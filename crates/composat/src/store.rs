use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use memmap2::Mmap;
use quick_cache::sync::{Cache as QuickCache, DefaultLifecycle, GuardResult};
use quick_cache::{DefaultHashBuilder, OptionsBuilder, Weighter};
use tempfile::Builder as TempFileBuilder;

use crate::band::BandKey;
use crate::error::{ComposatError, Result};
use crate::reader::{BandAccessPattern, BandSource, SatelliteDataset};

/// Default block height (in rows) for random-access LRU caching of sequential segments.
pub const CACHE_BLOCK_ROWS: usize = 64;

/// Default LRU budget (512 MiB) for `SpillBacked`, `ChunkCached`, and `Auto` random reads.
pub const DEFAULT_LRU_BUDGET_BYTES: usize = 512 * 1024 * 1024;

/// Convert a memory limit in MiB to bytes, rejecting `usize` overflow.
pub fn mib_to_bytes(mib: usize) -> std::result::Result<usize, String> {
    mib.checked_mul(1024 * 1024).ok_or_else(|| format!("memory limit overflow: {mib} MiB"))
}

/// Parse a memory limit string such as `512` (MiB), `512M`, `1GiB`, `2048K`, or `4096B`
/// into bytes, rejecting invalid syntax and `usize` overflow.
pub fn parse_memory_limit_bytes(s: &str) -> std::result::Result<usize, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("empty memory limit value".to_string());
    }
    let upper = trimmed.to_ascii_uppercase();
    let (num_str, mult): (&str, usize) =
        if let Some(n) = upper.strip_suffix("GIB").or_else(|| upper.strip_suffix('G')) { (n, 1024 * 1024 * 1024) }
        else if let Some(n) = upper.strip_suffix("MIB").or_else(|| upper.strip_suffix('M')) { (n, 1024 * 1024) }
        else if let Some(n) = upper.strip_suffix("KIB").or_else(|| upper.strip_suffix('K')) { (n, 1024) }
        else if let Some(n) = upper.strip_suffix('B') { (n, 1) }
        else { (upper.as_str(), 1024 * 1024) };
    let value: usize = num_str.trim().parse().map_err(|_| format!("invalid memory limit '{trimmed}'"))?;
    value.checked_mul(mult).ok_or_else(|| format!("memory limit overflow: '{trimmed}'"))
}

/// Unified runtime backing configuration derived from [`BandStoreMode`] and dataset access pattern.
///
/// Note on memory accounting: OS page-cache pages backing persistent `.cmmap` files in `cache_dir`
/// are managed by the kernel and sit outside `MemoryBounded`'s process-heap reservation budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TieredBacking {
    pub in_memory_budget_bytes: usize,
    pub lru_budget_bytes: usize,
    /// Temporary spill directory (files removed when dropped or on process exit).
    pub spill_dir: Option<PathBuf>,
    /// Optional persistent `mmap` cache directory retained across processes.
    pub cache_dir: Option<PathBuf>,
    /// Optional soft cap (in bytes) for retained `.cmmap` files in `cache_dir`.
    pub max_cache_bytes: Option<u64>,
}

/// Adaptive storage strategy for `BandStore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BandStoreMode {
    /// Use `SpillBacked` for sequential-segment datasets (HSD) and `ChunkCached` for random-chunk datasets.
    Auto { spill_dir: Option<PathBuf>, lru_budget_bytes: usize },
    /// Decompress sequential compressed segments once to a temporary file and serve random reads via LRU.
    SpillBacked { spill_dir: Option<PathBuf>, lru_budget_bytes: usize },
    /// Prefer keeping decompressed `u16` segments in RAM up to `max_memory_bytes`, spilling overflow to disk.
    MemoryBounded { max_memory_bytes: usize, spill_dir: Option<PathBuf> },
    /// Directly cache decoded random-access chunks (e.g. HDF5 2D chunks) in the shared LRU cache without spilling.
    ChunkCached { lru_budget_bytes: usize },
}

impl BandStoreMode {
    /// Adaptive default with default LRU budget and system temp dir.
    pub fn auto() -> Self {
        Self::Auto { spill_dir: None, lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES }
    }

    /// Parse a store mode name and attach optional memory budget and temporary spill directory.
    pub fn parse_with_options(
        mode: &str,
        memory_bytes: Option<usize>,
        spill_dir: Option<PathBuf>,
    ) -> std::result::Result<Self, String> {
        let budget = memory_bytes.unwrap_or(DEFAULT_LRU_BUDGET_BYTES);
        match Self::from_str(mode)? {
            Self::Auto { .. } => Ok(Self::Auto { spill_dir, lru_budget_bytes: budget }),
            Self::SpillBacked { .. } => Ok(Self::SpillBacked { spill_dir, lru_budget_bytes: budget }),
            Self::MemoryBounded { .. } => Ok(Self::MemoryBounded { max_memory_bytes: budget, spill_dir }),
            Self::ChunkCached { .. } if spill_dir.is_some() => {
                Err("store_mode='chunk_cached' cannot be combined with spill_dir".to_string())
            }
            Self::ChunkCached { .. } => Ok(Self::ChunkCached { lru_budget_bytes: budget }),
        }
    }

    pub(crate) fn resolve_backing(&self, pattern: BandAccessPattern) -> TieredBacking {
        match self {
            Self::Auto { spill_dir, lru_budget_bytes }
            | Self::SpillBacked { spill_dir, lru_budget_bytes } => TieredBacking {
                in_memory_budget_bytes: 0,
                lru_budget_bytes: *lru_budget_bytes,
                spill_dir: spill_dir.clone(),
                cache_dir: None,
                max_cache_bytes: None,
            },
            Self::ChunkCached { lru_budget_bytes } => TieredBacking {
                in_memory_budget_bytes: 0,
                lru_budget_bytes: *lru_budget_bytes,
                spill_dir: None,
                cache_dir: None,
                max_cache_bytes: None,
            },
            Self::MemoryBounded { max_memory_bytes, spill_dir } => {
                let (in_memory_budget_bytes, lru_budget_bytes) =
                    memory_bounded_budgets(pattern, *max_memory_bytes);
                TieredBacking {
                    in_memory_budget_bytes,
                    lru_budget_bytes,
                    spill_dir: spill_dir.clone(),
                    cache_dir: None,
                    max_cache_bytes: None,
                }
            }
        }
    }
}

impl FromStr for BandStoreMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "auto" => Ok(Self::auto()),
            "spill" | "spill_backed" => Ok(Self::SpillBacked { spill_dir: None, lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES }),
            "memory" | "memory_bounded" => Ok(Self::MemoryBounded { max_memory_bytes: DEFAULT_LRU_BUDGET_BYTES, spill_dir: None }),
            "chunk_cached" => Ok(Self::ChunkCached { lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES }),
            other => Err(format!("unsupported store_mode '{other}' (expected auto, spill, memory, or chunk_cached)")),
        }
    }
}

impl Default for BandStoreMode {
    fn default() -> Self { Self::auto() }
}

/// Runtime I/O and cache statistics for `BandStore`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub segments_decompressed: u64,
    pub chunks_decompressed: u64,
    pub bytes_spilled: u64,
    pub bytes_in_memory: u64,
    pub block_cache_bytes: u64,
    pub lru_hits: u64,
    pub lru_misses: u64,
    pub persistent_cache_hits: u64,
    pub persistent_cache_writes: u64,
}

impl StoreStats {
    /// Compute per-render counter deltas since `before`, keeping live `bytes_in_memory`
    /// and `block_cache_bytes`.
    pub fn delta_since(self, before: Self) -> Self {
        Self {
            segments_decompressed: self.segments_decompressed.saturating_sub(before.segments_decompressed),
            chunks_decompressed: self.chunks_decompressed.saturating_sub(before.chunks_decompressed),
            bytes_spilled: self.bytes_spilled.saturating_sub(before.bytes_spilled),
            bytes_in_memory: self.bytes_in_memory,
            block_cache_bytes: self.block_cache_bytes,
            lru_hits: self.lru_hits.saturating_sub(before.lru_hits),
            lru_misses: self.lru_misses.saturating_sub(before.lru_misses),
            persistent_cache_hits: self.persistent_cache_hits.saturating_sub(before.persistent_cache_hits),
            persistent_cache_writes: self.persistent_cache_writes.saturating_sub(before.persistent_cache_writes),
        }
    }
}

/// Thread-safe atomic backing counters shared across all `BandSource` instances in a `BandStore`.
#[derive(Default)]
pub struct AtomicStoreStats {
    segments_decompressed: AtomicU64,
    chunks_decompressed: AtomicU64,
    bytes_spilled: AtomicU64,
    bytes_in_memory: AtomicUsize,
    lru_hits: AtomicU64,
    lru_misses: AtomicU64,
    persistent_cache_hits: AtomicU64,
    persistent_cache_writes: AtomicU64,
}

/// RAII guard for a byte reservation against [`AtomicStoreStats`].
#[must_use = "dropping a MemoryReservation releases the reserved memory budget unless commit() is called"]
pub struct MemoryReservation<'a> {
    stats: &'a AtomicStoreStats,
    bytes: usize,
}

impl MemoryReservation<'_> {
    #[inline]
    pub fn commit(mut self) { self.bytes = 0; }
}

impl Drop for MemoryReservation<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.stats.release_memory(self.bytes);
        }
    }
}

impl AtomicStoreStats {
    #[inline]
    pub fn record_segment_decompressed(&self) { self.segments_decompressed.fetch_add(1, Ordering::Relaxed); }

    #[inline]
    pub fn record_chunk_decompressed(&self) { self.chunks_decompressed.fetch_add(1, Ordering::Relaxed); }

    #[inline]
    pub fn add_bytes_spilled(&self, bytes: u64) { self.bytes_spilled.fetch_add(bytes, Ordering::Relaxed); }

    #[inline]
    pub fn record_lru_hit(&self) { self.lru_hits.fetch_add(1, Ordering::Relaxed); }

    #[inline]
    pub fn record_lru_miss(&self) { self.lru_misses.fetch_add(1, Ordering::Relaxed); }

    #[inline]
    pub fn record_persistent_cache_hit(&self) { self.persistent_cache_hits.fetch_add(1, Ordering::Relaxed); }

    #[inline]
    pub fn record_persistent_cache_write(&self) { self.persistent_cache_writes.fetch_add(1, Ordering::Relaxed); }

    /// Attempt to reserve `bytes` against `limit_bytes` for in-memory segment storage.
    #[inline]
    pub fn try_reserve_memory(&self, bytes: usize, limit_bytes: usize) -> Option<MemoryReservation<'_>> {
        let mut cur = self.bytes_in_memory.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(bytes).filter(|&n| n <= limit_bytes)?;
            match self.bytes_in_memory.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some(MemoryReservation { stats: self, bytes }),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Release `bytes` previously reserved in `bytes_in_memory`, saturating at zero.
    #[inline]
    pub fn release_memory(&self, bytes: usize) {
        let mut cur = self.bytes_in_memory.load(Ordering::Relaxed);
        while let Err(actual) = self.bytes_in_memory.compare_exchange_weak(
            cur, cur.saturating_sub(bytes), Ordering::Relaxed, Ordering::Relaxed,
        ) {
            cur = actual;
        }
    }

    #[inline]
    pub fn snapshot(&self) -> StoreStats {
        StoreStats {
            segments_decompressed: self.segments_decompressed.load(Ordering::Relaxed),
            chunks_decompressed: self.chunks_decompressed.load(Ordering::Relaxed),
            bytes_spilled: self.bytes_spilled.load(Ordering::Relaxed),
            bytes_in_memory: self.bytes_in_memory.load(Ordering::Relaxed) as u64,
            block_cache_bytes: 0,
            lru_hits: self.lru_hits.load(Ordering::Relaxed),
            lru_misses: self.lru_misses.load(Ordering::Relaxed),
            persistent_cache_hits: self.persistent_cache_hits.load(Ordering::Relaxed),
            persistent_cache_writes: self.persistent_cache_writes.load(Ordering::Relaxed),
        }
    }
}

/// Compact key identifying a decoded `u16` block (1D row strip or 2D chunk) in `SharedBlockCache`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockCacheKey {
    pub band_slot: u32,
    pub part_idx: u32,
    pub block_idx: u32,
}

#[derive(Clone, Default)]
struct BlockWeighter;

impl Weighter<BlockCacheKey, Arc<[u16]>> for BlockWeighter {
    #[inline]
    fn weight(&self, _key: &BlockCacheKey, val: &Arc<[u16]>) -> u64 {
        (val.len() * std::mem::size_of::<u16>()).max(1) as u64
    }
}

type BlockCache = QuickCache<BlockCacheKey, Arc<[u16]>, BlockWeighter>;

/// Thread-safe byte-budgeted block cache shared across all bands in a `BandStore`
/// with single-flight loading via [`get_or_load`](Self::get_or_load).
pub struct SharedBlockCache {
    budget_bytes: usize,
    cache: Option<BlockCache>,
}

impl SharedBlockCache {
    pub fn new(budget_bytes: usize) -> Self {
        let cache = (budget_bytes > 0).then(|| {
            // Keep per-shard budgets large enough for full 0.5 km HSD 64-row blocks (~2.8 MiB).
            let target_shards = (budget_bytes / (4 * 1024 * 1024)).clamp(1, 16);
            let shards = 1usize << (usize::BITS - 1 - target_shards.leading_zeros());
            let estimated_items = (budget_bytes / (512 * 1024)).max(shards * 4);
            let options = OptionsBuilder::new()
                .shards(shards)
                .estimated_items_capacity(estimated_items)
                .weight_capacity(budget_bytes as u64)
                .build()
                .expect("valid quick_cache options");
            QuickCache::with_options(options, BlockWeighter, DefaultHashBuilder::default(), DefaultLifecycle::default())
        });
        Self { budget_bytes, cache }
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize { self.budget_bytes }

    #[inline]
    pub fn is_enabled(&self) -> bool { self.cache.is_some() }

    #[inline]
    pub fn weight_bytes(&self) -> u64 { self.cache.as_ref().map_or(0, |c| c.weight()) }

    /// Look up `key` or load it once across concurrent callers, returning `(data, was_hit)`.
    pub fn get_or_load<F>(&self, key: BlockCacheKey, loader: F) -> Result<(Arc<[u16]>, bool)>
    where
        F: FnOnce() -> Result<Arc<[u16]>>,
    {
        let Some(cache) = &self.cache else {
            return Ok((loader()?, false));
        };
        match cache.get_value_or_guard(&key, None) {
            GuardResult::Value(val) => Ok((val, true)),
            GuardResult::Guard(guard) => {
                let data = loader()?;
                let _ = guard.insert(Arc::clone(&data));
                Ok((data, false))
            }
            GuardResult::Timeout => unreachable!("get_value_or_guard without timeout cannot time out"),
        }
    }
}

type RingEvictFn = Box<dyn Fn() -> Result<()> + Send>;

/// Store-wide FIFO bounded segment ring buffer that evicts oldest in-memory segments to spill files
/// when reserving a new segment would exceed its byte budget.
pub(crate) struct SegmentRing {
    budget_bytes: usize,
    max_budget_bytes: usize,
    entries: Mutex<VecDeque<RingEvictFn>>,
}

impl SegmentRing {
    pub(crate) fn new(budget_bytes: usize) -> Self {
        Self::with_borrow_budget(budget_bytes, budget_bytes)
    }

    pub(crate) fn with_borrow_budget(budget_bytes: usize, max_budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            max_budget_bytes: max_budget_bytes.max(budget_bytes),
            entries: Mutex::new(VecDeque::new()),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn budget_bytes(&self) -> usize { self.budget_bytes }

    pub(crate) fn try_reserve<'a>(
        &self,
        stats: &'a AtomicStoreStats,
        bytes: usize,
    ) -> Result<Option<MemoryReservation<'a>>> {
        if self.budget_bytes == 0 || bytes > self.max_budget_bytes {
            return Ok(None);
        }
        // Allow a single large segment (e.g. 96.8 MB 500 m HSD) to borrow unused block-cache
        // headroom up to `max_budget_bytes` instead of always bypassing to spill.
        let limit = self.budget_bytes.max(bytes.min(self.max_budget_bytes));
        loop {
            let evict = {
                let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(res) = stats.try_reserve_memory(bytes, limit) {
                    return Ok(Some(res));
                }
                guard.pop_front()
            };
            let Some(evict) = evict else {
                // All budget bytes are currently held by concurrent in-flight decompressions.
                return Ok(None);
            };
            if let Err(err) = evict() {
                // Retain the entry on eviction failure (e.g. disk full) so quota is never leaked.
                let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
                guard.push_front(evict);
                return Err(err);
            }
        }
    }

    pub(crate) fn commit_and_push(&self, reservation: MemoryReservation<'_>, evict: RingEvictFn) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.push_back(evict);
        reservation.commit();
    }

    /// Evict all currently resident ring entries in FIFO order to lower peak memory before
    /// non-streaming monolithic decodes fall back to disk.
    pub(crate) fn evict_all(&self) -> Result<()> {
        loop {
            let evict = {
                let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
                guard.pop_front()
            };
            let Some(evict) = evict else {
                return Ok(());
            };
            if let Err(err) = evict() {
                let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
                guard.push_front(evict);
                return Err(err);
            }
        }
    }
}

/// Split the `lru_budget_bytes` budget between the bounded `SegmentRing` and `SharedBlockCache`
/// for `Auto`/`SpillBacked` sequential-segment datasets.
pub(crate) fn segment_ring_and_cache_budgets(
    backing: &TieredBacking,
    pattern: BandAccessPattern,
) -> (usize, usize) {
    if pattern == BandAccessPattern::SequentialSegments
        && backing.in_memory_budget_bytes == 0
        && backing.lru_budget_bytes > 0
    {
        let block_cache = backing.lru_budget_bytes / 4;
        let ring = backing.lru_budget_bytes.saturating_sub(block_cache);
        (ring, block_cache)
    } else {
        (0, backing.lru_budget_bytes)
    }
}

/// Per-band storage context injected into `SatelliteDataset::open_band`.
#[derive(Clone)]
pub struct BandStoreContext {
    backing: TieredBacking,
    band_slot: u32,
    cache: Arc<SharedBlockCache>,
    segment_ring: Arc<SegmentRing>,
    stats: Arc<AtomicStoreStats>,
}

impl BandStoreContext {
    pub fn new(
        backing: TieredBacking,
        band_slot: u32,
        cache: Arc<SharedBlockCache>,
        stats: Arc<AtomicStoreStats>,
    ) -> Self {
        Self { backing, band_slot, cache, segment_ring: Arc::new(SegmentRing::new(0)), stats }
    }

    pub(crate) fn with_segment_ring(mut self, ring: Arc<SegmentRing>) -> Self {
        self.segment_ring = ring;
        self
    }

    #[inline]
    pub fn backing(&self) -> &TieredBacking { &self.backing }

    #[inline]
    pub fn band_slot(&self) -> u32 { self.band_slot }

    #[inline]
    pub fn cache(&self) -> &Arc<SharedBlockCache> { &self.cache }

    #[inline]
    pub(crate) fn segment_ring(&self) -> &Arc<SegmentRing> { &self.segment_ring }

    #[inline]
    pub fn stats(&self) -> &Arc<AtomicStoreStats> { &self.stats }
}

struct BandSlot {
    slot: u32,
    source: OnceLock<Arc<dyn BandSource>>,
    init_lock: Mutex<()>,
}

/// Split a `MemoryBounded` total budget into `(in_memory_budget, lru_budget)` summing to `max_memory_bytes`.
pub(crate) fn memory_bounded_budgets(pattern: BandAccessPattern, max_memory_bytes: usize) -> (usize, usize) {
    match pattern {
        BandAccessPattern::RandomChunks => (0, max_memory_bytes),
        BandAccessPattern::SequentialSegments => {
            let lru = (max_memory_bytes / 4).min(DEFAULT_LRU_BUDGET_BYTES);
            (max_memory_bytes.saturating_sub(lru), lru)
        }
    }
}

/// Sensor-agnostic low-memory band store coordinating `BandSource` lifetimes,
/// global LRU block caching, and runtime I/O statistics.
pub struct BandStore {
    dataset: Arc<dyn SatelliteDataset>,
    mode: BandStoreMode,
    backing: TieredBacking,
    bands: RwLock<HashMap<(BandKey, u32), Arc<BandSlot>>>,
    next_slot: AtomicU32,
    cache: Arc<SharedBlockCache>,
    segment_ring: Arc<SegmentRing>,
    stats: Arc<AtomicStoreStats>,
}

const CACHE_MAGIC: [u8; 8] = *b"CMPMCAC\0";
const CACHE_VERSION: u32 = 2;
const CACHE_HEADER_LEN: usize = 96;
const HOST_ENDIAN_FLAG: u32 = if cfg!(target_endian = "big") { 1 } else { 0 };
const SOURCE_HEADER_DIGEST_BYTES: usize = 4096;
const STALE_TEMP_PREFIX: &str = ".tmp_cmmap_";
const STALE_TEMP_SUFFIX: &str = ".part";
const STALE_TEMP_MAX_AGE: Duration = Duration::from_secs(3600);

/// Deterministic content key for a persistent `mmap` band/segment cache entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PersistentCacheKey {
    pub(crate) filename: String,
    pub(crate) source_len: u64,
    pub(crate) source_mtime_secs: i64,
    pub(crate) source_mtime_nanos: u32,
    pub(crate) source_header_digest: (u64, u64),
}

fn fnv1a_pair(parts: &[&[u8]]) -> (u64, u64) {
    const FNV_PRIME_A: u64 = 0x0000_0100_0000_01b3;
    const FNV_PRIME_B: u64 = 0x9e37_79b1_85eb_ca87;
    let mut hi: u64 = 0xcbf2_9ce4_8422_2325;
    let mut lo: u64 = 0x8422_2325_cbf2_9ce4;
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            hi = (hi ^ 0xff).wrapping_mul(FNV_PRIME_A);
            lo = (lo ^ 0xff).wrapping_mul(FNV_PRIME_B);
        }
        for &b in *part {
            hi = (hi ^ u64::from(b)).wrapping_mul(FNV_PRIME_A);
            lo = (lo ^ u64::from(b)).wrapping_mul(FNV_PRIME_B);
        }
    }
    (hi, lo)
}

fn file_mtime_parts(meta: &fs::Metadata) -> (i64, u32) {
    let Ok(modified) = meta.modified() else {
        return (0, 0);
    };
    match modified.duration_since(UNIX_EPOCH) {
        Ok(d) => (i64::try_from(d.as_secs()).unwrap_or(i64::MAX), d.subsec_nanos()),
        Err(err) => {
            let d = err.duration();
            let secs = i64::try_from(d.as_secs()).unwrap_or(i64::MAX);
            if d.subsec_nanos() == 0 {
                (secs.saturating_neg(), 0)
            } else {
                (secs.saturating_neg().saturating_sub(1), 1_000_000_000 - d.subsec_nanos())
            }
        }
    }
}

fn read_source_header_digest(source_path: &Path) -> Result<(u64, u64)> {
    let mut file = File::open(source_path)?;
    let mut buf = [0u8; SOURCE_HEADER_DIGEST_BYTES];
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = file.read(&mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok(fnv1a_pair(&[&buf[..filled]]))
}

impl PersistentCacheKey {
    pub(crate) fn from_source(
        source_path: &Path,
        band: &BandKey,
        nominal_resolution_m: u32,
        tag: &str,
    ) -> Result<Self> {
        let meta = fs::metadata(source_path)?;
        let source_len = meta.len();
        let (source_mtime_secs, source_mtime_nanos) = file_mtime_parts(&meta);
        let source_header_digest = read_source_header_digest(source_path)?;
        let canonical = fs::canonicalize(source_path).unwrap_or_else(|_| source_path.to_path_buf());
        let path_bytes = canonical.to_string_lossy();
        let res_bytes = nominal_resolution_m.to_le_bytes();
        let (hash_hi, hash_lo) =
            fnv1a_pair(&[path_bytes.as_bytes(), band.as_str().as_bytes(), &res_bytes, tag.as_bytes()]);
        let sanitized_band: String = band
            .as_str()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let filename = format!("v{CACHE_VERSION}_{sanitized_band}_{hash_hi:016x}{hash_lo:016x}.cmmap");
        Ok(Self { filename, source_len, source_mtime_secs, source_mtime_nanos, source_header_digest })
    }
}

fn encode_cache_header(width: u64, height: u64, key: &PersistentCacheKey, payload_crc32: u32) -> [u8; CACHE_HEADER_LEN] {
    let mut h = [0u8; CACHE_HEADER_LEN];
    h[0..8].copy_from_slice(&CACHE_MAGIC);
    h[8..12].copy_from_slice(&CACHE_VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&HOST_ENDIAN_FLAG.to_le_bytes());
    h[16..24].copy_from_slice(&width.to_le_bytes());
    h[24..32].copy_from_slice(&height.to_le_bytes());
    h[32..40].copy_from_slice(&key.source_len.to_le_bytes());
    h[40..48].copy_from_slice(&key.source_mtime_secs.to_le_bytes());
    h[48..52].copy_from_slice(&key.source_mtime_nanos.to_le_bytes());
    h[52..56].copy_from_slice(&payload_crc32.to_le_bytes());
    h[56..64].copy_from_slice(&key.source_header_digest.0.to_le_bytes());
    h[64..72].copy_from_slice(&key.source_header_digest.1.to_le_bytes());
    let header_crc = crc32fast::hash(&h[0..72]);
    h[72..76].copy_from_slice(&header_crc.to_le_bytes());
    h
}

/// Remove orphaned `.tmp_cmmap_*.part` files older than `max_age` from `cache_dir`.
pub(crate) fn sweep_stale_part_files(cache_dir: &Path, max_age: Duration) {
    let Ok(entries) = fs::read_dir(cache_dir) else { return; };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with(STALE_TEMP_PREFIX) || !name.ends_with(STALE_TEMP_SUFFIX) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue; };
        if !meta.is_file() { continue; }
        let Ok(modified) = meta.modified() else { continue; };
        if now.duration_since(modified).is_ok_and(|age| age >= max_age) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Evict oldest `.cmmap` files (by modification time) until total cache size is `<= max_cache_bytes`.
///
/// The newly written `keep_path` is never evicted, and transient delete errors (for example,
/// active memory mappings on Windows) are ignored.
pub(crate) fn evict_cache_dir_over_limit(cache_dir: &Path, max_cache_bytes: u64, keep_path: Option<&Path>) {
    let Ok(entries) = fs::read_dir(cache_dir) else { return; };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total_bytes = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("cmmap") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue; };
        if !meta.is_file() { continue; }
        let len = meta.len();
        total_bytes = total_bytes.saturating_add(len);
        let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
        files.push((mtime, len, path));
    }
    if total_bytes <= max_cache_bytes {
        return;
    }
    files.sort_by_key(|(mtime, _, _)| *mtime);
    for (_, len, path) in files {
        if total_bytes <= max_cache_bytes {
            break;
        }
        if keep_path.is_some_and(|keep| keep == path.as_path()) {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
        }
    }
}

/// Streaming writer that writes host-endian `u16` payload bytes and incrementally computes
/// the full payload CRC32 checksum in a single sequential pass.
pub(crate) struct PersistentU16Writer {
    inner: BufWriter<File>,
    bytes_written: usize,
    hasher: crc32fast::Hasher,
    #[cfg(target_endian = "big")]
    scratch: Vec<u8>,
}

impl PersistentU16Writer {
    fn new(file: File, _expected_payload_bytes: usize) -> Self {
        Self {
            inner: BufWriter::with_capacity(256 * 1024, file),
            bytes_written: 0,
            hasher: crc32fast::Hasher::new(),
            #[cfg(target_endian = "big")]
            scratch: Vec::new(),
        }
    }

    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let write_end = self.bytes_written.checked_add(bytes.len()).ok_or_else(|| {
            ComposatError::Store("persistent cache payload byte count overflow".to_string())
        })?;
        self.hasher.update(bytes);
        self.inner.write_all(bytes)?;
        self.bytes_written = write_end;
        Ok(())
    }

    pub(crate) fn write_u16_slice(&mut self, pixels: &[u16]) -> Result<()> {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `u16` has no padding or invalid bit patterns; we only read its native-endian
            // byte representation for the lifetime of `pixels`.
            let bytes = unsafe {
                std::slice::from_raw_parts(pixels.as_ptr().cast::<u8>(), std::mem::size_of_val(pixels))
            };
            self.write_bytes(bytes)
        }
        #[cfg(target_endian = "big")]
        {
            let mut scratch = std::mem::take(&mut self.scratch);
            let res = (|| -> Result<()> {
                for chunk in pixels.chunks(128 * 1024) {
                    scratch.clear();
                    scratch.reserve(chunk.len() * 2);
                    for &v in chunk {
                        scratch.extend_from_slice(&v.to_ne_bytes());
                    }
                    self.write_bytes(&scratch)?;
                }
                Ok(())
            })();
            self.scratch = scratch;
            res
        }
    }

    fn finish(mut self) -> Result<(File, usize, u32)> {
        self.inner.flush()?;
        let file = self.inner.into_inner().map_err(|e| e.into_error())?;
        Ok((file, self.bytes_written, self.hasher.finalize()))
    }
}

/// Immutable read-only memory-mapped `u16` raster stored in the persistent cache directory.
///
/// Safety contract: cache files are written to a unique temp file, flushed and `sync_all`'d,
/// closed, and atomically renamed into place. Callers and external processes must never mutate
/// or truncate a published `.cmmap` file in place while it may be mapped.
pub(crate) struct PersistentU16Mmap {
    mmap: Mmap,
}

impl PersistentU16Mmap {
    fn expected_payload_bytes(width: usize, height: usize) -> Option<usize> {
        width.checked_mul(height)?.checked_mul(std::mem::size_of::<u16>())
    }

    /// Open and strictly validate an existing cache entry; returns `None` on miss, staleness, or corruption.
    pub(crate) fn open_valid(
        cache_dir: &Path,
        key: &PersistentCacheKey,
        width: usize,
        height: usize,
    ) -> Option<Self> {
        let payload_bytes = Self::expected_payload_bytes(width, height)?;
        let expected_total = CACHE_HEADER_LEN.checked_add(payload_bytes)?;
        let path = cache_dir.join(&key.filename);
        let file = File::open(path).ok()?;
        let file_len = file.metadata().ok()?.len();
        if file_len != expected_total as u64 {
            return None;
        }
        // SAFETY: Cache files are immutable after `sync_all` + atomic rename publication and are
        // never mutated or truncated in place.
        let mmap = unsafe { Mmap::map(&file) }.ok()?;
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Sequential);
        if mmap.len() != expected_total {
            return None;
        }
        let h = &mmap[..CACHE_HEADER_LEN];
        if h[0..8] != CACHE_MAGIC {
            return None;
        }
        let read_u32 = |off: usize| u32::from_le_bytes(h[off..off + 4].try_into().unwrap());
        let read_u64 = |off: usize| u64::from_le_bytes(h[off..off + 8].try_into().unwrap());
        let read_i64 = |off: usize| i64::from_le_bytes(h[off..off + 8].try_into().unwrap());
        if read_u32(8) != CACHE_VERSION
            || read_u32(12) != HOST_ENDIAN_FLAG
            || read_u32(72) != crc32fast::hash(&h[0..72])
            || read_u64(16) != width as u64
            || read_u64(24) != height as u64
            || read_u64(32) != key.source_len
            || read_i64(40) != key.source_mtime_secs
            || read_u32(48) != key.source_mtime_nanos
            || read_u64(56) != key.source_header_digest.0
            || read_u64(64) != key.source_header_digest.1
        {
            return None;
        }
        let expected_crc = read_u32(52);
        if crc32fast::hash(&mmap[CACHE_HEADER_LEN..]) != expected_crc {
            return None;
        }
        Some(Self { mmap })
    }

    /// Stream-write a new cache entry via temp file + `sync_all` + atomic rename, then open and return it mapped.
    pub(crate) fn create_streaming<F>(
        cache_dir: &Path,
        key: &PersistentCacheKey,
        width: usize,
        height: usize,
        fill: F,
    ) -> Result<Self>
    where
        F: FnOnce(&mut PersistentU16Writer) -> Result<()>,
    {
        let expected_payload_bytes = Self::expected_payload_bytes(width, height).ok_or_else(|| {
            ComposatError::Store(format!("persistent cache dimensions overflow: {width}x{height}"))
        })?;
        fs::create_dir_all(cache_dir)?;
        let temp = TempFileBuilder::new()
            .prefix(STALE_TEMP_PREFIX)
            .suffix(STALE_TEMP_SUFFIX)
            .tempfile_in(cache_dir)?;
        let mut writer = PersistentU16Writer::new(temp.reopen()?, expected_payload_bytes);
        writer.inner.write_all(&[0u8; CACHE_HEADER_LEN])?;
        fill(&mut writer)?;
        let (mut file, written, payload_crc32) = writer.finish()?;
        if written != expected_payload_bytes {
            return Err(ComposatError::Store(format!(
                "persistent cache payload size mismatch: wrote {written} bytes, expected {expected_payload_bytes}"
            )));
        }
        file.seek(SeekFrom::Start(0))?;
        let header = encode_cache_header(width as u64, height as u64, key, payload_crc32);
        file.write_all(&header)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);

        let final_path = cache_dir.join(&key.filename);
        match temp.persist(&final_path) {
            Ok(_) => Self::open_valid(cache_dir, key, width, height).ok_or_else(|| {
                ComposatError::Store(format!(
                    "failed to reopen newly written persistent cache file '{}'",
                    final_path.display()
                ))
            }),
            Err(persist_err) => {
                if let Some(existing) = Self::open_valid(cache_dir, key, width, height) {
                    return Ok(existing);
                }
                Err(persist_err.error.into())
            }
        }
    }

    /// Borrow the mapped payload as a zero-copy `&[u16]` when properly aligned on host endian.
    #[inline]
    pub(crate) fn payload_u16_slice(&self) -> Option<&[u16]> {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `u16` has no invalid bit patterns; `align_to` verifies alignment and exact length.
            let (prefix, mid, suffix) = unsafe { self.mmap[CACHE_HEADER_LEN..].align_to::<u16>() };
            (prefix.is_empty() && suffix.is_empty()).then_some(mid)
        }
        #[cfg(target_endian = "big")]
        {
            None
        }
    }

    /// Decode a contiguous slice of `dst.len()` host-endian `u16` pixels from `(x, row)`.
    #[inline]
    pub(crate) fn read_row_slice(&self, row: usize, width: usize, x: usize, dst: &mut [u16]) {
        let elem_start = row * width + x;
        if let Some(aligned) = self.payload_u16_slice() {
            dst.copy_from_slice(&aligned[elem_start..elem_start + dst.len()]);
            return;
        }
        let start = CACHE_HEADER_LEN + elem_start * 2;
        let end = start + dst.len() * 2;
        let raw = &self.mmap[start..end];
        for (d, pair) in dst.iter_mut().zip(raw.chunks_exact(2)) {
            *d = u16::from_ne_bytes([pair[0], pair[1]]);
        }
    }
}

impl BandStore {
    pub fn new(dataset: Arc<dyn SatelliteDataset>, mode: BandStoreMode) -> Self {
        Self::with_cache_dir_and_limit(dataset, mode, None, None)
    }

    /// Construct a `BandStore` with an optional persistent `mmap` cache directory retained across runs.
    pub fn with_cache_dir(
        dataset: Arc<dyn SatelliteDataset>,
        mode: BandStoreMode,
        cache_dir: Option<PathBuf>,
    ) -> Self {
        Self::with_cache_dir_and_limit(dataset, mode, cache_dir, None)
    }

    /// Construct a `BandStore` with an optional persistent `mmap` cache directory and soft size cap.
    pub fn with_cache_dir_and_limit(
        dataset: Arc<dyn SatelliteDataset>,
        mode: BandStoreMode,
        cache_dir: Option<PathBuf>,
        max_cache_bytes: Option<u64>,
    ) -> Self {
        if let Some(dir) = cache_dir.as_deref() {
            sweep_stale_part_files(dir, STALE_TEMP_MAX_AGE);
        }
        let mut backing = mode.resolve_backing(dataset.access_pattern());
        backing.cache_dir = cache_dir;
        backing.max_cache_bytes = max_cache_bytes;
        let (ring_budget, cache_budget) = segment_ring_and_cache_budgets(&backing, dataset.access_pattern());
        let cache = Arc::new(SharedBlockCache::new(cache_budget));
        let segment_ring = Arc::new(SegmentRing::with_borrow_budget(ring_budget, backing.lru_budget_bytes));
        Self {
            dataset,
            mode,
            backing,
            bands: RwLock::new(HashMap::new()),
            next_slot: AtomicU32::new(0),
            cache,
            segment_ring,
            stats: Arc::new(AtomicStoreStats::default()),
        }
    }

    #[inline]
    pub fn dataset(&self) -> &dyn SatelliteDataset { self.dataset.as_ref() }

    #[inline]
    pub fn dataset_arc(&self) -> Arc<dyn SatelliteDataset> { Arc::clone(&self.dataset) }

    #[inline]
    pub fn mode(&self) -> &BandStoreMode { &self.mode }

    #[inline]
    pub fn stats(&self) -> StoreStats {
        let mut st = self.stats.snapshot();
        st.block_cache_bytes = self.cache.weight_bytes();
        st
    }

    fn open_band_inner(&self, band: &BandKey, target_res_m: Option<u32>) -> Result<Arc<dyn BandSource>> {
        let meta = match target_res_m {
            Some(res) => self.dataset.band_meta_for_resolution(band, res)?,
            None => self.dataset.band_meta(band)?,
        };
        let key = (band.clone(), meta.nominal_resolution_m);
        let existing = {
            let guard = self.bands.read().map_err(|_| ComposatError::Store("band table rwlock poisoned".to_string()))?;
            guard.get(&key).cloned()
        };
        let entry = match existing {
            Some(e) => e,
            None => {
                let mut guard = self.bands.write().map_err(|_| ComposatError::Store("band table rwlock poisoned".to_string()))?;
                Arc::clone(guard.entry(key).or_insert_with(|| {
                    Arc::new(BandSlot {
                        slot: self.next_slot.fetch_add(1, Ordering::Relaxed),
                        source: OnceLock::new(),
                        init_lock: Mutex::new(()),
                    })
                }))
            }
        };
        if let Some(src) = entry.source.get() {
            return Ok(Arc::clone(src));
        }
        let _guard = entry.init_lock.lock().map_err(|_| ComposatError::Store("band init lock poisoned".to_string()))?;
        if let Some(src) = entry.source.get() {
            return Ok(Arc::clone(src));
        }
        let ctx = BandStoreContext::new(self.backing.clone(), entry.slot, Arc::clone(&self.cache), Arc::clone(&self.stats))
            .with_segment_ring(Arc::clone(&self.segment_ring));
        let src = match target_res_m {
            Some(res) => self.dataset.open_band_for_resolution(band, res, &ctx)?,
            None => self.dataset.open_band(band, &ctx)?,
        };
        let _ = entry.source.set(Arc::clone(&src));
        Ok(src)
    }

    /// Lazily open and retain a `BandSource` handle with lock-free fast path and per-band single-flight init.
    pub fn open_band(&self, band: &BandKey) -> Result<Arc<dyn BandSource>> {
        self.open_band_inner(band, None)
    }

    /// Lazily open and retain the resolution variant of `band` matching `target_res_m`,
    /// allocating an isolated `band_slot` per `(BandKey, nominal_resolution_m)` pair.
    pub fn open_band_for_resolution(&self, band: &BandKey, target_res_m: u32) -> Result<Arc<dyn BandSource>> {
        self.open_band_inner(band, Some(target_res_m))
    }

    /// Read a contiguous horizontal row window `[start_row, start_row + row_count)` into `dst`.
    pub fn read_row_range(&self, band: &BandKey, start_row: usize, row_count: usize, dst: &mut [u16]) -> Result<()> {
        let width = self.dataset.band_meta(band)?.area.width();
        self.read_rect(band, 0, start_row, width, row_count, dst)
    }

    /// Read an arbitrary rectangular window `[x..x+w, y..y+h]` into `dst` (row-major, North-up).
    pub fn read_rect(&self, band: &BandKey, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        let src = self.open_band(band)?;
        if !crate::reader::validate_read_rect(band, src.width(), src.height(), x, y, w, h, dst.len())? {
            return Ok(());
        }
        src.read_rect_raw(x, y, w, h, dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(block_idx: u32) -> BlockCacheKey {
        BlockCacheKey { band_slot: 0, part_idx: 0, block_idx }
    }

    #[test]
    fn shared_block_cache_evicts_over_budget() {
        let cache = SharedBlockCache::new(512);
        let load = |idx: u32| cache.get_or_load(key(idx), || Ok(Arc::from(vec![idx as u16; 128]))).expect("load ok");
        let (d0, hit0) = load(0);
        assert!(!hit0);
        assert_eq!(d0[0], 0);
        assert!(load(0).1);
        assert!(!load(1).1);
        assert!(!load(2).1);
        let inner = cache.cache.as_ref().expect("cache enabled");
        assert!(inner.weight() <= 512, "weight {} exceeded budget", inner.weight());
        assert!(inner.len() <= 2, "len {} exceeded 2 blocks", inner.len());
        assert!(!(inner.contains_key(&key(0)) && inner.contains_key(&key(1)) && inner.contains_key(&key(2))));
    }

    #[test]
    fn shared_block_cache_zero_budget_bypasses() {
        let cache = SharedBlockCache::new(0);
        assert!(!cache.is_enabled());
        let calls = AtomicUsize::new(0);
        for _ in 0..3 {
            let (data, hit) = cache.get_or_load(key(7), || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::from(vec![9u16; 16]))
            }).expect("load ok");
            assert!(!hit);
            assert_eq!(data[0], 9);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn shared_block_cache_recovers_after_loader_error() {
        let cache = SharedBlockCache::new(4096);
        let err = cache.get_or_load(key(1), || Err(ComposatError::Store("boom".to_string()))).expect_err("first load should fail");
        assert!(err.to_string().contains("boom"));
        let (data, hit1) = cache.get_or_load(key(1), || Ok(Arc::from(vec![42u16; 32]))).expect("retry should succeed");
        assert!(!hit1);
        assert_eq!(data[0], 42);
        let (data2, hit2) = cache.get_or_load(key(1), || panic!("should be cached")).expect("cached hit");
        assert!(hit2);
        assert_eq!(data2[0], 42);
    }

    #[test]
    fn memory_bounded_budgets_never_exceed_total() {
        for total in [0usize, 128, 171, 512 * 1024 * 1024, 2usize.saturating_mul(1024 * 1024 * 1024), 4usize.saturating_mul(1024 * 1024 * 1024)] {
            let (seq_mem, seq_lru) = memory_bounded_budgets(BandAccessPattern::SequentialSegments, total);
            assert_eq!(seq_mem + seq_lru, total, "seq total={total}");
            assert!(seq_lru <= DEFAULT_LRU_BUDGET_BYTES);
            let (rnd_mem, rnd_lru) = memory_bounded_budgets(BandAccessPattern::RandomChunks, total);
            assert_eq!((rnd_mem, rnd_lru), (0, total), "rnd total={total}");
        }
        let ds = Arc::new(MockDataset::new(BandAccessPattern::SequentialSegments, &["B01"], None));
        let mode = BandStoreMode::MemoryBounded { max_memory_bytes: 1024, spill_dir: None };
        let store = BandStore::new(ds, mode.clone());
        assert_eq!(store.mode(), &mode);
        assert_eq!(store.cache.budget_bytes(), 256);
        assert_eq!(
            store.backing,
            TieredBacking {
                in_memory_budget_bytes: 768,
                lru_budget_bytes: 256,
                spill_dir: None,
                cache_dir: None,
                max_cache_bytes: None,
            }
        );
    }

    struct MockBandSource { meta: crate::band::BandMeta }

    impl BandSource for MockBandSource {
        fn meta(&self) -> &crate::band::BandMeta { &self.meta }
        fn read_rect_raw(&self, _x: usize, _y: usize, _w: usize, _h: usize, _dst: &mut [u16]) -> Result<()> { Ok(()) }
        fn build_calibrator(&self, _mode: crate::band::CalibMode, _target: crate::band::CalibrationTarget) -> Result<crate::band::CalibrationLut> {
            Ok(crate::band::CalibrationLut::from_fn(self.meta.key.clone(), self.meta.quantity, |c| c as f32))
        }
    }

    struct MockDataset {
        pattern: BandAccessPattern,
        bands: Vec<crate::band::BandMeta>,
        barrier: Option<Arc<std::sync::Barrier>>,
        open_calls: Mutex<HashMap<BandKey, usize>>,
        fail_once: Mutex<Option<BandKey>>,
    }

    impl MockDataset {
        fn new(pattern: BandAccessPattern, names: &[&str], barrier: Option<Arc<std::sync::Barrier>>) -> Self {
            let area = crate::geo::AreaDefinition::from_lonlat_bbox("mock", "EPSG:4326", [0.0, 0.0, 10.0, 10.0], 4, 4).unwrap();
            let bands = names.iter().map(|n| crate::band::BandMeta {
                key: BandKey::new(*n),
                area: area.clone(),
                central_wavelength_um: 10.4,
                nominal_resolution_m: 2000,
                quantity: crate::band::PhysicalQuantity::BrightnessTemperatureK,
            }).collect();
            Self { pattern, bands, barrier, open_calls: Mutex::new(HashMap::new()), fail_once: Mutex::new(None) }
        }
    }

    impl SatelliteDataset for MockDataset {
        fn sensor(&self) -> crate::band::SensorKind { crate::band::SensorKind::Ahi }
        fn platform(&self) -> &str { "mock" }
        fn obs_time_midpoint_mjd(&self) -> f64 { 60_000.0 }
        fn satellite_position(&self) -> crate::geo::SatellitePosition {
            crate::geo::SatellitePosition { lon_deg: 140.7, lat_deg: 0.0, r_s_km: 42_164.0, r_eq_km: 6_378.137, r_pol_km: 6_356.752_3 }
        }
        fn available_bands(&self) -> Vec<BandKey> { self.bands.iter().map(|m| m.key.clone()).collect() }
        fn band_meta(&self, band: &BandKey) -> Result<&crate::band::BandMeta> {
            self.bands.iter().find(|m| &m.key == band).ok_or_else(|| ComposatError::BandNotFound(band.clone()))
        }
        fn access_pattern(&self) -> BandAccessPattern { self.pattern }
        fn open_band(&self, band: &BandKey, _store_ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
            *self.open_calls.lock().unwrap().entry(band.clone()).or_insert(0) += 1;
            let mut fail = self.fail_once.lock().unwrap();
            if fail.as_ref() == Some(band) {
                fail.take();
                return Err(ComposatError::Store("transient open error".to_string()));
            }
            drop(fail);
            if matches!(band.as_str(), "B01" | "B02") {
                if let Some(b) = &self.barrier {
                    b.wait();
                }
            }
            if band.as_str() == "B03" {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Ok(Arc::new(MockBandSource { meta: self.band_meta(band)?.clone() }))
        }
    }

    #[test]
    fn open_band_runs_different_bands_concurrently_and_deduplicates_same_band() {
        let ds = Arc::new(MockDataset::new(BandAccessPattern::RandomChunks, &["B01", "B02", "B03", "B04"], Some(Arc::new(std::sync::Barrier::new(2)))));
        *ds.fail_once.lock().unwrap() = Some(BandKey::new("B04"));
        let store = Arc::new(BandStore::new(Arc::clone(&ds) as Arc<dyn SatelliteDataset>, BandStoreMode::ChunkCached { lru_budget_bytes: 0 }));

        let (s1, s2) = (Arc::clone(&store), Arc::clone(&store));
        let t1 = std::thread::spawn(move || s1.open_band(&BandKey::new("B01")).unwrap());
        let t2 = std::thread::spawn(move || s2.open_band(&BandKey::new("B02")).unwrap());
        t1.join().unwrap();
        t2.join().unwrap();

        let srcs: Vec<_> = (0..4).map(|_| {
            let s = Arc::clone(&store);
            std::thread::spawn(move || s.open_band(&BandKey::new("B03")).unwrap())
        }).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect();
        for src in &srcs[1..] { assert!(Arc::ptr_eq(&srcs[0], src)); }
        assert_eq!(ds.open_calls.lock().unwrap().get(&BandKey::new("B03")), Some(&1));

        assert!(store.open_band(&BandKey::new("B04")).is_err());
        assert!(store.open_band(&BandKey::new("B04")).is_ok());
        assert_eq!(ds.open_calls.lock().unwrap().get(&BandKey::new("B04")), Some(&2));
        assert!(matches!(store.open_band(&BandKey::new("B99")), Err(ComposatError::BandNotFound(_))));
    }

    #[test]
    fn segment_ring_evicts_fifo_and_never_exceeds_budget() {
        let ring = SegmentRing::new(300);
        let stats = Arc::new(AtomicStoreStats::default());
        let evicted = Arc::new(Mutex::new(Vec::new()));

        assert_eq!(ring.budget_bytes(), 300);
        assert!(ring.try_reserve(&stats, 301).unwrap().is_none());

        for id in 0..5usize {
            let res = ring.try_reserve(&stats, 100).unwrap().expect("should reserve within budget");
            assert!(stats.snapshot().bytes_in_memory as usize <= 300);
            let (ev, st) = (Arc::clone(&evicted), Arc::clone(&stats));
            ring.commit_and_push(res, Box::new(move || {
                ev.lock().unwrap().push(id);
                st.release_memory(100);
                Ok(())
            }));
        }
        assert_eq!(stats.snapshot().bytes_in_memory, 300);
        assert_eq!(*evicted.lock().unwrap(), vec![0, 1]);

        // Empty queue with full budget returns Ok(None) rather than blocking.
        let busy_ring = SegmentRing::new(100);
        let busy_stats = AtomicStoreStats::default();
        let held = busy_stats.try_reserve_memory(100, 100).expect("hold budget");
        assert!(busy_ring.try_reserve(&busy_stats, 50).unwrap().is_none());
        drop(held);
        assert!(busy_ring.try_reserve(&busy_stats, 50).unwrap().is_some());
    }

    #[test]
    fn segment_ring_retains_entry_on_evict_error_and_borrows_headroom_for_500m() {
        use std::sync::atomic::AtomicBool;
        let ring = SegmentRing::new(100);
        let stats = Arc::new(AtomicStoreStats::default());
        let fail = Arc::new(AtomicBool::new(true));

        let r1 = ring.try_reserve(&stats, 100).unwrap().unwrap();
        let (f_c, s_c) = (Arc::clone(&fail), Arc::clone(&stats));
        ring.commit_and_push(r1, Box::new(move || {
            if f_c.load(Ordering::SeqCst) {
                return Err(ComposatError::Store("disk full".to_string()));
            }
            s_c.release_memory(100);
            Ok(())
        }));

        assert!(ring.try_reserve(&stats, 100).is_err());
        assert_eq!(stats.snapshot().bytes_in_memory, 100);
        // Entry was retained; clearing the fault lets the retry evict and reserve.
        fail.store(false, Ordering::SeqCst);
        let r2 = ring.try_reserve(&stats, 100).unwrap().expect("retry must evict retained entry");
        r2.commit();
        assert_eq!(stats.snapshot().bytes_in_memory, 100);

        // 128 MiB budget: 75% ring is 96 MiB, but 96.8 MB 500 m HSD segment must still fit via borrow.
        let backing = TieredBacking {
            in_memory_budget_bytes: 0,
            lru_budget_bytes: 128 * 1024 * 1024,
            spill_dir: None,
            cache_dir: None,
            max_cache_bytes: None,
        };
        let (ring_b, _cache_b) = segment_ring_and_cache_budgets(&backing, BandAccessPattern::SequentialSegments);
        let hsd_ring = SegmentRing::with_borrow_budget(ring_b, backing.lru_budget_bytes);
        let hsd_stats = AtomicStoreStats::default();
        let seg_500m = 22_000 * 2_200 * 2; // 96.8 MB
        let res = hsd_ring.try_reserve(&hsd_stats, seg_500m).unwrap();
        assert!(res.is_some(), "500 m segment ({seg_500m} B) must fit under 128 MiB budget");
    }

    #[test]
    fn segment_ring_evict_all_drains_fifo_and_retains_on_error() {
        use std::sync::atomic::AtomicBool;
        let ring = SegmentRing::new(300);
        let stats = Arc::new(AtomicStoreStats::default());
        let order = Arc::new(Mutex::new(Vec::new()));
        let fail_second = Arc::new(AtomicBool::new(true));

        for id in 0..3usize {
            let res = ring.try_reserve(&stats, 100).unwrap().unwrap();
            let (ord, st, fail) = (Arc::clone(&order), Arc::clone(&stats), Arc::clone(&fail_second));
            ring.commit_and_push(res, Box::new(move || {
                if id == 1 && fail.load(Ordering::SeqCst) {
                    return Err(ComposatError::Store("simulated spill failure".to_string()));
                }
                ord.lock().unwrap().push(id);
                st.release_memory(100);
                Ok(())
            }));
        }
        assert_eq!(stats.snapshot().bytes_in_memory, 300);

        // First entry evicts; second fails and must be pushed back without losing quota.
        assert!(ring.evict_all().is_err());
        assert_eq!(*order.lock().unwrap(), vec![0]);
        assert_eq!(stats.snapshot().bytes_in_memory, 200);

        // Clearing fault lets remaining entries drain in FIFO order.
        fail_second.store(false, Ordering::SeqCst);
        ring.evict_all().unwrap();
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2]);
        assert_eq!(stats.snapshot().bytes_in_memory, 0);

        // Repeated call on empty ring is a no-op.
        ring.evict_all().unwrap();
    }

    #[test]
    fn persistent_mmap_cache_round_trip_and_invalidation() {
        let tmp = tempfile::TempDir::new().unwrap();
        let src_path = tmp.path().join("src.dat");
        let cache_dir = tmp.path().join("cache");
        fs::write(&src_path, b"source-v1").unwrap();

        let b13 = BandKey::new("B13");
        let key_a = PersistentCacheKey::from_source(&src_path, &b13, 2000, "hsd_seg").unwrap();
        let key_b = PersistentCacheKey::from_source(&src_path, &b13, 2000, "other_tag").unwrap();
        let key_res = PersistentCacheKey::from_source(&src_path, &b13, 500, "hsd_seg").unwrap();
        assert_ne!(key_a.filename, key_b.filename);
        assert_ne!(key_a.filename, key_res.filename);

        // Small (<= 64 KiB) and large (> 64 KiB, catches mid-payload flips anywhere in file).
        for (tag, w, h) in [("small", 32usize, 16usize), ("large", 512usize, 256usize)] {
            let key = PersistentCacheKey::from_source(&src_path, &b13, 2000, tag).unwrap();
            let pixels: Vec<u16> = (0..(w * h)).map(|i| (i * 31 + 7) as u16).collect();
            let mapped = PersistentU16Mmap::create_streaming(&cache_dir, &key, w, h, |wr| {
                wr.write_u16_slice(&pixels)
            })
            .unwrap();
            let mut row = vec![0u16; w];
            for r in [0, h / 2, h - 1] {
                mapped.read_row_slice(r, w, 0, &mut row);
                assert_eq!(&row[..], &pixels[r * w..(r + 1) * w]);
            }
            drop(mapped);

            assert!(PersistentU16Mmap::open_valid(&cache_dir, &key, w, h).is_some());
            assert!(PersistentU16Mmap::open_valid(&cache_dir, &key, w + 1, h).is_none());

            let cache_path = cache_dir.join(&key.filename);
            let orig = fs::read(&cache_path).unwrap();

            // Truncated file.
            fs::write(&cache_path, &orig[..orig.len() - 1]).unwrap();
            assert!(PersistentU16Mmap::open_valid(&cache_dir, &key, w, h).is_none());

            // Wrong endian flag in header.
            let mut bad_endian = orig.clone();
            bad_endian[12..16].copy_from_slice(&(HOST_ENDIAN_FLAG ^ 1).to_le_bytes());
            fs::write(&cache_path, &bad_endian).unwrap();
            assert!(PersistentU16Mmap::open_valid(&cache_dir, &key, w, h).is_none());

            // Corrupted header byte.
            let mut bad_hdr = orig.clone();
            bad_hdr[20] ^= 0xff;
            fs::write(&cache_path, &bad_hdr).unwrap();
            assert!(PersistentU16Mmap::open_valid(&cache_dir, &key, w, h).is_none());

            // Corrupted payload bytes including arbitrary mid-payload offset (> 64 KiB).
            let payload_len = w * h * 2;
            let mid_off = payload_len / 2 + 137;
            let probes = if payload_len > 65_536 {
                vec![0, 71_000, mid_off, payload_len - 1]
            } else {
                vec![0, mid_off, payload_len - 1]
            };
            for off in probes {
                let mut bad_body = orig.clone();
                bad_body[CACHE_HEADER_LEN + off] ^= 0x55;
                fs::write(&cache_path, &bad_body).unwrap();
                assert!(
                    PersistentU16Mmap::open_valid(&cache_dir, &key, w, h).is_none(),
                    "{tag}: flip at payload offset {off} should invalidate entry"
                );
            }

            fs::write(&cache_path, &orig).unwrap();
            assert!(PersistentU16Mmap::open_valid(&cache_dir, &key, w, h).is_some());
        }

        // Same-length, same-mtime modification is invalidated by 4 KiB source header digest.
        let (w, h) = (32usize, 16usize);
        let fixed_mtime = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let same_len_a = b"source-AA";
        let same_len_b = b"source-BB";
        assert_eq!(same_len_a.len(), same_len_b.len());
        fs::OpenOptions::new().write(true).truncate(true).open(&src_path).unwrap().write_all(same_len_a).unwrap();
        fs::File::options().write(true).open(&src_path).unwrap().set_modified(fixed_mtime).unwrap();
        let digest_key_a = PersistentCacheKey::from_source(&src_path, &b13, 2000, "digest").unwrap();
        let pixels_a = vec![1111u16; w * h];
        drop(PersistentU16Mmap::create_streaming(&cache_dir, &digest_key_a, w, h, |wr| {
            wr.write_u16_slice(&pixels_a)
        }).unwrap());
        assert!(PersistentU16Mmap::open_valid(&cache_dir, &digest_key_a, w, h).is_some());

        fs::OpenOptions::new().write(true).truncate(true).open(&src_path).unwrap().write_all(same_len_b).unwrap();
        fs::File::options().write(true).open(&src_path).unwrap().set_modified(fixed_mtime).unwrap();
        let digest_key_b = PersistentCacheKey::from_source(&src_path, &b13, 2000, "digest").unwrap();
        assert_eq!(digest_key_a.source_len, digest_key_b.source_len);
        assert_eq!(digest_key_a.source_mtime_secs, digest_key_b.source_mtime_secs);
        assert_eq!(digest_key_a.source_mtime_nanos, digest_key_b.source_mtime_nanos);
        assert_ne!(digest_key_a.source_header_digest, digest_key_b.source_header_digest);
        assert!(PersistentU16Mmap::open_valid(&cache_dir, &digest_key_b, w, h).is_none());

        // Source length change produces a key that rejects the stale file and overwrites cleanly.
        let new_pixels = vec![4242u16; w * h];
        let overwritten = PersistentU16Mmap::create_streaming(&cache_dir, &digest_key_b, w, h, |wr| {
            wr.write_u16_slice(&new_pixels)
        })
        .unwrap();
        let mut got = vec![0u16; w];
        overwritten.read_row_slice(0, w, 0, &mut got);
        assert!(got.iter().all(|&v| v == 4242));
    }

    #[test]
    fn persistent_cache_sweeps_stale_parts_and_evicts_oldest_cmmap() {
        let tmp = tempfile::TempDir::new().unwrap();
        let cache_dir = tmp.path().join("cache");
        fs::create_dir_all(&cache_dir).unwrap();

        let stale_part = cache_dir.join(".tmp_cmmap_old.part");
        let fresh_part = cache_dir.join(".tmp_cmmap_new.part");
        fs::write(&stale_part, b"stale").unwrap();
        fs::write(&fresh_part, b"fresh").unwrap();
        let two_hours_ago = SystemTime::now() - Duration::from_secs(7200);
        fs::File::options().write(true).open(&stale_part).unwrap().set_modified(two_hours_ago).unwrap();

        sweep_stale_part_files(&cache_dir, STALE_TEMP_MAX_AGE);
        assert!(!stale_part.exists());
        assert!(fresh_part.exists());

        let oldest = cache_dir.join("a.cmmap");
        let middle = cache_dir.join("b.cmmap");
        let newest = cache_dir.join("c.cmmap");
        for (p, secs) in [(&oldest, 1_700_000_001), (&middle, 1_700_000_002), (&newest, 1_700_000_003)] {
            fs::write(p, vec![0u8; 100]).unwrap();
            fs::File::options().write(true).open(p).unwrap().set_modified(UNIX_EPOCH + Duration::from_secs(secs)).unwrap();
        }
        evict_cache_dir_over_limit(&cache_dir, 200, Some(&newest));
        assert!(!oldest.exists());
        assert!(middle.exists());
        assert!(newest.exists());
    }

    #[test]
    fn store_stats_reports_block_cache_bytes_and_chunks_decompressed() {
        let ds = Arc::new(MockDataset::new(BandAccessPattern::RandomChunks, &["B01"], None));
        let store = BandStore::new(ds, BandStoreMode::ChunkCached { lru_budget_bytes: 1024 * 1024 });
        let key = BlockCacheKey { band_slot: 0, part_idx: 0, block_idx: 0 };
        let _ = store.cache.get_or_load(key, || {
            store.stats.record_chunk_decompressed();
            Ok(Arc::from(vec![1u16; 128]))
        }).unwrap();
        let st = store.stats();
        assert_eq!(st.chunks_decompressed, 1);
        assert_eq!(st.segments_decompressed, 0);
        assert_eq!(st.block_cache_bytes, 256);
    }

    struct MultiResMockDataset {
        variants: Vec<crate::band::BandMeta>,
        opened: Mutex<Vec<(u32, u32)>>,
    }

    impl MultiResMockDataset {
        fn select(&self, band: &BandKey, target_res_m: Option<u32>) -> Result<&crate::band::BandMeta> {
            let matching: Vec<_> = self.variants.iter().filter(|m| &m.key == band).collect();
            if matching.is_empty() {
                return Err(ComposatError::BandNotFound(band.clone()));
            }
            let Some(target) = target_res_m else {
                return Ok(matching[0]);
            };
            let picked = matching
                .iter()
                .rev()
                .copied()
                .find(|m| m.nominal_resolution_m <= target)
                .unwrap_or(matching[0]);
            Ok(picked)
        }
    }

    impl SatelliteDataset for MultiResMockDataset {
        fn sensor(&self) -> crate::band::SensorKind { crate::band::SensorKind::Agri }
        fn platform(&self) -> &str { "FY-4B" }
        fn obs_time_midpoint_mjd(&self) -> f64 { 60_000.0 }
        fn satellite_position(&self) -> crate::geo::SatellitePosition {
            crate::geo::SatellitePosition { lon_deg: 105.0, lat_deg: 0.0, r_s_km: 42_164.0, r_eq_km: 6_378.137, r_pol_km: 6_356.752_3 }
        }
        fn available_bands(&self) -> Vec<BandKey> { vec![BandKey::new("C02")] }
        fn band_meta(&self, band: &BandKey) -> Result<&crate::band::BandMeta> { self.select(band, None) }
        fn band_meta_for_resolution(&self, band: &BandKey, target_res_m: u32) -> Result<&crate::band::BandMeta> {
            self.select(band, Some(target_res_m))
        }
        fn open_band(&self, band: &BandKey, store_ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
            let meta = self.select(band, None)?.clone();
            self.opened.lock().unwrap().push((meta.nominal_resolution_m, store_ctx.band_slot()));
            Ok(Arc::new(MockBandSource { meta }))
        }
        fn open_band_for_resolution(&self, band: &BandKey, target_res_m: u32, store_ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
            let meta = self.select(band, Some(target_res_m))?.clone();
            self.opened.lock().unwrap().push((meta.nominal_resolution_m, store_ctx.band_slot()));
            Ok(Arc::new(MockBandSource { meta }))
        }
    }

    #[test]
    fn open_band_for_resolution_isolates_slots_and_reuses_resolved_variants() {
        let area = crate::geo::AreaDefinition::from_lonlat_bbox("mock", "EPSG:4326", [0.0, 0.0, 10.0, 10.0], 4, 4).unwrap();
        let c02 = BandKey::new("C02");
        let variants = [500_u32, 1000, 2000, 4000]
            .into_iter()
            .map(|res| crate::band::BandMeta {
                key: c02.clone(),
                area: area.clone(),
                central_wavelength_um: 0.65,
                nominal_resolution_m: res,
                quantity: crate::band::PhysicalQuantity::ReflectancePercent,
            })
            .collect();
        let ds = Arc::new(MultiResMockDataset { variants, opened: Mutex::new(Vec::new()) });
        let store = BandStore::new(Arc::clone(&ds) as Arc<dyn SatelliteDataset>, BandStoreMode::ChunkCached { lru_budget_bytes: 0 });

        let s_default = store.open_band(&c02).unwrap();
        let s_501 = store.open_band_for_resolution(&c02, 501).unwrap();
        let s_250 = store.open_band_for_resolution(&c02, 250).unwrap();
        assert_eq!(s_default.meta().nominal_resolution_m, 500);
        assert!(Arc::ptr_eq(&s_default, &s_501));
        assert!(Arc::ptr_eq(&s_default, &s_250));

        let s_2004 = store.open_band_for_resolution(&c02, 2004).unwrap();
        let s_3500 = store.open_band_for_resolution(&c02, 3500).unwrap();
        assert_eq!(s_2004.meta().nominal_resolution_m, 2000);
        assert!(Arc::ptr_eq(&s_2004, &s_3500));
        assert!(!Arc::ptr_eq(&s_default, &s_2004));

        let s_4008 = store.open_band_for_resolution(&c02, 4008).unwrap();
        assert_eq!(s_4008.meta().nominal_resolution_m, 4000);

        let opened = ds.opened.lock().unwrap().clone();
        assert_eq!(opened.len(), 3);
        let res_list: Vec<u32> = opened.iter().map(|(r, _)| *r).collect();
        let slots: std::collections::HashSet<u32> = opened.iter().map(|(_, s)| *s).collect();
        assert_eq!(res_list, vec![500, 2000, 4000]);
        assert_eq!(slots.len(), 3);

        assert!(matches!(store.open_band_for_resolution(&BandKey::new("C99"), 2000), Err(ComposatError::BandNotFound(_))));
    }
}

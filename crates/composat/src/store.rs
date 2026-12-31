use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use quick_cache::sync::{Cache as QuickCache, DefaultLifecycle, GuardResult};
use quick_cache::{DefaultHashBuilder, OptionsBuilder, Weighter};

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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TieredBacking {
    pub in_memory_budget_bytes: usize,
    pub lru_budget_bytes: usize,
    pub spill_dir: Option<PathBuf>,
}

/// Adaptive storage strategy for `BandStore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BandStoreMode {
    /// Use `SpillBacked` for sequential-segment datasets (HSD) and `ChunkCached` for random-chunk datasets.
    Auto { cache_dir: Option<PathBuf>, lru_budget_bytes: usize },
    /// Decompress sequential compressed segments once to a temporary file and serve random reads via LRU.
    SpillBacked { cache_dir: Option<PathBuf>, lru_budget_bytes: usize },
    /// Prefer keeping decompressed `u16` segments in RAM up to `max_memory_bytes`, spilling overflow to disk.
    MemoryBounded { max_memory_bytes: usize, spill_dir: Option<PathBuf> },
    /// Directly cache decoded random-access chunks (e.g. HDF5 2D chunks) in the shared LRU cache without spilling.
    ChunkCached { lru_budget_bytes: usize },
}

impl BandStoreMode {
    /// Adaptive default with default LRU budget and system temp dir.
    pub fn auto() -> Self {
        Self::Auto { cache_dir: None, lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES }
    }

    /// Parse a store mode name and attach optional memory budget and cache/spill directory.
    pub fn parse_with_options(
        mode: &str,
        memory_bytes: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> std::result::Result<Self, String> {
        let budget = memory_bytes.unwrap_or(DEFAULT_LRU_BUDGET_BYTES);
        match Self::from_str(mode)? {
            Self::Auto { .. } => Ok(Self::Auto { cache_dir, lru_budget_bytes: budget }),
            Self::SpillBacked { .. } => Ok(Self::SpillBacked { cache_dir, lru_budget_bytes: budget }),
            Self::MemoryBounded { .. } => Ok(Self::MemoryBounded { max_memory_bytes: budget, spill_dir: cache_dir }),
            Self::ChunkCached { .. } if cache_dir.is_some() => {
                Err("store_mode='chunk_cached' cannot be combined with cache_dir".to_string())
            }
            Self::ChunkCached { .. } => Ok(Self::ChunkCached { lru_budget_bytes: budget }),
        }
    }

    pub(crate) fn resolve_backing(&self, pattern: BandAccessPattern) -> TieredBacking {
        match self {
            Self::Auto { cache_dir, lru_budget_bytes }
            | Self::SpillBacked { cache_dir, lru_budget_bytes } => TieredBacking {
                in_memory_budget_bytes: 0,
                lru_budget_bytes: *lru_budget_bytes,
                spill_dir: cache_dir.clone(),
            },
            Self::ChunkCached { lru_budget_bytes } => TieredBacking {
                in_memory_budget_bytes: 0,
                lru_budget_bytes: *lru_budget_bytes,
                spill_dir: None,
            },
            Self::MemoryBounded { max_memory_bytes, spill_dir } => {
                let (in_memory_budget_bytes, lru_budget_bytes) =
                    memory_bounded_budgets(pattern, *max_memory_bytes);
                TieredBacking { in_memory_budget_bytes, lru_budget_bytes, spill_dir: spill_dir.clone() }
            }
        }
    }
}

impl FromStr for BandStoreMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "auto" => Ok(Self::auto()),
            "spill" | "spill_backed" => Ok(Self::SpillBacked { cache_dir: None, lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES }),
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
    pub bytes_spilled: u64,
    pub bytes_in_memory: u64,
    pub lru_hits: u64,
    pub lru_misses: u64,
}

impl StoreStats {
    /// Compute per-render counter deltas since `before`, keeping live `bytes_in_memory`.
    pub fn delta_since(self, before: Self) -> Self {
        Self {
            segments_decompressed: self.segments_decompressed.saturating_sub(before.segments_decompressed),
            bytes_spilled: self.bytes_spilled.saturating_sub(before.bytes_spilled),
            bytes_in_memory: self.bytes_in_memory,
            lru_hits: self.lru_hits.saturating_sub(before.lru_hits),
            lru_misses: self.lru_misses.saturating_sub(before.lru_misses),
        }
    }
}

/// Thread-safe atomic backing counters shared across all `BandSource` instances in a `BandStore`.
#[derive(Default)]
pub struct AtomicStoreStats {
    segments_decompressed: AtomicU64,
    bytes_spilled: AtomicU64,
    bytes_in_memory: AtomicUsize,
    lru_hits: AtomicU64,
    lru_misses: AtomicU64,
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
    pub fn add_bytes_spilled(&self, bytes: u64) { self.bytes_spilled.fetch_add(bytes, Ordering::Relaxed); }

    #[inline]
    pub fn record_lru_hit(&self) { self.lru_hits.fetch_add(1, Ordering::Relaxed); }

    #[inline]
    pub fn record_lru_miss(&self) { self.lru_misses.fetch_add(1, Ordering::Relaxed); }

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
            bytes_spilled: self.bytes_spilled.load(Ordering::Relaxed),
            bytes_in_memory: self.bytes_in_memory.load(Ordering::Relaxed) as u64,
            lru_hits: self.lru_hits.load(Ordering::Relaxed),
            lru_misses: self.lru_misses.load(Ordering::Relaxed),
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
    bands: HashMap<BandKey, BandSlot>,
    cache: Arc<SharedBlockCache>,
    segment_ring: Arc<SegmentRing>,
    stats: Arc<AtomicStoreStats>,
}

impl BandStore {
    pub fn new(dataset: Arc<dyn SatelliteDataset>, mode: BandStoreMode) -> Self {
        let bands = dataset
            .available_bands()
            .into_iter()
            .enumerate()
            .map(|(idx, band)| (band, BandSlot { slot: idx as u32, source: OnceLock::new(), init_lock: Mutex::new(()) }))
            .collect();
        let backing = mode.resolve_backing(dataset.access_pattern());
        let (ring_budget, cache_budget) = segment_ring_and_cache_budgets(&backing, dataset.access_pattern());
        let cache = Arc::new(SharedBlockCache::new(cache_budget));
        let segment_ring = Arc::new(SegmentRing::with_borrow_budget(ring_budget, backing.lru_budget_bytes));
        Self { dataset, mode, backing, bands, cache, segment_ring, stats: Arc::new(AtomicStoreStats::default()) }
    }

    #[inline]
    pub fn dataset(&self) -> &dyn SatelliteDataset { self.dataset.as_ref() }

    #[inline]
    pub fn dataset_arc(&self) -> Arc<dyn SatelliteDataset> { Arc::clone(&self.dataset) }

    #[inline]
    pub fn mode(&self) -> &BandStoreMode { &self.mode }

    #[inline]
    pub fn stats(&self) -> StoreStats { self.stats.snapshot() }

    /// Lazily open and retain a `BandSource` handle with lock-free fast path and per-band single-flight init.
    pub fn open_band(&self, band: &BandKey) -> Result<Arc<dyn BandSource>> {
        let entry = self.bands.get(band).ok_or_else(|| ComposatError::BandNotFound(band.clone()))?;
        if let Some(src) = entry.source.get() {
            return Ok(Arc::clone(src));
        }
        let _guard = entry.init_lock.lock().map_err(|_| ComposatError::Store("band init lock poisoned".to_string()))?;
        if let Some(src) = entry.source.get() {
            return Ok(Arc::clone(src));
        }
        let ctx = BandStoreContext::new(self.backing.clone(), entry.slot, Arc::clone(&self.cache), Arc::clone(&self.stats))
            .with_segment_ring(Arc::clone(&self.segment_ring));
        let src = self.dataset.open_band(band, &ctx)?;
        let _ = entry.source.set(Arc::clone(&src));
        Ok(src)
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
    fn memory_reservation_releases_on_drop_and_keeps_on_commit() {
        let stats = AtomicStoreStats::default();
        let guard = stats.try_reserve_memory(1024, 1024).expect("initial reservation should succeed");
        assert_eq!(stats.snapshot().bytes_in_memory, 1024);
        assert!(stats.try_reserve_memory(1, 1024).is_none());
        drop(guard);
        assert_eq!(stats.snapshot().bytes_in_memory, 0);
        stats.try_reserve_memory(1024, 1024).expect("re-reservation after drop").commit();
        assert_eq!(stats.snapshot().bytes_in_memory, 1024);
        assert!(stats.try_reserve_memory(1, 1024).is_none());
        stats.release_memory(2048);
        assert_eq!(stats.snapshot().bytes_in_memory, 0);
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
        assert_eq!(store.backing, TieredBacking { in_memory_budget_bytes: 768, lru_budget_bytes: 256, spill_dir: None });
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
        };
        let (ring_b, _cache_b) = segment_ring_and_cache_budgets(&backing, BandAccessPattern::SequentialSegments);
        let hsd_ring = SegmentRing::with_borrow_budget(ring_b, backing.lru_budget_bytes);
        let hsd_stats = AtomicStoreStats::default();
        let seg_500m = 22_000 * 2_200 * 2; // 96.8 MB
        let res = hsd_ring.try_reserve(&hsd_stats, seg_500m).unwrap();
        assert!(res.is_some(), "500 m segment ({seg_500m} B) must fit under 128 MiB budget");
    }
}

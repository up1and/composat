use std::collections::HashMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use quick_cache::sync::{Cache as QuickCache, DefaultLifecycle, GuardResult};
use quick_cache::{DefaultHashBuilder, OptionsBuilder, Weighter};

use crate::band::BandKey;
use crate::error::{ComposatError, Result};
use crate::reader::{BandAccessPattern, BandSource, RowStripStream, SatelliteDataset};

/// Default block height (in rows) for random-access LRU caching of sequential segments.
pub const CACHE_BLOCK_ROWS: usize = 64;

/// Default LRU budget (512 MiB) for `SpillBacked`, `ChunkCached`, and `Auto` random reads.
pub const DEFAULT_LRU_BUDGET_BYTES: usize = 512 * 1024 * 1024;

/// Convert a memory limit in MiB to bytes, rejecting `usize` overflow.
pub fn mib_to_bytes(mib: usize) -> std::result::Result<usize, String> {
    mib.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("memory limit overflow: {mib} MiB"))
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
        if let Some(n) = upper.strip_suffix("GIB").or_else(|| upper.strip_suffix('G')) {
            (n, 1024 * 1024 * 1024)
        } else if let Some(n) = upper.strip_suffix("MIB").or_else(|| upper.strip_suffix('M')) {
            (n, 1024 * 1024)
        } else if let Some(n) = upper.strip_suffix("KIB").or_else(|| upper.strip_suffix('K')) {
            (n, 1024)
        } else if let Some(n) = upper.strip_suffix('B') {
            (n, 1)
        } else {
            // Bare integer interpreted as MiB for backwards compatibility.
            (upper.as_str(), 1024 * 1024)
        };
    let value: usize = num_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid memory limit '{trimmed}'"))?;
    value
        .checked_mul(mult)
        .ok_or_else(|| format!("memory limit overflow: '{trimmed}'"))
}

/// Adaptive storage strategy for `BandStore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BandStoreMode {
    /// Use `SpillBacked` for sequential-segment datasets (HSD) and `ChunkCached` for random-chunk
    /// datasets (HDF5/NetCDF-4). `NativeStreaming` is explicit opt-in only.
    Auto {
        cache_dir: Option<PathBuf>,
        lru_budget_bytes: usize,
    },
    /// Strict zero-temp-file sequential streaming only; random access returns an error.
    NativeStreaming,
    /// Decompress sequential compressed segments once to a temporary file and serve random reads via LRU.
    SpillBacked {
        cache_dir: Option<PathBuf>,
        lru_budget_bytes: usize,
    },
    /// Prefer keeping decompressed `u16` segments in RAM up to `max_memory_bytes`, spilling overflow to disk.
    MemoryBounded {
        max_memory_bytes: usize,
        spill_dir: Option<PathBuf>,
    },
    /// Directly cache decoded random-access chunks (e.g. HDF5 2D chunks) in the shared LRU cache without spilling.
    ChunkCached { lru_budget_bytes: usize },
}

impl BandStoreMode {
    /// Adaptive default: `SpillBacked` for sequential-segment datasets and `ChunkCached`
    /// for random-chunk datasets, with default LRU budget and system temp dir.
    pub fn auto() -> Self {
        Self::Auto {
            cache_dir: None,
            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
        }
    }

    /// Parse a store mode name and attach optional memory budget and cache/spill directory,
    /// rejecting incompatible combinations.
    pub fn parse_with_options(
        mode: &str,
        memory_bytes: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> std::result::Result<Self, String> {
        let base = Self::from_str(mode)?;
        match base {
            Self::Auto { .. } => Ok(Self::Auto {
                cache_dir,
                lru_budget_bytes: memory_bytes.unwrap_or(DEFAULT_LRU_BUDGET_BYTES),
            }),
            Self::NativeStreaming => {
                if memory_bytes.is_some() || cache_dir.is_some() {
                    return Err(
                        "store_mode='streaming' cannot be combined with memory limit or cache_dir"
                            .to_string(),
                    );
                }
                Ok(Self::NativeStreaming)
            }
            Self::SpillBacked { .. } => Ok(Self::SpillBacked {
                cache_dir,
                lru_budget_bytes: memory_bytes.unwrap_or(DEFAULT_LRU_BUDGET_BYTES),
            }),
            Self::MemoryBounded { .. } => Ok(Self::MemoryBounded {
                max_memory_bytes: memory_bytes.unwrap_or(DEFAULT_LRU_BUDGET_BYTES),
                spill_dir: cache_dir,
            }),
            Self::ChunkCached { .. } => {
                if cache_dir.is_some() {
                    return Err(
                        "store_mode='chunk_cached' cannot be combined with cache_dir".to_string(),
                    );
                }
                Ok(Self::ChunkCached {
                    lru_budget_bytes: memory_bytes.unwrap_or(DEFAULT_LRU_BUDGET_BYTES),
                })
            }
        }
    }
}

impl FromStr for BandStoreMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "auto" => Ok(Self::auto()),
            "streaming" | "native_streaming" => Ok(Self::NativeStreaming),
            "spill" | "spill_backed" => Ok(Self::SpillBacked {
                cache_dir: None,
                lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
            }),
            "memory" | "memory_bounded" => Ok(Self::MemoryBounded {
                max_memory_bytes: DEFAULT_LRU_BUDGET_BYTES,
                spill_dir: None,
            }),
            "chunk_cached" => Ok(Self::ChunkCached {
                lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
            }),
            other => Err(format!(
                "unsupported store_mode '{other}' (expected auto, streaming, spill, memory, or chunk_cached)"
            )),
        }
    }
}

impl Default for BandStoreMode {
    fn default() -> Self {
        Self::auto()
    }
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
    /// Compute per-render counter deltas since `before`, preserving `self.bytes_in_memory`
    /// as the current live gauge snapshot.
    pub fn delta_since(self, before: Self) -> Self {
        Self {
            segments_decompressed: self
                .segments_decompressed
                .saturating_sub(before.segments_decompressed),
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
///
/// Dropping this guard without calling [`commit`](Self::commit) automatically releases the
/// reserved bytes back to `bytes_in_memory`.
#[must_use = "dropping a MemoryReservation releases the reserved memory budget unless commit() is called"]
pub struct MemoryReservation<'a> {
    stats: &'a AtomicStoreStats,
    bytes: usize,
}

impl MemoryReservation<'_> {
    /// Commit the reservation so the reserved bytes remain accounted for in `bytes_in_memory`.
    #[inline]
    pub fn commit(mut self) {
        self.bytes = 0;
    }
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
    pub fn record_segment_decompressed(&self) {
        self.segments_decompressed.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_bytes_spilled(&self, bytes: u64) {
        self.bytes_spilled.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Attempt to reserve `bytes` against `limit_bytes` for in-memory segment storage.
    ///
    /// Returns an RAII [`MemoryReservation`] guard that releases the reservation on drop unless
    /// [`MemoryReservation::commit`] is called.
    #[inline]
    pub fn try_reserve_memory(
        &self,
        bytes: usize,
        limit_bytes: usize,
    ) -> Option<MemoryReservation<'_>> {
        let mut cur = self.bytes_in_memory.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > limit_bytes {
                return None;
            }
            match self.bytes_in_memory.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(MemoryReservation { stats: self, bytes }),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Release `bytes` previously reserved in `bytes_in_memory`, saturating at zero.
    #[inline]
    pub fn release_memory(&self, bytes: usize) {
        let mut cur = self.bytes_in_memory.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.bytes_in_memory.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    pub fn record_lru_hit(&self) {
        self.lru_hits.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_lru_miss(&self) {
        self.lru_misses.fetch_add(1, Ordering::Relaxed);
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

/// Thread-safe byte-budgeted block cache shared across all bands in a `BandStore`.
///
/// Backed by `quick_cache::sync::Cache` (sharded S3-FIFO) with single-flight loading via
/// [`get_or_load`](Self::get_or_load) so concurrent worker threads requesting the same uncached
/// block decompress it at most once.
pub struct SharedBlockCache {
    budget_bytes: usize,
    cache: Option<BlockCache>,
}

impl SharedBlockCache {
    pub fn new(budget_bytes: usize) -> Self {
        let cache = if budget_bytes == 0 {
            None
        } else {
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
            Some(QuickCache::with_options(
                options,
                BlockWeighter,
                DefaultHashBuilder::default(),
                DefaultLifecycle::default(),
            ))
        };
        Self {
            budget_bytes,
            cache,
        }
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.cache.is_some()
    }

    /// Look up `key` in the cache, or load it using single-flight deduplication so only one
    /// thread executes `loader` for a given `key` at a time.
    ///
    /// Returns `(data, was_hit)` where `was_hit` is `true` for direct cache hits and waiters
    /// that received the leader's loaded block.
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
                // Dropping `guard` on error or panic releases waiting threads automatically.
                let data = loader()?;
                let _ = guard.insert(Arc::clone(&data));
                Ok((data, false))
            }
            GuardResult::Timeout => {
                unreachable!("get_value_or_guard without timeout cannot time out")
            }
        }
    }
}

/// Per-band storage context injected into `SatelliteDataset::open_band`.
#[derive(Clone)]
pub struct BandStoreContext {
    mode: BandStoreMode,
    band_slot: u32,
    cache: Arc<SharedBlockCache>,
    stats: Arc<AtomicStoreStats>,
}

impl BandStoreContext {
    pub fn new(
        mode: BandStoreMode,
        band_slot: u32,
        cache: Arc<SharedBlockCache>,
        stats: Arc<AtomicStoreStats>,
    ) -> Self {
        Self {
            mode,
            band_slot,
            cache,
            stats,
        }
    }

    #[inline]
    pub fn mode(&self) -> &BandStoreMode {
        &self.mode
    }

    #[inline]
    pub fn band_slot(&self) -> u32 {
        self.band_slot
    }

    #[inline]
    pub fn cache(&self) -> &Arc<SharedBlockCache> {
        &self.cache
    }

    #[inline]
    pub fn stats(&self) -> &Arc<AtomicStoreStats> {
        &self.stats
    }
}

struct BandSlot {
    slot: u32,
    source: OnceLock<Arc<dyn BandSource>>,
    init_lock: Mutex<()>,
}

/// Split a `MemoryBounded` total budget into `(in_memory_budget, lru_budget)` such that
/// `in_memory_budget + lru_budget == max_memory_bytes`.
pub(crate) fn memory_bounded_budgets(
    access_pattern: BandAccessPattern,
    max_memory_bytes: usize,
) -> (usize, usize) {
    match access_pattern {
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
    effective_mode: BandStoreMode,
    bands: HashMap<BandKey, BandSlot>,
    cache: Arc<SharedBlockCache>,
    stats: Arc<AtomicStoreStats>,
}

impl BandStore {
    pub fn new(dataset: Arc<dyn SatelliteDataset>, mode: BandStoreMode) -> Self {
        let mut bands = HashMap::new();
        for (idx, band) in dataset.available_bands().into_iter().enumerate() {
            bands.insert(
                band,
                BandSlot {
                    slot: idx as u32,
                    source: OnceLock::new(),
                    init_lock: Mutex::new(()),
                },
            );
        }
        let (effective_mode, lru_budget) = match &mode {
            BandStoreMode::NativeStreaming => (mode.clone(), 0),
            BandStoreMode::Auto {
                lru_budget_bytes, ..
            }
            | BandStoreMode::SpillBacked {
                lru_budget_bytes, ..
            }
            | BandStoreMode::ChunkCached { lru_budget_bytes } => (mode.clone(), *lru_budget_bytes),
            BandStoreMode::MemoryBounded {
                max_memory_bytes,
                spill_dir,
            } => {
                let (in_memory_budget, lru_budget) =
                    memory_bounded_budgets(dataset.access_pattern(), *max_memory_bytes);
                (
                    BandStoreMode::MemoryBounded {
                        max_memory_bytes: in_memory_budget,
                        spill_dir: spill_dir.clone(),
                    },
                    lru_budget,
                )
            }
        };
        Self {
            dataset,
            mode,
            effective_mode,
            bands,
            cache: Arc::new(SharedBlockCache::new(lru_budget)),
            stats: Arc::new(AtomicStoreStats::default()),
        }
    }

    #[inline]
    pub fn dataset(&self) -> &dyn SatelliteDataset {
        self.dataset.as_ref()
    }

    #[inline]
    pub fn dataset_arc(&self) -> Arc<dyn SatelliteDataset> {
        Arc::clone(&self.dataset)
    }

    #[inline]
    pub fn mode(&self) -> &BandStoreMode {
        &self.mode
    }

    #[inline]
    pub fn stats(&self) -> StoreStats {
        self.stats.snapshot()
    }

    /// Lazily open and retain a `BandSource` handle so repeated accesses across
    /// tiles and composites share the exact same backing state.
    ///
    /// Uses a lock-free `OnceLock` fast path and per-band single-flight initialization
    /// so opening distinct bands concurrently never serializes on a global lock.
    pub fn open_band(&self, band: &BandKey) -> Result<Arc<dyn BandSource>> {
        let entry = self
            .bands
            .get(band)
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))?;
        if let Some(src) = entry.source.get() {
            return Ok(Arc::clone(src));
        }
        let _guard = entry
            .init_lock
            .lock()
            .map_err(|_| ComposatError::Store("band init lock poisoned".to_string()))?;
        if let Some(src) = entry.source.get() {
            return Ok(Arc::clone(src));
        }
        let ctx = BandStoreContext::new(
            self.effective_mode.clone(),
            entry.slot,
            Arc::clone(&self.cache),
            Arc::clone(&self.stats),
        );
        let src = self.dataset.open_band(band, &ctx)?;
        let _ = entry.source.set(Arc::clone(&src));
        Ok(src)
    }

    /// Open a zero-temp-file sequential strip reader from north to south.
    pub fn stream_rows(&self, band: &BandKey, strip_rows: usize) -> Result<Box<dyn RowStripStream>> {
        if strip_rows == 0 {
            return Err(ComposatError::Store("strip_rows must be > 0".to_string()));
        }
        let src = self.open_band(band)?;
        match src.stream_rows(strip_rows) {
            Some(res) => res,
            None => Err(ComposatError::Store(format!(
                "band '{band}' does not support sequential row streaming"
            ))),
        }
    }

    /// Read a contiguous horizontal row window `[start_row, start_row + row_count)`
    /// into `dst` (length must equal `width * row_count`).
    pub fn read_row_range(
        &self,
        band: &BandKey,
        start_row: usize,
        row_count: usize,
        dst: &mut [u16],
    ) -> Result<()> {
        let meta = self.dataset.band_meta(band)?;
        let width = meta.area.width();
        self.read_rect(band, 0, start_row, width, row_count, dst)
    }

    /// Read an arbitrary rectangular window `[x..x+w, y..y+h]` into `dst`
    /// (row-major, North-up, length must equal `w * h`).
    pub fn read_rect(
        &self,
        band: &BandKey,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        dst: &mut [u16],
    ) -> Result<()> {
        if matches!(self.mode, BandStoreMode::NativeStreaming) {
            return Err(ComposatError::Store(
                "random access read_rect/read_row_range is disabled in NativeStreaming mode; use stream_rows or SpillBacked/MemoryBounded/ChunkCached"
                    .to_string(),
            ));
        }

        let src = self.open_band(band)?;
        if !crate::reader::validate_read_rect(
            &self.mode,
            band,
            src.width(),
            src.height(),
            x,
            y,
            w,
            h,
            dst.len(),
        )? {
            return Ok(());
        }

        src.read_rect_raw(x, y, w, h, dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(block_idx: u32) -> BlockCacheKey {
        BlockCacheKey {
            band_slot: 0,
            part_idx: 0,
            block_idx,
        }
    }

    #[test]
    fn shared_block_cache_evicts_over_budget() {
        // Each block is 128 * 2 = 256 bytes; budget fits at most 2 blocks (512 bytes).
        let cache = SharedBlockCache::new(512);
        let load = |idx: u32| {
            cache
                .get_or_load(key(idx), || Ok(Arc::from(vec![idx as u16; 128])))
                .expect("load ok")
        };

        let (d0, hit0) = load(0);
        assert!(!hit0);
        assert_eq!(d0[0], 0);
        let (_, hit0_again) = load(0);
        assert!(hit0_again);

        let (_, hit1) = load(1);
        assert!(!hit1);
        let (_, hit2) = load(2);
        assert!(!hit2);

        // Under the 512-byte budget, S3-FIFO holds at most 2 blocks (2 * 256 bytes).
        let inner = cache.cache.as_ref().expect("cache enabled");
        assert!(inner.weight() <= 512, "weight {} exceeded budget", inner.weight());
        assert!(inner.len() <= 2, "len {} exceeded 2 blocks", inner.len());
        assert!(
            !(inner.contains_key(&key(0)) && inner.contains_key(&key(1)) && inner.contains_key(&key(2))),
            "expected at least one block to be evicted"
        );
    }

    #[test]
    fn shared_block_cache_zero_budget_bypasses() {
        let cache = SharedBlockCache::new(0);
        assert!(!cache.is_enabled());
        let calls = AtomicUsize::new(0);
        for _ in 0..3 {
            let (data, hit) = cache
                .get_or_load(key(7), || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(Arc::from(vec![9u16; 16]))
                })
                .expect("load ok");
            assert!(!hit);
            assert_eq!(data[0], 9);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn shared_block_cache_recovers_after_loader_error() {
        let cache = SharedBlockCache::new(4096);
        let err = cache
            .get_or_load(key(1), || Err(ComposatError::Store("boom".to_string())))
            .expect_err("first load should fail");
        assert!(err.to_string().contains("boom"));

        let (data, hit1) = cache
            .get_or_load(key(1), || Ok(Arc::from(vec![42u16; 32])))
            .expect("retry should succeed");
        assert!(!hit1);
        assert_eq!(data[0], 42);

        let (data2, hit2) = cache
            .get_or_load(key(1), || panic!("should be cached"))
            .expect("cached hit");
        assert!(hit2);
        assert_eq!(data2[0], 42);
    }

    #[test]
    fn memory_reservation_releases_on_drop_and_keeps_on_commit() {
        let stats = AtomicStoreStats::default();

        let guard = stats
            .try_reserve_memory(1024, 1024)
            .expect("initial reservation should succeed");
        assert_eq!(stats.snapshot().bytes_in_memory, 1024);
        assert!(stats.try_reserve_memory(1, 1024).is_none());

        drop(guard);
        assert_eq!(stats.snapshot().bytes_in_memory, 0);

        {
            let guard = stats
                .try_reserve_memory(1024, 1024)
                .expect("re-reservation after drop should succeed");
            guard.commit();
        }
        assert_eq!(stats.snapshot().bytes_in_memory, 1024);
        assert!(stats.try_reserve_memory(1, 1024).is_none());

        stats.release_memory(2048);
        assert_eq!(stats.snapshot().bytes_in_memory, 0);
    }

    #[test]
    fn memory_bounded_budgets_never_exceed_total() {
        let totals = [
            0usize,
            128,
            171,
            512 * 1024 * 1024,
            2usize.saturating_mul(1024 * 1024 * 1024),
            4usize.saturating_mul(1024 * 1024 * 1024),
        ];
        for total in totals {
            let (seq_mem, seq_lru) =
                memory_bounded_budgets(BandAccessPattern::SequentialSegments, total);
            assert_eq!(seq_mem + seq_lru, total, "seq total={total}");
            assert!(seq_lru <= DEFAULT_LRU_BUDGET_BYTES);

            let (rnd_mem, rnd_lru) =
                memory_bounded_budgets(BandAccessPattern::RandomChunks, total);
            assert_eq!(rnd_mem + rnd_lru, total, "rnd total={total}");
            assert_eq!(rnd_mem, 0);
            assert_eq!(rnd_lru, total);
        }

        // Verify BandStore wires the split budgets into cache and effective_mode while keeping mode().
        let ds = Arc::new(MockDataset::new(
            BandAccessPattern::SequentialSegments,
            &["B01"],
            None,
        ));
        let total = 1024usize;
        let store = BandStore::new(
            ds,
            BandStoreMode::MemoryBounded {
                max_memory_bytes: total,
                spill_dir: None,
            },
        );
        assert_eq!(
            store.mode(),
            &BandStoreMode::MemoryBounded {
                max_memory_bytes: total,
                spill_dir: None,
            }
        );
        assert_eq!(store.cache.budget_bytes(), 256);
        assert_eq!(
            store.effective_mode,
            BandStoreMode::MemoryBounded {
                max_memory_bytes: 768,
                spill_dir: None,
            }
        );
    }

    struct MockBandSource {
        meta: crate::band::BandMeta,
    }

    impl BandSource for MockBandSource {
        fn meta(&self) -> &crate::band::BandMeta {
            &self.meta
        }

        fn read_rect_raw(
            &self,
            _x: usize,
            _y: usize,
            _w: usize,
            _h: usize,
            _dst: &mut [u16],
        ) -> Result<()> {
            Ok(())
        }

        fn build_calibrator(
            &self,
            _mode: crate::band::CalibMode,
            _target: crate::band::CalibrationTarget,
        ) -> Result<crate::band::CalibrationLut> {
            Ok(crate::band::CalibrationLut::from_fn(
                self.meta.key.clone(),
                self.meta.quantity,
                |c| c as f32,
            ))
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
        fn new(
            pattern: BandAccessPattern,
            names: &[&str],
            barrier: Option<Arc<std::sync::Barrier>>,
        ) -> Self {
            let area = crate::geo::AreaDefinition::from_lonlat_bbox(
                "mock",
                "EPSG:4326",
                [0.0, 0.0, 10.0, 10.0],
                4,
                4,
            )
            .unwrap();
            let bands = names
                .iter()
                .map(|n| crate::band::BandMeta {
                    key: BandKey::new(*n),
                    area: area.clone(),
                    central_wavelength_um: 10.4,
                    nominal_resolution_m: 2000,
                    quantity: crate::band::PhysicalQuantity::BrightnessTemperatureK,
                })
                .collect();
            Self {
                pattern,
                bands,
                barrier,
                open_calls: Mutex::new(HashMap::new()),
                fail_once: Mutex::new(None),
            }
        }
    }

    impl SatelliteDataset for MockDataset {
        fn sensor(&self) -> crate::band::SensorKind {
            crate::band::SensorKind::Ahi
        }

        fn platform(&self) -> &str {
            "mock"
        }

        fn obs_time_midpoint_mjd(&self) -> f64 {
            60_000.0
        }

        fn satellite_position(&self) -> crate::geo::SatellitePosition {
            crate::geo::SatellitePosition {
                lon_deg: 140.7,
                lat_deg: 0.0,
                r_s_km: 42_164.0,
                r_eq_km: 6_378.137,
                r_pol_km: 6_356.752_3,
            }
        }

        fn available_bands(&self) -> Vec<BandKey> {
            self.bands.iter().map(|m| m.key.clone()).collect()
        }

        fn band_meta(&self, band: &BandKey) -> Result<&crate::band::BandMeta> {
            self.bands
                .iter()
                .find(|m| &m.key == band)
                .ok_or_else(|| ComposatError::BandNotFound(band.clone()))
        }

        fn access_pattern(&self) -> BandAccessPattern {
            self.pattern
        }

        fn open_band(
            &self,
            band: &BandKey,
            _store_ctx: &BandStoreContext,
        ) -> Result<Arc<dyn BandSource>> {
            {
                let mut counts = self.open_calls.lock().unwrap();
                *counts.entry(band.clone()).or_insert(0) += 1;
            }
            let should_fail = {
                let mut guard = self.fail_once.lock().unwrap();
                if guard.as_ref() == Some(band) {
                    guard.take();
                    true
                } else {
                    false
                }
            };
            if should_fail {
                return Err(ComposatError::Store("transient open error".to_string()));
            }
            if (band.as_str() == "B01" || band.as_str() == "B02") && self.barrier.is_some() {
                self.barrier.as_ref().unwrap().wait();
            }
            if band.as_str() == "B03" {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            let meta = self.band_meta(band)?.clone();
            Ok(Arc::new(MockBandSource { meta }))
        }
    }

    #[test]
    fn open_band_runs_different_bands_concurrently_and_deduplicates_same_band() {
        let ds = Arc::new(MockDataset::new(
            BandAccessPattern::RandomChunks,
            &["B01", "B02", "B03", "B04"],
            Some(Arc::new(std::sync::Barrier::new(2))),
        ));
        *ds.fail_once.lock().unwrap() = Some(BandKey::new("B04"));
        let store = Arc::new(BandStore::new(
            Arc::clone(&ds) as Arc<dyn SatelliteDataset>,
            BandStoreMode::ChunkCached {
                lru_budget_bytes: 0,
            },
        ));

        // 1. Opening B01 and B02 concurrently MUST enter dataset.open_band simultaneously
        //    (would deadlock if a global lock were held across open_band).
        let s1 = Arc::clone(&store);
        let s2 = Arc::clone(&store);
        let t1 = std::thread::spawn(move || s1.open_band(&BandKey::new("B01")).unwrap());
        let t2 = std::thread::spawn(move || s2.open_band(&BandKey::new("B02")).unwrap());
        t1.join().unwrap();
        t2.join().unwrap();

        // 2. Concurrent opens of the same band (B03) execute open_band exactly once.
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let s = Arc::clone(&store);
                std::thread::spawn(move || s.open_band(&BandKey::new("B03")).unwrap())
            })
            .collect();
        let srcs: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for src in &srcs[1..] {
            assert!(Arc::ptr_eq(&srcs[0], src));
        }
        assert_eq!(ds.open_calls.lock().unwrap().get(&BandKey::new("B03")), Some(&1));

        // 3. Failed open_band does not poison the slot; retry succeeds.
        assert!(store.open_band(&BandKey::new("B04")).is_err());
        assert!(store.open_band(&BandKey::new("B04")).is_ok());
        assert_eq!(ds.open_calls.lock().unwrap().get(&BandKey::new("B04")), Some(&2));

        // 4. Unknown band returns BandNotFound.
        assert!(matches!(
            store.open_band(&BandKey::new("B99")),
            Err(ComposatError::BandNotFound(_))
        ));
    }
}

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use crate::band::BandKey;
use crate::error::{Result, ComposatError};
use crate::reader::{BandSource, RowStripStream, SatelliteDataset};

/// Default block height (in rows) for random-access LRU caching of sequential segments.
pub const CACHE_BLOCK_ROWS: usize = 64;

/// Default LRU budget (512 MiB) for `SpillBacked`, `ChunkCached`, and `Auto` random reads.
pub const DEFAULT_LRU_BUDGET_BYTES: usize = 512 * 1024 * 1024;

/// Adaptive storage strategy for `BandStore`.
#[derive(Clone, Debug)]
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
    #[inline]
    pub fn try_reserve_memory(&self, bytes: usize, limit_bytes: usize) -> bool {
        let mut cur = self.bytes_in_memory.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return false;
            };
            if next > limit_bytes {
                return false;
            }
            match self.bytes_in_memory.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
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

struct CacheEntry {
    data: Arc<[u16]>,
    last_used: u64,
}

struct BlockLruCache {
    budget_bytes: usize,
    used_bytes: usize,
    clock: u64,
    entries: HashMap<BlockCacheKey, CacheEntry>,
    order: BTreeMap<u64, BlockCacheKey>,
}

impl BlockLruCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            clock: 0,
            entries: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    fn get(&mut self, key: BlockCacheKey) -> Option<Arc<[u16]>> {
        let entry = self.entries.get_mut(&key)?;
        self.order.remove(&entry.last_used);
        self.clock += 1;
        entry.last_used = self.clock;
        self.order.insert(self.clock, key);
        Some(Arc::clone(&entry.data))
    }

    fn insert(&mut self, key: BlockCacheKey, data: Arc<[u16]>) {
        let entry_bytes = data.len() * std::mem::size_of::<u16>();
        if entry_bytes > self.budget_bytes || self.budget_bytes == 0 {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.order.remove(&old.last_used);
            self.used_bytes -= old.data.len() * std::mem::size_of::<u16>();
        }
        while self.used_bytes + entry_bytes > self.budget_bytes {
            let Some((&oldest_ts, &oldest_key)) = self.order.iter().next() else {
                break;
            };
            self.order.remove(&oldest_ts);
            if let Some(evicted) = self.entries.remove(&oldest_key) {
                self.used_bytes -= evicted.data.len() * std::mem::size_of::<u16>();
            }
        }
        self.clock += 1;
        self.order.insert(self.clock, key);
        self.entries.insert(
            key,
            CacheEntry {
                data,
                last_used: self.clock,
            },
        );
        self.used_bytes += entry_bytes;
    }
}

enum InFlightState {
    Loading,
    Ready(Arc<[u16]>),
    Failed,
}

struct InFlightSlot {
    state: Mutex<InFlightState>,
    cvar: Condvar,
}

struct InFlightGuard<'a> {
    inflight: &'a Mutex<HashMap<BlockCacheKey, Arc<InFlightSlot>>>,
    key: BlockCacheKey,
    slot: Arc<InFlightSlot>,
    armed: bool,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Ok(mut map) = self.inflight.lock() {
            if map.get(&self.key).is_some_and(|s| Arc::ptr_eq(s, &self.slot)) {
                map.remove(&self.key);
            }
        }
        if let Ok(mut state) = self.slot.state.lock() {
            *state = InFlightState::Failed;
            self.slot.cvar.notify_all();
        }
    }
}

/// Thread-safe byte-budgeted LRU block cache shared across all bands in a `BandStore`.
///
/// Supports single-flight loading via [`get_or_load`](Self::get_or_load) so concurrent worker
/// threads requesting the same uncached block decompress it at most once.
pub struct SharedBlockCache {
    budget_bytes: usize,
    inner: Mutex<BlockLruCache>,
    inflight: Mutex<HashMap<BlockCacheKey, Arc<InFlightSlot>>>,
}

impl SharedBlockCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            inner: Mutex::new(BlockLruCache::new(budget_bytes)),
            inflight: Mutex::new(HashMap::new()),
        }
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.budget_bytes > 0
    }

    pub fn get(&self, key: BlockCacheKey) -> Result<Option<Arc<[u16]>>> {
        let mut lru = self
            .inner
            .lock()
            .map_err(|_| ComposatError::Store("LRU mutex poisoned".to_string()))?;
        Ok(lru.get(key))
    }

    pub fn insert(&self, key: BlockCacheKey, data: Arc<[u16]>) {
        if self.budget_bytes == 0 {
            return;
        }
        if let Ok(mut lru) = self.inner.lock() {
            lru.insert(key, data);
        }
    }

    /// Look up `key` in the LRU cache, or load it using single-flight deduplication so only one
    /// thread executes `loader` for a given `key` at a time.
    ///
    /// Returns `(data, was_hit)` where `was_hit` is `true` for direct cache hits and waiters
    /// that received the leader's loaded block.
    ///
    /// Lock ordering invariant: `self.inflight` -> `self.inner` (never reversed).
    /// `slot.state` is only ever locked on its own.
    pub fn get_or_load<F>(&self, key: BlockCacheKey, loader: F) -> Result<(Arc<[u16]>, bool)>
    where
        F: FnOnce() -> Result<Arc<[u16]>>,
    {
        if self.budget_bytes == 0 {
            return Ok((loader()?, false));
        }

        // Fast path: check LRU without touching `inflight`.
        if let Some(hit) = self.get(key)? {
            return Ok((hit, true));
        }

        // Slow path: coordinate concurrent misses through `inflight`.
        let (wait_slot, leader_slot) = {
            let mut inflight = self
                .inflight
                .lock()
                .map_err(|_| ComposatError::Store("inflight mutex poisoned".to_string()))?;

            // Re-check LRU in case a previous leader finished before we locked `inflight`.
            {
                let mut lru = self
                    .inner
                    .lock()
                    .map_err(|_| ComposatError::Store("LRU mutex poisoned".to_string()))?;
                if let Some(hit) = lru.get(key) {
                    return Ok((hit, true));
                }
            }

            if let Some(existing) = inflight.get(&key) {
                (Some(Arc::clone(existing)), None)
            } else {
                let slot = Arc::new(InFlightSlot {
                    state: Mutex::new(InFlightState::Loading),
                    cvar: Condvar::new(),
                });
                inflight.insert(key, Arc::clone(&slot));
                (None, Some(slot))
            }
        };

        if let Some(slot) = wait_slot {
            let mut state = slot
                .state
                .lock()
                .map_err(|_| ComposatError::Store("inflight slot mutex poisoned".to_string()))?;
            while matches!(*state, InFlightState::Loading) {
                state = slot
                    .cvar
                    .wait(state)
                    .map_err(|_| ComposatError::Store("inflight slot mutex poisoned".to_string()))?;
            }
            return match &*state {
                InFlightState::Ready(data) => Ok((Arc::clone(data), true)),
                InFlightState::Failed => {
                    drop(state);
                    Ok((loader()?, false))
                }
                InFlightState::Loading => unreachable!(),
            };
        }

        let slot = leader_slot.expect("leader slot present when wait_slot is None");
        let mut guard = InFlightGuard {
            inflight: &self.inflight,
            key,
            slot: Arc::clone(&slot),
            armed: true,
        };

        // Run loader with zero locks held; `guard` wakes waiters and cleans up on error or panic.
        let data = loader()?;

        {
            let mut inflight = self
                .inflight
                .lock()
                .map_err(|_| ComposatError::Store("inflight mutex poisoned".to_string()))?;
            {
                let mut lru = self
                    .inner
                    .lock()
                    .map_err(|_| ComposatError::Store("LRU mutex poisoned".to_string()))?;
                lru.insert(key, Arc::clone(&data));
            }
            if inflight
                .get(&key)
                .is_some_and(|s| Arc::ptr_eq(s, &slot))
            {
                inflight.remove(&key);
            }
        }

        guard.armed = false;
        if let Ok(mut state) = slot.state.lock() {
            *state = InFlightState::Ready(Arc::clone(&data));
            slot.cvar.notify_all();
        }

        Ok((data, false))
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

/// Sensor-agnostic low-memory band store coordinating `BandSource` lifetimes,
/// global LRU block caching, and runtime I/O statistics.
pub struct BandStore {
    dataset: Arc<dyn SatelliteDataset>,
    mode: BandStoreMode,
    band_slots: HashMap<BandKey, u32>,
    sources: RwLock<HashMap<BandKey, Arc<dyn BandSource>>>,
    cache: Arc<SharedBlockCache>,
    stats: Arc<AtomicStoreStats>,
}

impl BandStore {
    pub fn new(dataset: Arc<dyn SatelliteDataset>, mode: BandStoreMode) -> Self {
        let mut band_slots = HashMap::new();
        for (idx, band) in dataset.available_bands().into_iter().enumerate() {
            band_slots.insert(band, idx as u32);
        }
        let lru_budget = match &mode {
            BandStoreMode::NativeStreaming => 0,
            BandStoreMode::Auto {
                lru_budget_bytes, ..
            }
            | BandStoreMode::SpillBacked {
                lru_budget_bytes, ..
            }
            | BandStoreMode::ChunkCached { lru_budget_bytes } => *lru_budget_bytes,
            BandStoreMode::MemoryBounded {
                max_memory_bytes, ..
            } => (*max_memory_bytes / 4).min(DEFAULT_LRU_BUDGET_BYTES),
        };
        Self {
            dataset,
            mode,
            band_slots,
            sources: RwLock::new(HashMap::new()),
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
    pub fn open_band(&self, band: &BandKey) -> Result<Arc<dyn BandSource>> {
        if let Ok(guard) = self.sources.read() {
            if let Some(src) = guard.get(band) {
                return Ok(Arc::clone(src));
            }
        }
        let band_slot = self
            .band_slots
            .get(band)
            .copied()
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))?;
        let mut guard = self
            .sources
            .write()
            .map_err(|_| ComposatError::Store("band sources lock poisoned".to_string()))?;
        if let Some(src) = guard.get(band) {
            return Ok(Arc::clone(src));
        }
        let ctx = BandStoreContext::new(
            self.mode.clone(),
            band_slot,
            Arc::clone(&self.cache),
            Arc::clone(&self.stats),
        );
        let src = self.dataset.open_band(band, &ctx)?;
        guard.insert(band.clone(), Arc::clone(&src));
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
        let width = src.width();
        let height = src.height();

        if x.checked_add(w).is_none_or(|end| end > width)
            || y.checked_add(h).is_none_or(|end| end > height)
        {
            return Err(ComposatError::InvalidRect {
                band: band.clone(),
                x,
                y,
                w,
                h,
                width,
                height,
            });
        }
        let expected_len = w * h;
        if dst.len() != expected_len {
            return Err(ComposatError::Store(format!(
                "destination buffer length {} does not match {}x{} ({expected_len})",
                dst.len(),
                w,
                h
            )));
        }
        if expected_len == 0 {
            return Ok(());
        }

        src.read_rect_raw(x, y, w, h, dst)
    }
}

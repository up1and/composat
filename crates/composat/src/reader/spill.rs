use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use tempfile::{Builder as TempFileBuilder, NamedTempFile};

use crate::band::{BandKey, ByteOrder};
use crate::error::{ComposatError, Result};
use crate::store::{
    evict_cache_dir_over_limit, AtomicStoreStats, BlockCacheKey, PersistentCacheKey,
    PersistentU16Mmap, SegmentRing, SharedBlockCache, TieredBacking, CACHE_BLOCK_ROWS,
};

/// Dual-mode decoder for [`TieredU16Slot`].
///
/// Formats that support incremental decompression (e.g. HSD `.DAT.bz2`) should override
/// [`Self::supports_streaming`] and [`Self::stream_native_bytes`] so persistent `.cmmap`
/// cold writes and `SpillFile` fallbacks stay within a bounded streaming buffer.
pub(crate) trait TieredU16Decoder {
    /// Decode the entire raster/segment into host-endian `Vec<u16>`.
    ///
    /// Returning `Vec<u16>` (instead of `Arc<[u16]>`) lets spill/cache fallback paths drop
    /// the allocation without extra conversion copies.
    fn decode_full(&self) -> Result<Vec<u16>>;

    /// Return `true` if [`Self::stream_native_bytes`] can stream host-endian `u16` bytes directly.
    fn supports_streaming(&self) -> bool {
        false
    }

    /// Stream host-endian `u16` bytes to `sink` (called only when [`Self::supports_streaming`] is `true`).
    fn stream_native_bytes(&self, _sink: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        unreachable!("stream_native_bytes called when supports_streaming() is false")
    }
}

/// Source descriptor for loading and caching a single part inside a [`TieredU16Slot`].
#[derive(Copy, Clone)]
pub(crate) struct TieredSlotSpec<'a> {
    pub source_path: &'a Path,
    pub band: &'a BandKey,
    pub nominal_resolution_m: u32,
    pub cache_tag: &'a str,
    pub width: usize,
    pub height: usize,
    /// Present for uncompressed source files that can be read directly without decompression.
    pub raw_file: Option<(u64, ByteOrder)>,
}

enum TieredSlotState {
    Unloaded,
    RawFile { file: File, data_offset: u64, byte_order: ByteOrder },
    MmapCache(Arc<PersistentU16Mmap>),
    InMemory { data: Arc<[u16]>, bytes: usize, is_ring: bool },
    SpillFile { _temp: NamedTempFile, file: File },
}

/// Single-flight tiered `u16` backing slot supporting `RawFile`, persistent `.cmmap`,
/// memory-budgeted/ring-buffered RAM, and temporary `SpillFile` with 64-row LRU reads.
pub(crate) struct TieredU16Slot {
    state: RwLock<TieredSlotState>,
    load_lock: Mutex<()>,
    stats: Arc<AtomicStoreStats>,
}

impl TieredU16Slot {
    pub(crate) fn new(stats: Arc<AtomicStoreStats>) -> Self {
        Self {
            state: RwLock::new(TieredSlotState::Unloaded),
            load_lock: Mutex::new(()),
            stats,
        }
    }

    pub(crate) fn is_unloaded(&self) -> bool {
        self.state
            .read()
            .map(|g| matches!(*g, TieredSlotState::Unloaded))
            .unwrap_or(false)
    }

    pub(crate) fn ensure_loaded(
        self: &Arc<Self>,
        backing: &TieredBacking,
        ring: &SegmentRing,
        cancelled: &AtomicBool,
        spec: TieredSlotSpec<'_>,
        decoder: &dyn TieredU16Decoder,
    ) -> Result<()> {
        {
            let guard = self.state.read().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
            if !matches!(*guard, TieredSlotState::Unloaded) {
                return Ok(());
            }
        }

        let _load_guard = self.load_lock.lock().map_err(|_| ComposatError::Store("tiered slot load mutex poisoned".to_string()))?;
        {
            let guard = self.state.read().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
            if !matches!(*guard, TieredSlotState::Unloaded) {
                return Ok(());
            }
        }
        if cancelled.load(Ordering::Acquire) {
            return Err(ComposatError::Store("segment decompression cancelled".to_string()));
        }

        let data_bytes = spec
            .width
            .checked_mul(spec.height)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                ComposatError::Store(format!(
                    "tiered slot byte size overflow: {}x{}",
                    spec.width, spec.height
                ))
            })?;

        // 0. Uncompressed raw source file.
        if let Some((data_offset, byte_order)) = spec.raw_file {
            let file = File::open(spec.source_path)?;
            let mut guard = self.state.write().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
            *guard = TieredSlotState::RawFile { file, data_offset, byte_order };
            return Ok(());
        }

        // 1. Persistent `.cmmap` cache.
        if let Some(cache_dir) = backing.cache_dir.as_deref() {
            let key = PersistentCacheKey::from_source(
                spec.source_path,
                spec.band,
                spec.nominal_resolution_m,
                spec.cache_tag,
            )?;
            if let Some(mmap) = PersistentU16Mmap::open_valid(cache_dir, &key, spec.width, spec.height) {
                self.stats.record_persistent_cache_hit();
                let mut guard = self.state.write().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
                *guard = TieredSlotState::MmapCache(Arc::new(mmap));
                return Ok(());
            }
            if !decoder.supports_streaming() {
                ring.evict_all()?;
            }
            let mmap = PersistentU16Mmap::create_streaming(cache_dir, &key, spec.width, spec.height, |wr| {
                if decoder.supports_streaming() {
                    decoder.stream_native_bytes(&mut |chunk| wr.write_bytes(chunk))
                } else {
                    let pixels = decoder.decode_full()?;
                    let res = wr.write_u16_slice(&pixels);
                    drop(pixels);
                    res
                }
            })?;
            if let Some(max_bytes) = backing.max_cache_bytes {
                evict_cache_dir_over_limit(cache_dir, max_bytes, Some(&cache_dir.join(&key.filename)));
            }
            self.stats.record_segment_decompressed();
            self.stats.record_persistent_cache_write();
            let mut guard = self.state.write().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
            *guard = TieredSlotState::MmapCache(Arc::new(mmap));
            return Ok(());
        }

        // 2. Explicit memory-bounded RAM reservation.
        if backing.in_memory_budget_bytes > 0 {
            if let Some(reservation) = self.stats.try_reserve_memory(data_bytes, backing.in_memory_budget_bytes) {
                let data: Arc<[u16]> = decoder.decode_full()?.into();
                reservation.commit();
                self.stats.record_segment_decompressed();
                let mut guard = self.state.write().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
                *guard = TieredSlotState::InMemory { data, bytes: data_bytes, is_ring: false };
                return Ok(());
            }
        } else if let Some(reservation) = ring.try_reserve(&self.stats, data_bytes)? {
            // 3. Default Auto/SpillBacked FIFO SegmentRing.
            let data: Arc<[u16]> = decoder.decode_full()?.into();
            self.stats.record_segment_decompressed();
            {
                let mut guard = self.state.write().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
                *guard = TieredSlotState::InMemory { data, bytes: data_bytes, is_ring: true };
            }
            let weak = Arc::downgrade(self);
            let spill_dir = backing.spill_dir.clone();
            let stats = Arc::clone(&self.stats);
            ring.commit_and_push(reservation, Box::new(move || {
                evict_tiered_slot_to_spill(&weak, spill_dir.as_deref(), &stats)
            }));
            return Ok(());
        }

        // 4. Fallback SpillFile (never fail simply because data_bytes exceeds RAM budget).
        let (temp, file) = if decoder.supports_streaming() {
            let temp = create_spill_temp(backing.spill_dir.as_deref())?;
            let mut writer = BufWriter::with_capacity(256 * 1024, temp.reopen()?);
            decoder.stream_native_bytes(&mut |chunk| {
                writer.write_all(chunk)?;
                Ok(())
            })?;
            writer.flush()?;
            drop(writer);
            let read_file = temp.reopen()?;
            (temp, read_file)
        } else {
            ring.evict_all()?;
            let pixels = decoder.decode_full()?;
            let pair = write_u16_slice_to_spill(&pixels, backing.spill_dir.as_deref())?;
            drop(pixels);
            pair
        };
        self.stats.record_segment_decompressed();
        self.stats.add_bytes_spilled(data_bytes as u64);
        let mut guard = self.state.write().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
        *guard = TieredSlotState::SpillFile { _temp: temp, file };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_rect(
        self: &Arc<Self>,
        backing: &TieredBacking,
        ring: &SegmentRing,
        cache: &SharedBlockCache,
        band_slot: u32,
        part_idx: u32,
        cancelled: &AtomicBool,
        spec: TieredSlotSpec<'_>,
        decoder: &dyn TieredU16Decoder,
        x: usize,
        local_start: usize,
        w: usize,
        rows: usize,
        dst: &mut [u16],
    ) -> Result<()> {
        let native_bo = native_byte_order();
        loop {
            let guard = self.state.read().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
            match &*guard {
                TieredSlotState::Unloaded => {
                    drop(guard);
                    self.ensure_loaded(backing, ring, cancelled, spec, decoder)?;
                }
                TieredSlotState::MmapCache(mmap) => {
                    let mmap = Arc::clone(mmap);
                    drop(guard);
                    for r in 0..rows {
                        let dst_off = r * w;
                        mmap.read_row_slice(local_start + r, spec.width, x, &mut dst[dst_off..dst_off + w]);
                    }
                    return Ok(());
                }
                TieredSlotState::InMemory { data, is_ring, .. } => {
                    let data = Arc::clone(data);
                    let record_hit = *is_ring;
                    drop(guard);
                    if record_hit {
                        self.stats.record_lru_hit();
                    }
                    for r in 0..rows {
                        let src_off = (local_start + r) * spec.width + x;
                        let dst_off = r * w;
                        dst[dst_off..dst_off + w].copy_from_slice(&data[src_off..src_off + w]);
                    }
                    return Ok(());
                }
                TieredSlotState::RawFile { file, data_offset, byte_order } => {
                    return read_u16_file_rect_cached(
                        cache, &self.stats, band_slot, part_idx,
                        file, *data_offset, *byte_order, spec.width, spec.height, x, local_start, w, rows, dst,
                    );
                }
                TieredSlotState::SpillFile { file, .. } => {
                    // Hold the read guard so `NamedTempFile` cannot be dropped while reading.
                    return read_u16_file_rect_cached(
                        cache, &self.stats, band_slot, part_idx,
                        file, 0, native_bo, spec.width, spec.height, x, local_start, w, rows, dst,
                    );
                }
            }
        }
    }
}

impl Drop for TieredU16Slot {
    fn drop(&mut self) {
        if let Ok(TieredSlotState::InMemory { bytes, .. }) = self.state.get_mut() {
            self.stats.release_memory(*bytes);
        }
    }
}

fn evict_tiered_slot_to_spill(
    weak: &Weak<TieredU16Slot>,
    spill_dir: Option<&Path>,
    stats: &AtomicStoreStats,
) -> Result<()> {
    let Some(slot) = weak.upgrade() else {
        return Ok(());
    };
    let data = {
        let guard = slot.state.read().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
        match &*guard {
            TieredSlotState::InMemory { data, is_ring: true, .. } => Arc::clone(data),
            _ => return Ok(()),
        }
    };
    let (temp, file) = write_u16_slice_to_spill(&data, spill_dir)?;
    let mut guard = slot.state.write().map_err(|_| ComposatError::Store("tiered slot state rwlock poisoned".to_string()))?;
    if let TieredSlotState::InMemory { bytes: cur_bytes, is_ring: true, .. } = &*guard {
        let evicted_bytes = *cur_bytes;
        *guard = TieredSlotState::SpillFile { _temp: temp, file };
        stats.add_bytes_spilled(evicted_bytes as u64);
        stats.release_memory(evicted_bytes);
    }
    Ok(())
}

#[inline]
pub(crate) fn native_byte_order() -> ByteOrder {
    if cfg!(target_endian = "little") {
        ByteOrder::LittleEndian
    } else {
        ByteOrder::BigEndian
    }
}

pub(crate) fn create_spill_temp(spill_dir: Option<&Path>) -> Result<NamedTempFile> {
    let mut temp_builder = TempFileBuilder::new();
    temp_builder.prefix("composat_seg_").suffix(".bin");
    let temp = match spill_dir {
        Some(dir) => {
            std::fs::create_dir_all(dir)?;
            temp_builder.tempfile_in(dir)?
        }
        None => temp_builder.tempfile()?,
    };
    Ok(temp)
}

pub(crate) fn write_u16_slice_to_spill(
    data: &[u16],
    spill_dir: Option<&Path>,
) -> Result<(NamedTempFile, File)> {
    let temp = create_spill_temp(spill_dir)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, temp.reopen()?);
    let mut buf = Vec::with_capacity(256 * 1024);
    for chunk in data.chunks(128 * 1024) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_ne_bytes());
        }
        writer.write_all(&buf)?;
    }
    writer.flush()?;
    drop(writer);
    let read_file = temp.reopen()?;
    Ok((temp, read_file))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn read_u16_file_rect_cached(
    cache: &SharedBlockCache,
    stats: &AtomicStoreStats,
    band_slot: u32,
    part_idx: u32,
    file: &File,
    base_offset: u64,
    byte_order: ByteOrder,
    part_width: usize,
    part_lines: usize,
    x: usize,
    local_start: usize,
    w: usize,
    h: usize,
    dst: &mut [u16],
) -> Result<()> {
    if w == 0 || h == 0 {
        return Ok(());
    }
    if !cache.is_enabled() {
        let mut raw_row = vec![0u8; w * 2];
        for row_i in 0..h {
            let off = base_offset + (((local_start + row_i) * part_width + x) * 2) as u64;
            positioned_read_exact(file, off, &mut raw_row)?;
            byte_order.decode_u16_slice(&raw_row, &mut dst[row_i * w..(row_i + 1) * w]);
        }
        return Ok(());
    }

    let local_end = local_start + h;
    let mut dst_row = 0usize;
    for block_idx in (local_start / CACHE_BLOCK_ROWS)..=((local_end - 1) / CACHE_BLOCK_ROWS) {
        let key = BlockCacheKey {
            band_slot,
            part_idx,
            block_idx: block_idx as u32,
        };
        let b_start = block_idx * CACHE_BLOCK_ROWS;
        let b_rows = (part_lines - b_start).min(CACHE_BLOCK_ROWS);
        let (block_data, hit) = cache.get_or_load(key, || {
            let pixel_count = part_width * b_rows;
            let mut raw = vec![0u8; pixel_count * 2];
            positioned_read_exact(
                file,
                base_offset + ((b_start * part_width) * 2) as u64,
                &mut raw,
            )?;
            let mut decoded = vec![0u16; pixel_count];
            byte_order.decode_u16_slice(&raw, &mut decoded);
            Ok(decoded.into())
        })?;
        if hit {
            stats.record_lru_hit();
        } else {
            stats.record_lru_miss();
        }

        for ly in local_start.max(b_start)..local_end.min(b_start + b_rows) {
            let src_off = (ly - b_start) * part_width + x;
            let dst_off = dst_row * w;
            dst[dst_off..dst_off + w].copy_from_slice(&block_data[src_off..src_off + w]);
            dst_row += 1;
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn positioned_read_exact(file: &File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut pos = offset;
    while !buf.is_empty() {
        let n = file.seek_read(buf, pos)?;
        if n == 0 {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
        }
        pos += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
pub(crate) fn positioned_read_exact(file: &File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut pos = offset;
    while !buf.is_empty() {
        let n = file.read_at(buf, pos)?;
        if n == 0 {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
        }
        pos += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(any(windows, unix)))]
pub(crate) fn positioned_read_exact(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_roundtrip_uncached_and_block_cached_tracks_hits_and_misses() {
        let width = 10usize;
        let height = 130usize; // Spans 3 CACHE_BLOCK_ROWS (64) blocks: [0..64), [64..128), [128..130)
        let data: Vec<u16> = (0..(width * height) as u16).collect();
        let (_temp, file) = write_u16_slice_to_spill(&data, None).unwrap();

        let (x, w, y, h) = (3usize, 5usize, 10usize, 120usize);
        let mut expected = vec![0u16; w * h];
        for r in 0..h {
            let src = (y + r) * width + x;
            expected[r * w..(r + 1) * w].copy_from_slice(&data[src..src + w]);
        }

        let uncached = SharedBlockCache::new(0);
        let uncached_stats = AtomicStoreStats::default();
        let mut dst = vec![0u16; w * h];
        read_u16_file_rect_cached(
            &uncached, &uncached_stats, 0, 0, &file, 0, native_byte_order(),
            width, height, x, y, w, h, &mut dst,
        ).unwrap();
        assert_eq!(dst, expected);
        let snap = uncached_stats.snapshot();
        assert_eq!((snap.lru_hits, snap.lru_misses), (0, 0));

        let cached = SharedBlockCache::new(1024 * 1024);
        let cached_stats = AtomicStoreStats::default();
        dst.fill(0);
        read_u16_file_rect_cached(
            &cached, &cached_stats, 7, 2, &file, 0, native_byte_order(),
            width, height, x, y, w, h, &mut dst,
        ).unwrap();
        assert_eq!(dst, expected);
        let snap = cached_stats.snapshot();
        assert_eq!((snap.lru_hits, snap.lru_misses), (0, 3));

        dst.fill(0);
        read_u16_file_rect_cached(
            &cached, &cached_stats, 7, 2, &file, 0, native_byte_order(),
            width, height, x, y, w, h, &mut dst,
        ).unwrap();
        assert_eq!(dst, expected);
        let snap = cached_stats.snapshot();
        assert_eq!((snap.lru_hits, snap.lru_misses), (3, 3));
    }

    #[test]
    fn read_u16_file_rect_cached_handles_empty_rect() {
        let data = vec![1u16, 2, 3, 4];
        let (_temp, file) = write_u16_slice_to_spill(&data, None).unwrap();
        let cache = SharedBlockCache::new(4096);
        let stats = AtomicStoreStats::default();
        let mut empty = [];
        read_u16_file_rect_cached(
            &cache, &stats, 0, 0, &file, 0, native_byte_order(),
            2, 2, 0, 0, 0, 2, &mut empty,
        ).unwrap();
        read_u16_file_rect_cached(
            &cache, &stats, 0, 0, &file, 0, native_byte_order(),
            2, 2, 0, 0, 2, 0, &mut empty,
        ).unwrap();
        let snap = stats.snapshot();
        assert_eq!((snap.lru_hits, snap.lru_misses), (0, 0));
    }
}

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use bzip2::read::MultiBzDecoder;
use rayon::prelude::*;
use tempfile::{Builder as TempFileBuilder, NamedTempFile};

use crate::band::{BandMeta, ByteOrder, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::{ComposatError, Result};
use crate::reader::hsd::calibration::Calibrator;
use crate::reader::hsd::discovery::BandSegments;
use crate::reader::hsd::header::skip_exact;
use crate::reader::{validate_read_rect, BandAccessPattern, BandSource};
use crate::store::{
    evict_cache_dir_over_limit, AtomicStoreStats, BandStoreContext, BlockCacheKey,
    PersistentCacheKey, PersistentU16Mmap, SegmentRing, SharedBlockCache, TieredBacking,
    CACHE_BLOCK_ROWS,
};

enum SegmentState {
    Unloaded,
    RawDat { file: File, data_offset: u64, byte_order: ByteOrder },
    MmapCache(Arc<PersistentU16Mmap>),
    InMemory { data: Arc<[u16]>, bytes: usize, is_ring: bool },
    SpillFile { _temp: NamedTempFile, file: File },
}

struct SegmentSlot {
    state: RwLock<SegmentState>,
    load_lock: Mutex<()>,
    stats: Arc<AtomicStoreStats>,
}

impl SegmentSlot {
    fn new(stats: Arc<AtomicStoreStats>) -> Self {
        Self {
            state: RwLock::new(SegmentState::Unloaded),
            load_lock: Mutex::new(()),
            stats,
        }
    }
}

impl Drop for SegmentSlot {
    fn drop(&mut self) {
        if let Ok(SegmentState::InMemory { bytes, .. }) = self.state.get_mut() {
            self.stats.release_memory(*bytes);
        }
    }
}

struct HsdBandInner {
    meta: BandMeta,
    segs: BandSegments,
    backing: TieredBacking,
    band_slot: u32,
    cache: Arc<SharedBlockCache>,
    ring: Arc<SegmentRing>,
    stats: Arc<AtomicStoreStats>,
    slots: Vec<Arc<SegmentSlot>>,
    cancelled: AtomicBool,
}

/// Himawari HSD `BandSource` supporting concurrent single-decompression reads backed by a bounded
/// segment ring buffer and `SharedBlockCache`.
pub struct HsdBandSource {
    inner: Arc<HsdBandInner>,
}

impl Drop for HsdBandSource {
    fn drop(&mut self) {
        self.inner.cancelled.store(true, Ordering::Release);
    }
}

impl HsdBandSource {
    pub fn new(meta: BandMeta, segs: BandSegments, ctx: &BandStoreContext) -> Self {
        let stats = Arc::clone(ctx.stats());
        let slots = (0..segs.segments().len())
            .map(|_| Arc::new(SegmentSlot::new(Arc::clone(&stats))))
            .collect();
        Self {
            inner: Arc::new(HsdBandInner {
                meta,
                segs,
                backing: ctx.backing().clone(),
                band_slot: ctx.band_slot(),
                cache: Arc::clone(ctx.cache()),
                ring: Arc::clone(ctx.segment_ring()),
                stats,
                slots,
                cancelled: AtomicBool::new(false),
            }),
        }
    }
}

impl HsdBandInner {
    #[allow(clippy::too_many_arguments)]
    fn read_segment_rect_cached(
        &self,
        seg_idx: usize,
        file: &File,
        base_offset: u64,
        byte_order: ByteOrder,
        seg_width: usize,
        seg_lines: usize,
        x: usize,
        local_start: usize,
        w: usize,
        h: usize,
        dst: &mut [u16],
    ) -> Result<()> {
        if !self.cache.is_enabled() {
            let mut raw_row = vec![0u8; w * 2];
            for row_i in 0..h {
                let off = base_offset + (((local_start + row_i) * seg_width + x) * 2) as u64;
                positioned_read_exact(file, off, &mut raw_row)?;
                byte_order.decode_u16_slice(&raw_row, &mut dst[row_i * w..(row_i + 1) * w]);
            }
            return Ok(());
        }

        let local_end = local_start + h;
        let mut dst_row = 0usize;
        for block_idx in (local_start / CACHE_BLOCK_ROWS)..=((local_end - 1) / CACHE_BLOCK_ROWS) {
            let key = BlockCacheKey { band_slot: self.band_slot, part_idx: seg_idx as u32, block_idx: block_idx as u32 };
            let b_start = block_idx * CACHE_BLOCK_ROWS;
            let b_rows = (seg_lines - b_start).min(CACHE_BLOCK_ROWS);
            let (block_data, hit) = self.cache.get_or_load(key, || {
                let pixel_count = seg_width * b_rows;
                let mut raw = vec![0u8; pixel_count * 2];
                positioned_read_exact(file, base_offset + ((b_start * seg_width) * 2) as u64, &mut raw)?;
                let mut decoded = vec![0u16; pixel_count];
                byte_order.decode_u16_slice(&raw, &mut decoded);
                Ok(decoded.into())
            })?;
            if hit { self.stats.record_lru_hit(); } else { self.stats.record_lru_miss(); }

            for ly in local_start.max(b_start)..local_end.min(b_start + b_rows) {
                let src_off = (ly - b_start) * seg_width + x;
                let dst_off = dst_row * w;
                dst[dst_off..dst_off + w].copy_from_slice(&block_data[src_off..src_off + w]);
                dst_row += 1;
            }
        }
        Ok(())
    }

    fn is_unloaded(&self, seg_idx: usize) -> bool {
        self.slots[seg_idx]
            .state
            .read()
            .map(|g| matches!(*g, SegmentState::Unloaded))
            .unwrap_or(false)
    }

    fn ensure_segment_loaded(&self, seg_idx: usize) -> Result<()> {
        let slot = &self.slots[seg_idx];
        {
            let guard = slot.state.read().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
            if !matches!(*guard, SegmentState::Unloaded) {
                return Ok(());
            }
        }

        let _load_guard = slot.load_lock.lock().map_err(|_| ComposatError::Store("segment load mutex poisoned".to_string()))?;
        {
            let guard = slot.state.read().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
            if !matches!(*guard, SegmentState::Unloaded) {
                return Ok(());
            }
        }
        if self.cancelled.load(Ordering::Acquire) {
            return Err(ComposatError::Store("segment decompression cancelled".to_string()));
        }

        let seg = &self.segs.segments()[seg_idx];
        let width = self.segs.width();
        let lines = seg.header.data.num_lines as usize;
        let data_offset = seg.header.data_offset() as u64;
        let byte_order = seg.header.byte_order();
        let data_bytes = (width * lines) * 2;

        if !seg.is_bzip2 {
            let file = File::open(&seg.path)?;
            let mut guard = slot.state.write().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
            *guard = SegmentState::RawDat { file, data_offset, byte_order };
            return Ok(());
        }

        if let Some(cache_dir) = self.backing.cache_dir.as_deref() {
            let key = PersistentCacheKey::from_source(&seg.path, &self.meta.key, "hsd_seg")?;
            if let Some(mmap) = PersistentU16Mmap::open_valid(cache_dir, &key, width, lines) {
                self.stats.record_persistent_cache_hit();
                let mut guard = slot.state.write().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
                *guard = SegmentState::MmapCache(Arc::new(mmap));
                return Ok(());
            }
            let mmap = PersistentU16Mmap::create_streaming(cache_dir, &key, width, lines, |wr| {
                decompress_segment_into(
                    &seg.path,
                    data_offset,
                    byte_order,
                    data_bytes,
                    &self.cancelled,
                    |chunk| wr.write_bytes(chunk),
                )
            })?;
            if let Some(max_bytes) = self.backing.max_cache_bytes {
                evict_cache_dir_over_limit(cache_dir, max_bytes, Some(&cache_dir.join(&key.filename)));
            }
            self.stats.record_segment_decompressed();
            self.stats.record_persistent_cache_write();
            let mut guard = slot.state.write().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
            *guard = SegmentState::MmapCache(Arc::new(mmap));
            return Ok(());
        }

        if self.backing.in_memory_budget_bytes > 0 {
            if let Some(reservation) = self.stats.try_reserve_memory(data_bytes, self.backing.in_memory_budget_bytes) {
                let data = decompress_segment_to_memory(&seg.path, data_offset, byte_order, width * lines, &self.cancelled)?;
                reservation.commit();
                self.stats.record_segment_decompressed();
                let mut guard = slot.state.write().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
                *guard = SegmentState::InMemory { data, bytes: data_bytes, is_ring: false };
                return Ok(());
            }
        } else if let Some(reservation) = self.ring.try_reserve(&self.stats, data_bytes)? {
            let data = decompress_segment_to_memory(&seg.path, data_offset, byte_order, width * lines, &self.cancelled)?;
            self.stats.record_segment_decompressed();
            {
                let mut guard = slot.state.write().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
                *guard = SegmentState::InMemory { data, bytes: data_bytes, is_ring: true };
            }
            let weak = Arc::downgrade(slot);
            let spill_dir = self.backing.spill_dir.clone();
            let stats = Arc::clone(&self.stats);
            self.ring.commit_and_push(reservation, Box::new(move || evict_slot_to_spill(&weak, spill_dir.as_deref(), &stats)));
            return Ok(());
        }

        let (temp, file) = decompress_segment_to_spill(
            &seg.path,
            data_offset,
            byte_order,
            data_bytes,
            self.backing.spill_dir.as_deref(),
            &self.cancelled,
        )?;
        self.stats.record_segment_decompressed();
        self.stats.add_bytes_spilled(data_bytes as u64);
        let mut guard = slot.state.write().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
        *guard = SegmentState::SpillFile { _temp: temp, file };
        Ok(())
    }
}

impl BandSource for HsdBandSource {
    #[inline]
    fn meta(&self) -> &BandMeta { &self.inner.meta }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern { BandAccessPattern::SequentialSegments }

    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        let inner = &self.inner;
        let (width, height) = (inner.segs.width(), inner.segs.height());
        if !validate_read_rect(&inner.meta.key, width, height, x, y, w, h, dst.len())? {
            return Ok(());
        }
        if !inner.segs.is_contiguous() {
            dst.fill(inner.segs.invalid_fill_count());
        }
        let (base_line_0, end_y) = (inner.segs.first_line_0(), y + h);
        let native_bo = if cfg!(target_endian = "little") { ByteOrder::LittleEndian } else { ByteOrder::BigEndian };

        let mut overlaps: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        for (seg_idx, seg) in inner.segs.segments().iter().enumerate() {
            let seg_start = (seg.header.segment.first_line_no as usize - 1) - base_line_0;
            let seg_lines = seg.header.data.num_lines as usize;
            let seg_end = seg_start + seg_lines;
            if seg_end <= y || seg_start >= end_y { continue; }
            let overlap_start = y.max(seg_start);
            let rows = end_y.min(seg_end) - overlap_start;
            let (local_start, dst_row_start) = (overlap_start - seg_start, overlap_start - y);
            overlaps.push((seg_idx, local_start, dst_row_start, rows, seg_lines));
        }

        let unloaded: Vec<usize> = overlaps
            .iter()
            .filter_map(|&(seg_idx, ..)| inner.is_unloaded(seg_idx).then_some(seg_idx))
            .collect();
        if unloaded.len() > 1 {
            unloaded.par_iter().try_for_each(|&idx| inner.ensure_segment_loaded(idx))?;
        } else if unloaded.len() == 1 {
            inner.ensure_segment_loaded(unloaded[0])?;
        }

        for &(seg_idx, local_start, dst_row_start, rows, seg_lines) in &overlaps {
            loop {
                let guard = inner.slots[seg_idx].state.read().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
                match &*guard {
                    SegmentState::Unloaded => {
                        drop(guard);
                        inner.ensure_segment_loaded(seg_idx)?;
                    }
                    SegmentState::MmapCache(mmap) => {
                        let mmap = Arc::clone(mmap);
                        drop(guard);
                        for r in 0..rows {
                            let dst_off = (dst_row_start + r) * w;
                            mmap.read_row_slice(local_start + r, width, x, &mut dst[dst_off..dst_off + w]);
                        }
                        break;
                    }
                    SegmentState::InMemory { data, is_ring, .. } => {
                        let data = Arc::clone(data);
                        let record_hit = *is_ring;
                        drop(guard);
                        if record_hit {
                            inner.stats.record_lru_hit();
                        }
                        for r in 0..rows {
                            let src_off = (local_start + r) * width + x;
                            let dst_off = (dst_row_start + r) * w;
                            dst[dst_off..dst_off + w].copy_from_slice(&data[src_off..src_off + w]);
                        }
                        break;
                    }
                    SegmentState::RawDat { file, data_offset, byte_order } => {
                        inner.read_segment_rect_cached(
                            seg_idx, file, *data_offset, *byte_order, width, seg_lines, x, local_start, w, rows,
                            &mut dst[dst_row_start * w..(dst_row_start + rows) * w],
                        )?;
                        break;
                    }
                    SegmentState::SpillFile { file, .. } => {
                        inner.read_segment_rect_cached(
                            seg_idx, file, 0, native_bo, width, seg_lines, x, local_start, w, rows,
                            &mut dst[dst_row_start * w..(dst_row_start + rows) * w],
                        )?;
                        break;
                    }
                }
            }
        }

        Ok(())
    }

    fn build_calibrator(&self, mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        Ok(Calibrator::from_header_with_target(self.inner.segs.first_header(), mode, target)?.build_lut())
    }
}

fn create_spill_temp(spill_dir: Option<&Path>) -> Result<NamedTempFile> {
    let mut temp_builder = TempFileBuilder::new();
    temp_builder.prefix("composat_seg_").suffix(".bin");
    let temp = match spill_dir {
        Some(dir) => { std::fs::create_dir_all(dir)?; temp_builder.tempfile_in(dir)? }
        None => temp_builder.tempfile()?,
    };
    Ok(temp)
}

fn write_u16_slice_to_spill(data: &[u16], spill_dir: Option<&Path>) -> Result<(NamedTempFile, File)> {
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

fn evict_slot_to_spill(
    weak: &Weak<SegmentSlot>,
    spill_dir: Option<&Path>,
    stats: &AtomicStoreStats,
) -> Result<()> {
    let Some(slot) = weak.upgrade() else {
        return Ok(());
    };
    let data = {
        let guard = slot.state.read().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
        match &*guard {
            SegmentState::InMemory { data, is_ring: true, .. } => Arc::clone(data),
            _ => return Ok(()),
        }
    };
    let (temp, file) = write_u16_slice_to_spill(&data, spill_dir)?;
    let mut guard = slot.state.write().map_err(|_| ComposatError::Store("segment state rwlock poisoned".to_string()))?;
    if let SegmentState::InMemory { bytes: cur_bytes, is_ring: true, .. } = &*guard {
        let evicted_bytes = *cur_bytes;
        *guard = SegmentState::SpillFile { _temp: temp, file };
        stats.add_bytes_spilled(evicted_bytes as u64);
        stats.release_memory(evicted_bytes);
    }
    Ok(())
}

fn decompress_segment_into(
    path: &Path,
    data_offset: u64,
    byte_order: ByteOrder,
    expected_bytes: usize,
    cancelled: &AtomicBool,
    mut sink: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut decoder = MultiBzDecoder::new(BufReader::with_capacity(128 * 1024, File::open(path)?));
    skip_exact(&mut decoder, data_offset)?;
    let needs_swap = (cfg!(target_endian = "little") && byte_order == ByteOrder::BigEndian)
        || (cfg!(target_endian = "big") && byte_order == ByteOrder::LittleEndian);

    let mut buf = vec![0u8; 256 * 1024];
    let mut remaining = expected_bytes;
    while remaining > 0 {
        if cancelled.load(Ordering::Relaxed) {
            return Err(ComposatError::Store("segment decompression cancelled".to_string()));
        }
        let chunk = remaining.min(buf.len());
        decoder.read_exact(&mut buf[..chunk])?;
        if needs_swap {
            for pair in buf[..chunk].chunks_exact_mut(2) { pair.swap(0, 1); }
        }
        sink(&buf[..chunk])?;
        remaining -= chunk;
    }
    Ok(())
}

fn decompress_segment_to_spill(
    path: &Path,
    data_offset: u64,
    byte_order: ByteOrder,
    expected_bytes: usize,
    spill_dir: Option<&Path>,
    cancelled: &AtomicBool,
) -> Result<(NamedTempFile, File)> {
    let temp = create_spill_temp(spill_dir)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, temp.reopen()?);
    decompress_segment_into(path, data_offset, byte_order, expected_bytes, cancelled, |chunk| {
        writer.write_all(chunk)?;
        Ok(())
    })?;
    writer.flush()?;
    drop(writer);
    let read_file = temp.reopen()?;
    Ok((temp, read_file))
}

fn decompress_segment_to_memory(
    path: &Path,
    data_offset: u64,
    byte_order: ByteOrder,
    pixel_count: usize,
    cancelled: &AtomicBool,
) -> Result<Arc<[u16]>> {
    let mut decoder = MultiBzDecoder::new(BufReader::with_capacity(128 * 1024, File::open(path)?));
    skip_exact(&mut decoder, data_offset)?;
    let mut out = vec![0u16; pixel_count];
    let mut raw = vec![0u8; 256 * 1024];
    let mut written = 0usize;
    while written < pixel_count {
        if cancelled.load(Ordering::Relaxed) {
            return Err(ComposatError::Store("segment decompression cancelled".to_string()));
        }
        let pixels_this = (pixel_count - written).min(raw.len() / 2);
        decoder.read_exact(&mut raw[..pixels_this * 2])?;
        byte_order.decode_u16_slice(&raw[..pixels_this * 2], &mut out[written..written + pixels_this]);
        written += pixels_this;
    }
    Ok(out.into())
}

#[cfg(windows)]
fn positioned_read_exact(file: &File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut pos = offset;
    while !buf.is_empty() {
        let n = file.seek_read(buf, pos)?;
        if n == 0 { return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)); }
        pos += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn positioned_read_exact(file: &File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut pos = offset;
    while !buf.is_empty() {
        let n = file.read_at(buf, pos)?;
        if n == 0 { return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)); }
        pos += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(any(windows, unix)))]
fn positioned_read_exact(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

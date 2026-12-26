use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use bzip2::read::MultiBzDecoder;
use tempfile::{Builder as TempFileBuilder, NamedTempFile};

use crate::band::{BandMeta, ByteOrder, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::{Result, ComposatError};
use crate::reader::hsd::calibration::Calibrator;
use crate::reader::hsd::discovery::{BandSegments, HsdSegmentFile};
use crate::reader::{BandAccessPattern, BandSource, RowStripStream, StripRef};
use crate::store::{
    AtomicStoreStats, BandStoreContext, BandStoreMode, BlockCacheKey, SharedBlockCache,
    CACHE_BLOCK_ROWS,
};

enum SegmentBacking {
    RawDat {
        file: File,
        data_offset: u64,
        byte_order: ByteOrder,
    },
    SpillFile {
        _temp: NamedTempFile,
        file: File,
    },
    InMemory {
        data: Arc<[u16]>,
    },
}

/// Himawari HSD `BandSource` supporting both zero-temp-file sequential streaming
/// and single-decompression random reads backed by `SharedBlockCache`.
pub struct HsdBandSource {
    meta: BandMeta,
    segs: BandSegments,
    mode: BandStoreMode,
    band_slot: u32,
    cache: Arc<SharedBlockCache>,
    stats: Arc<AtomicStoreStats>,
    backings: Vec<Mutex<Option<SegmentBacking>>>,
}

impl HsdBandSource {
    pub fn new(meta: BandMeta, segs: BandSegments, ctx: &BandStoreContext) -> Self {
        let backings = (0..segs.segments().len())
            .map(|_| Mutex::new(None))
            .collect();
        Self {
            meta,
            segs,
            mode: ctx.mode().clone(),
            band_slot: ctx.band_slot(),
            cache: Arc::clone(ctx.cache()),
            stats: Arc::clone(ctx.stats()),
            backings,
        }
    }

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
                let ly = local_start + row_i;
                let off = base_offset + ((ly * seg_width + x) * 2) as u64;
                positioned_read_exact(file, off, &mut raw_row)?;
                let out_slice = &mut dst[row_i * w..(row_i + 1) * w];
                byte_order.decode_u16_slice(&raw_row, out_slice);
            }
            return Ok(());
        }

        let local_end = local_start + h;
        let first_block = local_start / CACHE_BLOCK_ROWS;
        let last_block = (local_end - 1) / CACHE_BLOCK_ROWS;
        let mut dst_row = 0usize;

        for block_idx in first_block..=last_block {
            let key = BlockCacheKey {
                band_slot: self.band_slot,
                part_idx: seg_idx as u32,
                block_idx: block_idx as u32,
            };
            let block_data = if let Some(hit) = self.cache.get(key)? {
                self.stats.record_lru_hit();
                hit
            } else {
                self.stats.record_lru_miss();
                let b_start = block_idx * CACHE_BLOCK_ROWS;
                let b_rows = (seg_lines - b_start).min(CACHE_BLOCK_ROWS);
                let pixel_count = seg_width * b_rows;
                let mut raw = vec![0u8; pixel_count * 2];
                let off = base_offset + ((b_start * seg_width) * 2) as u64;
                positioned_read_exact(file, off, &mut raw)?;
                let mut decoded = vec![0u16; pixel_count];
                byte_order.decode_u16_slice(&raw, &mut decoded);
                let arc: Arc<[u16]> = decoded.into();
                self.cache.insert(key, Arc::clone(&arc));
                arc
            };

            let b_start = block_idx * CACHE_BLOCK_ROWS;
            let b_rows = (seg_lines - b_start).min(CACHE_BLOCK_ROWS);
            let b_end = b_start + b_rows;
            let copy_start = local_start.max(b_start);
            let copy_end = local_end.min(b_end);
            for ly in copy_start..copy_end {
                let src_off = (ly - b_start) * seg_width + x;
                let dst_off = dst_row * w;
                dst[dst_off..dst_off + w].copy_from_slice(&block_data[src_off..src_off + w]);
                dst_row += 1;
            }
        }

        Ok(())
    }

    fn open_or_materialize_segment(
        &self,
        seg: &HsdSegmentFile,
        width: usize,
        lines: usize,
    ) -> Result<SegmentBacking> {
        let data_offset = seg.header.data_offset() as u64;
        let byte_order = seg.header.byte_order();
        let data_bytes = (width * lines) * 2;

        if !seg.is_bzip2 {
            let file = File::open(&seg.path)?;
            return Ok(SegmentBacking::RawDat {
                file,
                data_offset,
                byte_order,
            });
        }

        if let BandStoreMode::MemoryBounded {
            max_memory_bytes,
            spill_dir,
        } = &self.mode
        {
            if self.stats.try_reserve_memory(data_bytes, *max_memory_bytes) {
                let data =
                    decompress_segment_to_memory(&seg.path, data_offset, byte_order, width * lines)?;
                self.stats.record_segment_decompressed();
                return Ok(SegmentBacking::InMemory { data });
            }
            return self.decompress_segment_to_spill(
                &seg.path,
                data_offset,
                byte_order,
                data_bytes,
                spill_dir.as_deref(),
            );
        }

        let cache_dir = match &self.mode {
            BandStoreMode::SpillBacked { cache_dir, .. } => cache_dir.as_deref(),
            _ => None,
        };
        self.decompress_segment_to_spill(&seg.path, data_offset, byte_order, data_bytes, cache_dir)
    }

    fn decompress_segment_to_spill(
        &self,
        path: &Path,
        data_offset: u64,
        byte_order: ByteOrder,
        expected_bytes: usize,
        cache_dir: Option<&Path>,
    ) -> Result<SegmentBacking> {
        let mut temp_builder = TempFileBuilder::new();
        temp_builder.prefix("composat_seg_").suffix(".bin");
        let temp = match cache_dir {
            Some(dir) => {
                std::fs::create_dir_all(dir)?;
                temp_builder.tempfile_in(dir)?
            }
            None => temp_builder.tempfile()?,
        };

        let src_file = File::open(path)?;
        let mut decoder = MultiBzDecoder::new(BufReader::with_capacity(128 * 1024, src_file));
        skip_stream_bytes(&mut decoder, data_offset as usize)?;

        let needs_swap = (cfg!(target_endian = "little") && byte_order == ByteOrder::BigEndian)
            || (cfg!(target_endian = "big") && byte_order == ByteOrder::LittleEndian);

        let mut writer = BufWriter::with_capacity(256 * 1024, temp.reopen()?);
        let mut buf = vec![0u8; 256 * 1024];
        let mut remaining = expected_bytes;
        while remaining > 0 {
            let chunk = remaining.min(buf.len());
            decoder.read_exact(&mut buf[..chunk])?;
            if needs_swap {
                for pair in buf[..chunk].chunks_exact_mut(2) {
                    pair.swap(0, 1);
                }
            }
            writer.write_all(&buf[..chunk])?;
            remaining -= chunk;
        }
        writer.flush()?;
        drop(writer);

        let read_file = temp.reopen()?;
        self.stats.record_segment_decompressed();
        self.stats.add_bytes_spilled(expected_bytes as u64);

        Ok(SegmentBacking::SpillFile {
            _temp: temp,
            file: read_file,
        })
    }
}

impl BandSource for HsdBandSource {
    #[inline]
    fn meta(&self) -> &BandMeta {
        &self.meta
    }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern {
        BandAccessPattern::SequentialSegments
    }

    fn ensure_complete(&self) -> Result<()> {
        Ok(())
    }

    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        if matches!(self.mode, BandStoreMode::NativeStreaming) {
            return Err(ComposatError::Store(
                "random access read_rect_raw is disabled in NativeStreaming mode".to_string(),
            ));
        }

        self.ensure_complete()?;
        let width = self.segs.width();
        let height = self.segs.height();
        if x.checked_add(w).is_none_or(|end| end > width)
            || y.checked_add(h).is_none_or(|end| end > height)
        {
            return Err(ComposatError::InvalidRect {
                band: self.meta.key.clone(),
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

        if !self.segs.is_contiguous() {
            dst.fill(self.segs.invalid_fill_count());
        }

        let base_line_0 = self.segs.first_line_0();
        let end_y = y + h;

        for (seg_idx, seg) in self.segs.segments().iter().enumerate() {
            let seg_start = (seg.header.segment.first_line_no as usize - 1) - base_line_0;
            let seg_lines = seg.header.data.num_lines as usize;
            let seg_end = seg_start + seg_lines;

            if seg_end <= y || seg_start >= end_y {
                continue;
            }

            let overlap_start = y.max(seg_start);
            let overlap_end = end_y.min(seg_end);
            let local_start = overlap_start - seg_start;
            let rows = overlap_end - overlap_start;
            let dst_row_start = overlap_start - y;

            let mut guard = self.backings[seg_idx]
                .lock()
                .map_err(|_| ComposatError::Store("segment backing mutex poisoned".to_string()))?;
            if guard.is_none() {
                *guard = Some(self.open_or_materialize_segment(seg, width, seg_lines)?);
            }
            let backing = guard.as_ref().expect("initialized above");

            match backing {
                SegmentBacking::InMemory { data } => {
                    for r in 0..rows {
                        let local_y = local_start + r;
                        let src_off = local_y * width + x;
                        let dst_off = (dst_row_start + r) * w;
                        dst[dst_off..dst_off + w].copy_from_slice(&data[src_off..src_off + w]);
                    }
                }
                SegmentBacking::RawDat {
                    file,
                    data_offset,
                    byte_order,
                } => {
                    self.read_segment_rect_cached(
                        seg_idx,
                        file,
                        *data_offset,
                        *byte_order,
                        width,
                        seg_lines,
                        x,
                        local_start,
                        w,
                        rows,
                        &mut dst[dst_row_start * w..(dst_row_start + rows) * w],
                    )?;
                }
                SegmentBacking::SpillFile { file, .. } => {
                    let native_bo = if cfg!(target_endian = "little") {
                        ByteOrder::LittleEndian
                    } else {
                        ByteOrder::BigEndian
                    };
                    self.read_segment_rect_cached(
                        seg_idx,
                        file,
                        0,
                        native_bo,
                        width,
                        seg_lines,
                        x,
                        local_start,
                        w,
                        rows,
                        &mut dst[dst_row_start * w..(dst_row_start + rows) * w],
                    )?;
                }
            }
        }

        Ok(())
    }

    fn stream_rows(&self, strip_rows: usize) -> Option<Result<Box<dyn RowStripStream>>> {
        if strip_rows == 0 {
            return Some(Err(ComposatError::Store("strip_rows must be > 0".to_string())));
        }
        if !self.segs.is_contiguous() {
            return Some(Err(ComposatError::Store(format!(
                "sequential streaming requires contiguous HSD segments for {}",
                self.meta.key
            ))));
        }
        Some(Ok(Box::new(HsdStripStream::new(
            self.segs.clone(),
            strip_rows,
        ))))
    }

    fn build_calibrator(
        &self,
        mode: CalibMode,
        target: CalibrationTarget,
    ) -> Result<CalibrationLut> {
        let cal = Calibrator::from_header_with_target(self.segs.first_header(), mode, target)?;
        Ok(cal.build_lut())
    }
}

/// Zero-temp-file sequential strip reader across all segments of an HSD band.
pub struct HsdStripStream {
    segs: BandSegments,
    strip_rows: usize,
    seg_idx: usize,
    seg_reader: Option<Box<dyn Read>>,
    seg_rows_remaining: usize,
    seg_byte_order: ByteOrder,
    current_y: usize,
    raw_row_buf: Vec<u8>,
    out_buf: Vec<u16>,
}

impl HsdStripStream {
    pub fn new(segs: BandSegments, strip_rows: usize) -> Self {
        let width = segs.width();
        let byte_order = segs.first_header().byte_order();
        Self {
            segs,
            strip_rows,
            seg_idx: 0,
            seg_reader: None,
            seg_rows_remaining: 0,
            seg_byte_order: byte_order,
            current_y: 0,
            raw_row_buf: vec![0u8; width * 2],
            out_buf: Vec::with_capacity(width * strip_rows),
        }
    }
}

impl RowStripStream for HsdStripStream {
    #[inline]
    fn width(&self) -> usize {
        self.segs.width()
    }

    #[inline]
    fn height(&self) -> usize {
        self.segs.height()
    }

    fn next_strip(&mut self) -> Result<Option<StripRef<'_>>> {
        let width = self.segs.width();
        let height = self.segs.height();
        if self.current_y >= height {
            return Ok(None);
        }

        let start_row = self.current_y;
        let rows_to_read = (height - start_row).min(self.strip_rows);
        self.out_buf.resize(width * rows_to_read, 0);

        for r in 0..rows_to_read {
            while self.seg_rows_remaining == 0 {
                // Close previous segment decoder immediately before opening the next one.
                self.seg_reader = None;
                let Some(seg) = self.segs.segments().get(self.seg_idx) else {
                    return Err(ComposatError::Store(format!(
                        "unexpected end of segments for {} at row {}",
                        self.segs.band(),
                        start_row + r
                    )));
                };
                self.seg_idx += 1;
                let mut file = File::open(&seg.path)?;
                let data_offset = seg.header.data_offset();
                let reader: Box<dyn Read> = if seg.is_bzip2 {
                    let mut dec = MultiBzDecoder::new(BufReader::with_capacity(128 * 1024, file));
                    skip_stream_bytes(&mut dec, data_offset)?;
                    Box::new(dec)
                } else {
                    file.seek(SeekFrom::Start(data_offset as u64))?;
                    Box::new(BufReader::with_capacity(128 * 1024, file))
                };
                self.seg_reader = Some(reader);
                self.seg_rows_remaining = seg.header.data.num_lines as usize;
                self.seg_byte_order = seg.header.byte_order();
            }

            let reader = self.seg_reader.as_mut().expect("segment reader open");
            reader.read_exact(&mut self.raw_row_buf)?;
            let dst = &mut self.out_buf[r * width..(r + 1) * width];
            self.seg_byte_order.decode_u16_slice(&self.raw_row_buf, dst);
            self.seg_rows_remaining -= 1;
        }

        self.current_y += rows_to_read;
        Ok(Some(StripRef {
            start_row,
            rows: rows_to_read,
            width,
            counts: &self.out_buf,
        }))
    }
}

fn decompress_segment_to_memory(
    path: &Path,
    data_offset: u64,
    byte_order: ByteOrder,
    pixel_count: usize,
) -> Result<Arc<[u16]>> {
    let src_file = File::open(path)?;
    let mut decoder = MultiBzDecoder::new(BufReader::with_capacity(128 * 1024, src_file));
    skip_stream_bytes(&mut decoder, data_offset as usize)?;

    let mut out = vec![0u16; pixel_count];
    let mut raw = vec![0u8; 256 * 1024];
    let mut written = 0usize;
    while written < pixel_count {
        let pixels_this = (pixel_count - written).min(raw.len() / 2);
        let bytes_this = pixels_this * 2;
        decoder.read_exact(&mut raw[..bytes_this])?;
        byte_order.decode_u16_slice(&raw[..bytes_this], &mut out[written..written + pixels_this]);
        written += pixels_this;
    }
    Ok(out.into())
}

fn skip_stream_bytes<R: Read>(reader: &mut R, mut count: usize) -> Result<()> {
    let mut scratch = [0u8; 4096];
    while count > 0 {
        let chunk = count.min(scratch.len());
        reader.read_exact(&mut scratch[..chunk])?;
        count -= chunk;
    }
    Ok(())
}

#[cfg(windows)]
fn positioned_read_exact(file: &File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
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
fn positioned_read_exact(file: &File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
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
fn positioned_read_exact(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

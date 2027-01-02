use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bzip2::read::MultiBzDecoder;
use rayon::prelude::*;

use crate::band::{BandMeta, ByteOrder, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::{ComposatError, Result};
use crate::reader::hsd::calibration::Calibrator;
use crate::reader::hsd::discovery::BandSegments;
use crate::reader::hsd::header::skip_exact;
use crate::reader::spill::{TieredSlotSpec, TieredU16Decoder, TieredU16Slot};
use crate::reader::{validate_read_rect, BandAccessPattern, BandSource};
use crate::store::{
    AtomicStoreStats, BandStoreContext, SegmentRing, SharedBlockCache, TieredBacking,
};

struct HsdBandInner {
    meta: BandMeta,
    segs: BandSegments,
    backing: TieredBacking,
    band_slot: u32,
    cache: Arc<SharedBlockCache>,
    ring: Arc<SegmentRing>,
    slots: Vec<Arc<TieredU16Slot>>,
    cancelled: AtomicBool,
}

struct HsdSegmentDecoder<'a> {
    path: &'a Path,
    data_offset: u64,
    byte_order: ByteOrder,
    pixel_count: usize,
    cancelled: &'a AtomicBool,
}

impl TieredU16Decoder for HsdSegmentDecoder<'_> {
    fn decode_full(&self) -> Result<Vec<u16>> {
        decompress_segment_to_memory(
            self.path,
            self.data_offset,
            self.byte_order,
            self.pixel_count,
            self.cancelled,
        )
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    fn stream_native_bytes(&self, sink: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        decompress_segment_into(
            self.path,
            self.data_offset,
            self.byte_order,
            self.pixel_count * 2,
            self.cancelled,
            sink,
        )
    }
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
        let stats: Arc<AtomicStoreStats> = Arc::clone(ctx.stats());
        let slots = (0..segs.segments().len())
            .map(|_| Arc::new(TieredU16Slot::new(Arc::clone(&stats))))
            .collect();
        Self {
            inner: Arc::new(HsdBandInner {
                meta,
                segs,
                backing: ctx.backing().clone(),
                band_slot: ctx.band_slot(),
                cache: Arc::clone(ctx.cache()),
                ring: Arc::clone(ctx.segment_ring()),
                slots,
                cancelled: AtomicBool::new(false),
            }),
        }
    }
}

impl HsdBandInner {
    fn segment_spec_and_decoder(&self, seg_idx: usize) -> (TieredSlotSpec<'_>, HsdSegmentDecoder<'_>) {
        let seg = &self.segs.segments()[seg_idx];
        let width = self.segs.width();
        let lines = seg.header.data.num_lines as usize;
        let data_offset = seg.header.data_offset() as u64;
        let byte_order = seg.header.byte_order();
        let spec = TieredSlotSpec {
            source_path: &seg.path,
            band: &self.meta.key,
            nominal_resolution_m: self.meta.nominal_resolution_m,
            cache_tag: "hsd_seg",
            width,
            height: lines,
            raw_file: (!seg.is_bzip2).then_some((data_offset, byte_order)),
        };
        let decoder = HsdSegmentDecoder {
            path: &seg.path,
            data_offset,
            byte_order,
            pixel_count: width * lines,
            cancelled: &self.cancelled,
        };
        (spec, decoder)
    }

    fn ensure_segment_loaded(&self, seg_idx: usize) -> Result<()> {
        let (spec, decoder) = self.segment_spec_and_decoder(seg_idx);
        self.slots[seg_idx].ensure_loaded(&self.backing, &self.ring, &self.cancelled, spec, &decoder)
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

        let mut overlaps: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (seg_idx, seg) in inner.segs.segments().iter().enumerate() {
            let seg_start = (seg.header.segment.first_line_no as usize - 1) - base_line_0;
            let seg_lines = seg.header.data.num_lines as usize;
            let seg_end = seg_start + seg_lines;
            if seg_end <= y || seg_start >= end_y { continue; }
            let overlap_start = y.max(seg_start);
            let rows = end_y.min(seg_end) - overlap_start;
            let (local_start, dst_row_start) = (overlap_start - seg_start, overlap_start - y);
            overlaps.push((seg_idx, local_start, dst_row_start, rows));
        }

        let unloaded: Vec<usize> = overlaps
            .iter()
            .filter_map(|&(seg_idx, ..)| inner.slots[seg_idx].is_unloaded().then_some(seg_idx))
            .collect();
        if unloaded.len() > 1 {
            unloaded.par_iter().try_for_each(|&idx| inner.ensure_segment_loaded(idx))?;
        } else if unloaded.len() == 1 {
            inner.ensure_segment_loaded(unloaded[0])?;
        }

        for &(seg_idx, local_start, dst_row_start, rows) in &overlaps {
            let (spec, decoder) = inner.segment_spec_and_decoder(seg_idx);
            inner.slots[seg_idx].read_rect(
                &inner.backing,
                &inner.ring,
                &inner.cache,
                inner.band_slot,
                seg_idx as u32,
                &inner.cancelled,
                spec,
                &decoder,
                x,
                local_start,
                w,
                rows,
                &mut dst[dst_row_start * w..(dst_row_start + rows) * w],
            )?;
        }

        Ok(())
    }

    fn build_calibrator(&self, mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        Ok(Calibrator::from_header_with_target(self.inner.segs.first_header(), mode, target)?.build_lut())
    }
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

fn decompress_segment_to_memory(
    path: &Path,
    data_offset: u64,
    byte_order: ByteOrder,
    pixel_count: usize,
    cancelled: &AtomicBool,
) -> Result<Vec<u16>> {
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
    Ok(out)
}

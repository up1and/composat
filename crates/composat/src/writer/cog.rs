use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::geo::AreaDefinition;
use crate::writer::atomic::AtomicFile;
use crate::writer::geokeys::{build_geotiff_metadata, GeoTiffMetadata};
use crate::writer::geotiff_encoder::{
    encode_tiled_block, BigTiffMode, BlockCompressor, Compression, TiffLayout,
    BIGTIFF_AUTO_THRESHOLD_BYTES,
};
use crate::writer::tiff_ifd::{
    align_up, build_ifd_entries, header_size, ifd_alignment, ifd_table_size, inline_value_limit,
    resolve_bigtiff, write_ifd_table, write_padding_to, write_tiff_header, IfdEntry, IfdParams,
    TAG_TILE_BYTE_COUNTS, TAG_TILE_OFFSETS,
};
use crate::writer::{GeoTiffOptions, ImageWriter};

/// GDAL Ghost Header body (77 bytes; trailing space aligns full ghost header to 120 bytes).
const GDAL_GHOST_BODY: &[u8] =
    b"LAYOUT=IFDS_BEFORE_DATA\nBLOCK_ORDER=ROW_MAJOR\nKNOWN_INCOMPATIBLE_EDITION=NO\n ";

/// Compute 2×2 overview pyramid dimensions down to `width <= tile_width && height <= tile_height`.
/// Returns an empty `Vec` when the image already fits in a single tile.
pub fn compute_overview_dimensions(
    width: usize,
    height: usize,
    tile_width: usize,
    tile_height: usize,
) -> Vec<(usize, usize)> {
    let mut dims = Vec::new();
    let (mut cur_w, mut cur_h) = (width, height);
    if tile_width == 0 || tile_height == 0 {
        return dims;
    }
    while cur_w > tile_width || cur_h > tile_height {
        cur_w = cur_w.div_ceil(2);
        cur_h = cur_h.div_ceil(2);
        dims.push((cur_w, cur_h));
    }
    dims
}

/// Options controlling `CogWriter` output layout, compression, and metadata.
#[derive(Copy, Clone, Debug)]
pub struct CogOptions {
    pub tile_width: usize,
    pub tile_height: usize,
    pub compression: Compression,
    pub format: PixelFormat,
    pub bigtiff: BigTiffMode,
    pub bigtiff_threshold_bytes: u64,
    pub write_gdal_ghost_header: bool,
}

impl Default for CogOptions {
    fn default() -> Self {
        Self {
            tile_width: 512,
            tile_height: 512,
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Auto,
            bigtiff_threshold_bytes: BIGTIFF_AUTO_THRESHOLD_BYTES,
            write_gdal_ghost_header: true,
        }
    }
}

impl TryFrom<GeoTiffOptions> for CogOptions {
    type Error = ComposatError;

    fn try_from(opts: GeoTiffOptions) -> Result<Self> {
        match opts.layout {
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => Ok(Self {
                tile_width,
                tile_height,
                compression: opts.compression,
                format: opts.format,
                bigtiff: opts.bigtiff,
                bigtiff_threshold_bytes: opts.bigtiff_threshold_bytes,
                write_gdal_ghost_header: true,
            }),
            TiffLayout::Stripped { .. } => Err(ComposatError::Writer(
                "COG output requires tiled layout (cannot combine cog with stripped layout)"
                    .to_string(),
            )),
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct SpoolEntry {
    offset: u64,
    len: u64,
}

struct PendingTile {
    valid_w: usize,
    valid_h: usize,
    remaining_children: u8,
    pixels: Vec<u8>,
}

struct PyramidLevel {
    width: usize,
    height: usize,
    tiles_x: usize,
    tiles_y: usize,
    spooled: Vec<Option<SpoolEntry>>,
    pending: HashMap<(usize, usize), PendingTile>,
}

impl PyramidLevel {
    fn new(width: usize, height: usize, tile_width: usize, tile_height: usize) -> Self {
        let tiles_x = width.div_ceil(tile_width);
        let tiles_y = height.div_ceil(tile_height);
        Self {
            width,
            height,
            tiles_x,
            tiles_y,
            spooled: vec![None; tiles_x * tiles_y],
            pending: HashMap::new(),
        }
    }
}

/// Pure-Rust streaming Cloud Optimized GeoTIFF (COG) writer.
///
/// Spools compressed full-resolution and 2×2 overview tiles to a temporary file while
/// accumulating only active partial overview tiles in memory, then writes the final
/// COG in one sequential pass with IFDs before image data and coarsest-to-finest
/// overview tile ordering.
pub struct CogWriter {
    path: PathBuf,
    options: CogOptions,
    metadata: GeoTiffMetadata,
    overview_dims: Vec<(usize, usize)>,
    levels: Vec<PyramidLevel>,
    spool: BufWriter<File>,
    spool_pos: u64,
    bigtiff: bool,
    bigtiff_flag: Arc<AtomicBool>,
    compressor: BlockCompressor,
    downsample_buf: Vec<u8>,
    pad_buf: Vec<u8>,
    pred_buf: Vec<u8>,
    comp_buf: Vec<u8>,
}

impl CogWriter {
    pub fn create(
        path: impl AsRef<Path>,
        area: &AreaDefinition,
        options: CogOptions,
    ) -> Result<Self> {
        Self::create_in(path, area, options, None)
    }

    pub fn create_in(
        path: impl AsRef<Path>,
        area: &AreaDefinition,
        options: CogOptions,
        spool_dir: Option<&Path>,
    ) -> Result<Self> {
        let width = area.width();
        let height = area.height();
        if width == 0 || height == 0 {
            return Err(ComposatError::Writer(format!(
                "invalid image dimensions {width}x{height}"
            )));
        }
        let tw = options.tile_width;
        let th = options.tile_height;
        if tw == 0 || th == 0 || tw % 16 != 0 || th % 16 != 0 {
            return Err(ComposatError::Writer(format!(
                "tile size must be non-zero multiples of 16, got {tw}x{th}"
            )));
        }

        let overview_dims = compute_overview_dimensions(width, height, tw, th);
        let mut levels = Vec::with_capacity(1 + overview_dims.len());
        levels.push(PyramidLevel::new(width, height, tw, th));
        for &(ow, oh) in &overview_dims {
            levels.push(PyramidLevel::new(ow, oh, tw, th));
        }

        let compressor = BlockCompressor::new(options.compression)?;
        let spool_file = if let Some(dir) = spool_dir {
            std::fs::create_dir_all(dir)?;
            tempfile::tempfile_in(dir)?
        } else {
            tempfile::tempfile()?
        };

        let bigtiff = resolve_bigtiff(
            width,
            height,
            options.format,
            options.bigtiff,
            options.bigtiff_threshold_bytes,
        );

        Ok(Self {
            path: path.as_ref().to_path_buf(),
            options,
            metadata: build_geotiff_metadata(area),
            overview_dims,
            levels,
            spool: BufWriter::with_capacity(256 * 1024, spool_file),
            spool_pos: 0,
            bigtiff,
            bigtiff_flag: Arc::new(AtomicBool::new(bigtiff)),
            compressor,
            downsample_buf: Vec::new(),
            pad_buf: Vec::new(),
            pred_buf: Vec::new(),
            comp_buf: Vec::new(),
        })
    }

    #[inline]
    pub fn overview_dimensions(&self) -> &[(usize, usize)] {
        &self.overview_dims
    }

    #[inline]
    pub fn is_bigtiff(&self) -> bool {
        self.bigtiff
    }

    #[inline]
    pub(crate) fn bigtiff_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.bigtiff_flag)
    }

    pub fn finish_owned(mut self) -> Result<()> {
        for (lvl_idx, lvl) in self.levels.iter().enumerate() {
            let missing = lvl.spooled.iter().filter(|e| e.is_none()).count();
            if missing > 0 {
                return Err(ComposatError::Writer(format!(
                    "cannot finalize COG: level {lvl_idx} ({}x{}) is missing {missing} tile(s)",
                    lvl.width, lvl.height
                )));
            }
            if !lvl.pending.is_empty() {
                return Err(ComposatError::Writer(format!(
                    "cannot finalize COG: level {lvl_idx} has {} incomplete overview tile(s)",
                    lvl.pending.len()
                )));
            }
        }

        self.spool.flush()?;
        let mut spool_file = self
            .spool
            .into_inner()
            .map_err(|e| ComposatError::Io(e.into_error()))?;

        let ghost_header = if self.options.write_gdal_ghost_header {
            build_gdal_ghost_header()
        } else {
            Vec::new()
        };

        let mut bigtiff = self.bigtiff;
        let plan = loop {
            match plan_cog_layout(
                &self.levels,
                &self.options,
                &self.metadata,
                ghost_header.len() as u64,
                bigtiff,
            ) {
                Ok(p) => break p,
                Err(LayoutError::ExceedsClassicLimit) => {
                    if self.options.bigtiff == BigTiffMode::Never {
                        return Err(ComposatError::Writer(
                            "COG file exceeds Classic TIFF 4 GB limit; enable BigTIFF".to_string(),
                        ));
                    }
                    bigtiff = true;
                }
                Err(LayoutError::Other(e)) => return Err(e),
            }
        };

        self.bigtiff_flag.store(bigtiff, Ordering::Relaxed);

        let mut out = AtomicFile::create(&self.path)?;
        let mut write_pos = 0u64;

        // 1. TIFF / BigTIFF header
        write_tiff_header(&mut out, &mut write_pos, plan.ifd_offsets[0], bigtiff)?;

        // 2. Optional GDAL ghost header
        if !ghost_header.is_empty() {
            out.write_all(&ghost_header)?;
            write_pos += ghost_header.len() as u64;
        }

        let inline_limit = inline_value_limit(bigtiff);
        let ifd_align = ifd_alignment(bigtiff);

        // 3. Section 1: IFD tables + non-tile out-of-line tag payloads
        for (i, ifd) in plan.ifds.iter().enumerate() {
            write_padding_to(&mut out, &mut write_pos, ifd_align)?;
            debug_assert_eq!(write_pos, plan.ifd_offsets[i]);
            let next_ifd = plan.ifd_offsets.get(i + 1).copied().unwrap_or(0);
            write_ifd_table(
                &mut out,
                &mut write_pos,
                &ifd.entries,
                &ifd.value_offsets,
                next_ifd,
                bigtiff,
            )?;
            for (entry, &val_off) in ifd.entries.iter().zip(ifd.value_offsets.iter()) {
                if !is_tile_array_tag(entry.tag) && entry.data.len() > inline_limit {
                    write_padding_to(&mut out, &mut write_pos, 2)?;
                    debug_assert_eq!(write_pos, val_off);
                    out.write_all(&entry.data)?;
                    write_pos += entry.data.len() as u64;
                }
            }
        }

        // 4. Section 2: TileOffsets / TileByteCounts out-of-line arrays
        for ifd in &plan.ifds {
            for (entry, &val_off) in ifd.entries.iter().zip(ifd.value_offsets.iter()) {
                if is_tile_array_tag(entry.tag) && entry.data.len() > inline_limit {
                    write_padding_to(&mut out, &mut write_pos, ifd_align)?;
                    debug_assert_eq!(write_pos, val_off);
                    out.write_all(&entry.data)?;
                    write_pos += entry.data.len() as u64;
                }
            }
        }

        // 5. Section 3: Tile payloads ordered coarsest overview -> finest overview -> main image
        let mut copy_buf = Vec::new();
        for i in (0..self.levels.len()).rev() {
            let lvl = &self.levels[i];
            for (t, entry_opt) in lvl.spooled.iter().enumerate() {
                let entry = entry_opt.expect("verified complete above");
                write_padding_to(&mut out, &mut write_pos, 2)?;
                debug_assert_eq!(write_pos, plan.tile_offsets[i][t]);
                let len = entry.len as usize;
                copy_buf.resize(len, 0);
                spool_file.seek(SeekFrom::Start(entry.offset))?;
                spool_file.read_exact(&mut copy_buf[..len])?;
                out.write_all(&copy_buf[..len])?;
                write_pos += entry.len;
            }
        }

        debug_assert_eq!(write_pos, plan.total_size);
        out.persist()?;
        Ok(())
    }

    fn ingest_tile(
        &mut self,
        level_idx: usize,
        tx: usize,
        ty: usize,
        w: usize,
        h: usize,
        data: &[u8],
    ) -> Result<()> {
        let tw = self.options.tile_width;
        let th = self.options.tile_height;
        let payload = encode_tiled_block(
            data,
            w,
            h,
            tw,
            th,
            self.options.format,
            &mut self.compressor,
            &mut self.pad_buf,
            &mut self.pred_buf,
            &mut self.comp_buf,
        )?;
        let offset = self.spool_pos;
        let len = payload.len() as u64;
        self.spool.write_all(payload)?;
        self.spool_pos += len;

        let tile_slot = ty * self.levels[level_idx].tiles_x + tx;
        self.levels[level_idx].spooled[tile_slot] = Some(SpoolEntry { offset, len });

        if level_idx + 1 >= self.levels.len() {
            return Ok(());
        }

        let (dw, dh) = downsample_tile_2x2(
            data,
            w,
            h,
            self.options.format,
            &mut self.downsample_buf,
        );
        let ptx = tx / 2;
        let pty = ty / 2;
        let qx = (tx % 2) * (tw / 2);
        let qy = (ty % 2) * (th / 2);
        let bpp = self.options.format.bytes_per_pixel();

        let child_tiles_x = self.levels[level_idx].tiles_x;
        let child_tiles_y = self.levels[level_idx].tiles_y;
        let parent_completed = {
            let parent = &mut self.levels[level_idx + 1];
            let valid_w = (parent.width - ptx * tw).min(tw);
            let valid_h = (parent.height - pty * th).min(th);
            let entry = parent.pending.entry((ptx, pty)).or_insert_with(|| {
                let cx = (child_tiles_x - 2 * ptx).min(2);
                let cy = (child_tiles_y - 2 * pty).min(2);
                PendingTile {
                    valid_w,
                    valid_h,
                    remaining_children: (cx * cy) as u8,
                    pixels: vec![0u8; valid_w * valid_h * bpp],
                }
            });

            let src_stride = dw * bpp;
            let dst_stride = entry.valid_w * bpp;
            for row in 0..dh {
                let s0 = row * src_stride;
                let d0 = (qy + row) * dst_stride + qx * bpp;
                entry.pixels[d0..d0 + src_stride]
                    .copy_from_slice(&self.downsample_buf[s0..s0 + src_stride]);
            }

            entry.remaining_children -= 1;
            if entry.remaining_children == 0 {
                parent.pending.remove(&(ptx, pty))
            } else {
                None
            }
        };

        if let Some(done) = parent_completed {
            self.ingest_tile(level_idx + 1, ptx, pty, done.valid_w, done.valid_h, &done.pixels)?;
        }

        Ok(())
    }
}

impl ImageWriter for CogWriter {
    fn write_tile(&mut self, tx: usize, ty: usize, w: usize, h: usize, data: &[u8]) -> Result<()> {
        let tw = self.options.tile_width;
        let th = self.options.tile_height;
        let lvl0 = &self.levels[0];
        let bpp = self.options.format.bytes_per_pixel();
        let (_, _, slot) = TiffLayout::Tiled {
            tile_width: tw,
            tile_height: th,
        }
        .validate_block(
            "COG",
            lvl0.width,
            lvl0.height,
            bpp,
            tx,
            ty,
            w,
            h,
            data.len(),
        )?;
        if lvl0.spooled[slot].is_some() {
            return Err(ComposatError::Writer(format!(
                "duplicate tile write at ({tx},{ty})"
            )));
        }
        self.ingest_tile(0, tx, ty, w, h, data)
    }

    fn finish(self: Box<Self>) -> Result<()> {
        (*self).finish_owned()
    }
}

fn build_gdal_ghost_header() -> Vec<u8> {
    let prefix = format!("GDAL_STRUCTURAL_METADATA_SIZE={:06} bytes\n", GDAL_GHOST_BODY.len());
    let mut out = Vec::with_capacity(prefix.len() + GDAL_GHOST_BODY.len());
    out.extend_from_slice(prefix.as_bytes());
    out.extend_from_slice(GDAL_GHOST_BODY);
    out
}

#[inline]
fn is_tile_array_tag(tag: u16) -> bool {
    tag == TAG_TILE_OFFSETS || tag == TAG_TILE_BYTE_COUNTS
}

struct PlannedIfd {
    entries: Vec<IfdEntry>,
    value_offsets: Vec<u64>,
}

struct CogLayoutPlan {
    ifd_offsets: Vec<u64>,
    ifds: Vec<PlannedIfd>,
    tile_offsets: Vec<Vec<u64>>,
    total_size: u64,
}

enum LayoutError {
    ExceedsClassicLimit,
    Other(ComposatError),
}

fn plan_cog_layout(
    levels: &[PyramidLevel],
    options: &CogOptions,
    metadata: &GeoTiffMetadata,
    ghost_len: u64,
    bigtiff: bool,
) -> std::result::Result<CogLayoutPlan, LayoutError> {
    let header_len = header_size(bigtiff);
    let inline_limit = inline_value_limit(bigtiff);
    let ifd_align = ifd_alignment(bigtiff);
    let layout = TiffLayout::Tiled {
        tile_width: options.tile_width,
        tile_height: options.tile_height,
    };

    let mut ifds = Vec::with_capacity(levels.len());
    for (i, lvl) in levels.iter().enumerate() {
        let tile_counts: Vec<u64> = lvl
            .spooled
            .iter()
            .map(|e| e.expect("verified complete").len)
            .collect();
        let placeholder_offsets = vec![0u64; tile_counts.len()];
        let entries = build_ifd_entries(&IfdParams {
            width: lvl.width,
            height: lvl.height,
            layout,
            compression: options.compression,
            format: options.format,
            block_offsets: &placeholder_offsets,
            block_counts: &tile_counts,
            bigtiff,
            new_subfile_type: if i == 0 { None } else { Some(1) },
            geotiff: if i == 0 { Some(metadata) } else { None },
        })
        .map_err(LayoutError::Other)?;
        let value_offsets = vec![0u64; entries.len()];
        ifds.push(PlannedIfd {
            entries,
            value_offsets,
        });
    }

    let mut pos = header_len + ghost_len;
    let mut ifd_offsets = Vec::with_capacity(levels.len());

    // Section 1: IFD tables + non-tile out-of-line tag values
    for ifd in &mut ifds {
        pos = align_up(pos, ifd_align);
        ifd_offsets.push(pos);
        pos += ifd_table_size(ifd.entries.len(), bigtiff);
        for (j, entry) in ifd.entries.iter().enumerate() {
            if !is_tile_array_tag(entry.tag) && entry.data.len() > inline_limit {
                pos = align_up(pos, 2);
                ifd.value_offsets[j] = pos;
                pos += entry.data.len() as u64;
            }
        }
    }

    // Section 2: TileOffsets / TileByteCounts out-of-line arrays
    for ifd in &mut ifds {
        for (j, entry) in ifd.entries.iter().enumerate() {
            if is_tile_array_tag(entry.tag) && entry.data.len() > inline_limit {
                pos = align_up(pos, ifd_align);
                ifd.value_offsets[j] = pos;
                pos += entry.data.len() as u64;
            }
        }
    }

    // Section 3: Tile payloads ordered coarsest overview -> finest overview -> main image
    let mut tile_offsets = vec![Vec::new(); levels.len()];
    for i in (0..levels.len()).rev() {
        let lvl = &levels[i];
        let mut offsets = Vec::with_capacity(lvl.spooled.len());
        for entry_opt in &lvl.spooled {
            let entry = entry_opt.expect("verified complete");
            pos = align_up(pos, 2);
            offsets.push(pos);
            pos += entry.len;
        }
        tile_offsets[i] = offsets;
    }

    if !bigtiff && pos > u32::MAX as u64 {
        return Err(LayoutError::ExceedsClassicLimit);
    }

    // Patch TileOffsets entry payloads with exact computed offsets.
    for (i, ifd) in ifds.iter_mut().enumerate() {
        let real_entry = IfdEntry::offsets_or_counts(TAG_TILE_OFFSETS, &tile_offsets[i], bigtiff)
            .map_err(LayoutError::Other)?;
        let slot = ifd
            .entries
            .iter_mut()
            .find(|e| e.tag == TAG_TILE_OFFSETS)
            .expect("TileOffsets tag always present");
        debug_assert_eq!(slot.data.len(), real_entry.data.len());
        *slot = real_entry;
    }

    Ok(CogLayoutPlan {
        ifd_offsets,
        ifds,
        tile_offsets,
        total_size: pos,
    })
}

/// Exact 2×2 box-filter downsampler handling odd edge pixels (2×1, 1×2, 1×1).
fn downsample_tile_2x2(
    src: &[u8],
    w: usize,
    h: usize,
    format: PixelFormat,
    dst: &mut Vec<u8>,
) -> (usize, usize) {
    let dw = w.div_ceil(2);
    let dh = h.div_ceil(2);
    let bpp = format.bytes_per_pixel();
    dst.resize(dw * dh * bpp, 0);

    match format {
        PixelFormat::Rgba8 => {
            for dy in 0..dh {
                let y0 = dy * 2;
                let y1 = (y0 + 1).min(h - 1);
                for dx in 0..dw {
                    let x0 = dx * 2;
                    let x1 = (x0 + 1).min(w - 1);
                    let mut sum_r = 0u32;
                    let mut sum_g = 0u32;
                    let mut sum_b = 0u32;
                    let mut sum_a = 0u32;
                    let mut n = 0u32;
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let off = (sy * w + sx) * 4;
                            let a = src[off + 3] as u32;
                            sum_r += src[off] as u32 * a;
                            sum_g += src[off + 1] as u32 * a;
                            sum_b += src[off + 2] as u32 * a;
                            sum_a += a;
                            n += 1;
                        }
                    }
                    let d_off = (dy * dw + dx) * 4;
                    if sum_a == 0 {
                        dst[d_off..d_off + 4].copy_from_slice(&[0, 0, 0, 0]);
                    } else {
                        dst[d_off] = ((sum_r + sum_a / 2) / sum_a) as u8;
                        dst[d_off + 1] = ((sum_g + sum_a / 2) / sum_a) as u8;
                        dst[d_off + 2] = ((sum_b + sum_a / 2) / sum_a) as u8;
                        dst[d_off + 3] = ((sum_a + n / 2) / n) as u8;
                    }
                }
            }
        }
        PixelFormat::Rgb8 { nodata } => {
            for dy in 0..dh {
                let y0 = dy * 2;
                let y1 = (y0 + 1).min(h - 1);
                for dx in 0..dw {
                    let x0 = dx * 2;
                    let x1 = (x0 + 1).min(w - 1);
                    let mut sum_r = 0u32;
                    let mut sum_g = 0u32;
                    let mut sum_b = 0u32;
                    let mut valid = 0u32;
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let off = (sy * w + sx) * 3;
                            let r = src[off];
                            let g = src[off + 1];
                            let b = src[off + 2];
                            if r == nodata && g == nodata && b == nodata {
                                continue;
                            }
                            sum_r += r as u32;
                            sum_g += g as u32;
                            sum_b += b as u32;
                            valid += 1;
                        }
                    }
                    let d_off = (dy * dw + dx) * 3;
                    if valid == 0 {
                        dst[d_off..d_off + 3].copy_from_slice(&[nodata, nodata, nodata]);
                    } else {
                        dst[d_off] = ((sum_r + valid / 2) / valid) as u8;
                        dst[d_off + 1] = ((sum_g + valid / 2) / valid) as u8;
                        dst[d_off + 2] = ((sum_b + valid / 2) / valid) as u8;
                    }
                }
            }
        }
        PixelFormat::Gray8 { nodata } => {
            for dy in 0..dh {
                let y0 = dy * 2;
                let y1 = (y0 + 1).min(h - 1);
                for dx in 0..dw {
                    let x0 = dx * 2;
                    let x1 = (x0 + 1).min(w - 1);
                    let mut sum = 0u32;
                    let mut valid = 0u32;
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let v = src[sy * w + sx];
                            if v == nodata {
                                continue;
                            }
                            sum += v as u32;
                            valid += 1;
                        }
                    }
                    dst[dy * dw + dx] = if valid == 0 {
                        nodata
                    } else {
                        ((sum + valid / 2) / valid) as u8
                    };
                }
            }
        }
        PixelFormat::Float32 => {
            for dy in 0..dh {
                let y0 = dy * 2;
                let y1 = (y0 + 1).min(h - 1);
                for dx in 0..dw {
                    let x0 = dx * 2;
                    let x1 = (x0 + 1).min(w - 1);
                    let mut sum = 0.0f64;
                    let mut valid = 0u32;
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let off = (sy * w + sx) * 4;
                            let v = f32::from_le_bytes([
                                src[off],
                                src[off + 1],
                                src[off + 2],
                                src[off + 3],
                            ]);
                            if v.is_finite() {
                                sum += v as f64;
                                valid += 1;
                            }
                        }
                    }
                    let out_v = if valid == 0 {
                        f32::NAN
                    } else {
                        (sum / valid as f64) as f32
                    };
                    let d_off = (dy * dw + dx) * 4;
                    dst[d_off..d_off + 4].copy_from_slice(&out_v.to_le_bytes());
                }
            }
        }
    }

    (dw, dh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsample_tile_2x2_reuses_buffer_and_matches_exact_values() {
        // Rgba8: odd 3x3 followed by full 4x4 (buffer grown for 4x4 then reused cleanly)
        let mut buf = Vec::new();
        let src_full: Vec<u8> = [
            // Row 0..2: (10,20,30,255), (20,40,60,255), (0,0,0,0), (100,100,100,255)
            10, 20, 30, 255, 20, 40, 60, 255, 0, 0, 0, 0, 100, 100, 100, 255,
            // Row 1
            30, 60, 90, 255, 40, 80, 120, 255, 0, 0, 0, 0, 0, 0, 0, 0,
            // Row 2
            10, 10, 10, 255, 10, 10, 10, 255, 0, 0, 0, 0, 0, 0, 0, 0,
            // Row 3
            10, 10, 10, 255, 10, 10, 10, 255, 0, 0, 0, 0, 0, 0, 0, 0,
        ]
        .to_vec();
        let (dw, dh) = downsample_tile_2x2(&src_full, 4, 4, PixelFormat::Rgba8, &mut buf);
        assert_eq!((dw, dh), (2, 2));
        assert_eq!(&buf[0..4], &[25, 50, 75, 255]);
        assert_eq!(&buf[4..8], &[100, 100, 100, 64]);
        assert_eq!(&buf[8..12], &[10, 10, 10, 255]);
        assert_eq!(&buf[12..16], &[0, 0, 0, 0]);

        let ptr = buf.as_ptr();
        let cap = buf.capacity();

        // Odd 3x3 tile shrinks len without reallocating
        let src_odd = vec![100u8; 3 * 3 * 4];
        let (dw, dh) = downsample_tile_2x2(&src_odd, 3, 3, PixelFormat::Rgba8, &mut buf);
        assert_eq!((dw, dh), (2, 2));
        assert_eq!(buf.as_ptr(), ptr);
        assert_eq!(buf.capacity(), cap);
        assert!(buf.iter().all(|&b| b == 100));

        // Rgb8 (with nodata = 0)
        let mut rgb_buf = Vec::new();
        let src_rgb = [
            0u8, 0, 0, 10, 20, 30,
            30, 40, 50, 0, 0, 0,
        ];
        let (dw, dh) = downsample_tile_2x2(&src_rgb, 2, 2, PixelFormat::Rgb8 { nodata: 0 }, &mut rgb_buf);
        assert_eq!((dw, dh), (1, 1));
        assert_eq!(rgb_buf, vec![20, 30, 40]);

        // Gray8 (with nodata = 255)
        let mut gray_buf = Vec::new();
        let src_gray = [255u8, 10, 20, 30];
        let (dw, dh) = downsample_tile_2x2(&src_gray, 2, 2, PixelFormat::Gray8 { nodata: 255 }, &mut gray_buf);
        assert_eq!((dw, dh), (1, 1));
        assert_eq!(gray_buf, vec![20]);

        // Float32 (ignores NaN)
        let mut f32_buf = Vec::new();
        let mut src_f32 = Vec::with_capacity(16);
        for v in [1.0f32, f32::NAN, 3.0, 5.0] {
            src_f32.extend_from_slice(&v.to_le_bytes());
        }
        let (dw, dh) = downsample_tile_2x2(&src_f32, 2, 2, PixelFormat::Float32, &mut f32_buf);
        assert_eq!((dw, dh), (1, 1));
        let got_f32 = f32::from_le_bytes(f32_buf[..4].try_into().unwrap());
        assert!((got_f32 - 3.0).abs() < 1e-6);
    }
}

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tiff_core::{ByteOrder, Tag};
use tiff_writer::encoder;

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::geo::AreaDefinition;
use crate::writer::atomic::AtomicFile;
use crate::writer::geokeys::{build_geotiff_metadata, GeoTiffMetadata};
use crate::writer::geotiff_encoder::{
    build_image_builder, compress_block_for_layout, format_supports_sparse_zero,
    is_sparse_zero_block, map_tiff_err, resolve_bigtiff, BigTiffMode, Compression, TiffLayout,
    BIGTIFF_AUTO_THRESHOLD_BYTES,
};
use crate::writer::{GeoTiffOptions, ImageWriter, PreparedTile, TileEncodeSpec};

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
/// COG in one sequential pass via `tiff-writer` with IFDs before image data and
/// coarsest-to-finest overview tile ordering.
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
    downsample_buf: Vec<u8>,
    pad_buf: Vec<u8>,
    f32_buf: Vec<f32>,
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
            metadata: build_geotiff_metadata(area)?,
            overview_dims,
            levels,
            spool: BufWriter::with_capacity(256 * 1024, spool_file),
            spool_pos: 0,
            bigtiff,
            bigtiff_flag: Arc::new(AtomicBool::new(bigtiff)),
            downsample_buf: Vec::new(),
            pad_buf: Vec::new(),
            f32_buf: Vec::new(),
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

        let layout = TiffLayout::Tiled {
            tile_width: self.options.tile_width,
            tile_height: self.options.tile_height,
        };
        let builders: Vec<_> = self
            .levels
            .iter()
            .enumerate()
            .map(|(i, lvl)| {
                build_image_builder(
                    lvl.width,
                    lvl.height,
                    layout,
                    self.options.compression,
                    self.options.format,
                    if i == 0 { None } else { Some(1) },
                    if i == 0 { Some(&self.metadata) } else { None },
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let total_tile_bytes: u64 = self
            .levels
            .iter()
            .flat_map(|lvl| lvl.spooled.iter())
            .map(|e| e.expect("verified complete above").len)
            .try_fold(0u64, |acc, len| {
                acc.checked_add(len).ok_or_else(|| {
                    ComposatError::Writer("COG total tile byte size overflow".to_string())
                })
            })?;

        let bo = ByteOrder::LittleEndian;
        let mut bigtiff = self.bigtiff;
        let level_tags: Vec<Vec<Tag>> = loop {
            let tags_vec: Vec<Vec<Tag>> = builders
                .iter()
                .map(|b| b.checked_build_tags(bigtiff).map_err(map_tiff_err))
                .collect::<Result<Vec<_>>>()?;
            if bigtiff {
                break tags_vec;
            }
            let mut est = encoder::header_len(false) + ghost_header.len() as u64;
            for (i, tags) in tags_vec.iter().enumerate() {
                if i > 0 && est % 2 != 0 {
                    est += 1;
                }
                est = est
                    .checked_add(encoder::estimate_ifd_size(bo, false, tags).map_err(map_tiff_err)?)
                    .unwrap_or(u64::MAX);
            }
            est = est.checked_add(total_tile_bytes).unwrap_or(u64::MAX);
            if est <= u32::MAX as u64 {
                break tags_vec;
            }
            if self.options.bigtiff == BigTiffMode::Never {
                return Err(ComposatError::Writer(
                    "COG file exceeds Classic TIFF 4 GB limit; enable BigTIFF".to_string(),
                ));
            }
            bigtiff = true;
        };

        self.bigtiff_flag.store(bigtiff, Ordering::Relaxed);

        let mut out = AtomicFile::create(&self.path)?;

        // 1. TIFF / BigTIFF header (first IFD offset patched below).
        encoder::write_header(&mut out, bo, bigtiff).map_err(map_tiff_err)?;

        // 2. Optional GDAL ghost header.
        if !ghost_header.is_empty() {
            out.write_all(&ghost_header)?;
        }

        // 3. All IFDs immediately after header (+ ghost header) with no padding before IFD 0.
        let mut ifd_results = Vec::with_capacity(self.levels.len());
        for (i, (builder, tags)) in builders.iter().zip(level_tags.iter()).enumerate() {
            if i > 0 {
                let pos = out.stream_position()?;
                if pos % 2 != 0 {
                    out.write_all(&[0u8])?;
                }
            }
            let (offsets_tag_code, byte_counts_tag_code) = builder.offset_tag_codes();
            let res = encoder::write_ifd(
                &mut out,
                bo,
                bigtiff,
                tags,
                offsets_tag_code,
                byte_counts_tag_code,
                self.levels[i].spooled.len(),
            )
            .map_err(map_tiff_err)?;
            ifd_results.push(res);
        }

        // 4. Tile payloads ordered coarsest overview -> finest overview -> main image.
        let mut tile_offsets: Vec<Vec<u64>> = vec![Vec::new(); self.levels.len()];
        let mut tile_counts: Vec<Vec<u64>> = vec![Vec::new(); self.levels.len()];
        let mut copy_buf = Vec::new();
        for i in (0..self.levels.len()).rev() {
            let lvl = &self.levels[i];
            let mut offsets = Vec::with_capacity(lvl.spooled.len());
            let mut counts = Vec::with_capacity(lvl.spooled.len());
            for entry_opt in &lvl.spooled {
                let entry = entry_opt.expect("verified complete above");
                if entry.len == 0 {
                    offsets.push(0);
                    counts.push(0);
                    continue;
                }
                let off = out.stream_position()?;
                let len = entry.len as usize;
                copy_buf.resize(len, 0);
                spool_file.seek(SeekFrom::Start(entry.offset))?;
                spool_file.read_exact(&mut copy_buf[..len])?;
                out.write_all(&copy_buf[..len])?;
                offsets.push(off);
                counts.push(entry.len);
            }
            tile_offsets[i] = offsets;
            tile_counts[i] = counts;
        }

        // 5. Patch header first-IFD pointer, IFD chain, and tile offset/byte-count arrays.
        encoder::patch_first_ifd(&mut out, 0, bo, bigtiff, ifd_results[0].ifd_offset)
            .map_err(map_tiff_err)?;
        for i in 0..ifd_results.len() {
            if i + 1 < ifd_results.len() {
                encoder::patch_next_ifd(
                    &mut out,
                    bo,
                    bigtiff,
                    ifd_results[i].next_ifd_pointer_offset,
                    ifd_results[i + 1].ifd_offset,
                )
                .map_err(map_tiff_err)?;
            }
            let (offsets_tag_code, byte_counts_tag_code) = builders[i].offset_tag_codes();
            let off_pos = ifd_results[i]
                .offsets_tag_data_offset
                .or_else(|| {
                    encoder::find_tag_value_offset(
                        ifd_results[i].ifd_offset,
                        bigtiff,
                        &level_tags[i],
                        offsets_tag_code,
                    )
                })
                .ok_or_else(|| {
                    ComposatError::Writer(format!("missing TileOffsets tag in COG IFD {i}"))
                })?;
            encoder::patch_block_offsets(&mut out, bo, bigtiff, off_pos, &tile_offsets[i])
                .map_err(map_tiff_err)?;

            let cnt_pos = ifd_results[i]
                .byte_counts_tag_data_offset
                .or_else(|| {
                    encoder::find_tag_value_offset(
                        ifd_results[i].ifd_offset,
                        bigtiff,
                        &level_tags[i],
                        byte_counts_tag_code,
                    )
                })
                .ok_or_else(|| {
                    ComposatError::Writer(format!("missing TileByteCounts tag in COG IFD {i}"))
                })?;
            encoder::patch_block_byte_counts(&mut out, bo, bigtiff, cnt_pos, &tile_counts[i])
                .map_err(map_tiff_err)?;
        }

        out.persist()?;
        Ok(())
    }

    fn accumulate_parent_tile(
        &mut self,
        level_idx: usize,
        tx: usize,
        ty: usize,
        child_ds: Option<(usize, usize, &[u8])>,
    ) -> Result<()> {
        if level_idx + 1 >= self.levels.len() {
            return Ok(());
        }

        let tw = self.options.tile_width;
        let th = self.options.tile_height;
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
                    pixels: Vec::new(),
                }
            });

            if let Some((dw, dh, ds_bytes)) = child_ds {
                if entry.pixels.is_empty() {
                    entry.pixels.resize(entry.valid_w * entry.valid_h * bpp, 0);
                }
                let src_stride = dw * bpp;
                let dst_stride = entry.valid_w * bpp;
                for row in 0..dh {
                    let s0 = row * src_stride;
                    let d0 = (qy + row) * dst_stride + qx * bpp;
                    entry.pixels[d0..d0 + src_stride]
                        .copy_from_slice(&ds_bytes[s0..s0 + src_stride]);
                }
            }

            entry.remaining_children -= 1;
            if entry.remaining_children == 0 {
                parent.pending.remove(&(ptx, pty))
            } else {
                None
            }
        };

        if let Some(done) = parent_completed {
            if done.pixels.is_empty() {
                let parent_slot = pty * self.levels[level_idx + 1].tiles_x + ptx;
                self.levels[level_idx + 1].spooled[parent_slot] =
                    Some(SpoolEntry { offset: 0, len: 0 });
                self.accumulate_parent_tile(level_idx + 1, ptx, pty, None)?;
            } else {
                self.ingest_tile(level_idx + 1, ptx, pty, done.valid_w, done.valid_h, &done.pixels)?;
            }
        }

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
        let tile_slot = ty * self.levels[level_idx].tiles_x + tx;
        if is_sparse_zero_block(self.options.format, data) {
            self.levels[level_idx].spooled[tile_slot] = Some(SpoolEntry { offset: 0, len: 0 });
            return self.accumulate_parent_tile(level_idx, tx, ty, None);
        }

        let payload = compress_block_for_layout(
            data,
            w,
            h,
            TiffLayout::Tiled {
                tile_width: tw,
                tile_height: th,
            },
            self.options.compression,
            self.options.format,
            tile_slot,
            &mut self.pad_buf,
            &mut self.f32_buf,
        )?;
        let offset = self.spool_pos;
        let len = payload.len() as u64;
        self.spool.write_all(&payload)?;
        self.spool_pos += len;

        self.levels[level_idx].spooled[tile_slot] = Some(SpoolEntry { offset, len });

        if level_idx + 1 >= self.levels.len() {
            return Ok(());
        }

        let mut ds_buf = std::mem::take(&mut self.downsample_buf);
        let (dw, dh) = downsample_tile_2x2(data, w, h, self.options.format, &mut ds_buf);
        let res = self.accumulate_parent_tile(level_idx, tx, ty, Some((dw, dh, &ds_buf)));
        self.downsample_buf = ds_buf;
        res
    }

    fn validate_lvl0_slot(
        &self,
        tx: usize,
        ty: usize,
        w: usize,
        h: usize,
        data_len: Option<usize>,
    ) -> Result<usize> {
        let layout = TiffLayout::Tiled {
            tile_width: self.options.tile_width,
            tile_height: self.options.tile_height,
        };
        let lvl0 = &self.levels[0];
        let (_, _, slot) = match data_len {
            Some(len) => layout.validate_block(
                "COG",
                lvl0.width,
                lvl0.height,
                self.options.format.bytes_per_pixel(),
                tx,
                ty,
                w,
                h,
                len,
            )?,
            None => layout.validate_block_dims("COG", lvl0.width, lvl0.height, tx, ty, w, h)?,
        };
        if lvl0.spooled[slot].is_some() {
            return Err(ComposatError::Writer(format!(
                "duplicate tile write at ({tx},{ty})"
            )));
        }
        Ok(slot)
    }
}

impl ImageWriter for CogWriter {
    fn tile_encode_spec(&self) -> Option<TileEncodeSpec> {
        Some(TileEncodeSpec {
            layout: TiffLayout::Tiled {
                tile_width: self.options.tile_width,
                tile_height: self.options.tile_height,
            },
            compression: self.options.compression,
            format: self.options.format,
            sparse_zero_tiles: format_supports_sparse_zero(self.options.format),
            downsample_2x2: self.levels.len() > 1,
        })
    }

    fn write_tile(&mut self, tx: usize, ty: usize, w: usize, h: usize, data: &[u8]) -> Result<()> {
        let _ = self.validate_lvl0_slot(tx, ty, w, h, Some(data.len()))?;
        self.ingest_tile(0, tx, ty, w, h, data)
    }

    fn write_prepared_tile(
        &mut self,
        tx: usize,
        ty: usize,
        w: usize,
        h: usize,
        tile: &PreparedTile,
    ) -> Result<()> {
        if let PreparedTile::Raw(bytes) = tile {
            return self.write_tile(tx, ty, w, h, bytes);
        }
        let slot = self.validate_lvl0_slot(tx, ty, w, h, None)?;

        match tile {
            PreparedTile::Raw(_) => unreachable!(),
            PreparedTile::Sparse => {
                self.levels[0].spooled[slot] = Some(SpoolEntry { offset: 0, len: 0 });
                self.accumulate_parent_tile(0, tx, ty, None)
            }
            PreparedTile::Compressed {
                payload,
                downsampled,
            } => {
                let offset = self.spool_pos;
                let len = payload.len() as u64;
                self.spool.write_all(payload)?;
                self.spool_pos += len;
                self.levels[0].spooled[slot] = Some(SpoolEntry { offset, len });

                if self.levels.len() > 1 {
                    let bpp = self.options.format.bytes_per_pixel();
                    let Some((dw, dh, ds_bytes)) = downsampled else {
                        return Err(ComposatError::Writer(format!(
                            "missing downsampled overview buffer for COG tile ({tx},{ty})"
                        )));
                    };
                    if *dw != w.div_ceil(2)
                        || *dh != h.div_ceil(2)
                        || ds_bytes.len() != (*dw) * (*dh) * bpp
                    {
                        return Err(ComposatError::Writer(format!(
                            "invalid downsampled overview buffer for COG tile ({tx},{ty})"
                        )));
                    }
                    self.accumulate_parent_tile(0, tx, ty, Some((*dw, *dh, ds_bytes.as_slice())))?;
                }
                Ok(())
            }
        }
    }

    fn finish(self: Box<Self>) -> Result<()> {
        (*self).finish_owned()
    }
}

fn build_gdal_ghost_header() -> Vec<u8> {
    let prefix = format!(
        "GDAL_STRUCTURAL_METADATA_SIZE={:06} bytes\n",
        GDAL_GHOST_BODY.len()
    );
    let mut out = Vec::with_capacity(prefix.len() + GDAL_GHOST_BODY.len());
    out.extend_from_slice(prefix.as_bytes());
    out.extend_from_slice(GDAL_GHOST_BODY);
    out
}

#[inline]
fn for_each_2x2_cell(w: usize, h: usize, dw: usize, dh: usize, mut f: impl FnMut(usize, usize, usize, usize, usize)) {
    for dy in 0..dh {
        let y0 = dy * 2;
        let y1 = (y0 + 1).min(h - 1);
        for dx in 0..dw {
            let x0 = dx * 2;
            let x1 = (x0 + 1).min(w - 1);
            f(dy * dw + dx, x0, x1, y0, y1);
        }
    }
}

/// Exact 2×2 box-filter downsampler handling odd edge pixels (2×1, 1×2, 1×1).
pub(crate) fn downsample_tile_2x2(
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
            for_each_2x2_cell(w, h, dw, dh, |di, x0, x1, y0, y1| {
                let (mut sum_r, mut sum_g, mut sum_b, mut sum_a, mut n) = (0u32, 0u32, 0u32, 0u32, 0u32);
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
                let d_off = di * 4;
                if sum_a == 0 {
                    dst[d_off..d_off + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    dst[d_off] = ((sum_r + sum_a / 2) / sum_a) as u8;
                    dst[d_off + 1] = ((sum_g + sum_a / 2) / sum_a) as u8;
                    dst[d_off + 2] = ((sum_b + sum_a / 2) / sum_a) as u8;
                    dst[d_off + 3] = ((sum_a + n / 2) / n) as u8;
                }
            });
        }
        PixelFormat::Rgb8 { nodata } => {
            for_each_2x2_cell(w, h, dw, dh, |di, x0, x1, y0, y1| {
                let (mut sum_r, mut sum_g, mut sum_b, mut valid) = (0u32, 0u32, 0u32, 0u32);
                for sy in y0..=y1 {
                    for sx in x0..=x1 {
                        let off = (sy * w + sx) * 3;
                        let (r, g, b) = (src[off], src[off + 1], src[off + 2]);
                        if r == nodata && g == nodata && b == nodata { continue; }
                        sum_r += r as u32;
                        sum_g += g as u32;
                        sum_b += b as u32;
                        valid += 1;
                    }
                }
                let d_off = di * 3;
                if valid == 0 {
                    dst[d_off..d_off + 3].copy_from_slice(&[nodata, nodata, nodata]);
                } else {
                    dst[d_off] = ((sum_r + valid / 2) / valid) as u8;
                    dst[d_off + 1] = ((sum_g + valid / 2) / valid) as u8;
                    dst[d_off + 2] = ((sum_b + valid / 2) / valid) as u8;
                }
            });
        }
        PixelFormat::Gray8 { nodata } => {
            for_each_2x2_cell(w, h, dw, dh, |di, x0, x1, y0, y1| {
                let (mut sum, mut valid) = (0u32, 0u32);
                for sy in y0..=y1 {
                    for sx in x0..=x1 {
                        let v = src[sy * w + sx];
                        if v == nodata { continue; }
                        sum += v as u32;
                        valid += 1;
                    }
                }
                dst[di] = if valid == 0 { nodata } else { ((sum + valid / 2) / valid) as u8 };
            });
        }
        PixelFormat::Float32 => {
            for_each_2x2_cell(w, h, dw, dh, |di, x0, x1, y0, y1| {
                let (mut sum, mut valid) = (0.0f64, 0u32);
                for sy in y0..=y1 {
                    for sx in x0..=x1 {
                        let off = (sy * w + sx) * 4;
                        let v = f32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                        if v.is_finite() { sum += v as f64; valid += 1; }
                    }
                }
                let out_v = if valid == 0 { f32::NAN } else { (sum / valid as f64) as f32 };
                let d_off = di * 4;
                dst[d_off..d_off + 4].copy_from_slice(&out_v.to_le_bytes());
            });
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

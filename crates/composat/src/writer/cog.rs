use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::geo::AreaDefinition;
use crate::writer::geokeys::{
    build_geotiff_metadata, GeoTiffMetadata, TAG_GDAL_NODATA, TAG_GEO_ASCII_PARAMS,
    TAG_GEO_DOUBLE_PARAMS, TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};
use crate::writer::geotiff_encoder::{
    encode_tiled_block, BigTiffMode, Compression, IfdEntry, TiffLayout,
    BIGTIFF_AUTO_THRESHOLD_BYTES,
};
use crate::writer::{GeoTiffOptions, ImageWriter};

const TAG_NEW_SUBFILE_TYPE: u16 = 254;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_BYTE_COUNTS: u16 = 325;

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

        let spool_file = if let Some(dir) = spool_dir {
            std::fs::create_dir_all(dir)?;
            tempfile::tempfile_in(dir)?
        } else {
            tempfile::tempfile()?
        };

        let bpp = options.format.bytes_per_pixel() as u64;
        let est_uncompressed = (width as u64)
            .saturating_mul(height as u64)
            .saturating_mul(bpp);
        let bigtiff = match options.bigtiff {
            BigTiffMode::Always => true,
            BigTiffMode::Never => false,
            BigTiffMode::Auto => est_uncompressed >= options.bigtiff_threshold_bytes,
        };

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

        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(&self.path)?;
        let mut out = BufWriter::with_capacity(256 * 1024, file);
        let mut write_pos = 0u64;

        // 1. TIFF / BigTIFF header
        if bigtiff {
            out.write_all(b"II")?;
            out.write_all(&43u16.to_le_bytes())?;
            out.write_all(&8u16.to_le_bytes())?;
            out.write_all(&0u16.to_le_bytes())?;
            out.write_all(&plan.ifd_offsets[0].to_le_bytes())?;
            write_pos += 16;
        } else {
            out.write_all(b"II")?;
            out.write_all(&42u16.to_le_bytes())?;
            out.write_all(&(plan.ifd_offsets[0] as u32).to_le_bytes())?;
            write_pos += 8;
        }

        // 2. Optional GDAL ghost header
        if !ghost_header.is_empty() {
            out.write_all(&ghost_header)?;
            write_pos += ghost_header.len() as u64;
        }

        let inline_limit = if bigtiff { 8usize } else { 4usize };
        let ifd_align = if bigtiff { 8u64 } else { 4u64 };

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

        out.flush()?;
        debug_assert_eq!(write_pos, plan.total_size);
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
            self.options.compression,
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

        let (dw, dh, downsampled) = downsample_tile_2x2(data, w, h, self.options.format);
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
                    .copy_from_slice(&downsampled[s0..s0 + src_stride]);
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
        if tx >= lvl0.tiles_x || ty >= lvl0.tiles_y {
            return Err(ComposatError::Writer(format!(
                "tile index ({tx},{ty}) out of bounds ({}x{})",
                lvl0.tiles_x, lvl0.tiles_y
            )));
        }
        let expected_w = (lvl0.width - tx * tw).min(tw);
        let expected_h = (lvl0.height - ty * th).min(th);
        if w != expected_w || h != expected_h {
            return Err(ComposatError::Writer(format!(
                "tile ({tx},{ty}) size {w}x{h} != expected {expected_w}x{expected_h}"
            )));
        }
        let bpp = self.options.format.bytes_per_pixel();
        let expected_len = w * h * bpp;
        if data.len() != expected_len {
            return Err(ComposatError::Writer(format!(
                "tile byte length {} != {w}x{h}x{bpp} ({expected_len})",
                data.len()
            )));
        }
        let slot = ty * lvl0.tiles_x + tx;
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

#[inline]
fn align_up(pos: u64, align: u64) -> u64 {
    let rem = pos % align;
    if rem == 0 {
        pos
    } else {
        pos + (align - rem)
    }
}

fn write_padding_to<W: Write>(out: &mut W, write_pos: &mut u64, align: u64) -> Result<()> {
    let target = align_up(*write_pos, align);
    if target > *write_pos {
        let pad = (target - *write_pos) as usize;
        let zeros = [0u8; 8];
        out.write_all(&zeros[..pad])?;
        *write_pos = target;
    }
    Ok(())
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

fn build_ifd_entries(
    level: &PyramidLevel,
    is_main: bool,
    options: &CogOptions,
    metadata: &GeoTiffMetadata,
    tile_offsets: &[u64],
    tile_counts: &[u64],
    bigtiff: bool,
) -> Result<Vec<IfdEntry>> {
    let spp = options.format.samples_per_pixel() as u16;
    let bits = vec![options.format.bits_per_sample(); spp as usize];
    let sample_fmt = if matches!(options.format, PixelFormat::Float32) {
        3u16
    } else {
        1u16
    };
    let sample_formats = vec![sample_fmt; spp as usize];
    let photometric = if options.format.is_single_band() {
        1u16 // MinIsBlack
    } else {
        2u16 // RGB
    };

    let mut entries = Vec::with_capacity(if is_main { 24 } else { 16 });
    if !is_main {
        entries.push(IfdEntry::long(TAG_NEW_SUBFILE_TYPE, 1)); // Reduced-resolution image
    }
    entries.push(IfdEntry::long(256, level.width as u32));
    entries.push(IfdEntry::long(257, level.height as u32));
    entries.push(IfdEntry::shorts(258, &bits));
    entries.push(IfdEntry::short(259, options.compression.tiff_tag_value()));
    entries.push(IfdEntry::short(262, photometric));
    entries.push(IfdEntry::short(277, spp));
    entries.push(IfdEntry::short(284, 1)); // Chunky
    entries.push(IfdEntry::short(
        317,
        options.compression.predictor_tag_value_for(options.format),
    ));
    entries.push(IfdEntry::long(322, options.tile_width as u32));
    entries.push(IfdEntry::long(323, options.tile_height as u32));
    entries.push(IfdEntry::offsets_or_counts(
        TAG_TILE_OFFSETS,
        tile_offsets,
        bigtiff,
    )?);
    entries.push(IfdEntry::offsets_or_counts(
        TAG_TILE_BYTE_COUNTS,
        tile_counts,
        bigtiff,
    )?);
    if matches!(options.format, PixelFormat::Rgba8) {
        entries.push(IfdEntry::short(338, 2)); // EXTRASAMPLE_UNASSALPHA
    }
    entries.push(IfdEntry::shorts(339, &sample_formats));

    if is_main {
        entries.push(IfdEntry::doubles(
            TAG_MODEL_PIXEL_SCALE,
            &metadata.pixel_scale,
        ));
        entries.push(IfdEntry::doubles(TAG_MODEL_TIEPOINT, &metadata.tiepoint));
        entries.push(IfdEntry::shorts(
            TAG_GEO_KEY_DIRECTORY,
            &metadata.geo_key_directory,
        ));
        if !metadata.geo_double_params.is_empty() {
            entries.push(IfdEntry::doubles(
                TAG_GEO_DOUBLE_PARAMS,
                &metadata.geo_double_params,
            ));
        }
        if let Some(ref ascii) = metadata.geo_ascii_params {
            entries.push(IfdEntry::ascii(TAG_GEO_ASCII_PARAMS, ascii.clone()));
        }
        match options.format {
            PixelFormat::Rgb8 { nodata } | PixelFormat::Gray8 { nodata } => {
                let mut s = nodata.to_string().into_bytes();
                s.push(0);
                entries.push(IfdEntry::ascii(TAG_GDAL_NODATA, s));
            }
            PixelFormat::Float32 => {
                entries.push(IfdEntry::ascii(TAG_GDAL_NODATA, b"nan\0".to_vec()));
            }
            PixelFormat::Rgba8 => {}
        }
    }

    entries.sort_by_key(|e| e.tag);
    Ok(entries)
}

fn plan_cog_layout(
    levels: &[PyramidLevel],
    options: &CogOptions,
    metadata: &GeoTiffMetadata,
    ghost_len: u64,
    bigtiff: bool,
) -> std::result::Result<CogLayoutPlan, LayoutError> {
    let header_len = if bigtiff { 16u64 } else { 8u64 };
    let inline_limit = if bigtiff { 8usize } else { 4usize };
    let ifd_align = if bigtiff { 8u64 } else { 4u64 };

    let mut ifds = Vec::with_capacity(levels.len());
    for (i, lvl) in levels.iter().enumerate() {
        let tile_counts: Vec<u64> = lvl
            .spooled
            .iter()
            .map(|e| e.expect("verified complete").len)
            .collect();
        let placeholder_offsets = vec![0u64; tile_counts.len()];
        let entries = build_ifd_entries(
            lvl,
            i == 0,
            options,
            metadata,
            &placeholder_offsets,
            &tile_counts,
            bigtiff,
        )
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
        let table_size = if bigtiff {
            8 + 20 * (ifd.entries.len() as u64) + 8
        } else {
            2 + 12 * (ifd.entries.len() as u64) + 4
        };
        pos += table_size;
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

fn write_ifd_table<W: Write>(
    out: &mut W,
    write_pos: &mut u64,
    entries: &[IfdEntry],
    value_offsets: &[u64],
    next_ifd: u64,
    bigtiff: bool,
) -> Result<()> {
    if bigtiff {
        out.write_all(&(entries.len() as u64).to_le_bytes())?;
        *write_pos += 8;
        for (entry, &val_off) in entries.iter().zip(value_offsets.iter()) {
            out.write_all(&entry.tag.to_le_bytes())?;
            out.write_all(&entry.field_type.to_le_bytes())?;
            out.write_all(&entry.count.to_le_bytes())?;
            if entry.data.len() <= 8 {
                let mut inline = [0u8; 8];
                inline[..entry.data.len()].copy_from_slice(&entry.data);
                out.write_all(&inline)?;
            } else {
                out.write_all(&val_off.to_le_bytes())?;
            }
            *write_pos += 20;
        }
        out.write_all(&next_ifd.to_le_bytes())?;
        *write_pos += 8;
    } else {
        out.write_all(&(entries.len() as u16).to_le_bytes())?;
        *write_pos += 2;
        for (entry, &val_off) in entries.iter().zip(value_offsets.iter()) {
            let count_u32 = u32::try_from(entry.count).map_err(|_| {
                ComposatError::Writer(format!("tag {} count exceeds u32", entry.tag))
            })?;
            out.write_all(&entry.tag.to_le_bytes())?;
            out.write_all(&entry.field_type.to_le_bytes())?;
            out.write_all(&count_u32.to_le_bytes())?;
            if entry.data.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..entry.data.len()].copy_from_slice(&entry.data);
                out.write_all(&inline)?;
            } else {
                out.write_all(&(val_off as u32).to_le_bytes())?;
            }
            *write_pos += 12;
        }
        out.write_all(&(next_ifd as u32).to_le_bytes())?;
        *write_pos += 4;
    }
    Ok(())
}

/// Exact 2×2 box-filter downsampler handling odd edge pixels (2×1, 1×2, 1×1).
fn downsample_tile_2x2(src: &[u8], w: usize, h: usize, format: PixelFormat) -> (usize, usize, Vec<u8>) {
    let dw = w.div_ceil(2);
    let dh = h.div_ceil(2);
    let bpp = format.bytes_per_pixel();
    let mut dst = vec![0u8; dw * dh * bpp];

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

    (dw, dh, dst)
}

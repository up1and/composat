use std::path::Path;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tiff_core::{
    ByteOrder, Compression as TiffCompression, ExtraSample, PhotometricInterpretation, Predictor,
    SampleFormat, Tag, TagValue,
};
use tiff_writer::compress::{compress_block, BlockEncodingOptions};
use tiff_writer::{Error as TiffError, ImageBuilder, ImageHandle, TiffVariant, TiffWriter, WriteOptions};

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::writer::atomic::AtomicFile;
use crate::writer::geokeys::{
    GeoTiffMetadata, TAG_GDAL_NODATA, TAG_GEO_ASCII_PARAMS, TAG_GEO_DOUBLE_PARAMS,
    TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};

/// Default file-size threshold (~3.5 GB) above which `BigTiffMode::Auto` switches to BigTIFF.
///
/// For images below this threshold, `GeoTiffWriter` uses `TiffVariant::Auto`, selecting Classic
/// vs BigTIFF from the exact finalized file layout. For images at or above this threshold, it
/// selects BigTIFF upfront so `is_bigtiff()` reflects the choice immediately.
pub const BIGTIFF_AUTO_THRESHOLD_BYTES: u64 = 3_500_000_000;

/// Compression codec for GeoTIFF strips/tiles (all 100% pure Rust).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Compression {
    None,
    #[default]
    Deflate,
    Lzw,
    Zstd,
}

impl Compression {
    #[inline]
    pub const fn tiff_tag_value(self) -> u16 {
        match self {
            Self::None => 1,
            Self::Lzw => 5,
            Self::Deflate => 8,
            Self::Zstd => 50_000,
        }
    }

    #[inline]
    pub const fn predictor_tag_value(self) -> u16 {
        match self {
            Self::None => 1,
            Self::Deflate | Self::Lzw | Self::Zstd => 2,
        }
    }

    #[inline]
    pub const fn predictor_tag_value_for(self, format: PixelFormat) -> u16 {
        match self {
            Self::None => 1,
            Self::Deflate | Self::Lzw | Self::Zstd => match format {
                PixelFormat::Float32 => 3,
                _ => 2,
            },
        }
    }
}

impl FromStr for Compression {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "none" => Ok(Self::None),
            "deflate" => Ok(Self::Deflate),
            "lzw" => Ok(Self::Lzw),
            "zstd" => Ok(Self::Zstd),
            other => Err(format!(
                "unsupported compression '{other}' (expected none, deflate, lzw, or zstd)"
            )),
        }
    }
}

/// Physical block layout of the output GeoTIFF.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TiffLayout {
    Tiled { tile_width: usize, tile_height: usize },
    Stripped { rows_per_strip: usize },
}

impl TiffLayout {
    pub const DEFAULT_BLOCK_SIZE: usize = 512;

    pub fn tiled(tile_size: usize) -> std::result::Result<Self, String> {
        if tile_size == 0 {
            return Err("tile_size must be > 0".to_string());
        }
        Ok(Self::Tiled {
            tile_width: tile_size,
            tile_height: tile_size,
        })
    }

    pub fn stripped(rows_per_strip: usize) -> std::result::Result<Self, String> {
        if rows_per_strip == 0 {
            return Err("stripped_rows must be > 0".to_string());
        }
        Ok(Self::Stripped { rows_per_strip })
    }

    pub fn from_options(
        tile_size: usize,
        stripped_rows: Option<usize>,
    ) -> std::result::Result<Self, String> {
        match stripped_rows {
            Some(rows) => Self::stripped(rows),
            None => Self::tiled(tile_size),
        }
    }

    pub fn with_block_size(self, block_size: usize) -> std::result::Result<Self, String> {
        match self {
            Self::Tiled { .. } => Self::tiled(block_size),
            Self::Stripped { .. } => Self::stripped(block_size),
        }
    }

    #[inline]
    pub const fn is_tiled(self) -> bool {
        matches!(self, Self::Tiled { .. })
    }

    #[inline]
    pub const fn is_stripped(self) -> bool {
        matches!(self, Self::Stripped { .. })
    }

    pub(crate) fn block_count(self, label: &str, width: usize, height: usize) -> Result<usize> {
        match self {
            Self::Tiled {
                tile_width,
                tile_height,
            } => {
                if tile_width == 0 || tile_height == 0 {
                    return Err(ComposatError::Writer(format!(
                        "{label} tile dimensions must be > 0"
                    )));
                }
                width
                    .div_ceil(tile_width)
                    .checked_mul(height.div_ceil(tile_height))
                    .ok_or_else(|| {
                        ComposatError::Writer(format!("{label} tile count overflow"))
                    })
            }
            Self::Stripped { rows_per_strip } => {
                if rows_per_strip == 0 {
                    return Err(ComposatError::Writer(format!(
                        "{label} rows_per_strip must be > 0"
                    )));
                }
                Ok(height.div_ceil(rows_per_strip))
            }
        }
    }

    /// Validate tile/strip index and expected dimensions.
    /// Returns `(x0, y0, block_index)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_block_dims(
        self,
        label: &str,
        width: usize,
        height: usize,
        tx: usize,
        ty: usize,
        w: usize,
        h: usize,
    ) -> Result<(usize, usize, usize)> {
        let (x0, y0, expected_w, expected_h, block_idx) = match self {
            Self::Tiled {
                tile_width,
                tile_height,
            } => {
                let tiles_x = width.div_ceil(tile_width);
                let tiles_y = height.div_ceil(tile_height);
                if tx >= tiles_x || ty >= tiles_y {
                    return Err(ComposatError::Writer(format!(
                        "{label} tile index ({tx},{ty}) out of bounds ({tiles_x}x{tiles_y})"
                    )));
                }
                let x0 = tx * tile_width;
                let y0 = ty * tile_height;
                let expected_w = (width - x0).min(tile_width);
                let expected_h = (height - y0).min(tile_height);
                (x0, y0, expected_w, expected_h, ty * tiles_x + tx)
            }
            Self::Stripped { rows_per_strip } => {
                let strips = height.div_ceil(rows_per_strip);
                if tx != 0 || ty >= strips {
                    return Err(ComposatError::Writer(format!(
                        "{label} strip index ({tx},{ty}) invalid for {strips} strips"
                    )));
                }
                let y0 = ty * rows_per_strip;
                let expected_h = (height - y0).min(rows_per_strip);
                (0, y0, width, expected_h, ty)
            }
        };

        if w != expected_w || h != expected_h {
            return Err(ComposatError::Writer(format!(
                "{label} block ({tx},{ty}) dimensions {w}x{h} != expected {expected_w}x{expected_h}"
            )));
        }

        Ok((x0, y0, block_idx))
    }

    /// Validate tile/strip index, expected dimensions, and byte length.
    /// Returns `(x0, y0, block_index)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_block(
        self,
        label: &str,
        width: usize,
        height: usize,
        bytes_per_pixel: usize,
        tx: usize,
        ty: usize,
        w: usize,
        h: usize,
        data_len: usize,
    ) -> Result<(usize, usize, usize)> {
        let (x0, y0, block_idx) = self.validate_block_dims(label, width, height, tx, ty, w, h)?;

        let expected_len = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(bytes_per_pixel))
            .ok_or_else(|| {
                ComposatError::Writer(format!("{label} block byte size overflow"))
            })?;
        if data_len != expected_len {
            return Err(ComposatError::Writer(format!(
                "{label} block ({tx},{ty}) byte length {data_len} != expected {expected_len}"
            )));
        }

        Ok((x0, y0, block_idx))
    }
}

impl Default for TiffLayout {
    fn default() -> Self {
        Self::Tiled {
            tile_width: Self::DEFAULT_BLOCK_SIZE,
            tile_height: Self::DEFAULT_BLOCK_SIZE,
        }
    }
}

impl FromStr for TiffLayout {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "tiled" => Ok(Self::Tiled {
                tile_width: Self::DEFAULT_BLOCK_SIZE,
                tile_height: Self::DEFAULT_BLOCK_SIZE,
            }),
            "stripped" => Ok(Self::Stripped {
                rows_per_strip: Self::DEFAULT_BLOCK_SIZE,
            }),
            other => Err(format!(
                "unsupported layout '{other}' (expected tiled or stripped)"
            )),
        }
    }
}

/// Policy for Classic TIFF (32-bit offsets) vs BigTIFF (64-bit offsets).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BigTiffMode {
    #[default]
    Auto,
    Never,
    Always,
}

impl FromStr for BigTiffMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "auto" => Ok(Self::Auto),
            "never" => Ok(Self::Never),
            "always" => Ok(Self::Always),
            other => Err(format!(
                "unsupported bigtiff mode '{other}' (expected auto, never, or always)"
            )),
        }
    }
}

pub(crate) fn resolve_bigtiff(
    width: usize,
    height: usize,
    format: PixelFormat,
    mode: BigTiffMode,
    threshold_bytes: u64,
) -> bool {
    let bpp = format.bytes_per_pixel() as u64;
    let est_uncompressed = (width as u64)
        .saturating_mul(height as u64)
        .saturating_mul(bpp);
    match mode {
        BigTiffMode::Always => true,
        BigTiffMode::Never => false,
        BigTiffMode::Auto => est_uncompressed >= threshold_bytes,
    }
}

#[inline]
pub(crate) const fn to_tiff_compression(codec: Compression) -> TiffCompression {
    match codec {
        Compression::None => TiffCompression::None,
        Compression::Deflate => TiffCompression::Deflate,
        Compression::Lzw => TiffCompression::Lzw,
        Compression::Zstd => TiffCompression::Zstd,
    }
}

#[inline]
pub(crate) const fn to_tiff_predictor(codec: Compression, format: PixelFormat) -> Predictor {
    match codec {
        Compression::None => Predictor::None,
        Compression::Deflate | Compression::Lzw | Compression::Zstd => match format {
            PixelFormat::Float32 => Predictor::FloatingPoint,
            _ => Predictor::Horizontal,
        },
    }
}

pub(crate) fn map_tiff_err(err: TiffError) -> ComposatError {
    match err {
        TiffError::Io(e) => ComposatError::Io(e),
        TiffError::BlockAlreadyWritten { index } => {
            ComposatError::Writer(format!("duplicate GeoTIFF block index {index}"))
        }
        TiffError::IncompleteImage { written, total } => ComposatError::Writer(format!(
            "incomplete GeoTIFF output: missing {}/{total} block(s)",
            total - written
        )),
        other => ComposatError::Writer(other.to_string()),
    }
}

/// Build a `tiff_writer::ImageBuilder` configured for the given layout, format, and GeoTIFF tags.
pub(crate) fn build_image_builder(
    width: usize,
    height: usize,
    layout: TiffLayout,
    compression: Compression,
    format: PixelFormat,
    new_subfile_type: Option<u32>,
    geotiff: Option<&GeoTiffMetadata>,
) -> Result<ImageBuilder> {
    let w32 = u32::try_from(width)
        .map_err(|_| ComposatError::Writer(format!("image width {width} exceeds u32::MAX")))?;
    let h32 = u32::try_from(height)
        .map_err(|_| ComposatError::Writer(format!("image height {height} exceeds u32::MAX")))?;

    let spp = format.samples_per_pixel() as u16;
    let photometric = if format.is_single_band() {
        PhotometricInterpretation::MinIsBlack
    } else {
        PhotometricInterpretation::Rgb
    };

    let mut builder = ImageBuilder::new(w32, h32)
        .samples_per_pixel(spp)
        .bits_per_sample(format.bits_per_sample())
        .sample_format(if matches!(format, PixelFormat::Float32) {
            SampleFormat::Float
        } else {
            SampleFormat::Uint
        })
        .photometric(photometric)
        .compression(to_tiff_compression(compression))
        .predictor(to_tiff_predictor(compression, format));

    if matches!(format, PixelFormat::Rgba8) {
        builder = builder.extra_samples(vec![ExtraSample::UnassociatedAlpha]);
    }

    builder = match layout {
        TiffLayout::Stripped { rows_per_strip } => {
            let rps = u32::try_from(rows_per_strip).map_err(|_| {
                ComposatError::Writer(format!("rows_per_strip {rows_per_strip} exceeds u32::MAX"))
            })?;
            builder.strips(rps)
        }
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => {
            let tw = u32::try_from(tile_width).map_err(|_| {
                ComposatError::Writer(format!("tile_width {tile_width} exceeds u32::MAX"))
            })?;
            let th = u32::try_from(tile_height).map_err(|_| {
                ComposatError::Writer(format!("tile_height {tile_height} exceeds u32::MAX"))
            })?;
            builder.tiles(tw, th)
        }
    };

    if matches!(new_subfile_type, Some(1)) {
        builder = builder.overview();
    } else if let Some(v) = new_subfile_type {
        if v != 0 {
            return Err(ComposatError::Writer(format!(
                "unsupported NewSubfileType value {v}"
            )));
        }
    }

    if let Some(meta) = geotiff {
        builder = builder
            .tag(Tag::new(
                TAG_MODEL_PIXEL_SCALE,
                TagValue::Double(meta.pixel_scale.to_vec()),
            ))
            .tag(Tag::new(
                TAG_MODEL_TIEPOINT,
                TagValue::Double(meta.tiepoint.to_vec()),
            ))
            .tag(Tag::new(
                TAG_GEO_KEY_DIRECTORY,
                TagValue::Short(meta.geo_key_directory.clone()),
            ));
        if !meta.geo_double_params.is_empty() {
            builder = builder.tag(Tag::new(
                TAG_GEO_DOUBLE_PARAMS,
                TagValue::Double(meta.geo_double_params.clone()),
            ));
        }
        if let Some(ref ascii_bytes) = meta.geo_ascii_params {
            // `tiff_core::TagValue::Ascii` appends a NUL terminator automatically;
            // strip any trailing NUL already present in `GeoTiffMetadata`.
            let trimmed = ascii_bytes.strip_suffix(&[0]).unwrap_or(ascii_bytes);
            let s = String::from_utf8(trimmed.to_vec()).map_err(|e| {
                ComposatError::Writer(format!("GeoAsciiParamsTag is not valid UTF-8: {e}"))
            })?;
            builder = builder.tag(Tag::new(TAG_GEO_ASCII_PARAMS, TagValue::Ascii(s)));
        }
        match format {
            PixelFormat::Rgb8 { nodata } | PixelFormat::Gray8 { nodata } => {
                builder = builder.tag(Tag::new(
                    TAG_GDAL_NODATA,
                    TagValue::Ascii(nodata.to_string()),
                ));
            }
            PixelFormat::Float32 => {
                builder = builder.tag(Tag::new(
                    TAG_GDAL_NODATA,
                    TagValue::Ascii("nan".to_string()),
                ));
            }
            PixelFormat::Rgba8 => {}
        }
    }

    Ok(builder)
}

/// Zero-pad a partial edge tile to `tile_width × tile_height` into `pad_buf`.
/// Returns `raw_bytes` directly when the tile is already full-sized.
pub(crate) fn pad_tile_if_needed<'a>(
    raw_bytes: &'a [u8],
    w: usize,
    h: usize,
    tile_width: usize,
    tile_height: usize,
    bpp: usize,
    pad_buf: &'a mut Vec<u8>,
) -> Result<&'a [u8]> {
    if w == tile_width && h == tile_height {
        return Ok(raw_bytes);
    }
    if w > tile_width || h > tile_height {
        return Err(ComposatError::Writer(format!(
            "tile {w}x{h} exceeds configured {tile_width}x{tile_height}"
        )));
    }
    let full_len = tile_width * tile_height * bpp;
    pad_buf.clear();
    pad_buf.resize(full_len, 0);
    let src_stride = w * bpp;
    let dst_stride = tile_width * bpp;
    for row in 0..h {
        let s0 = row * src_stride;
        let d0 = row * dst_stride;
        pad_buf[d0..d0 + src_stride].copy_from_slice(&raw_bytes[s0..s0 + src_stride]);
    }
    Ok(pad_buf.as_slice())
}

/// Reinterpret little-endian f32 pixel bytes into a reusable `Vec<f32>`.
pub(crate) fn bytes_to_f32_buf(raw: &[u8], f32_buf: &mut Vec<f32>) {
    f32_buf.clear();
    f32_buf.reserve(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        f32_buf.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
}

/// Pass a zero-copy `&[f32]` view on aligned little-endian buffers, falling back to `f32_buf`.
#[inline]
fn with_f32_slice<R>(src: &[u8], f32_buf: &mut Vec<f32>, f: impl FnOnce(&[f32]) -> R) -> R {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` allows any 32-bit pattern and `align_to` verifies alignment and exact length.
        let (prefix, aligned, suffix) = unsafe { src.align_to::<f32>() };
        if prefix.is_empty() && suffix.is_empty() {
            return f(aligned);
        }
    }
    bytes_to_f32_buf(src, f32_buf);
    f(f32_buf)
}

/// Returns `true` when every byte in `bytes` is zero.
pub(crate) fn is_all_zero(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"));
        if word != 0 {
            return false;
        }
    }
    chunks.remainder().iter().all(|&b| b == 0)
}

/// Returns `true` when an all-zero tile is equivalent to transparent / nodata
/// under GDAL `SPARSE_OK` semantics.
///
/// Only `Rgba8` (alpha = 0) and `Rgb8` / `Gray8` with `nodata == 0` are eligible.
/// Non-zero nodata and `Float32` (whose `GDAL_NODATA` is `"nan"`) must never be
/// emitted sparsely, or readers would reinterpret valid zero pixels as nodata.
#[inline]
pub(crate) const fn format_supports_sparse_zero(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::Rgba8 | PixelFormat::Rgb8 { nodata: 0 } | PixelFormat::Gray8 { nodata: 0 }
    )
}

/// Returns `true` when `raw_bytes` can be emitted as a GDAL `SPARSE_OK` zero block.
#[inline]
pub(crate) fn is_sparse_zero_block(format: PixelFormat, raw_bytes: &[u8]) -> bool {
    format_supports_sparse_zero(format) && is_all_zero(raw_bytes)
}

/// Pad a partial edge tile if needed, apply predictor, and compress via `tiff_writer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_block_for_layout(
    raw_bytes: &[u8],
    w: usize,
    h: usize,
    layout: TiffLayout,
    compression: Compression,
    format: PixelFormat,
    block_index: usize,
    pad_buf: &mut Vec<u8>,
    f32_buf: &mut Vec<f32>,
) -> Result<Vec<u8>> {
    let bpp = format.bytes_per_pixel();
    let (src, row_width_pixels) = match layout {
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => (
            pad_tile_if_needed(raw_bytes, w, h, tile_width, tile_height, bpp, pad_buf)?,
            tile_width,
        ),
        TiffLayout::Stripped { .. } => (raw_bytes, w),
    };
    if compression == Compression::None {
        return Ok(src.to_vec());
    }
    let options = BlockEncodingOptions {
        byte_order: ByteOrder::LittleEndian,
        compression: to_tiff_compression(compression),
        predictor: to_tiff_predictor(compression, format),
        samples_per_pixel: format.samples_per_pixel() as u16,
        row_width_pixels,
        jpeg_options: None,
        jpeg_sampling: None,
        deflate_level: None,
    };
    if matches!(format, PixelFormat::Float32) {
        with_f32_slice(src, f32_buf, |vals| {
            compress_block(vals, options, block_index).map_err(map_tiff_err)
        })
    } else {
        compress_block(src, options, block_index).map_err(map_tiff_err)
    }
}

/// Low-level streaming Classic TIFF / BigTIFF encoder backed by `tiff-writer`.
pub(crate) struct GeoTiffEncoder {
    writer: TiffWriter<AtomicFile>,
    handle: ImageHandle,
    layout: TiffLayout,
    format: PixelFormat,
    block_count: usize,
    bigtiff: bool,
    bigtiff_flag: Arc<AtomicBool>,
    pad_buf: Vec<u8>,
    f32_buf: Vec<f32>,
}

impl GeoTiffEncoder {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        path: &Path,
        width: usize,
        height: usize,
        layout: TiffLayout,
        compression: Compression,
        format: PixelFormat,
        bigtiff_mode: BigTiffMode,
        bigtiff_threshold_bytes: u64,
        geotiff: GeoTiffMetadata,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ComposatError::Writer(format!(
                "invalid image dimensions {width}x{height}"
            )));
        }
        if let TiffLayout::Tiled {
            tile_width,
            tile_height,
        } = layout
        {
            if tile_width == 0 || tile_height == 0 || tile_width % 16 != 0 || tile_height % 16 != 0
            {
                return Err(ComposatError::Writer(format!(
                    "tile size must be non-zero multiples of 16, got {tile_width}x{tile_height}"
                )));
            }
        }
        // Check block count overflow before u32 conversion and before creating the output file.
        let block_count = layout.block_count("GeoTIFF", width, height)?;

        let upfront_bigtiff =
            resolve_bigtiff(width, height, format, bigtiff_mode, bigtiff_threshold_bytes);
        let variant = match bigtiff_mode {
            BigTiffMode::Always => TiffVariant::BigTiff,
            BigTiffMode::Never => TiffVariant::Classic,
            BigTiffMode::Auto => {
                if upfront_bigtiff {
                    TiffVariant::BigTiff
                } else {
                    TiffVariant::Auto
                }
            }
        };

        let builder = build_image_builder(
            width,
            height,
            layout,
            compression,
            format,
            None,
            Some(&geotiff),
        )?;
        let atomic = AtomicFile::create(path)?;
        let mut writer = TiffWriter::new(
            atomic,
            WriteOptions {
                byte_order: ByteOrder::LittleEndian,
                variant,
            },
        )
        .map_err(map_tiff_err)?;
        let handle = writer.add_image(builder).map_err(map_tiff_err)?;

        Ok(Self {
            writer,
            handle,
            layout,
            format,
            block_count,
            bigtiff: upfront_bigtiff,
            bigtiff_flag: Arc::new(AtomicBool::new(upfront_bigtiff)),
            pad_buf: Vec::new(),
            f32_buf: Vec::new(),
        })
    }

    #[inline]
    pub fn is_bigtiff(&self) -> bool {
        self.bigtiff_flag.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn bigtiff_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.bigtiff_flag)
    }

    /// Write a pre-compressed block payload directly at `block_index`.
    pub fn write_block_raw(&mut self, block_index: usize, compressed_bytes: &[u8]) -> Result<()> {
        if block_index >= self.block_count {
            return Err(ComposatError::Writer(format!(
                "block index {block_index} out of range ({})",
                self.block_count
            )));
        }
        self.writer
            .write_block_raw(&self.handle, block_index, compressed_bytes)
            .map_err(map_tiff_err)
    }

    /// Record a sparse zero block at `block_index` (offset=0, byte_count=0; GDAL `SPARSE_OK`).
    pub fn write_block_sparse(&mut self, block_index: usize) -> Result<()> {
        if block_index >= self.block_count {
            return Err(ComposatError::Writer(format!(
                "block index {block_index} out of range ({})",
                self.block_count
            )));
        }
        self.writer
            .write_block_sparse(&self.handle, block_index)
            .map_err(map_tiff_err)
    }

    /// Write one strip or tile block at `block_index`.
    /// For `Tiled` layouts, partial edge tiles are zero-padded to full tile dimensions
    /// and eligible all-zero tiles are recorded sparsely.
    pub fn write_block(
        &mut self,
        block_index: usize,
        raw_bytes: &[u8],
        w: usize,
        h: usize,
    ) -> Result<()> {
        if block_index >= self.block_count {
            return Err(ComposatError::Writer(format!(
                "block index {block_index} out of range ({})",
                self.block_count
            )));
        }
        let bpp = self.format.bytes_per_pixel();
        let expected_in = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(bpp))
            .ok_or_else(|| {
                ComposatError::Writer(format!(
                    "GeoTIFF block byte size overflow for {w}x{h}x{bpp}"
                ))
            })?;
        if raw_bytes.len() != expected_in {
            return Err(ComposatError::Writer(format!(
                "block byte length {} != {w}x{h}x{bpp} ({expected_in})",
                raw_bytes.len()
            )));
        }

        if self.layout.is_tiled() && is_sparse_zero_block(self.format, raw_bytes) {
            return self.write_block_sparse(block_index);
        }

        let src = match self.layout {
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => pad_tile_if_needed(raw_bytes, w, h, tile_width, tile_height, bpp, &mut self.pad_buf)?,
            TiffLayout::Stripped { .. } => raw_bytes,
        };

        if matches!(self.format, PixelFormat::Float32) {
            let writer = &mut self.writer;
            let handle = &self.handle;
            with_f32_slice(src, &mut self.f32_buf, |vals| {
                writer
                    .write_block(handle, block_index, vals)
                    .map_err(map_tiff_err)
            })
        } else {
            self.writer
                .write_block(&self.handle, block_index, src)
                .map_err(map_tiff_err)
        }
    }

    pub fn finish(self) -> Result<()> {
        let mut atomic = self.writer.finish().map_err(map_tiff_err)?;
        // Reflect TiffVariant::Auto promotion to BigTIFF (version 43) before persisting.
        if let Ok(version) = atomic.read_tiff_magic_version() {
            self.bigtiff_flag.store(version == 43, Ordering::Relaxed);
        } else {
            self.bigtiff_flag.store(self.bigtiff, Ordering::Relaxed);
        }
        atomic.persist()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_geotiff_meta() -> GeoTiffMetadata {
        GeoTiffMetadata {
            pixel_scale: [1.0, 1.0, 0.0],
            tiepoint: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            geo_key_directory: Vec::new(),
            geo_double_params: Vec::new(),
            geo_ascii_params: None,
        }
    }

    #[test]
    fn create_rejects_tile_count_overflow() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("overflow.tif");
        let err = GeoTiffEncoder::create(
            &path,
            usize::MAX,
            usize::MAX,
            TiffLayout::Tiled {
                tile_width: 16,
                tile_height: 16,
            },
            Compression::None,
            PixelFormat::Rgba8,
            BigTiffMode::Auto,
            BIGTIFF_AUTO_THRESHOLD_BYTES,
            test_geotiff_meta(),
        )
        .err()
        .expect("expected tile count overflow error");
        assert!(
            matches!(err, ComposatError::Writer(_)),
            "unexpected err: {err:?}"
        );
        assert!(err.to_string().contains("overflow"), "{err}");
        assert!(!path.exists());
    }

    #[test]
    fn write_block_rejects_byte_size_overflow() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("block_overflow.tif");
        let mut enc = GeoTiffEncoder::create(
            &path,
            16,
            16,
            TiffLayout::Tiled {
                tile_width: 16,
                tile_height: 16,
            },
            Compression::None,
            PixelFormat::Rgba8,
            BigTiffMode::Auto,
            BIGTIFF_AUTO_THRESHOLD_BYTES,
            test_geotiff_meta(),
        )
        .unwrap();
        let err = enc.write_block(0, &[], usize::MAX, 2).unwrap_err();
        assert!(
            matches!(err, ComposatError::Writer(_)),
            "unexpected err: {err:?}"
        );
        assert!(err.to_string().contains("overflow"), "{err}");
    }
}

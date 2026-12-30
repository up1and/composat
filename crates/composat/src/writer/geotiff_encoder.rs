use std::io::Write;
use std::path::Path;
use std::str::FromStr;

use weezl::encode::Encoder as LzwEncoder;
use weezl::BitOrder;

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::writer::atomic::AtomicFile;
use crate::writer::geokeys::GeoTiffMetadata;
use crate::writer::tiff_ifd::{
    build_ifd_entries, ifd_alignment, inline_value_limit, patch_first_ifd_offset, resolve_bigtiff,
    write_ifd_table, write_padding_to, write_tiff_header, IfdParams,
};

/// Default file-size threshold (~3.5 GB) above which `BigTiffMode::Auto` switches to BigTIFF.
///
/// Single-pass streaming `GeoTiffWriter` selects Classic vs BigTIFF upfront from the estimated
/// uncompressed pixel size (`width * height * bpp`). For borderline incompressible or
/// LZW-expanded images near the 4 GiB Classic TIFF limit, specify `BigTiffMode::Always`.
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
///
/// Note: in `Auto` mode, single-pass streaming `GeoTiffWriter` chooses the header format
/// upfront from `width * height * bpp` against `bigtiff_threshold_bytes` and cannot upgrade
/// mid-stream. Use `Always` for borderline images near 4 GiB (e.g., high-entropy LZW).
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

/// Low-level streaming Classic TIFF / BigTIFF encoder isolated from the rest of `composat`.
pub(crate) struct GeoTiffEncoder {
    writer: AtomicFile,
    width: usize,
    height: usize,
    layout: TiffLayout,
    format: PixelFormat,
    geotiff: GeoTiffMetadata,
    bigtiff: bool,
    block_offsets: Vec<u64>,
    block_counts: Vec<u64>,
    write_pos: u64,
    compressor: BlockCompressor,
    pred_buf: Vec<u8>,
    comp_buf: Vec<u8>,
    pad_buf: Vec<u8>,
}

impl GeoTiffEncoder {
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
        let block_count = layout.block_count("GeoTIFF", width, height)?;

        let compressor = BlockCompressor::new(compression)?;
        let bigtiff = resolve_bigtiff(width, height, format, bigtiff_mode, bigtiff_threshold_bytes);

        let mut writer = AtomicFile::create(path)?;

        // Write header with placeholder IFD offset (patched in `finish`).
        let mut write_pos = 0u64;
        write_tiff_header(&mut writer, &mut write_pos, 0, bigtiff)?;

        Ok(Self {
            writer,
            width,
            height,
            layout,
            format,
            geotiff,
            bigtiff,
            block_offsets: vec![0u64; block_count],
            block_counts: vec![0u64; block_count],
            write_pos,
            compressor,
            pred_buf: Vec::new(),
            comp_buf: Vec::new(),
            pad_buf: Vec::new(),
        })
    }

    #[inline]
    pub fn is_bigtiff(&self) -> bool {
        self.bigtiff
    }

    /// Write one strip or tile block at `block_index`.
    /// For `Tiled` layouts, partial edge tiles are zero-padded to full tile dimensions.
    pub fn write_block(
        &mut self,
        block_index: usize,
        raw_bytes: &[u8],
        w: usize,
        h: usize,
    ) -> Result<()> {
        if block_index >= self.block_offsets.len() {
            return Err(ComposatError::Writer(format!(
                "block index {block_index} out of range ({})",
                self.block_offsets.len()
            )));
        }
        if self.block_offsets[block_index] != 0 {
            return Err(ComposatError::Writer(format!(
                "duplicate GeoTIFF block index {block_index}"
            )));
        }
        let spp = self.format.samples_per_pixel();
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

        // Keep each block word-aligned before borrowing internal scratch buffers.
        write_padding_to(&mut self.writer, &mut self.write_pos, 2)?;
        let offset = self.write_pos;
        if !self.bigtiff && offset > (u32::MAX as u64) {
            return Err(ComposatError::Writer(format!(
                "file offset {offset} exceeds Classic TIFF 4 GB limit; enable BigTIFF"
            )));
        }

        let payload = match self.layout {
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => encode_tiled_block(
                raw_bytes,
                w,
                h,
                tile_width,
                tile_height,
                self.format,
                &mut self.compressor,
                &mut self.pad_buf,
                &mut self.pred_buf,
                &mut self.comp_buf,
            )?,
            TiffLayout::Stripped { .. } => {
                if self.compressor.is_none() {
                    raw_bytes
                } else {
                    if matches!(self.format, PixelFormat::Float32) {
                        apply_floating_point_predictor_f32(raw_bytes, w, h, &mut self.pred_buf);
                    } else {
                        apply_horizontal_predictor_u8(raw_bytes, w, h, spp, &mut self.pred_buf);
                    }
                    self.compressor.compress(&self.pred_buf, &mut self.comp_buf)?;
                    self.comp_buf.as_slice()
                }
            }
        };

        self.writer.write_all(payload)?;
        self.write_pos += payload.len() as u64;
        self.block_offsets[block_index] = offset;
        self.block_counts[block_index] = payload.len() as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        let missing = self.block_offsets.iter().filter(|&&off| off == 0).count();
        if missing > 0 {
            return Err(ComposatError::Writer(format!(
                "incomplete GeoTIFF output: missing {missing}/{} block(s)",
                self.block_offsets.len()
            )));
        }

        let entries = build_ifd_entries(&IfdParams {
            width: self.width,
            height: self.height,
            layout: self.layout,
            compression: self.compressor.codec(),
            format: self.format,
            block_offsets: &self.block_offsets,
            block_counts: &self.block_counts,
            bigtiff: self.bigtiff,
            new_subfile_type: None,
            geotiff: Some(&self.geotiff),
        })?;

        let inline_limit = inline_value_limit(self.bigtiff);
        let mut value_offsets = Vec::with_capacity(entries.len());

        // Write out-of-line tag payloads first.
        for entry in &entries {
            if entry.data.len() <= inline_limit {
                value_offsets.push(0u64);
            } else {
                write_padding_to(&mut self.writer, &mut self.write_pos, 2)?;
                let off = self.write_pos;
                if !self.bigtiff && off > (u32::MAX as u64) {
                    return Err(ComposatError::Writer(format!(
                        "tag {} value offset {off} exceeds Classic TIFF 4 GB limit",
                        entry.tag
                    )));
                }
                self.writer.write_all(&entry.data)?;
                self.write_pos += entry.data.len() as u64;
                value_offsets.push(off);
            }
        }

        // Align and write IFD.
        write_padding_to(
            &mut self.writer,
            &mut self.write_pos,
            ifd_alignment(self.bigtiff),
        )?;
        let ifd_offset = self.write_pos;
        if !self.bigtiff && ifd_offset > (u32::MAX as u64) {
            return Err(ComposatError::Writer(format!(
                "IFD offset {ifd_offset} exceeds Classic TIFF 4 GB limit; enable BigTIFF"
            )));
        }

        write_ifd_table(
            &mut self.writer,
            &mut self.write_pos,
            &entries,
            &value_offsets,
            0,
            self.bigtiff,
        )?;
        if !self.bigtiff && self.write_pos > (u32::MAX as u64) {
            return Err(ComposatError::Writer(format!(
                "Classic TIFF file size {} exceeds 4 GB limit; enable BigTIFF",
                self.write_pos
            )));
        }
        patch_first_ifd_offset(&mut self.writer, ifd_offset, self.bigtiff)?;
        self.writer.persist()?;

        Ok(())
    }
}

/// Pad a partial edge tile to `tile_width × tile_height`, apply predictor, and compress.
/// Returns a slice borrowing either `raw_bytes`, `pad_buf`, or `comp_buf`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_tiled_block<'a>(
    raw_bytes: &'a [u8],
    w: usize,
    h: usize,
    tile_width: usize,
    tile_height: usize,
    format: PixelFormat,
    compressor: &mut BlockCompressor,
    pad_buf: &'a mut Vec<u8>,
    pred_buf: &mut Vec<u8>,
    comp_buf: &'a mut Vec<u8>,
) -> Result<&'a [u8]> {
    let spp = format.samples_per_pixel();
    let bpp = format.bytes_per_pixel();
    let src_slice = if w == tile_width && h == tile_height {
        raw_bytes
    } else {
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
        pad_buf.as_slice()
    };

    if compressor.is_none() {
        Ok(src_slice)
    } else {
        if matches!(format, PixelFormat::Float32) {
            apply_floating_point_predictor_f32(src_slice, tile_width, tile_height, pred_buf);
        } else {
            apply_horizontal_predictor_u8(src_slice, tile_width, tile_height, spp, pred_buf);
        }
        compressor.compress(pred_buf, comp_buf)?;
        Ok(comp_buf.as_slice())
    }
}

/// Apply TIFF horizontal differencing (`Predictor = 2`) row-by-row per sample.
pub(crate) fn apply_horizontal_predictor_u8(
    src: &[u8],
    width: usize,
    height: usize,
    spp: usize,
    dst: &mut Vec<u8>,
) {
    let row_stride = width * spp;
    dst.resize(row_stride * height, 0);
    for row in 0..height {
        let off = row * row_stride;
        let s = &src[off..off + row_stride];
        let d = &mut dst[off..off + row_stride];
        d[..spp].copy_from_slice(&s[..spp]);
        for i in spp..row_stride {
            d[i] = s[i].wrapping_sub(s[i - spp]);
        }
    }
}

/// Apply TIFF Tech Note 3 floating-point predictor (`Predictor = 3`) for 1-channel LE `f32`:
/// scatter bytes into 4 big-endian byte planes (MSB first) then apply horizontal byte differencing.
pub(crate) fn apply_floating_point_predictor_f32(
    src: &[u8],
    width: usize,
    height: usize,
    dst: &mut Vec<u8>,
) {
    let row_stride = width * 4;
    dst.resize(row_stride * height, 0);
    for row in 0..height {
        let off = row * row_stride;
        let s = &src[off..off + row_stride];
        let d = &mut dst[off..off + row_stride];
        for x in 0..width {
            let b0 = s[x * 4];
            let b1 = s[x * 4 + 1];
            let b2 = s[x * 4 + 2];
            let b3 = s[x * 4 + 3];
            d[x] = b3;
            d[width + x] = b2;
            d[2 * width + x] = b1;
            d[3 * width + x] = b0;
        }
        for i in (1..row_stride).rev() {
            d[i] = d[i].wrapping_sub(d[i - 1]);
        }
    }
}

/// Reusable per-encoder block compressor avoiding repeated codec context setup
/// and output `Vec` reallocations across strips/tiles.
pub(crate) enum BlockCompressor {
    None,
    Deflate(flate2::Compress),
    Lzw(LzwEncoder),
    Zstd(Box<mzstd::Compressor>),
}

impl BlockCompressor {
    pub(crate) fn new(codec: Compression) -> Result<Self> {
        match codec {
            Compression::None => Ok(Self::None),
            Compression::Deflate => Ok(Self::Deflate(flate2::Compress::new(
                flate2::Compression::default(),
                true,
            ))),
            Compression::Lzw => Ok(Self::Lzw(LzwEncoder::with_tiff_size_switch(BitOrder::Msb, 8))),
            Compression::Zstd => {
                let level = mzstd::Level::try_from(3)
                    .map_err(|e| ComposatError::Writer(format!("invalid zstd level: {e}")))?;
                let config = mzstd::EncoderConfig::default().with_level(level);
                let enc = mzstd::Compressor::new(config)
                    .map_err(|e| ComposatError::Writer(format!("zstd init failed: {e}")))?;
                Ok(Self::Zstd(Box::new(enc)))
            }
        }
    }

    #[inline]
    pub(crate) fn codec(&self) -> Compression {
        match self {
            Self::None => Compression::None,
            Self::Deflate(_) => Compression::Deflate,
            Self::Lzw(_) => Compression::Lzw,
            Self::Zstd(_) => Compression::Zstd,
        }
    }

    #[inline]
    pub(crate) fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    pub(crate) fn compress(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        match self {
            Self::None => {
                out.extend_from_slice(input);
            }
            Self::Deflate(comp) => {
                comp.reset();
                let min_cap = input.len().min(65_536).saturating_add(64);
                if out.capacity() < min_cap {
                    out.reserve(min_cap);
                }
                let mut consumed = 0usize;
                loop {
                    let before_in = comp.total_in();
                    let before_out = out.len();
                    let status = comp
                        .compress_vec(&input[consumed..], out, flate2::FlushCompress::Finish)
                        .map_err(|e| ComposatError::Writer(format!("deflate encode failed: {e}")))?;
                    consumed += (comp.total_in() - before_in) as usize;
                    match status {
                        flate2::Status::StreamEnd => break,
                        flate2::Status::Ok | flate2::Status::BufError => {
                            let grow = if out.len() == before_out {
                                out.capacity()
                                    .saturating_sub(out.len())
                                    .saturating_add(4096)
                                    .max(out.len())
                            } else {
                                input.len().saturating_sub(consumed).max(4096)
                            };
                            out.reserve(grow);
                        }
                    }
                }
            }
            Self::Lzw(enc) => {
                enc.reset();
                enc.into_vec(out)
                    .encode_all(input)
                    .status
                    .map_err(|e| ComposatError::Writer(format!("LZW encode failed: {e}")))?;
            }
            Self::Zstd(enc) => {
                enc.compress_into(input, out)
                    .map_err(|e| ComposatError::Writer(format!("zstd encode failed: {e}")))?;
            }
        }
        Ok(())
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
        assert!(matches!(err, ComposatError::Writer(_)), "unexpected err: {err:?}");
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
        assert!(matches!(err, ComposatError::Writer(_)), "unexpected err: {err:?}");
        assert!(err.to_string().contains("overflow"), "{err}");
    }

    #[test]
    fn block_compressor_roundtrips_and_reuses_output_buffer() {
        use std::io::Read;

        let repetitive = vec![42u8; 8192];
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let incompressible: Vec<u8> = (0..8192)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed & 0xFF) as u8
            })
            .collect();
        let empty: &[u8] = &[];
        let inputs: [&[u8]; 3] = [&incompressible, &repetitive, empty];

        for codec in [
            Compression::None,
            Compression::Deflate,
            Compression::Lzw,
            Compression::Zstd,
        ] {
            let mut comp = BlockCompressor::new(codec).unwrap();
            let mut out = Vec::with_capacity(16_384);
            let init_ptr = out.as_ptr();
            let init_cap = out.capacity();

            for (idx, input) in inputs.iter().enumerate() {
                comp.compress(input, &mut out).unwrap();
                assert_eq!(
                    out.as_ptr(),
                    init_ptr,
                    "codec={codec:?} call={idx} reallocated output buffer"
                );
                assert_eq!(out.capacity(), init_cap);

                let decoded = match codec {
                    Compression::None => out.clone(),
                    Compression::Deflate => {
                        let mut dec = flate2::read::ZlibDecoder::new(out.as_slice());
                        let mut buf = Vec::new();
                        dec.read_to_end(&mut buf).unwrap();
                        buf
                    }
                    Compression::Lzw => weezl::decode::Decoder::with_tiff_size_switch(
                        BitOrder::Msb,
                        8,
                    )
                    .decode(&out)
                    .unwrap(),
                    Compression::Zstd => mzstd::Decompressor::default().decompress(&out).unwrap(),
                };
                assert_eq!(
                    decoded.as_slice(),
                    *input,
                    "codec={codec:?} call={idx} round-trip mismatch"
                );
            }
        }
    }
}

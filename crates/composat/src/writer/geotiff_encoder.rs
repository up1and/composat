use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use flate2::write::ZlibEncoder;
use weezl::encode::Encoder as LzwEncoder;
use weezl::BitOrder;

use crate::enhancer::PixelFormat;
use crate::error::{Result, ComposatError};
use crate::writer::geokeys::{
    GeoTiffMetadata, TAG_GDAL_NODATA, TAG_GEO_ASCII_PARAMS, TAG_GEO_DOUBLE_PARAMS,
    TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};

/// Default file-size threshold (~3.5 GB) above which `BigTiffMode::Auto` switches to BigTIFF.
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

/// Physical block layout of the output GeoTIFF.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TiffLayout {
    Tiled { tile_width: usize, tile_height: usize },
    Stripped { rows_per_strip: usize },
}

impl Default for TiffLayout {
    fn default() -> Self {
        Self::Tiled {
            tile_width: 512,
            tile_height: 512,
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

// TIFF field type codes
const TYPE_ASCII: u16 = 2;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_DOUBLE: u16 = 12;
const TYPE_LONG8: u16 = 16;

pub(crate) struct IfdEntry {
    pub(crate) tag: u16,
    pub(crate) field_type: u16,
    pub(crate) count: u64,
    pub(crate) data: Vec<u8>,
}

impl IfdEntry {
    pub(crate) fn short(tag: u16, v: u16) -> Self {
        Self {
            tag,
            field_type: TYPE_SHORT,
            count: 1,
            data: v.to_le_bytes().to_vec(),
        }
    }

    pub(crate) fn shorts(tag: u16, vals: &[u16]) -> Self {
        let mut data = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            tag,
            field_type: TYPE_SHORT,
            count: vals.len() as u64,
            data,
        }
    }

    pub(crate) fn long(tag: u16, v: u32) -> Self {
        Self {
            tag,
            field_type: TYPE_LONG,
            count: 1,
            data: v.to_le_bytes().to_vec(),
        }
    }

    pub(crate) fn offsets_or_counts(tag: u16, vals: &[u64], bigtiff: bool) -> Result<Self> {
        if bigtiff {
            let mut data = Vec::with_capacity(vals.len() * 8);
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            Ok(Self {
                tag,
                field_type: TYPE_LONG8,
                count: vals.len() as u64,
                data,
            })
        } else {
            let mut data = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                let v32 = u32::try_from(v).map_err(|_| {
                    ComposatError::Writer(format!(
                        "offset/count {v} exceeds Classic TIFF 4 GB limit; enable BigTIFF"
                    ))
                })?;
                data.extend_from_slice(&v32.to_le_bytes());
            }
            Ok(Self {
                tag,
                field_type: TYPE_LONG,
                count: vals.len() as u64,
                data,
            })
        }
    }

    pub(crate) fn doubles(tag: u16, vals: &[f64]) -> Self {
        let mut data = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            tag,
            field_type: TYPE_DOUBLE,
            count: vals.len() as u64,
            data,
        }
    }

    pub(crate) fn ascii(tag: u16, bytes: Vec<u8>) -> Self {
        Self {
            tag,
            field_type: TYPE_ASCII,
            count: bytes.len() as u64,
            data: bytes,
        }
    }
}

/// Low-level streaming Classic TIFF / BigTIFF encoder isolated from the rest of `composat`.
pub(crate) struct GeoTiffEncoder {
    writer: BufWriter<File>,
    width: usize,
    height: usize,
    layout: TiffLayout,
    compression: Compression,
    format: PixelFormat,
    geotiff: GeoTiffMetadata,
    bigtiff: bool,
    block_offsets: Vec<u64>,
    block_counts: Vec<u64>,
    write_pos: u64,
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
        let block_count = match layout {
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => {
                if tile_width == 0 || tile_height == 0 || tile_width % 16 != 0 || tile_height % 16 != 0
                {
                    return Err(ComposatError::Writer(format!(
                        "tile size must be non-zero multiples of 16, got {tile_width}x{tile_height}"
                    )));
                }
                let tiles_x = width.div_ceil(tile_width);
                let tiles_y = height.div_ceil(tile_height);
                tiles_x * tiles_y
            }
            TiffLayout::Stripped { rows_per_strip } => {
                if rows_per_strip == 0 {
                    return Err(ComposatError::Writer(
                        "rows_per_strip must be > 0".to_string(),
                    ));
                }
                height.div_ceil(rows_per_strip)
            }
        };

        let bpp = format.bytes_per_pixel() as u64;
        let est_uncompressed = (width as u64)
            .saturating_mul(height as u64)
            .saturating_mul(bpp);
        let bigtiff = match bigtiff_mode {
            BigTiffMode::Always => true,
            BigTiffMode::Never => false,
            BigTiffMode::Auto => est_uncompressed >= bigtiff_threshold_bytes,
        };

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);

        // Write header with placeholder IFD offset (patched in `finish`).
        let write_pos = if bigtiff {
            writer.write_all(b"II")?;
            writer.write_all(&43u16.to_le_bytes())?;
            writer.write_all(&8u16.to_le_bytes())?;
            writer.write_all(&0u16.to_le_bytes())?;
            writer.write_all(&0u64.to_le_bytes())?;
            16u64
        } else {
            writer.write_all(b"II")?;
            writer.write_all(&42u16.to_le_bytes())?;
            writer.write_all(&0u32.to_le_bytes())?;
            8u64
        };

        Ok(Self {
            writer,
            width,
            height,
            layout,
            compression,
            format,
            geotiff,
            bigtiff,
            block_offsets: vec![0u64; block_count],
            block_counts: vec![0u64; block_count],
            write_pos,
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
        let spp = self.format.samples_per_pixel();
        let bpp = self.format.bytes_per_pixel();
        let expected_in = w * h * bpp;
        if raw_bytes.len() != expected_in {
            return Err(ComposatError::Writer(format!(
                "block byte length {} != {w}x{h}x{bpp} ({expected_in})",
                raw_bytes.len()
            )));
        }

        // Keep each block word-aligned before borrowing internal scratch buffers.
        self.align_to(2)?;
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
                self.compression,
                &mut self.pad_buf,
                &mut self.pred_buf,
                &mut self.comp_buf,
            )?,
            TiffLayout::Stripped { .. } => {
                if self.compression == Compression::None {
                    raw_bytes
                } else {
                    if matches!(self.format, PixelFormat::Float32) {
                        apply_floating_point_predictor_f32(raw_bytes, w, h, &mut self.pred_buf);
                    } else {
                        apply_horizontal_predictor_u8(raw_bytes, w, h, spp, &mut self.pred_buf);
                    }
                    compress_block(self.compression, &self.pred_buf, &mut self.comp_buf)?;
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
        let spp = self.format.samples_per_pixel() as u16;
        let bits = vec![self.format.bits_per_sample(); spp as usize];
        let sample_fmt = if matches!(self.format, PixelFormat::Float32) {
            3u16
        } else {
            1u16
        };
        let sample_formats = vec![sample_fmt; spp as usize];
        let photometric = if self.format.is_single_band() {
            1u16 // MinIsBlack
        } else {
            2u16 // RGB
        };

        let mut entries = Vec::with_capacity(24);
        entries.push(IfdEntry::long(256, self.width as u32));
        entries.push(IfdEntry::long(257, self.height as u32));
        entries.push(IfdEntry::shorts(258, &bits));
        entries.push(IfdEntry::short(259, self.compression.tiff_tag_value()));
        entries.push(IfdEntry::short(262, photometric));
        entries.push(IfdEntry::short(277, spp));
        entries.push(IfdEntry::short(284, 1)); // Chunky
        entries.push(IfdEntry::short(
            317,
            self.compression.predictor_tag_value_for(self.format),
        ));
        if matches!(self.format, PixelFormat::Rgba8) {
            entries.push(IfdEntry::short(338, 2)); // EXTRASAMPLE_UNASSALPHA
        }
        entries.push(IfdEntry::shorts(339, &sample_formats));

        match self.layout {
            TiffLayout::Stripped { rows_per_strip } => {
                entries.push(IfdEntry::offsets_or_counts(
                    273,
                    &self.block_offsets,
                    self.bigtiff,
                )?);
                entries.push(IfdEntry::long(278, rows_per_strip as u32));
                entries.push(IfdEntry::offsets_or_counts(
                    279,
                    &self.block_counts,
                    self.bigtiff,
                )?);
            }
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => {
                entries.push(IfdEntry::long(322, tile_width as u32));
                entries.push(IfdEntry::long(323, tile_height as u32));
                entries.push(IfdEntry::offsets_or_counts(
                    324,
                    &self.block_offsets,
                    self.bigtiff,
                )?);
                entries.push(IfdEntry::offsets_or_counts(
                    325,
                    &self.block_counts,
                    self.bigtiff,
                )?);
            }
        }

        // GeoTIFF tags
        entries.push(IfdEntry::doubles(
            TAG_MODEL_PIXEL_SCALE,
            &self.geotiff.pixel_scale,
        ));
        entries.push(IfdEntry::doubles(
            TAG_MODEL_TIEPOINT,
            &self.geotiff.tiepoint,
        ));
        entries.push(IfdEntry::shorts(
            TAG_GEO_KEY_DIRECTORY,
            &self.geotiff.geo_key_directory,
        ));
        if !self.geotiff.geo_double_params.is_empty() {
            entries.push(IfdEntry::doubles(
                TAG_GEO_DOUBLE_PARAMS,
                &self.geotiff.geo_double_params,
            ));
        }
        if let Some(ref ascii) = self.geotiff.geo_ascii_params {
            entries.push(IfdEntry::ascii(TAG_GEO_ASCII_PARAMS, ascii.clone()));
        }
        match self.format {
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

        // TIFF spec requires IFD entries sorted by ascending tag number.
        entries.sort_by_key(|e| e.tag);

        let inline_limit = if self.bigtiff { 8usize } else { 4usize };
        let mut value_offsets = Vec::with_capacity(entries.len());

        // Write out-of-line tag payloads first.
        for entry in &entries {
            if entry.data.len() <= inline_limit {
                value_offsets.push(0u64);
            } else {
                self.align_to(2)?;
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
        self.align_to(if self.bigtiff { 8 } else { 4 })?;
        let ifd_offset = self.write_pos;

        if self.bigtiff {
            self.writer
                .write_all(&(entries.len() as u64).to_le_bytes())?;
            for (entry, &val_off) in entries.iter().zip(value_offsets.iter()) {
                self.writer.write_all(&entry.tag.to_le_bytes())?;
                self.writer.write_all(&entry.field_type.to_le_bytes())?;
                self.writer.write_all(&entry.count.to_le_bytes())?;
                if entry.data.len() <= 8 {
                    let mut inline = [0u8; 8];
                    inline[..entry.data.len()].copy_from_slice(&entry.data);
                    self.writer.write_all(&inline)?;
                } else {
                    self.writer.write_all(&val_off.to_le_bytes())?;
                }
            }
            self.writer.write_all(&0u64.to_le_bytes())?; // Next IFD offset
            self.writer.flush()?;

            self.writer.seek(SeekFrom::Start(8))?;
            self.writer.write_all(&ifd_offset.to_le_bytes())?;
            self.writer.flush()?;
        } else {
            let ifd_off_u32 = u32::try_from(ifd_offset).map_err(|_| {
                ComposatError::Writer(format!(
                    "IFD offset {ifd_offset} exceeds Classic TIFF 4 GB limit; enable BigTIFF"
                ))
            })?;
            self.writer
                .write_all(&(entries.len() as u16).to_le_bytes())?;
            for (entry, &val_off) in entries.iter().zip(value_offsets.iter()) {
                let count_u32 = u32::try_from(entry.count).map_err(|_| {
                    ComposatError::Writer(format!("tag {} count exceeds u32", entry.tag))
                })?;
                self.writer.write_all(&entry.tag.to_le_bytes())?;
                self.writer.write_all(&entry.field_type.to_le_bytes())?;
                self.writer.write_all(&count_u32.to_le_bytes())?;
                if entry.data.len() <= 4 {
                    let mut inline = [0u8; 4];
                    inline[..entry.data.len()].copy_from_slice(&entry.data);
                    self.writer.write_all(&inline)?;
                } else {
                    self.writer.write_all(&(val_off as u32).to_le_bytes())?;
                }
            }
            self.writer.write_all(&0u32.to_le_bytes())?; // Next IFD offset
            self.writer.flush()?;

            self.writer.seek(SeekFrom::Start(4))?;
            self.writer.write_all(&ifd_off_u32.to_le_bytes())?;
            self.writer.flush()?;
        }

        Ok(())
    }

    fn align_to(&mut self, align: u64) -> Result<()> {
        let rem = self.write_pos % align;
        if rem != 0 {
            let pad = (align - rem) as usize;
            let zeros = [0u8; 8];
            self.writer.write_all(&zeros[..pad])?;
            self.write_pos += pad as u64;
        }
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
    compression: Compression,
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

    if compression == Compression::None {
        Ok(src_slice)
    } else {
        if matches!(format, PixelFormat::Float32) {
            apply_floating_point_predictor_f32(src_slice, tile_width, tile_height, pred_buf);
        } else {
            apply_horizontal_predictor_u8(src_slice, tile_width, tile_height, spp, pred_buf);
        }
        compress_block(compression, pred_buf, comp_buf)?;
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

pub(crate) fn compress_block(codec: Compression, input: &[u8], out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    match codec {
        Compression::None => {
            out.extend_from_slice(input);
        }
        Compression::Deflate => {
            let mut enc = ZlibEncoder::new(Vec::new(), flate2::Compression::default());
            enc.write_all(input)?;
            *out = enc.finish()?;
        }
        Compression::Lzw => {
            let mut enc = LzwEncoder::with_tiff_size_switch(BitOrder::Msb, 8);
            *out = enc
                .encode(input)
                .map_err(|e| ComposatError::Writer(format!("LZW encode failed: {e}")))?;
        }
        Compression::Zstd => {
            let level = mzstd::Level::try_from(3)
                .map_err(|e| ComposatError::Writer(format!("invalid zstd level: {e}")))?;
            let config = mzstd::EncoderConfig::default().with_level(level);
            let mut enc = mzstd::Compressor::new(config)
                .map_err(|e| ComposatError::Writer(format!("zstd init failed: {e}")))?;
            *out = enc
                .compress(input)
                .map_err(|e| ComposatError::Writer(format!("zstd encode failed: {e}")))?;
        }
    }
    Ok(())
}

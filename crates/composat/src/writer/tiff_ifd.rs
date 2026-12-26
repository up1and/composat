use std::io::{Seek, SeekFrom, Write};

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::writer::geokeys::{
    GeoTiffMetadata, TAG_GDAL_NODATA, TAG_GEO_ASCII_PARAMS, TAG_GEO_DOUBLE_PARAMS,
    TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};
use crate::writer::geotiff_encoder::{BigTiffMode, Compression, TiffLayout};

// TIFF field type codes
const TYPE_ASCII: u16 = 2;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_DOUBLE: u16 = 12;
const TYPE_LONG8: u16 = 16;

pub(crate) const TAG_NEW_SUBFILE_TYPE: u16 = 254;
pub(crate) const TAG_TILE_OFFSETS: u16 = 324;
pub(crate) const TAG_TILE_BYTE_COUNTS: u16 = 325;

#[inline]
pub(crate) const fn header_size(bigtiff: bool) -> u64 {
    if bigtiff {
        16
    } else {
        8
    }
}

#[inline]
pub(crate) const fn inline_value_limit(bigtiff: bool) -> usize {
    if bigtiff {
        8
    } else {
        4
    }
}

#[inline]
pub(crate) const fn ifd_alignment(bigtiff: bool) -> u64 {
    if bigtiff {
        8
    } else {
        4
    }
}

#[inline]
pub(crate) const fn ifd_table_size(entry_count: usize, bigtiff: bool) -> u64 {
    let n = entry_count as u64;
    if bigtiff {
        8 + 20 * n + 8
    } else {
        2 + 12 * n + 4
    }
}

#[inline]
pub(crate) const fn align_up(pos: u64, align: u64) -> u64 {
    let rem = pos % align;
    if rem == 0 {
        pos
    } else {
        pos + (align - rem)
    }
}

pub(crate) fn write_padding_to<W: Write>(
    out: &mut W,
    write_pos: &mut u64,
    align: u64,
) -> Result<()> {
    let target = align_up(*write_pos, align);
    if target > *write_pos {
        let pad = (target - *write_pos) as usize;
        let zeros = [0u8; 8];
        out.write_all(&zeros[..pad])?;
        *write_pos = target;
    }
    Ok(())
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

pub(crate) struct IfdParams<'a> {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) layout: TiffLayout,
    pub(crate) compression: Compression,
    pub(crate) format: PixelFormat,
    pub(crate) block_offsets: &'a [u64],
    pub(crate) block_counts: &'a [u64],
    pub(crate) bigtiff: bool,
    pub(crate) new_subfile_type: Option<u32>,
    pub(crate) geotiff: Option<&'a GeoTiffMetadata>,
}

/// Assemble and sort all TIFF/GeoTIFF IFD entries for a main image or overview level.
pub(crate) fn build_ifd_entries(params: &IfdParams<'_>) -> Result<Vec<IfdEntry>> {
    let spp = params.format.samples_per_pixel() as u16;
    let bits = vec![params.format.bits_per_sample(); spp as usize];
    let sample_fmt = if matches!(params.format, PixelFormat::Float32) {
        3u16
    } else {
        1u16
    };
    let sample_formats = vec![sample_fmt; spp as usize];
    let photometric = if params.format.is_single_band() {
        1u16 // MinIsBlack
    } else {
        2u16 // RGB
    };

    let mut entries = Vec::with_capacity(if params.geotiff.is_some() { 24 } else { 16 });
    if let Some(subfile_type) = params.new_subfile_type {
        entries.push(IfdEntry::long(TAG_NEW_SUBFILE_TYPE, subfile_type));
    }
    entries.push(IfdEntry::long(256, params.width as u32));
    entries.push(IfdEntry::long(257, params.height as u32));
    entries.push(IfdEntry::shorts(258, &bits));
    entries.push(IfdEntry::short(259, params.compression.tiff_tag_value()));
    entries.push(IfdEntry::short(262, photometric));
    entries.push(IfdEntry::short(277, spp));
    entries.push(IfdEntry::short(284, 1)); // Chunky
    entries.push(IfdEntry::short(
        317,
        params.compression.predictor_tag_value_for(params.format),
    ));
    if matches!(params.format, PixelFormat::Rgba8) {
        entries.push(IfdEntry::short(338, 2)); // EXTRASAMPLE_UNASSALPHA
    }
    entries.push(IfdEntry::shorts(339, &sample_formats));

    match params.layout {
        TiffLayout::Stripped { rows_per_strip } => {
            entries.push(IfdEntry::offsets_or_counts(
                273,
                params.block_offsets,
                params.bigtiff,
            )?);
            entries.push(IfdEntry::long(278, rows_per_strip as u32));
            entries.push(IfdEntry::offsets_or_counts(
                279,
                params.block_counts,
                params.bigtiff,
            )?);
        }
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => {
            entries.push(IfdEntry::long(322, tile_width as u32));
            entries.push(IfdEntry::long(323, tile_height as u32));
            entries.push(IfdEntry::offsets_or_counts(
                TAG_TILE_OFFSETS,
                params.block_offsets,
                params.bigtiff,
            )?);
            entries.push(IfdEntry::offsets_or_counts(
                TAG_TILE_BYTE_COUNTS,
                params.block_counts,
                params.bigtiff,
            )?);
        }
    }

    if let Some(geotiff) = params.geotiff {
        entries.push(IfdEntry::doubles(
            TAG_MODEL_PIXEL_SCALE,
            &geotiff.pixel_scale,
        ));
        entries.push(IfdEntry::doubles(TAG_MODEL_TIEPOINT, &geotiff.tiepoint));
        entries.push(IfdEntry::shorts(
            TAG_GEO_KEY_DIRECTORY,
            &geotiff.geo_key_directory,
        ));
        if !geotiff.geo_double_params.is_empty() {
            entries.push(IfdEntry::doubles(
                TAG_GEO_DOUBLE_PARAMS,
                &geotiff.geo_double_params,
            ));
        }
        if let Some(ref ascii) = geotiff.geo_ascii_params {
            entries.push(IfdEntry::ascii(TAG_GEO_ASCII_PARAMS, ascii.clone()));
        }
        match params.format {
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

    // TIFF spec requires IFD entries sorted by ascending tag number.
    entries.sort_by_key(|e| e.tag);
    Ok(entries)
}

/// Write a little-endian Classic TIFF (8 bytes) or BigTIFF (16 bytes) header.
pub(crate) fn write_tiff_header<W: Write>(
    out: &mut W,
    write_pos: &mut u64,
    first_ifd_offset: u64,
    bigtiff: bool,
) -> Result<()> {
    if bigtiff {
        out.write_all(b"II")?;
        out.write_all(&43u16.to_le_bytes())?;
        out.write_all(&8u16.to_le_bytes())?;
        out.write_all(&0u16.to_le_bytes())?;
        out.write_all(&first_ifd_offset.to_le_bytes())?;
        *write_pos += 16;
    } else {
        let off_u32 = u32::try_from(first_ifd_offset).map_err(|_| {
            ComposatError::Writer(format!(
                "IFD offset {first_ifd_offset} exceeds Classic TIFF 4 GB limit; enable BigTIFF"
            ))
        })?;
        out.write_all(b"II")?;
        out.write_all(&42u16.to_le_bytes())?;
        out.write_all(&off_u32.to_le_bytes())?;
        *write_pos += 8;
    }
    Ok(())
}

/// Flush, seek back to the TIFF header IFD offset field, patch `ifd_offset`, and flush.
pub(crate) fn patch_first_ifd_offset<W: Write + Seek>(
    out: &mut W,
    ifd_offset: u64,
    bigtiff: bool,
) -> Result<()> {
    out.flush()?;
    if bigtiff {
        out.seek(SeekFrom::Start(8))?;
        out.write_all(&ifd_offset.to_le_bytes())?;
    } else {
        let off_u32 = u32::try_from(ifd_offset).map_err(|_| {
            ComposatError::Writer(format!(
                "IFD offset {ifd_offset} exceeds Classic TIFF 4 GB limit; enable BigTIFF"
            ))
        })?;
        out.seek(SeekFrom::Start(4))?;
        out.write_all(&off_u32.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}

/// Serialize an IFD table (Classic TIFF or BigTIFF) and advance `write_pos`.
pub(crate) fn write_ifd_table<W: Write>(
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
        let entry_count = u16::try_from(entries.len()).map_err(|_| {
            ComposatError::Writer(format!(
                "IFD entry count {} exceeds Classic TIFF u16 limit",
                entries.len()
            ))
        })?;
        out.write_all(&entry_count.to_le_bytes())?;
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
                let off_u32 = u32::try_from(val_off).map_err(|_| {
                    ComposatError::Writer(format!(
                        "tag {} value offset {val_off} exceeds Classic TIFF 4 GB limit",
                        entry.tag
                    ))
                })?;
                out.write_all(&off_u32.to_le_bytes())?;
            }
            *write_pos += 12;
        }
        let next_u32 = u32::try_from(next_ifd).map_err(|_| {
            ComposatError::Writer(format!(
                "next IFD offset {next_ifd} exceeds Classic TIFF 4 GB limit; enable BigTIFF"
            ))
        })?;
        out.write_all(&next_u32.to_le_bytes())?;
        *write_pos += 4;
    }
    Ok(())
}

use std::collections::HashMap;
use std::path::Path;

use hdf5_pure::{
    AttrValue, ChunkCacheConfig, Dataset as H5Dataset, Datatype, DatatypeByteOrder,
    Error as H5Error, File as H5File, FileAccessProperties, FormatError as H5FormatError, Layout,
    MetadataCacheConfig,
};

use crate::band::ByteOrder;
use crate::error::{ComposatError, Result};
use crate::geo::SweepAxis;
use crate::store::{AtomicStoreStats, BlockCacheKey, SharedBlockCache};

/// Default metadata budget per open HDF5 file handle (2 MiB, sufficient for single-band NetCDF-4 files).
pub(crate) const DEFAULT_HDF5_METADATA_CACHE_BYTES: usize = 2 * 1024 * 1024;

/// Sentinel magnitude above which NetCDF-4 floating-point values are treated as fill values
/// (e.g. `NC_FILL_FLOAT = 9.96920997e+36`).
const NC_FLOAT_FILL_THRESHOLD: f64 = 1e30;

/// Open an HDF5/NetCDF-4 file in streaming mode with `hdf5-pure`'s raw chunk cache disabled
/// so decoded `u16` chunks live exclusively in `composat`'s global `SharedBlockCache`.
pub(crate) fn open_hdf5_streaming(path: &Path) -> Result<H5File> {
    let props = FileAccessProperties::new()
        .with_metadata_cache(MetadataCacheConfig::new(DEFAULT_HDF5_METADATA_CACHE_BYTES))
        .with_chunk_cache(
            ChunkCacheConfig::new()
                .with_max_bytes(0)
                .with_max_slots(0)
                .with_index_cache(true),
        );
    H5File::open_streaming_with_options(path, props).map_err(|e| h5_err(path, e))
}

#[inline]
pub(crate) fn h5_err(path: &Path, err: impl std::fmt::Display) -> ComposatError {
    ComposatError::Hdf5 {
        path: path.to_path_buf(),
        message: err.to_string(),
    }
}

pub(crate) fn attr_f64(attrs: &HashMap<String, AttrValue>, key: &str) -> Option<f64> {
    let v = attrs.get(key)?;
    v.as_f64()
        .or_else(|| v.as_i64().map(|x| x as f64))
        .or_else(|| v.as_u64().map(|x| x as f64))
}

pub(crate) fn attr_i64(attrs: &HashMap<String, AttrValue>, key: &str) -> Option<i64> {
    let v = attrs.get(key)?;
    v.as_i64()
        .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
}

pub(crate) fn attr_i64_pair(attrs: &HashMap<String, AttrValue>, key: &str) -> Option<(i64, i64)> {
    let v = attrs.get(key)?;
    let vals = v.to_i64s()?;
    if vals.len() == 2 {
        Some((vals[0], vals[1]))
    } else {
        None
    }
}

pub(crate) fn attr_str<'a>(attrs: &'a HashMap<String, AttrValue>, key: &str) -> Option<&'a str> {
    attrs.get(key)?.as_str()
}

/// Read an optional scalar dataset widened to `f64`, returning `Ok(None)` if missing or empty.
pub(crate) fn read_scalar_f64(file: &H5File, path: &Path, name: &str) -> Result<Option<f64>> {
    match file.dataset(name) {
        Ok(ds) => {
            let vals = ds.read_f64().map_err(|e| h5_err(path, e))?;
            Ok(vals.first().copied())
        }
        Err(H5Error::Format(H5FormatError::PathNotFound(_))) => Ok(None),
        Err(e) => Err(h5_err(path, e)),
    }
}

/// Read an optional scalar dataset widened to `f64`, filtering out `_FillValue` matches
/// as well as non-finite values and NetCDF-4 float fill sentinels (`|v| >= 1e30`).
pub(crate) fn read_valid_scalar_f64(file: &H5File, path: &Path, name: &str) -> Result<Option<f64>> {
    let ds = match file.dataset(name) {
        Ok(ds) => ds,
        Err(H5Error::Format(H5FormatError::PathNotFound(_))) => return Ok(None),
        Err(e) => return Err(h5_err(path, e)),
    };
    let vals = ds.read_f64().map_err(|e| h5_err(path, e))?;
    let Some(&val) = vals.first() else {
        return Ok(None);
    };
    if !val.is_finite() || val.abs() >= NC_FLOAT_FILL_THRESHOLD {
        return Ok(None);
    }
    if let Ok(attrs) = ds.attrs() {
        if let Some(fill) = attr_f64(&attrs, "_FillValue") {
            if fill.is_finite() && (val == fill || (fill != 0.0 && ((val - fill) / fill).abs() < 1e-6))
            {
                return Ok(None);
            }
        }
    }
    Ok(Some(val))
}

/// Parsed CF-convention geostationary projection attributes from an HDF5/NetCDF-4 dataset.
pub(crate) struct Hdf5GeosProjAttrs {
    pub sub_lon_deg: f64,
    pub h_m: f64,
    pub r_eq_km: f64,
    pub r_pol_km: f64,
    pub r_s_km: f64,
    pub sweep: SweepAxis,
}

/// Parse CF geostationary projection attributes from `dataset_path`.
pub(crate) fn parse_cf_geos_projection(
    file: &H5File,
    path: &Path,
    dataset_path: &str,
    default_sweep: SweepAxis,
) -> Result<Hdf5GeosProjAttrs> {
    let proj_ds = file.dataset(dataset_path).map_err(|e| h5_err(path, e))?;
    let proj_attrs = proj_ds.attrs().map_err(|e| h5_err(path, e))?;
    let sub_lon_deg = attr_f64(&proj_attrs, "longitude_of_projection_origin")
        .ok_or_else(|| h5_err(path, "missing longitude_of_projection_origin"))?;
    let h_m = attr_f64(&proj_attrs, "perspective_point_height")
        .ok_or_else(|| h5_err(path, "missing perspective_point_height"))?;
    let a_m = attr_f64(&proj_attrs, "semi_major_axis")
        .ok_or_else(|| h5_err(path, "missing semi_major_axis"))?;
    let b_m = attr_f64(&proj_attrs, "semi_minor_axis")
        .ok_or_else(|| h5_err(path, "missing semi_minor_axis"))?;
    let sweep = match attr_str(&proj_attrs, "sweep_angle_axis")
        .and_then(|s| s.trim().chars().next())
    {
        Some(c) => SweepAxis::from_char(c).ok_or_else(|| {
            h5_err(
                path,
                format!("unsupported sweep_angle_axis '{c}' (expected 'x' or 'y')"),
            )
        })?,
        None => default_sweep,
    };
    Ok(Hdf5GeosProjAttrs {
        sub_lon_deg,
        h_m,
        r_eq_km: a_m / 1000.0,
        r_pol_km: b_m / 1000.0,
        r_s_km: (h_m + a_m) / 1000.0,
        sweep,
    })
}

/// Bucket a sub-satellite pixel step (in meters) to a nominal sensor resolution.
pub(crate) fn nominal_resolution_from_step_m(step_m: f64) -> u32 {
    if step_m < 750.0 {
        500
    } else if step_m < 1500.0 {
        1000
    } else if step_m < 3000.0 {
        2000
    } else {
        ((step_m / 100.0).round().max(1.0) as u32) * 100
    }
}

/// Extract positive 2D `(chunk_h, chunk_w)` from an HDF5 dataset's chunked layout, if present.
pub(crate) fn chunk_shape_2d(dataset: &H5Dataset, path: &Path) -> Result<Option<(usize, usize)>> {
    match dataset.layout().map_err(|e| h5_err(path, e))? {
        Layout::Chunked { chunk_shape, .. } if chunk_shape.len() == 2 => {
            let ch = chunk_shape[0] as usize;
            let cw = chunk_shape[1] as usize;
            if ch > 0 && cw > 0 {
                Ok(Some((ch, cw)))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

/// Validate that `dt` is a 16-bit integer `FixedPoint` datatype and resolve `_Unsigned`
/// into `(byte_order, signed_raw)`.
pub(crate) fn parse_u16_encoding(
    path: &Path,
    dt: &Datatype,
    attrs: &HashMap<String, AttrValue>,
    var_name: &str,
) -> Result<(ByteOrder, bool)> {
    let (bo, dt_signed) = match dt {
        Datatype::FixedPoint(fp) => {
            if fp.size().get() != 2 {
                return Err(h5_err(
                    path,
                    format!(
                        "expected 16-bit integer {var_name} datatype, got {} bytes",
                        fp.size()
                    ),
                ));
            }
            let bo = match fp.byte_order() {
                DatatypeByteOrder::LittleEndian => ByteOrder::LittleEndian,
                DatatypeByteOrder::BigEndian => ByteOrder::BigEndian,
                other => {
                    return Err(h5_err(
                        path,
                        format!("unsupported {var_name} byte order {other:?}"),
                    ));
                }
            };
            (bo, fp.layout().signed())
        }
        other => {
            return Err(h5_err(
                path,
                format!("expected FixedPoint {var_name} datatype, got {other:?}"),
            ));
        }
    };
    let unsigned_attr = attr_str(attrs, "_Unsigned")
        .map(|s| s.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    Ok((bo, dt_signed && !unsigned_attr))
}

/// Read a 2D `[y..y+h, x..x+w]` window from an HDF5 16-bit dataset and decode into native `u16`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_h5_u16_region(
    dataset: &H5Dataset,
    path: &Path,
    var_name: &str,
    byte_order: ByteOrder,
    y: usize,
    x: usize,
    h: usize,
    w: usize,
    dst: &mut [u16],
) -> Result<()> {
    let expected_bytes = h * w * 2;
    let raw = dataset
        .read_raw_region(&[y as u64, x as u64], &[h as u64, w as u64])
        .map_err(|e| h5_err(path, e))?;
    if raw.len() != expected_bytes {
        return Err(h5_err(
            path,
            format!(
                "{var_name} read_raw_region({y},{x},{h},{w}) returned {} bytes, expected {expected_bytes}",
                raw.len()
            ),
        ));
    }
    byte_order.decode_u16_slice(&raw, dst);
    Ok(())
}

/// Return `Some((ch, cw))` when caching is enabled and a single decoded chunk fits within the budget.
pub(crate) fn chunk_fits_cache(
    cache: &SharedBlockCache,
    dataset_height: usize,
    dataset_width: usize,
    chunk_shape: Option<(usize, usize)>,
) -> Option<(usize, usize)> {
    if !cache.is_enabled() {
        return None;
    }
    let (ch, cw) = chunk_shape?;
    let max_h = ch.min(dataset_height);
    let max_w = cw.min(dataset_width);
    if max_h.saturating_mul(max_w).saturating_mul(2) <= cache.budget_bytes() {
        Some((ch, cw))
    } else {
        None
    }
}

pub(crate) struct ChunkedCacheParams<'a> {
    pub band_slot: u32,
    pub part_idx: u32,
    pub dataset_height: usize,
    pub dataset_width: usize,
    pub chunk_shape: (usize, usize),
    pub cache: &'a SharedBlockCache,
    pub stats: &'a AtomicStoreStats,
}

/// Read rows `[local_y0..local_y1)` and columns `[x..x+w)` through `SharedBlockCache`,
/// invoking `read_region` lazily on cache misses and mapping dataset rows via `map_dst_row`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_chunked_u16_cached(
    params: &ChunkedCacheParams<'_>,
    local_y0: usize,
    local_y1: usize,
    x: usize,
    w: usize,
    dst: &mut [u16],
    map_dst_row: impl Fn(usize) -> usize,
    read_region: impl Fn(usize, usize, usize, usize, &mut [u16]) -> Result<()>,
) -> Result<()> {
    let (ch, cw) = params.chunk_shape;
    let end_x = x + w;
    let num_cx = params.dataset_width.div_ceil(cw);
    let cy0 = local_y0 / ch;
    let cy1 = (local_y1 - 1) / ch;
    let cx0 = x / cw;
    let cx1 = (end_x - 1) / cw;

    for cy in cy0..=cy1 {
        let chunk_y0 = cy * ch;
        let cur_h = (params.dataset_height - chunk_y0).min(ch);
        let ov_ly0 = local_y0.max(chunk_y0);
        let ov_ly1 = local_y1.min(chunk_y0 + cur_h);

        for cx in cx0..=cx1 {
            let chunk_x0 = cx * cw;
            let cur_w = (params.dataset_width - chunk_x0).min(cw);
            let ov_x0 = x.max(chunk_x0);
            let ov_x1 = end_x.min(chunk_x0 + cur_w);

            let key = BlockCacheKey {
                band_slot: params.band_slot,
                part_idx: params.part_idx,
                block_idx: (cy * num_cx + cx) as u32,
            };

            let (chunk_data, hit) = params.cache.get_or_load(key, || {
                let mut decoded = vec![0u16; cur_h * cur_w];
                read_region(chunk_y0, chunk_x0, cur_h, cur_w, &mut decoded)?;
                params.stats.record_segment_decompressed();
                Ok(decoded.into())
            })?;
            if hit {
                params.stats.record_lru_hit();
            } else {
                params.stats.record_lru_miss();
            }

            let copy_w = ov_x1 - ov_x0;
            let src_col = ov_x0 - chunk_x0;
            let dst_col = ov_x0 - x;
            for local_row in ov_ly0..ov_ly1 {
                let dst_row = map_dst_row(local_row);
                let src_off = (local_row - chunk_y0) * cur_w + src_col;
                let dst_off = dst_row * w + dst_col;
                dst[dst_off..dst_off + copy_w]
                    .copy_from_slice(&chunk_data[src_off..src_off + copy_w]);
            }
        }
    }

    Ok(())
}

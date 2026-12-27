use std::path::Path;

use hdf5_reader::error::Error as H5Error;
use hdf5_reader::{
    Attribute as H5Attribute, ByteOrder as H5ByteOrder, Dataset as H5Dataset, Datatype, H5Type,
    Hdf5File as H5File, OpenOptions as H5OpenOptions, SliceInfo, SliceInfoElem,
};

use crate::band::ByteOrder;
use crate::error::{ComposatError, Result};
use crate::geo::SweepAxis;
use crate::store::{AtomicStoreStats, BlockCacheKey, SharedBlockCache};

/// Sentinel magnitude above which NetCDF-4 floating-point values are treated as fill values
/// (e.g. `NC_FILL_FLOAT = 9.96920997e+36`).
const NC_FLOAT_FILL_THRESHOLD: f64 = 1e30;

/// Open an HDF5/NetCDF-4 file in range-backed mode with `hdf5-reader`'s internal chunk cache
/// disabled (which also disables its 32 MiB hot-dataset copy) so decoded `u16` chunks live
/// exclusively in `composat`'s global `SharedBlockCache` while per-dataset B-tree index LRU caches
/// remain active.
pub(crate) fn open_hdf5_streaming(path: &Path) -> Result<H5File> {
    let opts = H5OpenOptions::default()
        .with_chunk_cache_bytes(0)
        .with_chunk_cache_slots(0);
    H5File::open_with_options(path, opts).map_err(|e| h5_err(path, e))
}

#[inline]
pub(crate) fn h5_err(path: &Path, err: impl std::fmt::Display) -> ComposatError {
    ComposatError::Hdf5 {
        path: path.to_path_buf(),
        message: err.to_string(),
    }
}

/// Return `true` when `err` represents a missing HDF5 dataset, group, or attribute,
/// recursively unwrapping `Error::Context` wrappers added by `hdf5-reader`.
pub(crate) fn is_h5_not_found(err: &H5Error) -> bool {
    match err {
        H5Error::DatasetNotFound(_) | H5Error::GroupNotFound(_) | H5Error::AttributeNotFound(_) => {
            true
        }
        H5Error::Context { source, .. } => is_h5_not_found(source),
        _ => false,
    }
}

#[inline]
fn find_attr<'a>(attrs: &'a [H5Attribute], key: &str) -> Option<&'a H5Attribute> {
    attrs.iter().find(|a| a.name == key)
}

pub(crate) fn attr_f64(attrs: &[H5Attribute], key: &str) -> Option<f64> {
    let attr = find_attr(attrs, key)?;
    match &attr.datatype {
        Datatype::FloatingPoint { size: 4, .. } => attr.read_scalar::<f32>().ok().map(|v| v as f64),
        Datatype::FloatingPoint { size: 8, .. } => attr.read_scalar::<f64>().ok(),
        Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => attr.read_scalar::<i8>().ok().map(|v| v as f64),
        Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => attr.read_scalar::<u8>().ok().map(|v| v as f64),
        Datatype::FixedPoint {
            size: 2,
            signed: true,
            ..
        } => attr.read_scalar::<i16>().ok().map(|v| v as f64),
        Datatype::FixedPoint {
            size: 2,
            signed: false,
            ..
        } => attr.read_scalar::<u16>().ok().map(|v| v as f64),
        Datatype::FixedPoint {
            size: 4,
            signed: true,
            ..
        } => attr.read_scalar::<i32>().ok().map(|v| v as f64),
        Datatype::FixedPoint {
            size: 4,
            signed: false,
            ..
        } => attr.read_scalar::<u32>().ok().map(|v| v as f64),
        Datatype::FixedPoint {
            size: 8,
            signed: true,
            ..
        } => attr.read_scalar::<i64>().ok().map(|v| v as f64),
        Datatype::FixedPoint {
            size: 8,
            signed: false,
            ..
        } => attr.read_scalar::<u64>().ok().map(|v| v as f64),
        _ => None,
    }
}

pub(crate) fn attr_i64(attrs: &[H5Attribute], key: &str) -> Option<i64> {
    let attr = find_attr(attrs, key)?;
    match &attr.datatype {
        Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => attr.read_scalar::<i8>().ok().map(i64::from),
        Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => attr.read_scalar::<u8>().ok().map(i64::from),
        Datatype::FixedPoint {
            size: 2,
            signed: true,
            ..
        } => attr.read_scalar::<i16>().ok().map(i64::from),
        Datatype::FixedPoint {
            size: 2,
            signed: false,
            ..
        } => attr.read_scalar::<u16>().ok().map(i64::from),
        Datatype::FixedPoint {
            size: 4,
            signed: true,
            ..
        } => attr.read_scalar::<i32>().ok().map(i64::from),
        Datatype::FixedPoint {
            size: 4,
            signed: false,
            ..
        } => attr.read_scalar::<u32>().ok().map(i64::from),
        Datatype::FixedPoint {
            size: 8,
            signed: true,
            ..
        } => attr.read_scalar::<i64>().ok(),
        Datatype::FixedPoint {
            size: 8,
            signed: false,
            ..
        } => attr.read_scalar::<u64>().ok().and_then(|u| i64::try_from(u).ok()),
        _ => None,
    }
}

pub(crate) fn attr_i64_pair(attrs: &[H5Attribute], key: &str) -> Option<(i64, i64)> {
    let attr = find_attr(attrs, key)?;
    macro_rules! read_pair {
        ($ty:ty, $conv:expr) => {{
            let vals = attr.read_1d::<$ty>().ok()?;
            if vals.len() == 2 {
                Some(($conv(vals[0])?, $conv(vals[1])?))
            } else {
                None
            }
        }};
    }
    match &attr.datatype {
        Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => read_pair!(i8, |v: i8| Some(i64::from(v))),
        Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => read_pair!(u8, |v: u8| Some(i64::from(v))),
        Datatype::FixedPoint {
            size: 2,
            signed: true,
            ..
        } => read_pair!(i16, |v: i16| Some(i64::from(v))),
        Datatype::FixedPoint {
            size: 2,
            signed: false,
            ..
        } => read_pair!(u16, |v: u16| Some(i64::from(v))),
        Datatype::FixedPoint {
            size: 4,
            signed: true,
            ..
        } => read_pair!(i32, |v: i32| Some(i64::from(v))),
        Datatype::FixedPoint {
            size: 4,
            signed: false,
            ..
        } => read_pair!(u32, |v: u32| Some(i64::from(v))),
        Datatype::FixedPoint {
            size: 8,
            signed: true,
            ..
        } => read_pair!(i64, Some),
        Datatype::FixedPoint {
            size: 8,
            signed: false,
            ..
        } => read_pair!(u64, |v: u64| i64::try_from(v).ok()),
        _ => None,
    }
}

pub(crate) fn attr_string(attrs: &[H5Attribute], key: &str) -> Option<String> {
    find_attr(attrs, key)?.read_string().ok()
}

/// Read a numeric HDF5 dataset and widen every element to `f64`.
pub(crate) fn read_dataset_f64(ds: &H5Dataset, path: &Path) -> Result<Vec<f64>> {
    macro_rules! read_as_f64 {
        ($ty:ty) => {{
            let arr = ds.read_array::<$ty>().map_err(|e| h5_err(path, e))?;
            Ok(arr.into_iter().map(|v| v as f64).collect())
        }};
    }
    match ds.dtype() {
        Datatype::FloatingPoint { size: 4, .. } => read_as_f64!(f32),
        Datatype::FloatingPoint { size: 8, .. } => {
            let arr = ds.read_array::<f64>().map_err(|e| h5_err(path, e))?;
            Ok(arr.into_iter().collect())
        }
        Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => read_as_f64!(i8),
        Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => read_as_f64!(u8),
        Datatype::FixedPoint {
            size: 2,
            signed: true,
            ..
        } => read_as_f64!(i16),
        Datatype::FixedPoint {
            size: 2,
            signed: false,
            ..
        } => read_as_f64!(u16),
        Datatype::FixedPoint {
            size: 4,
            signed: true,
            ..
        } => read_as_f64!(i32),
        Datatype::FixedPoint {
            size: 4,
            signed: false,
            ..
        } => read_as_f64!(u32),
        Datatype::FixedPoint {
            size: 8,
            signed: true,
            ..
        } => read_as_f64!(i64),
        Datatype::FixedPoint {
            size: 8,
            signed: false,
            ..
        } => read_as_f64!(u64),
        other => Err(h5_err(
            path,
            format!("unsupported numeric datatype {other:?} for dataset '{}'", ds.name()),
        )),
    }
}

/// Read an integer HDF5 dataset and convert every element to `i32` (checked for wider types).
pub(crate) fn read_dataset_i32(ds: &H5Dataset, path: &Path) -> Result<Vec<i32>> {
    macro_rules! read_checked_i32 {
        ($ty:ty) => {{
            let arr = ds.read_array::<$ty>().map_err(|e| h5_err(path, e))?;
            arr.into_iter()
                .map(|v| {
                    i32::try_from(v).map_err(|_| {
                        h5_err(
                            path,
                            format!(
                                "value {v} in dataset '{}' exceeds i32 range",
                                ds.name()
                            ),
                        )
                    })
                })
                .collect()
        }};
    }
    match ds.dtype() {
        Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => {
            let arr = ds.read_array::<i8>().map_err(|e| h5_err(path, e))?;
            Ok(arr.into_iter().map(i32::from).collect())
        }
        Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => {
            let arr = ds.read_array::<u8>().map_err(|e| h5_err(path, e))?;
            Ok(arr.into_iter().map(i32::from).collect())
        }
        Datatype::FixedPoint {
            size: 2,
            signed: true,
            ..
        } => {
            let arr = ds.read_array::<i16>().map_err(|e| h5_err(path, e))?;
            Ok(arr.into_iter().map(i32::from).collect())
        }
        Datatype::FixedPoint {
            size: 2,
            signed: false,
            ..
        } => {
            let arr = ds.read_array::<u16>().map_err(|e| h5_err(path, e))?;
            Ok(arr.into_iter().map(i32::from).collect())
        }
        Datatype::FixedPoint {
            size: 4,
            signed: true,
            ..
        } => {
            let arr = ds.read_array::<i32>().map_err(|e| h5_err(path, e))?;
            Ok(arr.into_iter().collect())
        }
        Datatype::FixedPoint {
            size: 4,
            signed: false,
            ..
        } => read_checked_i32!(u32),
        Datatype::FixedPoint {
            size: 8,
            signed: true,
            ..
        } => read_checked_i32!(i64),
        Datatype::FixedPoint {
            size: 8,
            signed: false,
            ..
        } => read_checked_i32!(u64),
        other => Err(h5_err(
            path,
            format!("unsupported integer datatype {other:?} for dataset '{}'", ds.name()),
        )),
    }
}

/// Read an optional scalar dataset widened to `f64`, returning `Ok(None)` if missing or empty.
pub(crate) fn read_scalar_f64(file: &H5File, path: &Path, name: &str) -> Result<Option<f64>> {
    match file.dataset(name) {
        Ok(ds) => {
            let vals = read_dataset_f64(&ds, path)?;
            Ok(vals.first().copied())
        }
        Err(e) if is_h5_not_found(&e) => Ok(None),
        Err(e) => Err(h5_err(path, e)),
    }
}

/// Read an optional scalar dataset widened to `f64`, filtering out `_FillValue` matches
/// as well as non-finite values and NetCDF-4 float fill sentinels (`|v| >= 1e30`).
pub(crate) fn read_valid_scalar_f64(file: &H5File, path: &Path, name: &str) -> Result<Option<f64>> {
    let ds = match file.dataset(name) {
        Ok(ds) => ds,
        Err(e) if is_h5_not_found(&e) => return Ok(None),
        Err(e) => return Err(h5_err(path, e)),
    };
    let vals = read_dataset_f64(&ds, path)?;
    let Some(&val) = vals.first() else {
        return Ok(None);
    };
    if !val.is_finite() || val.abs() >= NC_FLOAT_FILL_THRESHOLD {
        return Ok(None);
    }
    let attrs = ds.attributes();
    if let Some(fill) = attr_f64(&attrs, "_FillValue") {
        if fill.is_finite() && (val == fill || (fill != 0.0 && ((val - fill) / fill).abs() < 1e-6))
        {
            return Ok(None);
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
    let proj_attrs = proj_ds.attributes();
    let sub_lon_deg = attr_f64(&proj_attrs, "longitude_of_projection_origin")
        .ok_or_else(|| h5_err(path, "missing longitude_of_projection_origin"))?;
    let h_m = attr_f64(&proj_attrs, "perspective_point_height")
        .ok_or_else(|| h5_err(path, "missing perspective_point_height"))?;
    let a_m = attr_f64(&proj_attrs, "semi_major_axis")
        .ok_or_else(|| h5_err(path, "missing semi_major_axis"))?;
    let b_m = attr_f64(&proj_attrs, "semi_minor_axis")
        .ok_or_else(|| h5_err(path, "missing semi_minor_axis"))?;
    let sweep = match attr_string(&proj_attrs, "sweep_angle_axis")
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
pub(crate) fn chunk_shape_2d(dataset: &H5Dataset) -> Option<(usize, usize)> {
    match dataset.chunks() {
        Some(dims) if dims.len() == 2 => {
            let ch = dims[0] as usize;
            let cw = dims[1] as usize;
            if ch > 0 && cw > 0 {
                Some((ch, cw))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Validate that `dt` is a 16-bit integer `FixedPoint` datatype and resolve `_Unsigned`
/// into `(byte_order, signed_raw)`.
pub(crate) fn parse_u16_encoding(
    path: &Path,
    dt: &Datatype,
    attrs: &[H5Attribute],
    var_name: &str,
) -> Result<(ByteOrder, bool)> {
    let (bo, dt_signed) = match dt {
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } => {
            if *size != 2 {
                return Err(h5_err(
                    path,
                    format!("expected 16-bit integer {var_name} datatype, got {size} bytes"),
                ));
            }
            let bo = match *byte_order {
                H5ByteOrder::LittleEndian => ByteOrder::LittleEndian,
                H5ByteOrder::BigEndian => ByteOrder::BigEndian,
                #[allow(unreachable_patterns)]
                other => {
                    return Err(h5_err(
                        path,
                        format!("unsupported {var_name} byte order {other:?}"),
                    ));
                }
            };
            (bo, *signed)
        }
        other => {
            return Err(h5_err(
                path,
                format!("expected FixedPoint {var_name} datatype, got {other:?}"),
            ));
        }
    };
    let unsigned_attr = attr_string(attrs, "_Unsigned")
        .map(|s| s.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    Ok((bo, dt_signed && !unsigned_attr))
}

/// Zero-unsafe raw 16-bit fixed-point element that accepts both signed (`i16` + `_Unsigned="true"`
/// in GOES-R ABI) and unsigned (`u16` in MTG FCI) 2-byte HDF5 datasets in either endianness.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct RawU16(u16);

impl H5Type for RawU16 {
    fn hdf5_type() -> Datatype {
        Datatype::FixedPoint {
            size: 2,
            signed: false,
            byte_order: if cfg!(target_endian = "little") {
                H5ByteOrder::LittleEndian
            } else {
                H5ByteOrder::BigEndian
            },
        }
    }

    fn from_bytes(bytes: &[u8], dtype: &Datatype) -> std::result::Result<Self, H5Error> {
        match dtype {
            Datatype::FixedPoint {
                size: 2,
                byte_order,
                ..
            } => {
                if bytes.len() < 2 {
                    return Err(H5Error::InvalidData(format!(
                        "expected 2 bytes for RawU16, got {}",
                        bytes.len()
                    )));
                }
                let pair = [bytes[0], bytes[1]];
                match *byte_order {
                    H5ByteOrder::LittleEndian => Ok(RawU16(u16::from_le_bytes(pair))),
                    H5ByteOrder::BigEndian => Ok(RawU16(u16::from_be_bytes(pair))),
                    #[allow(unreachable_patterns)]
                    other => Err(H5Error::UnsupportedEncoding(format!(
                        "unsupported 16-bit integer byte order {other:?}"
                    ))),
                }
            }
            other => Err(H5Error::TypeMismatch {
                expected: "16-bit FixedPoint".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }

    fn element_size(_dtype: &Datatype) -> usize {
        2
    }

    fn decode_vec(
        raw: &[u8],
        dtype: &Datatype,
        count: usize,
    ) -> Option<std::result::Result<Vec<Self>, H5Error>> {
        match dtype {
            Datatype::FixedPoint {
                size: 2,
                byte_order,
                ..
            } => {
                let total_bytes = count.checked_mul(2)?;
                if raw.len() < total_bytes {
                    return None;
                }
                let bytes = &raw[..total_bytes];
                let values = match *byte_order {
                    H5ByteOrder::LittleEndian => bytes
                        .chunks_exact(2)
                        .map(|c| RawU16(u16::from_le_bytes([c[0], c[1]])))
                        .collect(),
                    H5ByteOrder::BigEndian => bytes
                        .chunks_exact(2)
                        .map(|c| RawU16(u16::from_be_bytes([c[0], c[1]])))
                        .collect(),
                    #[allow(unreachable_patterns)]
                    other => {
                        return Some(Err(H5Error::UnsupportedEncoding(format!(
                            "unsupported 16-bit integer byte order {other:?}"
                        ))));
                    }
                };
                Some(Ok(values))
            }
            _ => None,
        }
    }

    fn native_copy_compatible(_dtype: &Datatype) -> bool {
        false
    }
}

/// Read a 2D `[y..y+h, x..x+w]` window from an HDF5 16-bit dataset and decode into native `u16`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_h5_u16_region(
    dataset: &H5Dataset,
    path: &Path,
    var_name: &str,
    y: usize,
    x: usize,
    h: usize,
    w: usize,
    dst: &mut [u16],
) -> Result<()> {
    let expected = h * w;
    if dst.len() != expected {
        return Err(h5_err(
            path,
            format!(
                "{var_name} destination length {} does not match requested {h}x{w} ({expected})",
                dst.len()
            ),
        ));
    }
    let selection = SliceInfo {
        selections: vec![
            SliceInfoElem::Slice {
                start: y as u64,
                end: (y + h) as u64,
                step: 1,
            },
            SliceInfoElem::Slice {
                start: x as u64,
                end: (x + w) as u64,
                step: 1,
            },
        ],
    };
    let arr = dataset
        .read_slice::<RawU16>(&selection)
        .map_err(|e| h5_err(path, e))?;
    if arr.len() != expected {
        return Err(h5_err(
            path,
            format!(
                "{var_name} read_slice({y},{x},{h},{w}) returned {} elements, expected {expected}",
                arr.len()
            ),
        ));
    }
    for (d, s) in dst.iter_mut().zip(arr.iter()) {
        *d = s.0;
    }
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

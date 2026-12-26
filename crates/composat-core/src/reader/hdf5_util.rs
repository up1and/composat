use std::collections::HashMap;
use std::path::Path;

use hdf5_pure::{
    AttrValue, ChunkCacheConfig, Datatype, DatatypeByteOrder, Error as H5Error, File as H5File,
    FileAccessProperties, FormatError as H5FormatError, MetadataCacheConfig,
};

use crate::band::ByteOrder;
use crate::error::{Result, ComposatError};

/// Default metadata budget per open HDF5 file handle (2 MiB, sufficient for single-band NetCDF-4 files).
pub(crate) const DEFAULT_HDF5_METADATA_CACHE_BYTES: usize = 2 * 1024 * 1024;

/// Sentinel magnitude above which NetCDF-4 floating-point values are treated as fill values
/// (e.g. `NC_FILL_FLOAT = 9.96920997e+36`).
const NC_FLOAT_FILL_THRESHOLD: f64 = 1e30;

/// Open an HDF5/NetCDF-4 file in streaming mode with `hdf5-pure`'s raw chunk cache disabled
/// so decoded `u16` chunks live exclusively in `composat`'s global `SharedBlockCache`.
pub(crate) fn open_hdf5_streaming(path: &Path) -> Result<H5File> {
    open_hdf5_streaming_with_meta_budget(path, DEFAULT_HDF5_METADATA_CACHE_BYTES)
}

/// Open an HDF5/NetCDF-4 file in streaming mode with a caller-specified metadata cache budget
/// and `hdf5-pure`'s raw chunk cache disabled.
pub(crate) fn open_hdf5_streaming_with_meta_budget(
    path: &Path,
    meta_cache_bytes: usize,
) -> Result<H5File> {
    let props = FileAccessProperties::new()
        .with_metadata_cache(MetadataCacheConfig::new(meta_cache_bytes))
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

/// Validate that `dt` is a 16-bit integer `FixedPoint` datatype and return `(byte_order, signed)`.
pub(crate) fn parse_u16_datatype(
    path: &Path,
    dt: &Datatype,
    var_name: &str,
) -> Result<(ByteOrder, bool)> {
    match dt {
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
            Ok((bo, fp.layout().signed()))
        }
        other => Err(h5_err(
            path,
            format!("expected FixedPoint {var_name} datatype, got {other:?}"),
        )),
    }
}

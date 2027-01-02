use std::borrow::Cow;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use hdf5_reader::error::Error as H5Error;
use hdf5_reader::{
    Attribute as H5Attribute, ByteOrder as H5ByteOrder, Dataset as H5Dataset, Datatype, H5Type,
    Hdf5File as H5File, OpenOptions as H5OpenOptions, SliceInfo, SliceInfoElem,
};
use quick_cache::sync::Cache as QuickCache;

use crate::band::{
    BandKey, BandMeta, ByteOrder, CalibMode, CalibrationLut, CalibrationTarget, PhysicalQuantity,
};
use crate::error::{ComposatError, Result};
use crate::geo::{AreaDefinition, GeosProjection, SweepAxis};
use crate::reader::{validate_read_rect, BandAccessPattern, BandSource};
use crate::store::{
    evict_cache_dir_over_limit, AtomicStoreStats, BandStoreContext, BlockCacheKey,
    PersistentCacheKey, PersistentU16Mmap, PersistentU16Writer, SharedBlockCache,
};

/// Sentinel magnitude above which NetCDF-4 floating-point values are treated as fill values.
const NC_FLOAT_FILL_THRESHOLD: f64 = 1e30;

/// Maximum decoded chunk bytes allowed by default in `hdf5-reader` (256 MiB).
pub(crate) const DEFAULT_MAX_HDF5_CHUNK_BYTES: usize = 256 * 1024 * 1024;

/// Maximum decoded selection bytes allowed in a single `hdf5-reader` read call (512 MiB).
pub(crate) const MAX_HDF5_READ_BYTES: usize = 512 * 1024 * 1024;

/// Maximum number of cached `H5Dataset` handles kept per open HDF5 file in [`Hdf5FilePool`].
const DATASET_CACHE_PER_FILE: usize = 32;

/// Open an HDF5/NetCDF-4 file in streaming range-backed mode with custom chunk and read byte
/// limits and `hdf5-reader`'s internal chunk cache disabled.
pub(crate) fn open_hdf5_streaming_with_limits(
    path: &Path,
    max_chunk_bytes: usize,
    max_read_bytes: usize,
) -> Result<H5File> {
    let opts = H5OpenOptions::default()
        .with_chunk_cache_bytes(0)
        .with_chunk_cache_slots(1)
        .with_max_chunk_bytes(max_chunk_bytes)
        .with_max_read_bytes(max_read_bytes);
    H5File::open_with_options(path, opts).map_err(|e| h5_err(path, e))
}

/// Open an HDF5/NetCDF-4 file in streaming range-backed mode with `hdf5-reader`'s internal
/// chunk cache disabled so decoded `u16` chunks live exclusively in `composat`'s `SharedBlockCache`.
pub(crate) fn open_hdf5_streaming(path: &Path) -> Result<H5File> {
    open_hdf5_streaming_with_limits(path, DEFAULT_MAX_HDF5_CHUNK_BYTES, MAX_HDF5_READ_BYTES)
}

#[inline]
pub(crate) fn h5_err(path: &Path, err: impl std::fmt::Display) -> ComposatError {
    ComposatError::Hdf5 { path: path.to_path_buf(), message: err.to_string() }
}

pub(crate) fn is_h5_not_found(err: &H5Error) -> bool {
    match err {
        H5Error::DatasetNotFound(_) | H5Error::GroupNotFound(_) | H5Error::AttributeNotFound(_) => true,
        H5Error::Context { source, .. } => is_h5_not_found(source),
        _ => false,
    }
}

pub(crate) fn dir_has_matching_file(dir: &Path, pred: fn(&Path) -> bool) -> bool {
    dir.is_dir() && fs::read_dir(dir).ok().is_some_and(|rd| rd.filter_map(|e| e.ok()).any(|e| pred(&e.path())))
}

pub(crate) fn collect_sorted_files(dir: &Path, pred: fn(&Path) -> bool) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if pred(&path) { paths.push(path); }
    }
    paths.sort();
    Ok(paths)
}

#[inline]
fn find_attr<'a>(attrs: &'a [H5Attribute], key: &str) -> Option<&'a H5Attribute> {
    attrs.iter().find(|a| a.name == key)
}

macro_rules! match_h5_int {
    ($dtype:expr, $ty:ident => $body:expr, _ => $fallback:expr $(,)?) => {
        match $dtype {
            Datatype::FixedPoint { size: 1, signed: true, .. } => { type $ty = i8; $body }
            Datatype::FixedPoint { size: 1, signed: false, .. } => { type $ty = u8; $body }
            Datatype::FixedPoint { size: 2, signed: true, .. } => { type $ty = i16; $body }
            Datatype::FixedPoint { size: 2, signed: false, .. } => { type $ty = u16; $body }
            Datatype::FixedPoint { size: 4, signed: true, .. } => { type $ty = i32; $body }
            Datatype::FixedPoint { size: 4, signed: false, .. } => { type $ty = u32; $body }
            Datatype::FixedPoint { size: 8, signed: true, .. } => { type $ty = i64; $body }
            Datatype::FixedPoint { size: 8, signed: false, .. } => { type $ty = u64; $body }
            _ => $fallback,
        }
    };
}

macro_rules! match_h5_numeric {
    ($dtype:expr, $ty:ident => $body:expr, _ => $fallback:expr $(,)?) => {
        match $dtype {
            Datatype::FloatingPoint { size: 4, .. } => { type $ty = f32; $body }
            Datatype::FloatingPoint { size: 8, .. } => { type $ty = f64; $body }
            other => match_h5_int!(other, $ty => $body, _ => $fallback),
        }
    };
}

pub(crate) fn attr_f64(attrs: &[H5Attribute], key: &str) -> Option<f64> {
    let attr = find_attr(attrs, key)?;
    match_h5_numeric!(&attr.datatype, T => attr.read_scalar::<T>().ok().map(|v| v as f64), _ => None)
}

pub(crate) fn attr_i64(attrs: &[H5Attribute], key: &str) -> Option<i64> {
    let attr = find_attr(attrs, key)?;
    match_h5_int!(&attr.datatype, T => attr.read_scalar::<T>().ok().and_then(|v| i64::try_from(v).ok()), _ => None)
}

pub(crate) fn attr_i64_pair(attrs: &[H5Attribute], key: &str) -> Option<(i64, i64)> {
    let attr = find_attr(attrs, key)?;
    match_h5_int!(
        &attr.datatype,
        T => {
            let vals = attr.read_1d::<T>().ok()?;
            (vals.len() == 2).then(|| Some((i64::try_from(vals[0]).ok()?, i64::try_from(vals[1]).ok()?))).flatten()
        },
        _ => None,
    )
}

pub(crate) fn attr_string(attrs: &[H5Attribute], key: &str) -> Option<String> {
    find_attr(attrs, key)?.read_string().ok()
}

pub(crate) fn read_dataset_f64(ds: &H5Dataset, path: &Path) -> Result<Vec<f64>> {
    let dtype = ds.dtype();
    match_h5_numeric!(
        dtype,
        T => Ok(ds.read_array::<T>().map_err(|e| h5_err(path, e))?.into_iter().map(|v| v as f64).collect()),
        _ => Err(h5_err(path, format!("unsupported numeric datatype {dtype:?} for dataset '{}'", ds.name()))),
    )
}

pub(crate) fn read_dataset_i32(ds: &H5Dataset, path: &Path) -> Result<Vec<i32>> {
    let dtype = ds.dtype();
    match_h5_int!(
        dtype,
        T => ds.read_array::<T>().map_err(|e| h5_err(path, e))?.into_iter()
            .map(|v| i32::try_from(v).map_err(|_| h5_err(path, format!("value {v} in dataset '{}' exceeds i32 range", ds.name()))))
            .collect(),
        _ => Err(h5_err(path, format!("unsupported integer datatype {dtype:?} for dataset '{}'", ds.name()))),
    )
}

#[inline]
pub(crate) fn is_h5_fill_f64(val: f64, fill: Option<f64>) -> bool {
    !val.is_finite()
        || val.abs() >= NC_FLOAT_FILL_THRESHOLD
        || fill.is_some_and(|f| f.is_finite() && (val == f || (f != 0.0 && ((val - f) / f).abs() < 1e-6)))
}

pub(crate) fn read_valid_scalar_f64(file: &H5File, path: &Path, name: &str) -> Result<Option<f64>> {
    let ds = match file.dataset(name) {
        Ok(ds) => ds,
        Err(e) if is_h5_not_found(&e) => return Ok(None),
        Err(e) => return Err(h5_err(path, e)),
    };
    let Some(&val) = read_dataset_f64(&ds, path)?.first() else { return Ok(None); };
    Ok((!is_h5_fill_f64(val, attr_f64(&ds.attributes(), "_FillValue"))).then_some(val))
}

/// Parsed CF-convention geostationary projection attributes from an HDF5/NetCDF-4 dataset.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Hdf5GeosProjAttrs {
    pub sub_lon_deg: f64,
    pub r_eq_km: f64,
    pub r_pol_km: f64,
    pub r_s_km: f64,
    pub sweep: SweepAxis,
}

pub(crate) fn parse_cf_geos_projection(file: &H5File, path: &Path, dataset_path: &str, default_sweep: SweepAxis) -> Result<Hdf5GeosProjAttrs> {
    let attrs = file.dataset(dataset_path).map_err(|e| h5_err(path, e))?.attributes();
    let req = |k: &str| attr_f64(&attrs, k).ok_or_else(|| h5_err(path, format!("missing {k}")));
    let (sub_lon_deg, h_m, a_m, b_m) = (req("longitude_of_projection_origin")?, req("perspective_point_height")?, req("semi_major_axis")?, req("semi_minor_axis")?);
    let sweep = match attr_string(&attrs, "sweep_angle_axis").and_then(|s| s.trim().chars().next()) {
        Some(c) => SweepAxis::from_char(c).ok_or_else(|| h5_err(path, format!("unsupported sweep_angle_axis '{c}' (expected 'x' or 'y')")))?,
        None => default_sweep,
    };
    Ok(Hdf5GeosProjAttrs { sub_lon_deg, r_eq_km: a_m / 1000.0, r_pol_km: b_m / 1000.0, r_s_km: (h_m + a_m) / 1000.0, sweep })
}

pub(crate) fn nominal_resolution_from_step_m(step_m: f64) -> u32 {
    if step_m < 750.0 { 500 }
    else if step_m < 1500.0 { 1000 }
    else if step_m < 3000.0 { 2000 }
    else { ((step_m / 100.0).round().max(1.0) as u32) * 100 }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_geos_band_meta(
    prefix: &str,
    key: BandKey,
    proj: &Hdf5GeosProjAttrs,
    x0_rad: f64,
    y0_rad: f64,
    dx_rad: f64,
    dy_rad: f64,
    width: usize,
    height: usize,
    central_wavelength_um: f64,
    is_vnir: bool,
) -> Result<BandMeta> {
    let geos = GeosProjection::from_fixed_grid(proj.sub_lon_deg, proj.r_s_km, proj.r_eq_km, proj.r_pol_km, x0_rad, y0_rad, dx_rad, dy_rad, proj.sweep)?;
    let nominal_resolution_m = nominal_resolution_from_step_m(dx_rad * geos.h_m());
    let area = AreaDefinition::from_geos_grid(format!("{prefix}_{}", key.as_str().to_ascii_lowercase()), geos, width, height, 0)?;
    let quantity = if is_vnir { PhysicalQuantity::ReflectancePercent } else { PhysicalQuantity::BrightnessTemperatureK };
    Ok(BandMeta { key, area, central_wavelength_um, nominal_resolution_m, quantity })
}

pub(crate) fn chunk_shape_2d(dataset: &H5Dataset) -> Option<(usize, usize)> {
    match dataset.chunks() {
        Some(dims) if dims.len() == 2 && dims[0] > 0 && dims[1] > 0 => Some((dims[0] as usize, dims[1] as usize)),
        _ => None,
    }
}

pub(crate) fn parse_u16_encoding(path: &Path, dt: &Datatype, attrs: &[H5Attribute], var_name: &str) -> Result<(ByteOrder, bool)> {
    let Datatype::FixedPoint { size, signed, byte_order } = dt else {
        return Err(h5_err(path, format!("expected FixedPoint {var_name} datatype, got {dt:?}")));
    };
    if *size != 2 {
        return Err(h5_err(path, format!("expected 16-bit integer {var_name} datatype, got {size} bytes")));
    }
    let bo = match *byte_order {
        H5ByteOrder::LittleEndian => ByteOrder::LittleEndian,
        H5ByteOrder::BigEndian => ByteOrder::BigEndian,
        #[allow(unreachable_patterns)]
        other => return Err(h5_err(path, format!("unsupported {var_name} byte order {other:?}"))),
    };
    let unsigned_attr = attr_string(attrs, "_Unsigned").is_some_and(|s| s.trim().eq_ignore_ascii_case("true"));
    Ok((bo, *signed && !unsigned_attr))
}

struct OpenHdf5File {
    file: Arc<H5File>,
    datasets: QuickCache<String, H5Dataset>,
}

/// Bounded single-flight cache of open HDF5 streaming handles and dataset handles.
pub(crate) struct Hdf5FilePool {
    capacity: usize,
    files: QuickCache<PathBuf, Arc<OpenHdf5File>>,
}

impl std::fmt::Debug for Hdf5FilePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hdf5FilePool").field("capacity", &self.capacity).field("open_handles", &self.files.len()).finish()
    }
}

impl Hdf5FilePool {
    pub(crate) fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self { capacity, files: QuickCache::new(capacity) }
    }

    fn get_or_open_entry_with(&self, path: &Path, opener: impl FnOnce(&Path) -> Result<H5File>) -> Result<Arc<OpenHdf5File>> {
        self.files.get_or_insert_with(path, || {
            Ok(Arc::new(OpenHdf5File { file: Arc::new(opener(path)?), datasets: QuickCache::new(DATASET_CACHE_PER_FILE) }))
        })
    }

    #[cfg(test)]
    pub(crate) fn get_or_open(&self, path: &Path) -> Result<Arc<H5File>> {
        Ok(Arc::clone(&self.get_or_open_entry_with(path, open_hdf5_streaming)?.file))
    }

    pub(crate) fn get_or_open_dataset(&self, path: &Path, dataset_path: &str) -> Result<H5Dataset> {
        let entry = self.get_or_open_entry_with(path, open_hdf5_streaming)?;
        entry.datasets.get_or_insert_with(dataset_path, || entry.file.dataset(dataset_path).map_err(|e| h5_err(path, e)))
    }
}

/// Zero-unsafe raw 16-bit fixed-point element supporting signed/unsigned 2-byte HDF5 datasets.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct RawU16(u16);

impl H5Type for RawU16 {
    fn hdf5_type() -> Datatype {
        Datatype::FixedPoint {
            size: 2,
            signed: false,
            byte_order: if cfg!(target_endian = "little") { H5ByteOrder::LittleEndian } else { H5ByteOrder::BigEndian },
        }
    }

    fn from_bytes(bytes: &[u8], dtype: &Datatype) -> std::result::Result<Self, H5Error> {
        let Datatype::FixedPoint { size: 2, byte_order, .. } = dtype else {
            return Err(H5Error::TypeMismatch { expected: "16-bit FixedPoint".to_string(), actual: format!("{dtype:?}") });
        };
        if bytes.len() < 2 {
            return Err(H5Error::InvalidData(format!("expected 2 bytes for RawU16, got {}", bytes.len())));
        }
        let pair = [bytes[0], bytes[1]];
        match *byte_order {
            H5ByteOrder::LittleEndian => Ok(RawU16(u16::from_le_bytes(pair))),
            H5ByteOrder::BigEndian => Ok(RawU16(u16::from_be_bytes(pair))),
            #[allow(unreachable_patterns)]
            other => Err(H5Error::UnsupportedEncoding(format!("unsupported 16-bit integer byte order {other:?}"))),
        }
    }

    fn element_size(_dtype: &Datatype) -> usize { 2 }

    fn decode_vec(raw: &[u8], dtype: &Datatype, count: usize) -> Option<std::result::Result<Vec<Self>, H5Error>> {
        let Datatype::FixedPoint { size: 2, byte_order, .. } = dtype else { return None; };
        let Some(total_bytes) = count.checked_mul(2) else {
            return Some(Err(H5Error::InvalidData(format!("RawU16 decode byte length overflow for count {count}"))));
        };
        if raw.len() < total_bytes {
            return Some(Err(H5Error::InvalidData(format!("RawU16 buffer truncated: got {} bytes, expected {total_bytes}", raw.len()))));
        }
        let bytes = &raw[..total_bytes];
        let values = match *byte_order {
            H5ByteOrder::LittleEndian => bytes.chunks_exact(2).map(|c| RawU16(u16::from_le_bytes([c[0], c[1]]))).collect(),
            H5ByteOrder::BigEndian => bytes.chunks_exact(2).map(|c| RawU16(u16::from_be_bytes([c[0], c[1]]))).collect(),
            #[allow(unreachable_patterns)]
            other => return Some(Err(H5Error::UnsupportedEncoding(format!("unsupported 16-bit integer byte order {other:?}")))),
        };
        Some(Ok(values))
    }

    fn native_copy_compatible(dtype: &Datatype) -> bool {
        let native = if cfg!(target_endian = "little") { H5ByteOrder::LittleEndian } else { H5ByteOrder::BigEndian };
        matches!(dtype, Datatype::FixedPoint { size: 2, byte_order, .. } if *byte_order == native)
    }
}

fn build_2d_slice_info(path: &Path, var_name: &str, y: usize, x: usize, h: usize, w: usize) -> Result<(usize, SliceInfo)> {
    let expected = h.checked_mul(w).ok_or_else(|| h5_err(path, format!("{var_name} region dimensions overflow: {h}x{w}")))?;
    let y_end = y.checked_add(h).ok_or_else(|| h5_err(path, format!("{var_name} row slice end overflow: {y}+{h}")))?;
    let x_end = x.checked_add(w).ok_or_else(|| h5_err(path, format!("{var_name} col slice end overflow: {x}+{w}")))?;
    let selections = vec![
        SliceInfoElem::Slice { start: y as u64, end: y_end as u64, step: 1 },
        SliceInfoElem::Slice { start: x as u64, end: x_end as u64, step: 1 },
    ];
    Ok((expected, SliceInfo { selections }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn read_h5_u16_with(
    dataset: &H5Dataset,
    path: &Path,
    var_name: &str,
    y: usize,
    x: usize,
    h: usize,
    w: usize,
    dst: Option<&mut [u16]>,
) -> Result<Option<Arc<[u16]>>> {
    let (expected, selection) = build_2d_slice_info(path, var_name, y, x, h, w)?;
    if let Some(ref buf) = dst {
        if buf.len() != expected {
            return Err(h5_err(path, format!("{var_name} destination length {} does not match requested {h}x{w} ({expected})", buf.len())));
        }
    }
    let arr = dataset.read_slice::<RawU16>(&selection).map_err(|e| h5_err(path, e))?;
    if arr.len() != expected {
        return Err(h5_err(path, format!("{var_name} read_slice({y},{x},{h},{w}) returned {} elements, expected {expected}", arr.len())));
    }
    if let Some(buf) = dst {
        if let Some(slice) = arr.as_slice() {
            for (d, s) in buf.iter_mut().zip(slice.iter()) { *d = s.0; }
        } else {
            for (d, s) in buf.iter_mut().zip(arr.iter()) { *d = s.0; }
        }
        Ok(None)
    } else if arr.is_standard_layout() {
        let (raw_vec, offset) = arr.into_raw_vec_and_offset();
        let off = offset.unwrap_or(0);
        Ok(Some(raw_vec[off..off + expected].iter().map(|s| s.0).collect()))
    } else {
        Ok(Some(arr.iter().map(|s| s.0).collect()))
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_h5_u16_to_writer(
    dataset: &H5Dataset,
    path: &Path,
    var_name: &str,
    y: usize,
    x: usize,
    h: usize,
    w: usize,
    wr: &mut PersistentU16Writer,
    scratch: &mut Vec<u16>,
) -> Result<()> {
    let (expected, selection) = build_2d_slice_info(path, var_name, y, x, h, w)?;
    let arr = dataset.read_slice::<RawU16>(&selection).map_err(|e| h5_err(path, e))?;
    if arr.len() != expected {
        return Err(h5_err(path, format!("{var_name} read_slice({y},{x},{h},{w}) returned {} elements, expected {expected}", arr.len())));
    }
    if let Some(slice) = arr.as_slice() {
        // SAFETY: `RawU16` is `#[repr(transparent)]` over `u16`.
        let u16_slice = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u16>(), slice.len()) };
        wr.write_u16_slice(u16_slice)
    } else {
        scratch.clear();
        scratch.reserve(expected);
        scratch.extend(arr.iter().map(|s| s.0));
        wr.write_u16_slice(&scratch[..expected])
    }
}

fn chunk_fits_cache(cache: &SharedBlockCache, dataset_height: usize, dataset_width: usize, chunk_shape: Option<(usize, usize)>) -> Option<(usize, usize)> {
    if !cache.is_enabled() { return None; }
    let (ch, cw) = chunk_shape?;
    (ch.min(dataset_height).saturating_mul(cw.min(dataset_width)).saturating_mul(2) <= cache.budget_bytes()).then_some((ch, cw))
}

/// Decode an entire 2D `u16` dataset into a host-endian `Vec<u16>` in a single pass,
/// reinterpreting `RawU16` in-place when layout permits to avoid doubling peak memory.
pub(crate) fn read_h5_full_u16(
    dataset: &H5Dataset,
    path: &Path,
    var_name: &str,
    expected_len: usize,
) -> Result<Vec<u16>> {
    let arr = dataset.read_array::<RawU16>().map_err(|e| h5_err(path, e))?;
    if arr.len() != expected_len {
        return Err(h5_err(
            path,
            format!("{var_name} read_array returned {} elements, expected {expected_len}", arr.len()),
        ));
    }
    if arr.is_standard_layout() {
        let (raw_vec, offset) = arr.into_raw_vec_and_offset();
        let off = offset.unwrap_or(0);
        if off == 0 && raw_vec.len() == expected_len {
            let mut raw_vec = std::mem::ManuallyDrop::new(raw_vec);
            // SAFETY: `RawU16` is `#[repr(transparent)]` over `u16`, so layout/alignment/size match.
            let out = unsafe {
                Vec::from_raw_parts(raw_vec.as_mut_ptr().cast::<u16>(), raw_vec.len(), raw_vec.capacity())
            };
            return Ok(out);
        }
        return Ok(raw_vec[off..off + expected_len].iter().map(|s| s.0).collect());
    }
    Ok(arr.iter().map(|s| s.0).collect())
}

pub(crate) fn checked_chunk_block_idx(cy: usize, num_cx: usize, cx: usize) -> Result<u32> {
    let linear = cy.checked_mul(num_cx).and_then(|v| v.checked_add(cx))
        .ok_or_else(|| ComposatError::Store(format!("HDF5 chunk index overflow: cy={cy}, num_cx={num_cx}, cx={cx}")))?;
    u32::try_from(linear).map_err(|_| ComposatError::Store(format!("HDF5 chunk index {linear} exceeds u32::MAX")))
}

/// Calibration parameter adapter implemented by ABI and FCI calibration structs.
pub(crate) trait Hdf5Calibrator: Send + Sync {
    fn build_lut(&self, mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut>;
}

/// Single HDF5 file slice contributing rows `[row_start_0..row_end_0)` to an [`Hdf5ChunkedBandSource`].
pub(crate) struct Hdf5Part {
    pub path: PathBuf,
    pub row_start_0: usize,
    pub row_end_0: usize,
    pub height: usize,
    pub width: usize,
    pub chunk_shape: Option<(usize, usize)>,
}

enum Hdf5DatasetHandle {
    Direct { dataset: H5Dataset, name: Cow<'static, str> },
    Pooled { pool: Arc<Hdf5FilePool>, dataset_path: String },
}

struct PartMmapSlot {
    state: RwLock<Option<Arc<PersistentU16Mmap>>>,
    load_lock: Mutex<()>,
}

impl PartMmapSlot {
    fn new() -> Self {
        Self { state: RwLock::new(None), load_lock: Mutex::new(()) }
    }
}

/// Shared chunk-cached HDF5 `BandSource` used by both GOES-R ABI (single-part) and MTG FCI (multi-part).
pub(crate) struct Hdf5ChunkedBandSource<C> {
    meta: BandMeta,
    calib: C,
    handle: Hdf5DatasetHandle,
    parts: Vec<Hdf5Part>,
    flip_y: bool,
    is_complete_coverage: bool,
    fill_value_u16: u16,
    band_slot: u32,
    cache: Arc<SharedBlockCache>,
    cache_dir: Option<PathBuf>,
    max_cache_bytes: Option<u64>,
    part_mmaps: Vec<PartMmapSlot>,
    stats: Arc<AtomicStoreStats>,
}

impl<C: Hdf5Calibrator> Hdf5ChunkedBandSource<C> {
    pub(crate) fn single(
        meta: BandMeta,
        calib: C,
        path: PathBuf,
        dataset: H5Dataset,
        var_name: impl Into<Cow<'static, str>>,
        chunk_shape: Option<(usize, usize)>,
        ctx: &BandStoreContext,
    ) -> Self {
        let (width, height) = (meta.area.width(), meta.area.height());
        let part = Hdf5Part { path, row_start_0: 0, row_end_0: height, height, width, chunk_shape };
        let cache_dir = ctx.backing().cache_dir.clone();
        let max_cache_bytes = ctx.backing().max_cache_bytes;
        let part_mmaps = if cache_dir.is_some() { vec![PartMmapSlot::new()] } else { Vec::new() };
        Self {
            meta,
            calib,
            handle: Hdf5DatasetHandle::Direct { dataset, name: var_name.into() },
            parts: vec![part],
            flip_y: false,
            is_complete_coverage: true,
            fill_value_u16: 0,
            band_slot: ctx.band_slot(),
            cache: Arc::clone(ctx.cache()),
            cache_dir,
            max_cache_bytes,
            part_mmaps,
            stats: Arc::clone(ctx.stats()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multi_part(
        meta: BandMeta,
        calib: C,
        pool: Arc<Hdf5FilePool>,
        dataset_path: String,
        parts: Vec<Hdf5Part>,
        flip_y: bool,
        is_complete_coverage: bool,
        fill_value_u16: u16,
        ctx: &BandStoreContext,
    ) -> Self {
        let cache_dir = ctx.backing().cache_dir.clone();
        let max_cache_bytes = ctx.backing().max_cache_bytes;
        let part_mmaps = if cache_dir.is_some() {
            (0..parts.len()).map(|_| PartMmapSlot::new()).collect()
        } else {
            Vec::new()
        };
        Self {
            meta,
            calib,
            handle: Hdf5DatasetHandle::Pooled { pool, dataset_path },
            parts,
            flip_y,
            is_complete_coverage,
            fill_value_u16,
            band_slot: ctx.band_slot(),
            cache: Arc::clone(ctx.cache()),
            cache_dir,
            max_cache_bytes,
            part_mmaps,
            stats: Arc::clone(ctx.stats()),
        }
    }

    fn cache_tag(&self) -> &str {
        match &self.handle {
            Hdf5DatasetHandle::Direct { name, .. } => name.as_ref(),
            Hdf5DatasetHandle::Pooled { dataset_path, .. } => dataset_path.as_str(),
        }
    }

    fn ensure_part_mmap(&self, part_idx: usize, part: &Hdf5Part, cache_dir: &Path) -> Result<Arc<PersistentU16Mmap>> {
        let slot = &self.part_mmaps[part_idx];
        {
            let guard = slot.state.read().map_err(|_| ComposatError::Store("hdf5 mmap slot rwlock poisoned".to_string()))?;
            if let Some(mmap) = guard.as_ref() {
                return Ok(Arc::clone(mmap));
            }
        }
        let _load_guard = slot.load_lock.lock().map_err(|_| ComposatError::Store("hdf5 mmap load mutex poisoned".to_string()))?;
        {
            let guard = slot.state.read().map_err(|_| ComposatError::Store("hdf5 mmap slot rwlock poisoned".to_string()))?;
            if let Some(mmap) = guard.as_ref() {
                return Ok(Arc::clone(mmap));
            }
        }
        let key = PersistentCacheKey::from_source(
            &part.path,
            &self.meta.key,
            self.meta.nominal_resolution_m,
            self.cache_tag(),
        )?;
        if let Some(mmap) = PersistentU16Mmap::open_valid(cache_dir, &key, part.width, part.height) {
            self.stats.record_persistent_cache_hit();
            let mmap = Arc::new(mmap);
            let mut guard = slot.state.write().map_err(|_| ComposatError::Store("hdf5 mmap slot rwlock poisoned".to_string()))?;
            *guard = Some(Arc::clone(&mmap));
            return Ok(mmap);
        }
        let max_rows_by_mem = ((16 * 1024 * 1024) / (part.width.max(1) * 2)).max(1);
        let strip_rows = part.chunk_shape.map(|(ch, _)| ch.clamp(1, 256)).unwrap_or(256).min(max_rows_by_mem);
        let mmap = PersistentU16Mmap::create_streaming(cache_dir, &key, part.width, part.height, |wr| {
            let mut scratch: Vec<u16> = Vec::new();
            let mut ry = 0usize;
            while ry < part.height {
                let rh = (part.height - ry).min(strip_rows);
                match &self.handle {
                    Hdf5DatasetHandle::Direct { dataset, name } => {
                        stream_h5_u16_to_writer(dataset, &part.path, name, ry, 0, rh, part.width, wr, &mut scratch)?;
                    }
                    Hdf5DatasetHandle::Pooled { pool, dataset_path } => {
                        let ds = pool.get_or_open_dataset(&part.path, dataset_path)?;
                        stream_h5_u16_to_writer(&ds, &part.path, dataset_path, ry, 0, rh, part.width, wr, &mut scratch)?;
                    }
                }
                ry += rh;
            }
            Ok(())
        })?;
        if let Some(max_bytes) = self.max_cache_bytes {
            evict_cache_dir_over_limit(cache_dir, max_bytes, Some(&cache_dir.join(&key.filename)));
        }
        self.stats.record_segment_decompressed();
        self.stats.record_persistent_cache_write();
        let mmap = Arc::new(mmap);
        let mut guard = slot.state.write().map_err(|_| ComposatError::Store("hdf5 mmap slot rwlock poisoned".to_string()))?;
        *guard = Some(Arc::clone(&mmap));
        Ok(mmap)
    }

    fn read_part_u16(&self, path: &Path, ry: usize, rx: usize, rh: usize, rw: usize, dst: Option<&mut [u16]>) -> Result<Option<Arc<[u16]>>> {
        match &self.handle {
            Hdf5DatasetHandle::Direct { dataset, name } => read_h5_u16_with(dataset, path, name, ry, rx, rh, rw, dst),
            Hdf5DatasetHandle::Pooled { pool, dataset_path } => {
                let ds = pool.get_or_open_dataset(path, dataset_path)?;
                read_h5_u16_with(&ds, path, dataset_path, ry, rx, rh, rw, dst)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn read_part_cached(
        &self,
        part_idx: usize,
        part: &Hdf5Part,
        chunk_shape: (usize, usize),
        local_y0: usize,
        local_y1: usize,
        x: usize,
        w: usize,
        dst: &mut [u16],
        map_dst_row: impl Fn(usize) -> usize,
    ) -> Result<()> {
        if local_y0 >= local_y1 || w == 0 { return Ok(()); }
        let (ch, cw) = chunk_shape;
        let end_x = x + w;
        let num_cx = part.width.div_ceil(cw);
        for cy in (local_y0 / ch)..=((local_y1 - 1) / ch) {
            let chunk_y0 = cy * ch;
            let cur_h = (part.height - chunk_y0).min(ch);
            let (ov_ly0, ov_ly1) = (local_y0.max(chunk_y0), local_y1.min(chunk_y0 + cur_h));
            for cx in (x / cw)..=((end_x - 1) / cw) {
                let chunk_x0 = cx * cw;
                let cur_w = (part.width - chunk_x0).min(cw);
                let (ov_x0, ov_x1) = (x.max(chunk_x0), end_x.min(chunk_x0 + cur_w));
                let key = BlockCacheKey { band_slot: self.band_slot, part_idx: part_idx as u32, block_idx: checked_chunk_block_idx(cy, num_cx, cx)? };
                let (chunk_data, hit) = self.cache.get_or_load(key, || {
                    let chunk_len = cur_h.checked_mul(cur_w).ok_or_else(|| ComposatError::Store(format!("HDF5 chunk size overflow: {cur_h}x{cur_w}")))?;
                    let decoded = self.read_part_u16(&part.path, chunk_y0, chunk_x0, cur_h, cur_w, None)?.expect("arc requested");
                    if decoded.len() != chunk_len {
                        return Err(ComposatError::Store(format!("HDF5 chunk length {} does not match {cur_h}x{cur_w} ({chunk_len})", decoded.len())));
                    }
                    self.stats.record_chunk_decompressed();
                    Ok(decoded)
                })?;
                if hit { self.stats.record_lru_hit(); } else { self.stats.record_lru_miss(); }
                let (copy_w, src_col, dst_col) = (ov_x1 - ov_x0, ov_x0 - chunk_x0, ov_x0 - x);
                for local_row in ov_ly0..ov_ly1 {
                    let src_off = (local_row - chunk_y0) * cur_w + src_col;
                    let dst_off = map_dst_row(local_row) * w + dst_col;
                    dst[dst_off..dst_off + copy_w].copy_from_slice(&chunk_data[src_off..src_off + copy_w]);
                }
            }
        }
        Ok(())
    }
}

impl<C: Hdf5Calibrator> BandSource for Hdf5ChunkedBandSource<C> {
    #[inline]
    fn meta(&self) -> &BandMeta { &self.meta }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern { BandAccessPattern::RandomChunks }

    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        let (width, height) = (self.width(), self.height());
        if !validate_read_rect(&self.meta.key, width, height, x, y, w, h, dst.len())? { return Ok(()); }
        if !self.is_complete_coverage { dst.fill(self.fill_value_u16); }

        let flip_y = self.flip_y;
        let (yf_start, yf_end) = if flip_y { (height - (y + h), height - y) } else { (y, y + h) };
        let first_idx = self.parts.partition_point(|p| p.row_end_0 <= yf_start);
        let mut scratch: Vec<u16> = Vec::new();

        for (offset, part) in self.parts[first_idx..].iter().enumerate() {
            if part.row_start_0 >= yf_end { break; }
            let (ov_yf0, ov_yf1) = (yf_start.max(part.row_start_0), yf_end.min(part.row_end_0));
            if ov_yf0 >= ov_yf1 { continue; }
            let (local_y0, local_y1) = (ov_yf0 - part.row_start_0, ov_yf1 - part.row_start_0);
            if let Some(cache_dir) = self.cache_dir.as_deref() {
                let mmap = self.ensure_part_mmap(first_idx + offset, part, cache_dir)?;
                for local_row in local_y0..local_y1 {
                    let yf = part.row_start_0 + local_row;
                    let dst_row = if flip_y { (height - 1 - yf) - y } else { yf - y };
                    mmap.read_row_slice(local_row, part.width, x, &mut dst[dst_row * w..(dst_row + 1) * w]);
                }
            } else if let Some(chunk_shape) = chunk_fits_cache(&self.cache, part.height, part.width, part.chunk_shape) {
                self.read_part_cached(first_idx + offset, part, chunk_shape, local_y0, local_y1, x, w, dst, |local_row| {
                    let yf = part.row_start_0 + local_row;
                    if flip_y { (height - 1 - yf) - y } else { yf - y }
                })?;
            } else {
                let read_h = local_y1 - local_y0;
                if !flip_y && ov_yf0 == yf_start && ov_yf1 == yf_end {
                    self.read_part_u16(&part.path, local_y0, x, read_h, w, Some(dst))?;
                } else {
                    scratch.resize(read_h * w, 0);
                    self.read_part_u16(&part.path, local_y0, x, read_h, w, Some(&mut scratch))?;
                    for i in 0..read_h {
                        let yf = ov_yf0 + i;
                        let dst_row = if flip_y { (height - 1 - yf) - y } else { yf - y };
                        dst[dst_row * w..(dst_row + 1) * w].copy_from_slice(&scratch[i * w..(i + 1) * w]);
                    }
                }
            }
        }
        Ok(())
    }

    fn build_calibrator(&self, mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        self.calib.build_lut(mode, target)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    use hdf5_writer::{DatasetBuilder, Hdf5Builder, WriteOptions};

    use super::*;

    fn write_minimal_h5(path: &Path) {
        let bytes = Hdf5Builder::new()
            .dataset(DatasetBuilder::typed_data("val", vec![2, 2], &[1_u16, 2, 3, 4]).unwrap())
            .into_plan().unwrap().encode(WriteOptions::default()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn checked_chunk_block_idx_validates_bounds() {
        assert_eq!(checked_chunk_block_idx(3, 10, 4).unwrap(), 34);
        assert!(matches!(checked_chunk_block_idx(usize::MAX, 2, 0), Err(ComposatError::Store(_))));
        assert!(matches!(checked_chunk_block_idx(1, usize::MAX, 1), Err(ComposatError::Store(_))));
        #[cfg(target_pointer_width = "64")]
        {
            let err = checked_chunk_block_idx(1, (u32::MAX as usize) + 1, 0).unwrap_err();
            assert!(matches!(err, ComposatError::Store(_)) && err.to_string().contains("u32::MAX"), "{err}");
        }
    }

    #[test]
    fn raw_u16_native_copy_compatible_checks_size_and_endianness() {
        let (native, opposite) = if cfg!(target_endian = "little") {
            (H5ByteOrder::LittleEndian, H5ByteOrder::BigEndian)
        } else {
            (H5ByteOrder::BigEndian, H5ByteOrder::LittleEndian)
        };
        assert!(RawU16::native_copy_compatible(&Datatype::FixedPoint { size: 2, signed: false, byte_order: native }));
        assert!(RawU16::native_copy_compatible(&Datatype::FixedPoint { size: 2, signed: true, byte_order: native }));
        assert!(!RawU16::native_copy_compatible(&Datatype::FixedPoint { size: 2, signed: false, byte_order: opposite }));
        assert!(!RawU16::native_copy_compatible(&Datatype::FixedPoint { size: 1, signed: false, byte_order: native }));
        assert!(!RawU16::native_copy_compatible(&Datatype::FixedPoint { size: 4, signed: true, byte_order: native }));
        assert!(!RawU16::native_copy_compatible(&Datatype::FloatingPoint { size: 4, byte_order: native }));
    }

    #[test]
    fn raw_u16_decode_vec_decodes_and_fails_fast_on_malformed_buffers() {
        let le_dt = Datatype::FixedPoint { size: 2, signed: false, byte_order: H5ByteOrder::LittleEndian };
        let be_dt = Datatype::FixedPoint { size: 2, signed: true, byte_order: H5ByteOrder::BigEndian };
        let le_bytes = [0x34, 0x12, 0xcd, 0xab];
        let decoded_le: Vec<u16> = RawU16::decode_vec(&le_bytes, &le_dt, 2).unwrap().unwrap().into_iter().map(|r| r.0).collect();
        assert_eq!(decoded_le, vec![0x1234, 0xabcd]);
        let decoded_be: Vec<u16> = RawU16::decode_vec(&[0x12, 0x34, 0xab, 0xcd], &be_dt, 2).unwrap().unwrap().into_iter().map(|r| r.0).collect();
        assert_eq!(decoded_be, vec![0x1234, 0xabcd]);
        assert!(matches!(RawU16::decode_vec(&le_bytes, &le_dt, usize::MAX), Some(Err(H5Error::InvalidData(_)))));
        assert!(matches!(RawU16::decode_vec(&[0x34, 0x12, 0xcd], &le_dt, 2), Some(Err(H5Error::InvalidData(_)))));
    }

    #[test]
    fn open_hdf5_streaming_with_limits_enforces_and_relaxes_chunk_limit() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("chunked.h5");
        let data: Vec<u16> = (0..256).collect();
        let bytes = Hdf5Builder::new()
            .dataset(
                DatasetBuilder::typed_data("val", vec![16, 16], &data)
                    .unwrap()
                    .chunked(vec![16, 16]),
            )
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .unwrap();
        fs::write(&path, bytes).unwrap();

        let restricted = open_hdf5_streaming_with_limits(&path, 256, 4096).unwrap();
        let err = restricted.dataset("val").unwrap().read_array::<u16>().unwrap_err();
        assert!(matches!(h5_err(&path, err), ComposatError::Hdf5 { .. }));

        let relaxed = open_hdf5_streaming_with_limits(&path, 1024, 4096).unwrap();
        let got = relaxed.dataset("val").unwrap().read_array::<u16>().unwrap();
        assert_eq!(got.as_slice().unwrap(), data.as_slice());
    }

    #[test]
    fn file_pool_single_flight_deduplicates_concurrent_opens() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("chunk.nc");
        write_minimal_h5(&path);
        let (pool, opens, barrier) = (Arc::new(Hdf5FilePool::new(4)), Arc::new(AtomicUsize::new(0)), Arc::new(Barrier::new(2)));
        let mut handles = (0..2).map(|_| {
            let (pool, opens, barrier, path) = (Arc::clone(&pool), Arc::clone(&opens), Arc::clone(&barrier), path.clone());
            std::thread::spawn(move || {
                barrier.wait();
                pool.get_or_open_entry_with(&path, |p| {
                    opens.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    open_hdf5_streaming(p)
                }).unwrap()
            })
        }).collect::<Vec<_>>();
        let (e0, e1) = (handles.remove(0).join().unwrap(), handles.remove(0).join().unwrap());
        assert_eq!(opens.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&e0, &e1));
    }

    #[test]
    fn file_pool_caches_datasets_and_bounds_capacity() {
        let dir = tempfile::TempDir::new().unwrap();
        let (p1, p2, p3) = (dir.path().join("c1.nc"), dir.path().join("c2.nc"), dir.path().join("c3.nc"));
        for p in [&p1, &p2, &p3] { write_minimal_h5(p); }
        let pool = Hdf5FilePool::new(2);
        let ds1 = pool.get_or_open_dataset(&p1, "val").unwrap();
        let ds2 = pool.get_or_open_dataset(&p1, "val").unwrap();
        assert_eq!(ds1.read_array::<u16>().unwrap().as_slice().unwrap(), &[1, 2, 3, 4]);
        assert_eq!(ds2.read_array::<u16>().unwrap().as_slice().unwrap(), &[1, 2, 3, 4]);
        let _ = pool.get_or_open(&p2).unwrap();
        let _ = pool.get_or_open(&p3).unwrap();
        assert!(pool.files.len() <= 2, "pool exceeded capacity: {} > 2", pool.files.len());
    }

    struct DummyCalib;

    impl Hdf5Calibrator for DummyCalib {
        fn build_lut(&self, _mode: CalibMode, _target: CalibrationTarget) -> Result<CalibrationLut> {
            Ok(CalibrationLut::from_fn(BandKey::new("test"), PhysicalQuantity::BrightnessTemperatureK, |c| c as f32))
        }
    }

    #[test]
    fn hdf5_chunked_source_persistent_mmap_multipart_flip_y_and_no_alias() {
        let dir = tempfile::TempDir::new().unwrap();
        let cache_dir = dir.path().join("cache");
        let p0 = dir.path().join("part0.nc");
        let p1 = dir.path().join("part1.nc");
        let data0_a: Vec<u16> = (0..16).collect();
        let data0_b: Vec<u16> = (100..116).collect();
        let data1_a: Vec<u16> = (16..32).collect();
        let data1_b: Vec<u16> = (116..132).collect();
        for (p, a, b) in [(&p0, &data0_a, &data0_b), (&p1, &data1_a, &data1_b)] {
            let bytes = Hdf5Builder::new()
                .dataset(DatasetBuilder::typed_data("band_a", vec![4, 4], a.as_slice()).unwrap())
                .dataset(DatasetBuilder::typed_data("band_b", vec![4, 4], b.as_slice()).unwrap())
                .into_plan().unwrap().encode(WriteOptions::default()).unwrap();
            fs::write(p, bytes).unwrap();
        }
        let area = AreaDefinition::from_lonlat_bbox("t", "EPSG:4326", [0.0, 0.0, 4.0, 8.0], 4, 8).unwrap();
        let make_src = |key: &str, ds_path: &str, cache: Option<PathBuf>| {
            let meta = BandMeta {
                key: BandKey::new(key),
                area: area.clone(),
                central_wavelength_um: 10.5,
                nominal_resolution_m: 2000,
                quantity: PhysicalQuantity::BrightnessTemperatureK,
            };
            let backing = crate::store::TieredBacking {
                in_memory_budget_bytes: 0,
                lru_budget_bytes: 0,
                spill_dir: None,
                cache_dir: cache,
                max_cache_bytes: None,
            };
            let stats = Arc::new(AtomicStoreStats::default());
            let ctx = BandStoreContext::new(backing, 0, Arc::new(SharedBlockCache::new(0)), Arc::clone(&stats));
            let parts = vec![
                Hdf5Part { path: p0.clone(), row_start_0: 0, row_end_0: 4, height: 4, width: 4, chunk_shape: None },
                Hdf5Part { path: p1.clone(), row_start_0: 4, row_end_0: 8, height: 4, width: 4, chunk_shape: None },
            ];
            (Hdf5ChunkedBandSource::multi_part(meta, DummyCalib, Arc::new(Hdf5FilePool::new(4)), ds_path.to_string(), parts, true, true, 0, &ctx), stats)
        };

        let (uncached_a, _) = make_src("A", "band_a", None);
        let (cold_a, st_cold_a) = make_src("A", "band_a", Some(cache_dir.clone()));
        let (cold_b, st_cold_b) = make_src("B", "band_b", Some(cache_dir.clone()));
        let (warm_a, st_warm_a) = make_src("A", "band_a", Some(cache_dir));

        let read_all = |s: &Hdf5ChunkedBandSource<DummyCalib>| {
            let mut buf = vec![0u16; 32];
            s.read_rect_raw(0, 0, 4, 8, &mut buf).unwrap();
            buf
        };
        let expected_a = read_all(&uncached_a);
        assert_eq!(read_all(&cold_a), expected_a);
        assert_eq!(read_all(&warm_a), expected_a);
        assert_eq!(read_all(&cold_b), expected_a.iter().map(|v| v + 100).collect::<Vec<_>>());
        assert_eq!((st_cold_a.snapshot().persistent_cache_writes, st_cold_b.snapshot().persistent_cache_writes), (2, 2));
        assert_eq!((st_warm_a.snapshot().persistent_cache_hits, st_warm_a.snapshot().segments_decompressed), (2, 0));
    }
}

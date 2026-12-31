use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hdf5_reader::{Attribute as H5Attribute, Dataset as H5Dataset, Hdf5File as H5File};
use rayon::prelude::*;

use crate::band::{BandKey, BandMeta, ByteOrder, SensorKind};
use crate::error::{ComposatError, Result};
use crate::geo::{SatellitePosition, SweepAxis};
use crate::reader::fci::calibration::FciCalibParams;
use crate::reader::fci::source::FciBandSource;
use crate::reader::hdf5_util::{
    attr_f64, attr_i64, attr_i64_pair, attr_string, build_geos_band_meta, chunk_shape_2d,
    collect_sorted_files, dir_has_matching_file, h5_err, is_h5_fill_f64, is_h5_not_found,
    open_hdf5_streaming, parse_cf_geos_projection, parse_u16_encoding, read_dataset_f64,
    read_valid_scalar_f64, Hdf5FilePool, Hdf5GeosProjAttrs,
};
use crate::reader::time::parse_ymd_hms_to_mjd;
use crate::reader::{BandAccessPattern, BandSource, SatelliteDataset};
use crate::store::BandStoreContext;

const FCI_EPOCH_MJD: f64 = 51_544.0;
const AU_KM: f64 = 149_597_870.7;
const MAX_FCI_GRID_DIM: usize = 1_000_000;
const FCI_FILE_POOL_CAPACITY: usize = 16;

/// Return `true` if `path` looks like a Meteosat-12 FCI L1c BODY NetCDF-4 chunk file.
pub fn is_fci_file(path: &Path) -> bool {
    path.is_file()
        && path.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
            let lower = n.to_ascii_lowercase();
            lower.ends_with(".nc") && lower.contains("fci-1c-rrad") && !lower.contains("chk-trail")
        })
}

/// Return `true` if `dir` is a directory containing at least one FCI L1c BODY `.nc` chunk file.
pub fn is_fci_dir(dir: &Path) -> bool { dir_has_matching_file(dir, is_fci_file) }

/// Physical row-range slice belonging to a single FCI BODY chunk file.
#[derive(Clone, Debug)]
pub struct FciBandChunk {
    pub path: PathBuf,
    pub row_start_0: usize,
    pub row_end_0: usize,
    pub height: usize,
    pub width: usize,
    pub chunk_shape: Option<(usize, usize)>,
}

/// Aggregated metadata and sorted chunk table for a single FCI spectral band.
#[derive(Clone, Debug)]
pub struct FciBandEntry {
    pub meta: BandMeta,
    pub dataset_path: String,
    pub calib: FciCalibParams,
    pub byte_order: ByteOrder,
    pub fill_value_u16: u16,
    pub flip_y: bool,
    pub is_complete_coverage: bool,
    pub chunks: Vec<FciBandChunk>,
}

struct ChannelPlacement {
    x0_rad: f64,
    y0_rad: f64,
    dx_rad: f64,
    dy_rad: f64,
    flip_y: bool,
}

#[derive(Clone)]
struct ChannelDatasetAttrs {
    byte_order: ByteOrder,
    signed_raw: bool,
    scale_factor: f64,
    add_offset: f64,
    warm_scale_factor: Option<f64>,
    warm_add_offset: Option<f64>,
    fill_value: Option<i64>,
    fill_value_u16: u16,
    valid_range: Option<(i64, i64)>,
    valid_cold_range: Option<(i64, i64)>,
}

struct ScannedFciChannel {
    ch_name: String,
    dataset_path: String,
    full_width: usize,
    full_height: usize,
    placement: ChannelPlacement,
    ds_attrs: ChannelDatasetAttrs,
    chunk: FciBandChunk,
    calib: Option<FciCalibParams>,
}

struct ScannedFciFile {
    path: PathBuf,
    platform: String,
    product_id: String,
    min_time_sec: f64,
    max_time_sec: f64,
    min_fallback_mjd: f64,
    max_fallback_mjd: f64,
    esd_au_sum: f64,
    esd_count: usize,
    proj: Hdf5GeosProjAttrs,
    channels: Vec<ScannedFciChannel>,
}

struct PendingBand {
    ch_name: String,
    product_id: String,
    dataset_path: String,
    full_width: usize,
    full_height: usize,
    placement: ChannelPlacement,
    proj: Hdf5GeosProjAttrs,
    ds_attrs: ChannelDatasetAttrs,
    calib: Option<FciCalibParams>,
    chunks: Vec<FciBandChunk>,
}

struct DatasetScan {
    platform: Option<String>,
    product_id: Option<String>,
    min_time_sec: f64,
    max_time_sec: f64,
    min_fallback_mjd: f64,
    max_fallback_mjd: f64,
    esd_au_sum: f64,
    esd_count: usize,
}

impl DatasetScan {
    fn new() -> Self {
        Self {
            platform: None,
            product_id: None,
            min_time_sec: f64::INFINITY,
            max_time_sec: f64::NEG_INFINITY,
            min_fallback_mjd: f64::INFINITY,
            max_fallback_mjd: f64::NEG_INFINITY,
            esd_au_sum: 0.0,
            esd_count: 0,
        }
    }
}

fn map_platform_name(raw: Option<&str>) -> String {
    match raw.map(str::trim) {
        Some("MTI1") => "MTG-I1".to_string(),
        Some("MTI2") => "MTG-I2".to_string(),
        Some("MTI3") => "MTG-I3".to_string(),
        Some("MTI4") => "MTG-I4".to_string(),
        Some(other) if !other.is_empty() => other.to_string(),
        _ => "MTG-FCI".to_string(),
    }
}

fn nominal_wavelength_um(ch_name: &str) -> Option<f64> {
    Some(match ch_name {
        "vis_04" => 0.444, "vis_05" => 0.510, "vis_06" => 0.640, "vis_08" => 0.865,
        "vis_09" => 0.914, "nir_13" => 1.380, "nir_16" => 1.610, "nir_22" => 2.250,
        "ir_38" => 3.800, "wv_63" => 6.300, "wv_73" => 7.350, "ir_87" => 8.700,
        "ir_97" => 9.660, "ir_105" => 10.500, "ir_123" => 12.300, "ir_133" => 13.300,
        _ => return None,
    })
}

fn product_family(pid: &str) -> String { pid.replace("FDHSI", "RAD").replace("HRFI", "RAD") }

#[inline]
fn f64_approx_eq(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9_f64.max(1e-9 * a.abs().max(b.abs()))
}

#[inline]
fn opt_f64_approx_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) { (Some(x), Some(y)) => f64_approx_eq(x, y), (None, None) => true, _ => false }
}

fn validate_chunk_consistency(
    existing: &PendingBand,
    path: &Path,
    ch_name: &str,
    file_product_id: &str,
    proj: &Hdf5GeosProjAttrs,
    placement: &ChannelPlacement,
    attrs: &ChannelDatasetAttrs,
) -> Result<()> {
    let err = |field: &str, expected: String, got: String| {
        h5_err(path, format!("inconsistent FCI chunk for channel '{ch_name}': {field} mismatch (expected {expected}, got {got})"))
    };
    macro_rules! check_eq {
        ($field:expr, $a:expr, $b:expr) => {
            if $a != $b { return Err(err($field, format!("{:?}", $a), format!("{:?}", $b))); }
        };
    }
    macro_rules! check_f64 {
        ($field:expr, $a:expr, $b:expr) => {
            if !f64_approx_eq($a, $b) { return Err(err($field, $a.to_string(), $b.to_string())); }
        };
    }
    macro_rules! check_opt_f64 {
        ($field:expr, $a:expr, $b:expr) => {
            if !opt_f64_approx_eq($a, $b) { return Err(err($field, format!("{:?}", $a), format!("{:?}", $b))); }
        };
    }

    if existing.product_id != file_product_id {
        return Err(err("product_id", existing.product_id.clone(), file_product_id.to_string()));
    }
    check_eq!("flip_y", existing.placement.flip_y, placement.flip_y);
    check_f64!("x0_rad", existing.placement.x0_rad, placement.x0_rad);
    check_f64!("y0_rad", existing.placement.y0_rad, placement.y0_rad);
    check_f64!("dx_rad", existing.placement.dx_rad, placement.dx_rad);
    check_f64!("dy_rad", existing.placement.dy_rad, placement.dy_rad);
    check_eq!("sweep", existing.proj.sweep, proj.sweep);
    check_f64!("sub_lon_deg", existing.proj.sub_lon_deg, proj.sub_lon_deg);
    check_f64!("r_s_km", existing.proj.r_s_km, proj.r_s_km);
    check_f64!("r_eq_km", existing.proj.r_eq_km, proj.r_eq_km);
    check_f64!("r_pol_km", existing.proj.r_pol_km, proj.r_pol_km);
    check_eq!("byte_order", existing.ds_attrs.byte_order, attrs.byte_order);
    check_eq!("signed_raw", existing.ds_attrs.signed_raw, attrs.signed_raw);
    check_f64!("scale_factor", existing.ds_attrs.scale_factor, attrs.scale_factor);
    check_f64!("add_offset", existing.ds_attrs.add_offset, attrs.add_offset);
    check_opt_f64!("warm_scale_factor", existing.ds_attrs.warm_scale_factor, attrs.warm_scale_factor);
    check_opt_f64!("warm_add_offset", existing.ds_attrs.warm_add_offset, attrs.warm_add_offset);
    check_eq!("fill_value", existing.ds_attrs.fill_value, attrs.fill_value);
    check_eq!("fill_value_u16", existing.ds_attrs.fill_value_u16, attrs.fill_value_u16);
    check_eq!("valid_range", existing.ds_attrs.valid_range, attrs.valid_range);
    check_eq!("valid_cold_range", existing.ds_attrs.valid_cold_range, attrs.valid_cold_range);
    Ok(())
}

fn read_pos_row(file: &H5File, path: &Path, ds_path: &str) -> Result<usize> {
    let ds = file.dataset(ds_path).map_err(|e| h5_err(path, e))?;
    let v = *read_dataset_f64(&ds, path)?.first().ok_or_else(|| h5_err(path, format!("dataset '{ds_path}' is empty")))?;
    if is_h5_fill_f64(v, attr_f64(&ds.attributes(), "_FillValue")) || v < 1.0 || v > (MAX_FCI_GRID_DIM as f64) {
        return Err(h5_err(path, format!("invalid row position {v} in '{ds_path}' (expected 1..={MAX_FCI_GRID_DIM})")));
    }
    Ok(v.round() as usize)
}

fn read_fci_axis(file: &H5File, path: &Path, ch_name: &str, axis: &str, fallback: usize) -> Result<(f64, f64, usize)> {
    let attrs = file.dataset(&format!("data/{ch_name}/measured/{axis}")).map_err(|e| h5_err(path, e))?.attributes();
    let scale = attr_f64(&attrs, "scale_factor").ok_or_else(|| h5_err(path, format!("missing {axis} scale_factor for {ch_name}")))?;
    let off = attr_f64(&attrs, "add_offset").unwrap_or(0.0);
    let extent = match attr_i64_pair(&attrs, "valid_range") {
        None => fallback,
        Some((lo, hi)) if hi > 0 && lo <= hi && hi <= (MAX_FCI_GRID_DIM as i64) => {
            usize::try_from(hi).map_err(|_| h5_err(path, format!("invalid {axis} valid_range upper bound {hi} for {ch_name}")))?
        }
        Some((lo, hi)) => {
            return Err(h5_err(path, format!("invalid {axis} valid_range [{lo}, {hi}] for {ch_name} (expected upper bound in 1..={MAX_FCI_GRID_DIM} and lo <= hi)")));
        }
    };
    Ok((scale, off, extent))
}

fn read_channel_dataset_attrs(path: &Path, rad_ds: &H5Dataset, rad_path: &str) -> Result<ChannelDatasetAttrs> {
    let rad_attrs = rad_ds.attributes();
    let (byte_order, signed_raw) = parse_u16_encoding(path, rad_ds.dtype(), &rad_attrs, rad_path)?;
    let fill_value = attr_i64(&rad_attrs, "_FillValue");
    let fill_value_u16 = if signed_raw {
        fill_value.and_then(|v| i16::try_from(v).ok()).map(|s| s as u16).unwrap_or(i16::MIN as u16)
    } else {
        fill_value.and_then(|v| u16::try_from(v).ok()).unwrap_or(u16::MAX)
    };
    Ok(ChannelDatasetAttrs {
        byte_order,
        signed_raw,
        scale_factor: attr_f64(&rad_attrs, "scale_factor").unwrap_or(1.0),
        add_offset: attr_f64(&rad_attrs, "add_offset").unwrap_or(0.0),
        warm_scale_factor: attr_f64(&rad_attrs, "warm_scale_factor"),
        warm_add_offset: attr_f64(&rad_attrs, "warm_add_offset"),
        fill_value,
        fill_value_u16,
        valid_range: attr_i64_pair(&rad_attrs, "valid_range"),
        valid_cold_range: attr_i64_pair(&rad_attrs, "valid_cold_range"),
    })
}

fn read_channel_calibration(file: &H5File, path: &Path, ch_name: &str, ds_attrs: &ChannelDatasetAttrs) -> Result<FciCalibParams> {
    let prefix = format!("data/{ch_name}/measured");
    let read_s = |name: &str| read_valid_scalar_f64(file, path, &format!("{prefix}/{name}"));
    let solar_irradiance = read_s("channel_effective_solar_irradiance")?;
    let vc = read_s("radiance_to_bt_conversion_coefficient_wavenumber")?;
    let a = read_s("radiance_to_bt_conversion_coefficient_a")?;
    let b = read_s("radiance_to_bt_conversion_coefficient_b")?;
    let c1 = read_s("radiance_to_bt_conversion_constant_c1")?;
    let c2 = read_s("radiance_to_bt_conversion_constant_c2")?;
    let radiance_unit_conversion = read_s("radiance_unit_conversion_coefficient")?;
    // Classify IR first: `ir_38` carries both solar irradiance and Planck constants.
    let is_vnir = !(vc.is_some_and(|v| v > 0.0) && c1.is_some_and(|v| v > 0.0) && c2.is_some_and(|v| v > 0.0) && a.is_some_and(|v| v != 0.0) && b.is_some());
    let central_wavelength_um = vc.filter(|&v| v > 0.0).map(|v| 10_000.0 / v)
        .or_else(|| radiance_unit_conversion.filter(|&u| u > 0.0).map(|u| (10.0 / u).sqrt()))
        .or_else(|| nominal_wavelength_um(ch_name))
        .ok_or_else(|| h5_err(path, format!("cannot determine central wavelength for FCI channel '{ch_name}'")))?;

    Ok(FciCalibParams {
        band: BandKey::new(ch_name),
        is_vnir,
        central_wavelength_um,
        scale_factor: ds_attrs.scale_factor,
        add_offset: ds_attrs.add_offset,
        warm_scale_factor: ds_attrs.warm_scale_factor,
        warm_add_offset: ds_attrs.warm_add_offset,
        fill_value: ds_attrs.fill_value,
        valid_range: ds_attrs.valid_range,
        valid_cold_range: ds_attrs.valid_cold_range,
        signed_raw: ds_attrs.signed_raw,
        radiance_unit_conversion,
        solar_irradiance,
        earth_sun_distance_au: 1.0,
        vc, a, b, c1, c2,
    })
}

fn record_file_time(file: &H5File, path: &Path, root_attrs: &[H5Attribute], totals: &mut DatasetScan) {
    if let Ok(time_ds) = file.dataset("time") {
        let fill = attr_f64(&time_ds.attributes(), "_FillValue");
        if let Ok(vals) = read_dataset_f64(&time_ds, path) {
            for &t in &vals {
                if !is_h5_fill_f64(t, fill) && t >= 0.0 {
                    totals.min_time_sec = totals.min_time_sec.min(t);
                    totals.max_time_sec = totals.max_time_sec.max(t);
                }
            }
        }
    }
    if let Some(mjd) = attr_string(root_attrs, "time_coverage_start").as_deref().and_then(parse_ymd_hms_to_mjd) {
        totals.min_fallback_mjd = totals.min_fallback_mjd.min(mjd);
    }
    if let Some(mjd) = attr_string(root_attrs, "time_coverage_end").as_deref().and_then(parse_ymd_hms_to_mjd) {
        totals.max_fallback_mjd = totals.max_fallback_mjd.max(mjd);
    }
}

fn record_file_esd(file: &H5File, path: &Path, totals: &mut DatasetScan) {
    if let Ok(esd_ds) = file.dataset("state/celestial/earth_sun_distance") {
        let attrs = esd_ds.attributes();
        let fill = attr_f64(&attrs, "_FillValue");
        let file_is_km = attr_string(&attrs, "units").is_some_and(|u| u.to_ascii_lowercase().contains("km"));
        if let Ok(vals) = read_dataset_f64(&esd_ds, path) {
            for &v in &vals {
                if !is_h5_fill_f64(v, fill) && v > 0.0 {
                    totals.esd_au_sum += if file_is_km || v > 1e6 { v / AU_KM } else { v };
                    totals.esd_count += 1;
                }
            }
        }
    }
}

fn scan_channel_standalone(
    file: &H5File,
    path: &Path,
    ch_name: &str,
    seen_calib: &Mutex<HashSet<(String, usize, usize)>>,
) -> Result<Option<ScannedFciChannel>> {
    let rad_path = format!("data/{ch_name}/measured/effective_radiance");
    let rad_ds = match file.dataset(&rad_path) {
        Ok(ds) => ds,
        Err(e) if is_h5_not_found(&e) => return Ok(None),
        Err(e) => return Err(h5_err(path, e)),
    };
    let shape = rad_ds.shape();
    if shape.len() != 2 {
        return Err(h5_err(path, format!("expected 2D {rad_path}, got shape {shape:?}")));
    }
    let (chunk_h, chunk_w) = (shape[0] as usize, shape[1] as usize);
    if chunk_h == 0 || chunk_w == 0 { return Ok(None); }

    let start_row_1 = read_pos_row(file, path, &format!("data/{ch_name}/measured/start_position_row"))?;
    let end_row_1 = read_pos_row(file, path, &format!("data/{ch_name}/measured/end_position_row"))?;
    if end_row_1 < start_row_1 || end_row_1 - start_row_1 + 1 != chunk_h {
        return Err(h5_err(path, format!("chunk row range {start_row_1}..={end_row_1} does not match {rad_path} height {chunk_h}")));
    }
    let (row_start_0, row_end_0) = (start_row_1 - 1, end_row_1);

    let (x_scale, x_off, full_width) = read_fci_axis(file, path, ch_name, "x", chunk_w)?;
    if chunk_w != full_width {
        return Err(h5_err(path, format!("{rad_path} width {chunk_w} does not match full width {full_width}")));
    }
    let (y_scale, y_off, full_height) = read_fci_axis(file, path, ch_name, "y", row_end_0)?;
    if row_end_0 > full_height {
        return Err(h5_err(path, format!("{rad_path} end row {row_end_0} exceeds full height {full_height}")));
    }
    if !x_scale.is_finite() || x_scale == 0.0 || !y_scale.is_finite() || y_scale == 0.0 {
        return Err(h5_err(path, format!("invalid x/y scale_factor ({x_scale}, {y_scale}) for {ch_name}")));
    }

    // FCI x is positive-West (x_scale < 0) and y is South-to-North (y_scale > 0).
    let (x0_rad, dx_rad) = if x_scale < 0.0 { (-(x_scale + x_off), -x_scale) } else { (x_scale + x_off, x_scale) };
    let (flip_y, y0_rad, dy_rad) = if y_scale > 0.0 {
        (true, (full_height as f64) * y_scale + y_off, y_scale)
    } else {
        (false, y_scale + y_off, -y_scale)
    };
    let placement = ChannelPlacement { x0_rad, y0_rad, dx_rad, dy_rad, flip_y };
    let chunk = FciBandChunk { path: path.to_path_buf(), row_start_0, row_end_0, height: chunk_h, width: chunk_w, chunk_shape: chunk_shape_2d(&rad_ds) };
    let ds_attrs = read_channel_dataset_attrs(path, &rad_ds, &rad_path)?;
    let bucket_key = (ch_name.to_string(), full_width, full_height);
    let read_calib = seen_calib.lock().unwrap_or_else(|e| e.into_inner()).insert(bucket_key);
    let calib = if read_calib {
        Some(read_channel_calibration(file, path, ch_name, &ds_attrs)?)
    } else {
        None
    };
    Ok(Some(ScannedFciChannel {
        ch_name: ch_name.to_string(),
        dataset_path: rad_path,
        full_width,
        full_height,
        placement,
        ds_attrs,
        chunk,
        calib,
    }))
}

fn scan_file_standalone(
    path: &Path,
    seen_calib: &Mutex<HashSet<(String, usize, usize)>>,
) -> Result<ScannedFciFile> {
    let file = open_hdf5_streaming(path)?;
    let root_attrs = file.root_group().map_err(|e| h5_err(path, e))?.attributes().map_err(|e| h5_err(path, e))?;
    let platform = map_platform_name(attr_string(&root_attrs, "platform").as_deref());
    let product_id = attr_string(&root_attrs, "product_id").unwrap_or_else(|| "FCI-1C-RRAD".to_string()).trim().to_string();
    let mut local = DatasetScan::new();
    record_file_time(&file, path, &root_attrs, &mut local);
    record_file_esd(&file, path, &mut local);
    let proj = parse_cf_geos_projection(&file, path, "data/mtg_geos_projection", SweepAxis::Y)?;
    let (ch_names, _) = file.group("data").map_err(|e| h5_err(path, e))?.member_names().map_err(|e| h5_err(path, e))?;
    let mut channels = Vec::new();
    for ch_name in ch_names {
        if let Some(ch) = scan_channel_standalone(&file, path, &ch_name, seen_calib)? {
            channels.push(ch);
        }
    }
    Ok(ScannedFciFile {
        path: path.to_path_buf(),
        platform,
        product_id,
        min_time_sec: local.min_time_sec,
        max_time_sec: local.max_time_sec,
        min_fallback_mjd: local.min_fallback_mjd,
        max_fallback_mjd: local.max_fallback_mjd,
        esd_au_sum: local.esd_au_sum,
        esd_count: local.esd_count,
        proj,
        channels,
    })
}

fn merge_scanned_file(
    sf: ScannedFciFile,
    totals: &mut DatasetScan,
    pending: &mut BTreeMap<(String, usize, usize), PendingBand>,
) -> Result<()> {
    match &totals.platform {
        Some(existing) if existing != &sf.platform => {
            return Err(h5_err(&sf.path, format!("inconsistent FCI chunk platform: expected '{existing}', got '{}'", sf.platform)));
        }
        None => totals.platform = Some(sf.platform),
        _ => {}
    }
    match &totals.product_id {
        Some(existing) if product_family(existing) != product_family(&sf.product_id) => {
            return Err(h5_err(&sf.path, format!("inconsistent FCI chunk product_id: expected compatible with '{existing}', got '{}'", sf.product_id)));
        }
        None => totals.product_id = Some(sf.product_id.clone()),
        _ => {}
    }
    totals.min_time_sec = totals.min_time_sec.min(sf.min_time_sec);
    totals.max_time_sec = totals.max_time_sec.max(sf.max_time_sec);
    totals.min_fallback_mjd = totals.min_fallback_mjd.min(sf.min_fallback_mjd);
    totals.max_fallback_mjd = totals.max_fallback_mjd.max(sf.max_fallback_mjd);
    totals.esd_au_sum += sf.esd_au_sum;
    totals.esd_count += sf.esd_count;

    for ch in sf.channels {
        let bucket_key = (ch.ch_name.clone(), ch.full_width, ch.full_height);
        if let Some(existing) = pending.get_mut(&bucket_key) {
            validate_chunk_consistency(existing, &sf.path, &ch.ch_name, &sf.product_id, &sf.proj, &ch.placement, &ch.ds_attrs)?;
            if existing.calib.is_none() {
                existing.calib = ch.calib;
            }
            existing.chunks.push(ch.chunk);
        } else {
            pending.insert(bucket_key, PendingBand {
                ch_name: ch.ch_name,
                product_id: sf.product_id.clone(),
                dataset_path: ch.dataset_path,
                full_width: ch.full_width,
                full_height: ch.full_height,
                placement: ch.placement,
                proj: sf.proj,
                ds_attrs: ch.ds_attrs,
                calib: ch.calib,
                chunks: vec![ch.chunk],
            });
        }
    }
    Ok(())
}

fn validate_and_sort_chunks(pb: &mut PendingBand, band_key: &BandKey) -> Result<bool> {
    pb.chunks.sort_by_key(|c| c.row_start_0);
    for win in pb.chunks.windows(2) {
        if win[1].row_start_0 < win[0].row_end_0 {
            return Err(ComposatError::Store(format!(
                "overlapping FCI chunks for band {band_key}: rows {}..{} and {}..{}",
                win[0].row_start_0, win[0].row_end_0, win[1].row_start_0, win[1].row_end_0
            )));
        }
    }
    let mut expected_row = 0usize;
    let complete = !pb.chunks.is_empty() && pb.chunks.iter().all(|c| {
        let ok = c.row_start_0 == expected_row;
        expected_row = c.row_end_0;
        ok
    }) && expected_row == pb.full_height;
    Ok(complete)
}

fn assemble_bands(pending: BTreeMap<(String, usize, usize), PendingBand>, esd_au: f64) -> Result<BTreeMap<BandKey, FciBandEntry>> {
    let mut by_channel: BTreeMap<String, Vec<PendingBand>> = BTreeMap::new();
    for (_, pb) in pending { by_channel.entry(pb.ch_name.clone()).or_default().push(pb); }
    let mut bands = BTreeMap::new();
    for (ch_name, mut variants) in by_channel {
        variants.sort_by(|a, b| b.full_width.cmp(&a.full_width));
        let multi = variants.len() > 1;
        for (idx, mut pb) in variants.into_iter().enumerate() {
            let key_str = if idx == 0 { ch_name.clone() }
                else if multi && idx == 1 { format!("{ch_name}_fdhsi") }
                else { format!("{ch_name}_{}px", pb.full_width) };
            let band_key = BandKey::new(key_str);
            let is_complete_coverage = validate_and_sort_chunks(&mut pb, &band_key)?;
            let mut calib = pb.calib.ok_or_else(|| ComposatError::Store(format!("missing calibration parameters for FCI band {band_key}")))?;
            let meta = build_geos_band_meta(
                "fci", band_key.clone(), &pb.proj,
                pb.placement.x0_rad, pb.placement.y0_rad, pb.placement.dx_rad, pb.placement.dy_rad,
                pb.full_width, pb.full_height, calib.central_wavelength_um, calib.is_vnir,
            )?;
            calib.band = band_key.clone();
            calib.earth_sun_distance_au = esd_au;
            bands.insert(band_key, FciBandEntry {
                meta, dataset_path: pb.dataset_path, calib,
                byte_order: pb.ds_attrs.byte_order, fill_value_u16: pb.ds_attrs.fill_value_u16,
                flip_y: pb.placement.flip_y, is_complete_coverage, chunks: pb.chunks,
            });
        }
    }
    Ok(bands)
}

/// Discovered Meteosat-12 (MTG-I1) FCI Level 1c multi-chunk dataset.
#[derive(Clone, Debug)]
pub struct FciDataset {
    bands: BTreeMap<BandKey, FciBandEntry>,
    platform: String,
    product_id: String,
    obs_time_midpoint_mjd: f64,
    sat_pos: SatellitePosition,
    file_pool: Arc<Hdf5FilePool>,
}

impl FciDataset {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_files(&collect_sorted_files(dir.as_ref(), is_fci_file)?)
    }

    pub fn from_files(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(ComposatError::Store("no Meteosat FCI L1c NetCDF-4 (.nc) BODY chunk files found".to_string()));
        }
        let seen_calib = Mutex::new(HashSet::new());
        let scanned = if paths.len() <= 1 {
            paths
                .iter()
                .map(|p| scan_file_standalone(p, &seen_calib))
                .collect::<Result<Vec<_>>>()?
        } else {
            paths
                .par_iter()
                .map(|p| scan_file_standalone(p, &seen_calib))
                .collect::<Result<Vec<_>>>()?
        };
        let mut pending = BTreeMap::new();
        let mut totals = DatasetScan::new();
        for sf in scanned {
            merge_scanned_file(sf, &mut totals, &mut pending)?;
        }
        if pending.is_empty() {
            return Err(ComposatError::Store("no FCI spectral channels with measured/effective_radiance found".to_string()));
        }
        let obs_time_midpoint_mjd = if totals.min_time_sec.is_finite() && totals.max_time_sec.is_finite() {
            FCI_EPOCH_MJD + 0.5 * (totals.min_time_sec + totals.max_time_sec) / 86_400.0
        } else if totals.min_fallback_mjd.is_finite() && totals.max_fallback_mjd.is_finite() {
            0.5 * (totals.min_fallback_mjd + totals.max_fallback_mjd)
        } else if totals.min_fallback_mjd.is_finite() {
            totals.min_fallback_mjd
        } else if totals.max_fallback_mjd.is_finite() {
            totals.max_fallback_mjd
        } else {
            return Err(ComposatError::Store("unable to determine observation time from FCI dataset".to_string()));
        };
        let esd_au = if totals.esd_count > 0 { totals.esd_au_sum / (totals.esd_count as f64) } else { 1.0 };
        let bands = assemble_bands(pending, esd_au)?;
        let first = bands.values().next().expect("non-empty validated above");
        let geos = first.meta.area.projection().as_geos()
            .ok_or_else(|| ComposatError::Projection("expected GEOS projection in FCI band metadata".to_string()))?;
        let sat_pos = SatellitePosition::from_geos(geos);
        Ok(Self {
            bands,
            platform: totals.platform.unwrap_or_else(|| "MTG-FCI".to_string()),
            product_id: totals.product_id.unwrap_or_else(|| "FCI-1C-RRAD".to_string()),
            obs_time_midpoint_mjd,
            sat_pos,
            file_pool: Arc::new(Hdf5FilePool::new(FCI_FILE_POOL_CAPACITY)),
        })
    }

    #[inline]
    pub fn bands(&self) -> &BTreeMap<BandKey, FciBandEntry> { &self.bands }

    #[inline]
    pub fn product_id(&self) -> &str { &self.product_id }
}

impl SatelliteDataset for FciDataset {
    #[inline]
    fn sensor(&self) -> SensorKind { SensorKind::Fci }

    #[inline]
    fn platform(&self) -> &str { &self.platform }

    #[inline]
    fn obs_time_midpoint_mjd(&self) -> f64 { self.obs_time_midpoint_mjd }

    #[inline]
    fn satellite_position(&self) -> SatellitePosition { self.sat_pos }

    fn available_bands(&self) -> Vec<BandKey> { self.bands.keys().cloned().collect() }

    fn band_meta(&self, band: &BandKey) -> Result<&BandMeta> {
        self.bands.get(band).map(|b| &b.meta).ok_or_else(|| ComposatError::BandNotFound(band.clone()))
    }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern { BandAccessPattern::RandomChunks }

    fn open_band(&self, band: &BandKey, store_ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
        let entry = self.bands.get(band).ok_or_else(|| ComposatError::BandNotFound(band.clone()))?;
        Ok(Arc::new(FciBandSource::new(entry.clone(), Arc::clone(&self.file_pool), store_ctx)))
    }
}

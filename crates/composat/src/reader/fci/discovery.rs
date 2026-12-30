use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hdf5_reader::{Attribute as H5Attribute, Dataset as H5Dataset, Hdf5File as H5File};
use quick_cache::sync::Cache as QuickCache;

use crate::band::{BandKey, BandMeta, ByteOrder, PhysicalQuantity, SensorKind};
use crate::error::{ComposatError, Result};
use crate::geo::{AreaDefinition, GeosProjection, SatellitePosition, SweepAxis};
use crate::reader::fci::calibration::FciCalibParams;
use crate::reader::fci::source::FciBandSource;
use crate::reader::hdf5_util::{
    attr_f64, attr_i64, attr_i64_pair, attr_string, chunk_shape_2d, h5_err, is_h5_fill_f64,
    is_h5_not_found, nominal_resolution_from_step_m, open_hdf5_streaming,
    parse_cf_geos_projection, parse_u16_encoding, read_dataset_f64, read_valid_scalar_f64,
    Hdf5GeosProjAttrs,
};
use crate::reader::time::parse_ymd_hms_to_mjd;
use crate::reader::{BandAccessPattern, BandSource, SatelliteDataset};
use crate::store::BandStoreContext;

/// MJD epoch of `2000-01-01T00:00:00Z` (Meteosat FCI `/time` variable epoch).
const FCI_EPOCH_MJD: f64 = 51_544.0;

/// Astronomical unit in kilometers.
const AU_KM: f64 = 149_597_870.7;

/// Upper bound on FCI grid dimensions and 1-based row indices (far above MTG HRFI's 22,272 lines).
const MAX_FCI_GRID_DIM: usize = 1_000_000;

/// Maximum number of simultaneously open FCI chunk NetCDF-4 file handles.
const FCI_FILE_POOL_CAPACITY: usize = 16;

/// Maximum number of cached `H5Dataset` handles kept per open FCI file.
const FCI_DATASET_CACHE_PER_FILE: usize = 32;

/// Return `true` if `path` looks like a Meteosat-12 FCI L1c BODY NetCDF-4 chunk file.
pub fn is_fci_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    path.is_file()
        && lower.ends_with(".nc")
        && lower.contains("fci-1c-rrad")
        && !lower.contains("chk-trail")
}

/// Return `true` if `dir` is a directory containing at least one FCI L1c BODY `.nc` chunk file.
pub fn is_fci_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.filter_map(|e| e.ok()).any(|e| is_fci_file(&e.path()))
}

struct FciOpenFile {
    file: Arc<H5File>,
    datasets: QuickCache<String, H5Dataset>,
}

/// Bounded single-flight cache of open HDF5 streaming handles and dataset handles
/// shared across all bands in an `FciDataset`.
pub(crate) struct FciFilePool {
    capacity: usize,
    files: QuickCache<PathBuf, Arc<FciOpenFile>>,
}

impl std::fmt::Debug for FciFilePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FciFilePool")
            .field("capacity", &self.capacity)
            .field("open_handles", &self.files.len())
            .finish()
    }
}

impl FciFilePool {
    pub(crate) fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            files: QuickCache::new(capacity),
        }
    }

    fn get_or_open_entry_with(
        &self,
        path: &Path,
        opener: impl FnOnce(&Path) -> Result<H5File>,
    ) -> Result<Arc<FciOpenFile>> {
        self.files.get_or_insert_with(path, || {
            let file = Arc::new(opener(path)?);
            Ok(Arc::new(FciOpenFile {
                file,
                datasets: QuickCache::new(FCI_DATASET_CACHE_PER_FILE),
            }))
        })
    }

    #[cfg(test)]
    pub(crate) fn get_or_open(&self, path: &Path) -> Result<Arc<H5File>> {
        Ok(Arc::clone(
            &self.get_or_open_entry_with(path, open_hdf5_streaming)?.file,
        ))
    }

    pub(crate) fn get_or_open_dataset(&self, path: &Path, dataset_path: &str) -> Result<H5Dataset> {
        let entry = self.get_or_open_entry_with(path, open_hdf5_streaming)?;
        entry
            .datasets
            .get_or_insert_with(dataset_path, || {
                entry.file.dataset(dataset_path).map_err(|e| h5_err(path, e))
            })
    }
}

/// Physical row-range slice belonging to a single FCI BODY chunk file.
#[derive(Clone, Debug)]
pub struct FciBandChunk {
    pub path: PathBuf,
    /// 0-based inclusive start row in the file's native (South-up) row order.
    pub row_start_0: usize,
    /// 0-based exclusive end row in the file's native (South-up) row order.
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
    /// True when the raw NetCDF-4 rows are stored South-to-North (`y_scale > 0`) and must be flipped vertically.
    pub flip_y: bool,
    /// True when `chunks` cover every row `0..meta.area.height()` with no gaps.
    pub is_complete_coverage: bool,
    /// Chunks sorted ascending by `row_start_0`.
    pub chunks: Vec<FciBandChunk>,
}

struct PendingBand {
    ch_name: String,
    product_id: String,
    dataset_path: String,
    full_width: usize,
    full_height: usize,
    x0_rad: f64,
    y0_rad: f64,
    dx_rad: f64,
    dy_rad: f64,
    sub_lon_deg: f64,
    r_s_km: f64,
    r_eq_km: f64,
    r_pol_km: f64,
    sweep: SweepAxis,
    byte_order: ByteOrder,
    fill_value_u16: u16,
    flip_y: bool,
    calib: FciCalibParams,
    chunks: Vec<FciBandChunk>,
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
    match ch_name {
        "vis_04" => Some(0.444),
        "vis_05" => Some(0.510),
        "vis_06" => Some(0.640),
        "vis_08" => Some(0.865),
        "vis_09" => Some(0.914),
        "nir_13" => Some(1.380),
        "nir_16" => Some(1.610),
        "nir_22" => Some(2.250),
        "ir_38" => Some(3.800),
        "wv_63" => Some(6.300),
        "wv_73" => Some(7.350),
        "ir_87" => Some(8.700),
        "ir_97" => Some(9.660),
        "ir_105" => Some(10.500),
        "ir_123" => Some(12.300),
        "ir_133" => Some(13.300),
        _ => None,
    }
}

fn read_pos_row(file: &H5File, path: &Path, ds_path: &str) -> Result<usize> {
    let ds = file.dataset(ds_path).map_err(|e| h5_err(path, e))?;
    let vals = read_dataset_f64(&ds, path)?;
    let v = *vals
        .first()
        .ok_or_else(|| h5_err(path, format!("dataset '{ds_path}' is empty")))?;
    let attrs = ds.attributes();
    let fill = attr_f64(&attrs, "_FillValue");
    if is_h5_fill_f64(v, fill) || v < 1.0 || v > (MAX_FCI_GRID_DIM as f64) {
        return Err(h5_err(
            path,
            format!("invalid row position {v} in '{ds_path}' (expected 1..={MAX_FCI_GRID_DIM})"),
        ));
    }
    Ok(v.round() as usize)
}

/// Normalize FDHSI/HRFI product IDs so coexisting full-disk and high-resolution FCI chunks match.
fn product_family(pid: &str) -> String {
    pid.replace("FDHSI", "RAD").replace("HRFI", "RAD")
}

/// Cross-file metadata and observation totals accumulated while scanning FCI chunk files.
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

/// Full-frame grid attributes read from a channel's `x`/`y` datasets.
struct ChannelGrid {
    full_width: usize,
    full_height: usize,
    x_scale: f64,
    x_off: f64,
    y_scale: f64,
    y_off: f64,
}

/// Radian placement and row orientation derived from a channel's grid attributes.
struct ChannelPlacement {
    x0_rad: f64,
    y0_rad: f64,
    dx_rad: f64,
    dy_rad: f64,
    flip_y: bool,
}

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

struct ChannelCalibration {
    calib: FciCalibParams,
    byte_order: ByteOrder,
    fill_value_u16: u16,
}

#[inline]
fn f64_approx_eq(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9_f64.max(1e-9 * a.abs().max(b.abs()))
}

#[inline]
fn opt_f64_approx_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => f64_approx_eq(x, y),
        (None, None) => true,
        _ => false,
    }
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
    let err = |field: &str, expected: String, got: String| -> ComposatError {
        h5_err(
            path,
            format!(
                "inconsistent FCI chunk for channel '{ch_name}': {field} mismatch (expected {expected}, got {got})"
            ),
        )
    };

    if existing.product_id != file_product_id {
        return Err(err(
            "product_id",
            existing.product_id.clone(),
            file_product_id.to_string(),
        ));
    }

    if existing.flip_y != placement.flip_y {
        return Err(err(
            "flip_y",
            existing.flip_y.to_string(),
            placement.flip_y.to_string(),
        ));
    }
    for (field, a, b) in [
        ("x0_rad", existing.x0_rad, placement.x0_rad),
        ("y0_rad", existing.y0_rad, placement.y0_rad),
        ("dx_rad", existing.dx_rad, placement.dx_rad),
        ("dy_rad", existing.dy_rad, placement.dy_rad),
    ] {
        if !f64_approx_eq(a, b) {
            return Err(err(field, a.to_string(), b.to_string()));
        }
    }

    if existing.sweep != proj.sweep {
        return Err(err(
            "sweep",
            format!("{:?}", existing.sweep),
            format!("{:?}", proj.sweep),
        ));
    }
    for (field, a, b) in [
        ("sub_lon_deg", existing.sub_lon_deg, proj.sub_lon_deg),
        ("r_s_km", existing.r_s_km, proj.r_s_km),
        ("r_eq_km", existing.r_eq_km, proj.r_eq_km),
        ("r_pol_km", existing.r_pol_km, proj.r_pol_km),
    ] {
        if !f64_approx_eq(a, b) {
            return Err(err(field, a.to_string(), b.to_string()));
        }
    }

    if existing.byte_order != attrs.byte_order {
        return Err(err(
            "byte_order",
            format!("{:?}", existing.byte_order),
            format!("{:?}", attrs.byte_order),
        ));
    }
    if existing.calib.signed_raw != attrs.signed_raw {
        return Err(err(
            "signed_raw",
            existing.calib.signed_raw.to_string(),
            attrs.signed_raw.to_string(),
        ));
    }
    for (field, a, b) in [
        ("scale_factor", existing.calib.scale_factor, attrs.scale_factor),
        ("add_offset", existing.calib.add_offset, attrs.add_offset),
    ] {
        if !f64_approx_eq(a, b) {
            return Err(err(field, a.to_string(), b.to_string()));
        }
    }
    for (field, a, b) in [
        (
            "warm_scale_factor",
            existing.calib.warm_scale_factor,
            attrs.warm_scale_factor,
        ),
        (
            "warm_add_offset",
            existing.calib.warm_add_offset,
            attrs.warm_add_offset,
        ),
    ] {
        if !opt_f64_approx_eq(a, b) {
            return Err(err(field, format!("{a:?}"), format!("{b:?}")));
        }
    }
    if existing.calib.fill_value != attrs.fill_value {
        return Err(err(
            "fill_value",
            format!("{:?}", existing.calib.fill_value),
            format!("{:?}", attrs.fill_value),
        ));
    }
    if existing.fill_value_u16 != attrs.fill_value_u16 {
        return Err(err(
            "fill_value_u16",
            existing.fill_value_u16.to_string(),
            attrs.fill_value_u16.to_string(),
        ));
    }
    if existing.calib.valid_range != attrs.valid_range {
        return Err(err(
            "valid_range",
            format!("{:?}", existing.calib.valid_range),
            format!("{:?}", attrs.valid_range),
        ));
    }
    if existing.calib.valid_cold_range != attrs.valid_cold_range {
        return Err(err(
            "valid_cold_range",
            format!("{:?}", existing.calib.valid_cold_range),
            format!("{:?}", attrs.valid_cold_range),
        ));
    }

    Ok(())
}

fn scan_file(
    path: &Path,
    totals: &mut DatasetScan,
    pending: &mut BTreeMap<(String, usize, usize), PendingBand>,
) -> Result<()> {
    let file = open_hdf5_streaming(path)?;
    let root_attrs = file
        .root_group()
        .map_err(|e| h5_err(path, e))?
        .attributes()
        .map_err(|e| h5_err(path, e))?;

    let file_platform = map_platform_name(attr_string(&root_attrs, "platform").as_deref());
    if let Some(ref existing) = totals.platform {
        if existing != &file_platform {
            return Err(h5_err(
                path,
                format!(
                    "inconsistent FCI chunk platform: expected '{existing}', got '{file_platform}'"
                ),
            ));
        }
    } else {
        totals.platform = Some(file_platform);
    }

    let file_product_id = attr_string(&root_attrs, "product_id")
        .unwrap_or_else(|| "FCI-1C-RRAD".to_string())
        .trim()
        .to_string();
    if let Some(ref existing) = totals.product_id {
        if product_family(existing) != product_family(&file_product_id) {
            return Err(h5_err(
                path,
                format!(
                    "inconsistent FCI chunk product_id: expected compatible with '{existing}', got '{file_product_id}'"
                ),
            ));
        }
    } else {
        totals.product_id = Some(file_product_id.clone());
    }

    record_file_time(&file, path, &root_attrs, totals);
    record_file_esd(&file, path, totals);

    // Projection definition from `/data/mtg_geos_projection`.
    let proj = parse_cf_geos_projection(&file, path, "data/mtg_geos_projection", SweepAxis::Y)?;

    scan_band_channels(&file, path, &file_product_id, &proj, pending)
}

fn record_file_time(
    file: &H5File,
    path: &Path,
    root_attrs: &[H5Attribute],
    totals: &mut DatasetScan,
) {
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
    if let Some(mjd) = attr_string(root_attrs, "time_coverage_start")
        .as_deref()
        .and_then(parse_ymd_hms_to_mjd)
    {
        totals.min_fallback_mjd = totals.min_fallback_mjd.min(mjd);
    }
    if let Some(mjd) = attr_string(root_attrs, "time_coverage_end")
        .as_deref()
        .and_then(parse_ymd_hms_to_mjd)
    {
        totals.max_fallback_mjd = totals.max_fallback_mjd.max(mjd);
    }
}

fn record_file_esd(file: &H5File, path: &Path, totals: &mut DatasetScan) {
    if let Ok(esd_ds) = file.dataset("state/celestial/earth_sun_distance") {
        let attrs = esd_ds.attributes();
        let fill = attr_f64(&attrs, "_FillValue");
        let file_is_km = attr_string(&attrs, "units")
            .is_some_and(|u| u.to_ascii_lowercase().contains("km"));
        if let Ok(vals) = read_dataset_f64(&esd_ds, path) {
            for &v in &vals {
                if !is_h5_fill_f64(v, fill) && v > 0.0 {
                    let v_au = if file_is_km || v > 1e6 { v / AU_KM } else { v };
                    totals.esd_au_sum += v_au;
                    totals.esd_count += 1;
                }
            }
        }
    }
}

fn scan_band_channels(
    file: &H5File,
    path: &Path,
    file_product_id: &str,
    proj: &Hdf5GeosProjAttrs,
    pending: &mut BTreeMap<(String, usize, usize), PendingBand>,
) -> Result<()> {
    let data_grp = file.group("data").map_err(|e| h5_err(path, e))?;
    let (ch_names, _) = data_grp.member_names().map_err(|e| h5_err(path, e))?;

    for ch_name in ch_names {
        scan_channel(file, path, &ch_name, file_product_id, proj, pending)?;
    }
    Ok(())
}

fn scan_channel(
    file: &H5File,
    path: &Path,
    ch_name: &str,
    file_product_id: &str,
    proj: &Hdf5GeosProjAttrs,
    pending: &mut BTreeMap<(String, usize, usize), PendingBand>,
) -> Result<()> {
    let rad_path = format!("data/{ch_name}/measured/effective_radiance");
    let rad_ds = match file.dataset(&rad_path) {
        Ok(ds) => ds,
        Err(e) if is_h5_not_found(&e) => return Ok(()),
        Err(e) => return Err(h5_err(path, e)),
    };

    let shape = rad_ds.shape();
    if shape.len() != 2 {
        return Err(h5_err(
            path,
            format!("expected 2D {rad_path}, got shape {shape:?}"),
        ));
    }
    let chunk_h = shape[0] as usize;
    let chunk_w = shape[1] as usize;
    if chunk_h == 0 || chunk_w == 0 {
        return Ok(());
    }

    let (row_start_0, row_end_0) = read_chunk_rows(file, path, ch_name, &rad_path, chunk_h)?;
    let chunk_shape = chunk_shape_2d(&rad_ds);
    let grid = read_channel_grid(file, path, ch_name, &rad_path, chunk_w, row_end_0)?;

    let bucket_key = (ch_name.to_string(), grid.full_width, grid.full_height);
    let placement = channel_placement(&grid, path, ch_name)?;
    let chunk = FciBandChunk {
        path: path.to_path_buf(),
        row_start_0,
        row_end_0,
        height: chunk_h,
        width: chunk_w,
        chunk_shape,
    };
    if let Some(existing) = pending.get_mut(&bucket_key) {
        let ds_attrs = read_channel_dataset_attrs(path, &rad_ds, &rad_path)?;
        validate_chunk_consistency(
            existing,
            path,
            ch_name,
            file_product_id,
            proj,
            &placement,
            &ds_attrs,
        )?;
        existing.chunks.push(chunk);
        return Ok(());
    }

    let calibration = read_channel_calibration(file, path, ch_name, &rad_ds, &rad_path)?;

    pending.insert(
        bucket_key,
        PendingBand {
            ch_name: ch_name.to_string(),
            product_id: file_product_id.to_string(),
            dataset_path: rad_path,
            full_width: grid.full_width,
            full_height: grid.full_height,
            x0_rad: placement.x0_rad,
            y0_rad: placement.y0_rad,
            dx_rad: placement.dx_rad,
            dy_rad: placement.dy_rad,
            sub_lon_deg: proj.sub_lon_deg,
            r_s_km: proj.r_s_km,
            r_eq_km: proj.r_eq_km,
            r_pol_km: proj.r_pol_km,
            sweep: proj.sweep,
            byte_order: calibration.byte_order,
            fill_value_u16: calibration.fill_value_u16,
            flip_y: placement.flip_y,
            calib: calibration.calib,
            chunks: vec![chunk],
        },
    );
    Ok(())
}

fn read_chunk_rows(
    file: &H5File,
    path: &Path,
    ch_name: &str,
    rad_path: &str,
    chunk_h: usize,
) -> Result<(usize, usize)> {
    let start_row_1 = read_pos_row(
        file,
        path,
        &format!("data/{ch_name}/measured/start_position_row"),
    )?;
    let end_row_1 = read_pos_row(
        file,
        path,
        &format!("data/{ch_name}/measured/end_position_row"),
    )?;
    if end_row_1 < start_row_1 || end_row_1 - start_row_1 + 1 != chunk_h {
        return Err(h5_err(
            path,
            format!(
                "chunk row range {start_row_1}..={end_row_1} does not match {rad_path} height {chunk_h}"
            ),
        ));
    }
    Ok((start_row_1 - 1, end_row_1))
}

fn parse_grid_extent_from_valid_range(
    attrs: &[H5Attribute],
    path: &Path,
    axis: &str,
    ch_name: &str,
    fallback: usize,
) -> Result<usize> {
    let Some((lo, hi)) = attr_i64_pair(attrs, "valid_range") else {
        return Ok(fallback);
    };
    if hi <= 0 || lo > hi || hi > (MAX_FCI_GRID_DIM as i64) {
        return Err(h5_err(
            path,
            format!(
                "invalid {axis} valid_range [{lo}, {hi}] for {ch_name} (expected upper bound in 1..={MAX_FCI_GRID_DIM} and lo <= hi)"
            ),
        ));
    }
    usize::try_from(hi).map_err(|_| {
        h5_err(
            path,
            format!("invalid {axis} valid_range upper bound {hi} for {ch_name}"),
        )
    })
}

fn read_channel_grid(
    file: &H5File,
    path: &Path,
    ch_name: &str,
    rad_path: &str,
    chunk_w: usize,
    fallback_full_height: usize,
) -> Result<ChannelGrid> {
    let x_ds = file
        .dataset(&format!("data/{ch_name}/measured/x"))
        .map_err(|e| h5_err(path, e))?;
    let x_attrs = x_ds.attributes();
    let x_scale = attr_f64(&x_attrs, "scale_factor")
        .ok_or_else(|| h5_err(path, format!("missing x scale_factor for {ch_name}")))?;
    let x_off = attr_f64(&x_attrs, "add_offset").unwrap_or(0.0);
    let full_width =
        parse_grid_extent_from_valid_range(&x_attrs, path, "x", ch_name, chunk_w)?;
    if chunk_w != full_width {
        return Err(h5_err(
            path,
            format!("{rad_path} width {chunk_w} does not match full width {full_width}"),
        ));
    }

    let y_ds = file
        .dataset(&format!("data/{ch_name}/measured/y"))
        .map_err(|e| h5_err(path, e))?;
    let y_attrs = y_ds.attributes();
    let y_scale = attr_f64(&y_attrs, "scale_factor")
        .ok_or_else(|| h5_err(path, format!("missing y scale_factor for {ch_name}")))?;
    let y_off = attr_f64(&y_attrs, "add_offset").unwrap_or(0.0);
    let full_height = parse_grid_extent_from_valid_range(
        &y_attrs,
        path,
        "y",
        ch_name,
        fallback_full_height,
    )?;
    if fallback_full_height > full_height {
        return Err(h5_err(
            path,
            format!(
                "{rad_path} end row {fallback_full_height} exceeds full height {full_height}"
            ),
        ));
    }

    Ok(ChannelGrid {
        full_width,
        full_height,
        x_scale,
        x_off,
        y_scale,
        y_off,
    })
}

fn channel_placement(grid: &ChannelGrid, path: &Path, ch_name: &str) -> Result<ChannelPlacement> {
    if !grid.x_scale.is_finite()
        || grid.x_scale == 0.0
        || !grid.y_scale.is_finite()
        || grid.y_scale == 0.0
    {
        return Err(h5_err(
            path,
            format!(
                "invalid x/y scale_factor ({}, {}) for {ch_name}",
                grid.x_scale, grid.y_scale
            ),
        ));
    }

    // FCI x is positive-West (x_scale < 0, col 1 at +0.1556 rad West).
    // Convert to PROJ `+proj=geos` positive-East without flipping columns horizontally.
    let (x0_rad, dx_rad) = if grid.x_scale < 0.0 {
        (-(1.0 * grid.x_scale + grid.x_off), -grid.x_scale)
    } else {
        (1.0 * grid.x_scale + grid.x_off, grid.x_scale)
    };

    // FCI y is South-to-North (y_scale > 0, row 1 at -0.1556 rad South).
    // Flip rows vertically in `FciBandSource::read_rect_raw` to expose North-up rasters.
    let (flip_y, y0_rad, dy_rad) = if grid.y_scale > 0.0 {
        (
            true,
            (grid.full_height as f64) * grid.y_scale + grid.y_off,
            grid.y_scale,
        )
    } else {
        (false, 1.0 * grid.y_scale + grid.y_off, -grid.y_scale)
    };

    Ok(ChannelPlacement {
        x0_rad,
        y0_rad,
        dx_rad,
        dy_rad,
        flip_y,
    })
}

/// Lightweight metadata read directly from `effective_radiance`'s HDF5 dtype and attributes
/// (no extra HDF5 dataset reads), shared by initial band setup and subsequent chunk validation.
fn read_channel_dataset_attrs(
    path: &Path,
    rad_ds: &H5Dataset,
    rad_path: &str,
) -> Result<ChannelDatasetAttrs> {
    let rad_dt = rad_ds.dtype();
    let rad_attrs = rad_ds.attributes();
    let (byte_order, signed_raw) = parse_u16_encoding(path, rad_dt, &rad_attrs, rad_path)?;

    let scale_factor = attr_f64(&rad_attrs, "scale_factor").unwrap_or(1.0);
    let add_offset = attr_f64(&rad_attrs, "add_offset").unwrap_or(0.0);
    let warm_scale_factor = attr_f64(&rad_attrs, "warm_scale_factor");
    let warm_add_offset = attr_f64(&rad_attrs, "warm_add_offset");
    let fill_value = attr_i64(&rad_attrs, "_FillValue");
    let fill_value_u16 = if signed_raw {
        fill_value
            .and_then(|v| i16::try_from(v).ok())
            .map(|s| s as u16)
            .unwrap_or(i16::MIN as u16)
    } else {
        fill_value
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(u16::MAX)
    };
    let valid_range = attr_i64_pair(&rad_attrs, "valid_range");
    let valid_cold_range = attr_i64_pair(&rad_attrs, "valid_cold_range");

    Ok(ChannelDatasetAttrs {
        byte_order,
        signed_raw,
        scale_factor,
        add_offset,
        warm_scale_factor,
        warm_add_offset,
        fill_value,
        fill_value_u16,
        valid_range,
        valid_cold_range,
    })
}

fn read_channel_calibration(
    file: &H5File,
    path: &Path,
    ch_name: &str,
    rad_ds: &H5Dataset,
    rad_path: &str,
) -> Result<ChannelCalibration> {
    let ds_attrs = read_channel_dataset_attrs(path, rad_ds, rad_path)?;

    let prefix = format!("data/{ch_name}/measured");
    let solar_irradiance = read_valid_scalar_f64(
        file,
        path,
        &format!("{prefix}/channel_effective_solar_irradiance"),
    )?;
    let vc = read_valid_scalar_f64(
        file,
        path,
        &format!("{prefix}/radiance_to_bt_conversion_coefficient_wavenumber"),
    )?;
    let a = read_valid_scalar_f64(
        file,
        path,
        &format!("{prefix}/radiance_to_bt_conversion_coefficient_a"),
    )?;
    let b = read_valid_scalar_f64(
        file,
        path,
        &format!("{prefix}/radiance_to_bt_conversion_coefficient_b"),
    )?;
    let c1 = read_valid_scalar_f64(
        file,
        path,
        &format!("{prefix}/radiance_to_bt_conversion_constant_c1"),
    )?;
    let c2 = read_valid_scalar_f64(
        file,
        path,
        &format!("{prefix}/radiance_to_bt_conversion_constant_c2"),
    )?;
    let radiance_unit_conversion = read_valid_scalar_f64(
        file,
        path,
        &format!("{prefix}/radiance_unit_conversion_coefficient"),
    )?;

    // Classify IR first: `ir_38` carries both solar irradiance and Planck constants.
    let has_valid_planck = vc.is_some_and(|v| v > 0.0)
        && c1.is_some_and(|v| v > 0.0)
        && c2.is_some_and(|v| v > 0.0)
        && a.is_some_and(|v| v != 0.0)
        && b.is_some();
    let is_vnir = !has_valid_planck;

    let central_wavelength_um = if let Some(v) = vc.filter(|&v| v > 0.0) {
        10_000.0 / v
    } else if let Some(u) = radiance_unit_conversion.filter(|&u| u > 0.0) {
        (10.0 / u).sqrt()
    } else {
        nominal_wavelength_um(ch_name).ok_or_else(|| {
            h5_err(
                path,
                format!("cannot determine central wavelength for FCI channel '{ch_name}'"),
            )
        })?
    };

    let calib = FciCalibParams {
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
        vc,
        a,
        b,
        c1,
        c2,
    };

    Ok(ChannelCalibration {
        calib,
        byte_order: ds_attrs.byte_order,
        fill_value_u16: ds_attrs.fill_value_u16,
    })
}

fn resolve_obs_time_midpoint(totals: &DatasetScan) -> Result<f64> {
    let Some(obs_time_midpoint_mjd) = midpoint_mjd_from_totals(totals) else {
        return Err(ComposatError::Store(
            "unable to determine observation time from FCI dataset".to_string(),
        ));
    };
    Ok(obs_time_midpoint_mjd)
}

fn midpoint_mjd_from_totals(totals: &DatasetScan) -> Option<f64> {
    if totals.min_time_sec.is_finite() && totals.max_time_sec.is_finite() {
        Some(FCI_EPOCH_MJD + 0.5 * (totals.min_time_sec + totals.max_time_sec) / 86_400.0)
    } else if totals.min_fallback_mjd.is_finite() && totals.max_fallback_mjd.is_finite() {
        Some(0.5 * (totals.min_fallback_mjd + totals.max_fallback_mjd))
    } else if totals.min_fallback_mjd.is_finite() {
        Some(totals.min_fallback_mjd)
    } else if totals.max_fallback_mjd.is_finite() {
        Some(totals.max_fallback_mjd)
    } else {
        None
    }
}

fn resolve_earth_sun_distance_au(totals: &DatasetScan) -> f64 {
    if totals.esd_count > 0 {
        totals.esd_au_sum / (totals.esd_count as f64)
    } else {
        1.0
    }
}

fn assemble_bands(
    pending: BTreeMap<(String, usize, usize), PendingBand>,
    earth_sun_distance_au: f64,
) -> Result<BTreeMap<BandKey, FciBandEntry>> {
    // Group pending entries by channel name so FDHSI & HRFI overlap assigns deterministic keys.
    let mut by_channel: BTreeMap<String, Vec<PendingBand>> = BTreeMap::new();
    for (_, pb) in pending {
        by_channel.entry(pb.ch_name.clone()).or_default().push(pb);
    }

    let mut bands: BTreeMap<BandKey, FciBandEntry> = BTreeMap::new();
    for (ch_name, mut variants) in by_channel {
        // Highest resolution (largest width) gets the canonical channel name.
        variants.sort_by(|a, b| b.full_width.cmp(&a.full_width));
        let multi = variants.len() > 1;

        for (idx, mut pb) in variants.into_iter().enumerate() {
            let band_key = variant_band_key(&ch_name, idx, multi, pb.full_width);
            let is_complete_coverage = validate_and_sort_chunks(&mut pb, &band_key)?;
            let entry = build_band_entry(
                pb,
                band_key.clone(),
                is_complete_coverage,
                earth_sun_distance_au,
            )?;
            bands.insert(band_key, entry);
        }
    }
    Ok(bands)
}

fn variant_band_key(ch_name: &str, idx: usize, multi: bool, full_width: usize) -> BandKey {
    let key_str = if idx == 0 {
        ch_name.to_string()
    } else if multi && idx == 1 {
        format!("{ch_name}_fdhsi")
    } else {
        format!("{ch_name}_{full_width}px")
    };
    BandKey::new(key_str)
}

fn validate_and_sort_chunks(pb: &mut PendingBand, band_key: &BandKey) -> Result<bool> {
    // Sort chunks by row_start_0 (never by filename creation timestamp!).
    pb.chunks.sort_by_key(|c| c.row_start_0);
    for win in pb.chunks.windows(2) {
        if win[1].row_start_0 < win[0].row_end_0 {
            return Err(ComposatError::Store(format!(
                "overlapping FCI chunks for band {band_key}: rows {}..{} and {}..{}",
                win[0].row_start_0, win[0].row_end_0, win[1].row_start_0, win[1].row_end_0
            )));
        }
    }

    let mut is_complete_coverage = !pb.chunks.is_empty();
    let mut expected_row = 0usize;
    for c in &pb.chunks {
        if c.row_start_0 != expected_row {
            is_complete_coverage = false;
            break;
        }
        expected_row = c.row_end_0;
    }
    if expected_row != pb.full_height {
        is_complete_coverage = false;
    }
    Ok(is_complete_coverage)
}

fn build_band_entry(
    mut pb: PendingBand,
    band_key: BandKey,
    is_complete_coverage: bool,
    earth_sun_distance_au: f64,
) -> Result<FciBandEntry> {
    let geos = GeosProjection::from_fixed_grid(
        pb.sub_lon_deg,
        pb.r_s_km,
        pb.r_eq_km,
        pb.r_pol_km,
        pb.x0_rad,
        pb.y0_rad,
        pb.dx_rad,
        pb.dy_rad,
        pb.sweep,
    )?;
    let h_m = geos.h_m();
    let area = AreaDefinition::from_geos_grid(
        format!("fci_{}", band_key.as_str().to_ascii_lowercase()),
        geos,
        pb.full_width,
        pb.full_height,
        0,
    )?;
    let nominal_resolution_m = nominal_resolution_from_step_m(pb.dx_rad * h_m);
    let quantity = if pb.calib.is_vnir {
        PhysicalQuantity::ReflectancePercent
    } else {
        PhysicalQuantity::BrightnessTemperatureK
    };

    pb.calib.band = band_key.clone();
    pb.calib.earth_sun_distance_au = earth_sun_distance_au;

    let meta = BandMeta {
        key: band_key,
        area,
        central_wavelength_um: pb.calib.central_wavelength_um,
        nominal_resolution_m,
        quantity,
    };

    Ok(FciBandEntry {
        meta,
        dataset_path: pb.dataset_path,
        calib: pb.calib,
        byte_order: pb.byte_order,
        fill_value_u16: pb.fill_value_u16,
        flip_y: pb.flip_y,
        is_complete_coverage,
        chunks: pb.chunks,
    })
}

/// Discovered Meteosat-12 (MTG-I1) FCI Level 1c multi-chunk dataset.
#[derive(Clone, Debug)]
pub struct FciDataset {
    bands: BTreeMap<BandKey, FciBandEntry>,
    platform: String,
    product_id: String,
    obs_time_midpoint_mjd: f64,
    sat_pos: SatellitePosition,
    file_pool: Arc<FciFilePool>,
}

impl FciDataset {
    /// Discover all FCI L1c BODY `.nc` chunk files inside `dir`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if is_fci_file(&path) {
                paths.push(path);
            }
        }
        paths.sort();
        Self::from_files(&paths)
    }

    /// Build an `FciDataset` from an explicit list of FCI L1c BODY `.nc` chunk files.
    pub fn from_files(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(ComposatError::Store(
                "no Meteosat FCI L1c NetCDF-4 (.nc) BODY chunk files found".to_string(),
            ));
        }

        // Keyed by (channel_name, full_width, full_height) so FDHSI & HRFI coexist cleanly.
        let mut pending: BTreeMap<(String, usize, usize), PendingBand> = BTreeMap::new();
        let mut totals = DatasetScan::new();
        for path in paths {
            scan_file(path, &mut totals, &mut pending)?;
        }

        if pending.is_empty() {
            return Err(ComposatError::Store(
                "no FCI spectral channels with measured/effective_radiance found".to_string(),
            ));
        }

        let obs_time_midpoint_mjd = resolve_obs_time_midpoint(&totals)?;
        let earth_sun_distance_au = resolve_earth_sun_distance_au(&totals);
        let bands = assemble_bands(pending, earth_sun_distance_au)?;

        let first = bands.values().next().expect("non-empty validated above");
        let geos = first.meta.area.projection().as_geos().ok_or_else(|| {
            ComposatError::Projection("expected GEOS projection in FCI band metadata".to_string())
        })?;
        let sat_pos = SatellitePosition::from_geos(geos);

        Ok(Self {
            bands,
            platform: totals.platform.unwrap_or_else(|| "MTG-FCI".to_string()),
            product_id: totals
                .product_id
                .unwrap_or_else(|| "FCI-1C-RRAD".to_string()),
            obs_time_midpoint_mjd,
            sat_pos,
            file_pool: Arc::new(FciFilePool::new(FCI_FILE_POOL_CAPACITY)),
        })
    }

    #[inline]
    pub fn bands(&self) -> &BTreeMap<BandKey, FciBandEntry> {
        &self.bands
    }

    #[inline]
    pub fn product_id(&self) -> &str {
        &self.product_id
    }
}

impl SatelliteDataset for FciDataset {
    #[inline]
    fn sensor(&self) -> SensorKind {
        SensorKind::Fci
    }

    #[inline]
    fn platform(&self) -> &str {
        &self.platform
    }

    #[inline]
    fn obs_time_midpoint_mjd(&self) -> f64 {
        self.obs_time_midpoint_mjd
    }

    #[inline]
    fn satellite_position(&self) -> SatellitePosition {
        self.sat_pos
    }

    fn available_bands(&self) -> Vec<BandKey> {
        self.bands.keys().cloned().collect()
    }

    fn band_meta(&self, band: &BandKey) -> Result<&BandMeta> {
        self.bands
            .get(band)
            .map(|b| &b.meta)
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))
    }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern {
        BandAccessPattern::RandomChunks
    }

    fn open_band(
        &self,
        band: &BandKey,
        store_ctx: &BandStoreContext,
    ) -> Result<Arc<dyn BandSource>> {
        let entry = self
            .bands
            .get(band)
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))?;
        Ok(Arc::new(FciBandSource::new(
            entry.clone(),
            Arc::clone(&self.file_pool),
            store_ctx,
        )))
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
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .unwrap();
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn file_pool_single_flight_deduplicates_concurrent_opens() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("chunk.nc");
        write_minimal_h5(&path);

        let pool = Arc::new(FciFilePool::new(4));
        let opens = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(2));

        let mut handles = Vec::new();
        for _ in 0..2 {
            let pool = Arc::clone(&pool);
            let opens = Arc::clone(&opens);
            let barrier = Arc::clone(&barrier);
            let path = path.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                pool.get_or_open_entry_with(&path, |p| {
                    opens.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    open_hdf5_streaming(p)
                })
                .unwrap()
            }));
        }

        let e0 = handles.remove(0).join().unwrap();
        let e1 = handles.remove(0).join().unwrap();
        assert_eq!(opens.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&e0, &e1));
    }

    #[test]
    fn file_pool_caches_datasets_and_bounds_capacity() {
        let dir = tempfile::TempDir::new().unwrap();
        let p1 = dir.path().join("c1.nc");
        let p2 = dir.path().join("c2.nc");
        let p3 = dir.path().join("c3.nc");
        for p in [&p1, &p2, &p3] {
            write_minimal_h5(p);
        }

        let pool = FciFilePool::new(2);
        let ds1 = pool.get_or_open_dataset(&p1, "val").unwrap();
        let ds2 = pool.get_or_open_dataset(&p1, "val").unwrap();
        assert_eq!(ds1.read_array::<u16>().unwrap().as_slice().unwrap(), &[1, 2, 3, 4]);
        assert_eq!(ds2.read_array::<u16>().unwrap().as_slice().unwrap(), &[1, 2, 3, 4]);

        let _ = pool.get_or_open(&p2).unwrap();
        let _ = pool.get_or_open(&p3).unwrap();
        assert!(
            pool.files.len() <= 2,
            "pool exceeded capacity: {} > 2",
            pool.files.len()
        );
    }
}

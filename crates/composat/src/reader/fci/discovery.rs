use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hdf5_reader::Hdf5File as H5File;

use crate::band::{BandKey, BandMeta, ByteOrder, PhysicalQuantity, SensorKind};
use crate::error::{ComposatError, Result};
use crate::geo::{AreaDefinition, GeosProjection, SatellitePosition, SweepAxis};
use crate::reader::fci::calibration::FciCalibParams;
use crate::reader::fci::source::FciBandSource;
use crate::reader::hdf5_util::{
    attr_f64, attr_i64, attr_i64_pair, attr_string, chunk_shape_2d, h5_err, is_h5_not_found,
    nominal_resolution_from_step_m, open_hdf5_streaming, parse_cf_geos_projection,
    parse_u16_encoding, read_dataset_f64, read_valid_scalar_f64,
};
use crate::reader::time::parse_ymd_hms_to_mjd;
use crate::reader::{BandAccessPattern, BandSource, SatelliteDataset};
use crate::store::BandStoreContext;

/// MJD epoch of `2000-01-01T00:00:00Z` (Meteosat FCI `/time` variable epoch).
const FCI_EPOCH_MJD: f64 = 51_544.0;

/// Astronomical unit in kilometers.
const AU_KM: f64 = 149_597_870.7;

/// Maximum number of simultaneously open FCI chunk NetCDF-4 file handles.
const FCI_FILE_POOL_CAPACITY: usize = 16;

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

/// Bounded LRU pool of open HDF5 streaming handles shared across all bands in an `FciDataset`.
pub(crate) struct FciFilePool {
    capacity: usize,
    entries: Mutex<VecDeque<(PathBuf, Arc<H5File>)>>,
}

impl std::fmt::Debug for FciFilePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let len = self.entries.lock().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("FciFilePool")
            .field("capacity", &self.capacity)
            .field("open_handles", &len)
            .finish()
    }
}

impl FciFilePool {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Mutex::new(VecDeque::with_capacity(capacity.max(1))),
        }
    }

    pub(crate) fn get_or_open(&self, path: &Path) -> Result<Arc<H5File>> {
        {
            let mut guard = self
                .entries
                .lock()
                .map_err(|_| ComposatError::Store("FCI file pool mutex poisoned".to_string()))?;
            if let Some(pos) = guard.iter().position(|(p, _)| p == path) {
                let entry = guard.remove(pos).expect("position valid");
                let handle = Arc::clone(&entry.1);
                guard.push_back(entry);
                return Ok(handle);
            }
        }

        // Open outside the lock to avoid blocking concurrent threads on I/O.
        let opened = Arc::new(open_hdf5_streaming(path)?);

        let mut guard = self
            .entries
            .lock()
            .map_err(|_| ComposatError::Store("FCI file pool mutex poisoned".to_string()))?;
        if let Some(pos) = guard.iter().position(|(p, _)| p == path) {
            let entry = guard.remove(pos).expect("position valid");
            let handle = Arc::clone(&entry.1);
            guard.push_back(entry);
            return Ok(handle);
        }
        while guard.len() >= self.capacity {
            guard.pop_front();
        }
        guard.push_back((path.to_path_buf(), Arc::clone(&opened)));
        Ok(opened)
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
    if !v.is_finite() || v < 1.0 {
        return Err(h5_err(
            path,
            format!("invalid row position {v} in '{ds_path}' (expected >= 1)"),
        ));
    }
    Ok(v.round() as usize)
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

        let mut platform: Option<String> = None;
        let mut product_id: Option<String> = None;
        let mut min_time_sec = f64::INFINITY;
        let mut max_time_sec = f64::NEG_INFINITY;
        let mut min_fallback_mjd = f64::INFINITY;
        let mut max_fallback_mjd = f64::NEG_INFINITY;
        let mut esd_sum = 0.0f64;
        let mut esd_count = 0usize;
        let mut esd_is_km = false;

        // Keyed by (channel_name, full_width, full_height) so FDHSI & HRFI coexist cleanly.
        let mut pending: BTreeMap<(String, usize, usize), PendingBand> = BTreeMap::new();

        for path in paths {
            let file = open_hdf5_streaming(path)?;
            let root_attrs = file
                .root_group()
                .map_err(|e| h5_err(path, e))?
                .attributes()
                .map_err(|e| h5_err(path, e))?;

            if platform.is_none() {
                platform = Some(map_platform_name(
                    attr_string(&root_attrs, "platform").as_deref(),
                ));
            }
            if product_id.is_none() {
                product_id = Some(
                    attr_string(&root_attrs, "product_id")
                        .unwrap_or_else(|| "FCI-1C-RRAD".to_string())
                        .trim()
                        .to_string(),
                );
            }

            if let Ok(time_ds) = file.dataset("time") {
                if let Ok(vals) = read_dataset_f64(&time_ds, path) {
                    for &t in &vals {
                        if t.is_finite() && (0.0..1e30).contains(&t) {
                            min_time_sec = min_time_sec.min(t);
                            max_time_sec = max_time_sec.max(t);
                        }
                    }
                }
            }
            if let Some(mjd) = attr_string(&root_attrs, "time_coverage_start")
                .as_deref()
                .and_then(parse_ymd_hms_to_mjd)
            {
                min_fallback_mjd = min_fallback_mjd.min(mjd);
            }
            if let Some(mjd) = attr_string(&root_attrs, "time_coverage_end")
                .as_deref()
                .and_then(parse_ymd_hms_to_mjd)
            {
                max_fallback_mjd = max_fallback_mjd.max(mjd);
            }

            if let Ok(esd_ds) = file.dataset("state/celestial/earth_sun_distance") {
                let attrs = esd_ds.attributes();
                if attr_string(&attrs, "units")
                    .is_some_and(|u| u.to_ascii_lowercase().contains("km"))
                {
                    esd_is_km = true;
                }
                if let Ok(vals) = read_dataset_f64(&esd_ds, path) {
                    for &v in &vals {
                        if v.is_finite() && v > 0.0 && v < 1e30 {
                            esd_sum += v;
                            esd_count += 1;
                        }
                    }
                }
            }

            // Projection definition from `/data/mtg_geos_projection`.
            let proj =
                parse_cf_geos_projection(&file, path, "data/mtg_geos_projection", SweepAxis::Y)?;

            let data_grp = file.group("data").map_err(|e| h5_err(path, e))?;
            let (ch_names, _) = data_grp.member_names().map_err(|e| h5_err(path, e))?;

            for ch_name in ch_names {
                let rad_path = format!("data/{ch_name}/measured/effective_radiance");
                let rad_ds = match file.dataset(&rad_path) {
                    Ok(ds) => ds,
                    Err(e) if is_h5_not_found(&e) => continue,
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
                    continue;
                }

                let start_row_1 =
                    read_pos_row(&file, path, &format!("data/{ch_name}/measured/start_position_row"))?;
                let end_row_1 =
                    read_pos_row(&file, path, &format!("data/{ch_name}/measured/end_position_row"))?;
                if end_row_1 < start_row_1 || end_row_1 - start_row_1 + 1 != chunk_h {
                    return Err(h5_err(
                        path,
                        format!(
                            "chunk row range {start_row_1}..={end_row_1} does not match {rad_path} height {chunk_h}"
                        ),
                    ));
                }
                let row_start_0 = start_row_1 - 1;
                let row_end_0 = end_row_1;

                let chunk_shape = chunk_shape_2d(&rad_ds);

                let x_ds = file
                    .dataset(&format!("data/{ch_name}/measured/x"))
                    .map_err(|e| h5_err(path, e))?;
                let x_attrs = x_ds.attributes();
                let x_scale = attr_f64(&x_attrs, "scale_factor")
                    .ok_or_else(|| h5_err(path, format!("missing x scale_factor for {ch_name}")))?;
                let x_off = attr_f64(&x_attrs, "add_offset").unwrap_or(0.0);
                let full_width = attr_i64_pair(&x_attrs, "valid_range")
                    .map(|(_, hi)| hi as usize)
                    .unwrap_or(chunk_w);
                if chunk_w != full_width {
                    return Err(h5_err(
                        path,
                        format!(
                            "{rad_path} width {chunk_w} does not match full width {full_width}"
                        ),
                    ));
                }

                let y_ds = file
                    .dataset(&format!("data/{ch_name}/measured/y"))
                    .map_err(|e| h5_err(path, e))?;
                let y_attrs = y_ds.attributes();
                let y_scale = attr_f64(&y_attrs, "scale_factor")
                    .ok_or_else(|| h5_err(path, format!("missing y scale_factor for {ch_name}")))?;
                let y_off = attr_f64(&y_attrs, "add_offset").unwrap_or(0.0);
                let full_height = attr_i64_pair(&y_attrs, "valid_range")
                    .map(|(_, hi)| hi as usize)
                    .unwrap_or(end_row_1);

                let bucket_key = (ch_name.clone(), full_width, full_height);
                if let Some(existing) = pending.get_mut(&bucket_key) {
                    existing.chunks.push(FciBandChunk {
                        path: path.to_path_buf(),
                        row_start_0,
                        row_end_0,
                        height: chunk_h,
                        width: chunk_w,
                        chunk_shape,
                    });
                    continue;
                }

                if !x_scale.is_finite() || x_scale == 0.0 || !y_scale.is_finite() || y_scale == 0.0 {
                    return Err(h5_err(
                        path,
                        format!("invalid x/y scale_factor ({x_scale}, {y_scale}) for {ch_name}"),
                    ));
                }

                // FCI x is positive-West (x_scale < 0, col 1 at +0.1556 rad West).
                // Convert to PROJ `+proj=geos` positive-East without flipping columns horizontally.
                let (x0_rad, dx_rad) = if x_scale < 0.0 {
                    (-(1.0 * x_scale + x_off), -x_scale)
                } else {
                    (1.0 * x_scale + x_off, x_scale)
                };

                // FCI y is South-to-North (y_scale > 0, row 1 at -0.1556 rad South).
                // Flip rows vertically in `FciBandSource::read_rect_raw` to expose North-up rasters.
                let (flip_y, y0_rad, dy_rad) = if y_scale > 0.0 {
                    (true, (full_height as f64) * y_scale + y_off, y_scale)
                } else {
                    (false, 1.0 * y_scale + y_off, -y_scale)
                };

                let rad_dt = rad_ds.dtype();
                let rad_attrs = rad_ds.attributes();
                let (byte_order, signed_raw) =
                    parse_u16_encoding(path, rad_dt, &rad_attrs, &rad_path)?;

                let scale_factor = attr_f64(&rad_attrs, "scale_factor").unwrap_or(1.0);
                let add_offset = attr_f64(&rad_attrs, "add_offset").unwrap_or(0.0);
                let warm_scale_factor = attr_f64(&rad_attrs, "warm_scale_factor");
                let warm_add_offset = attr_f64(&rad_attrs, "warm_add_offset");
                let fill_value = attr_i64(&rad_attrs, "_FillValue");
                let fill_value_u16 = fill_value
                    .and_then(|v| u16::try_from(v).ok())
                    .unwrap_or(u16::MAX);
                let valid_range = attr_i64_pair(&rad_attrs, "valid_range");
                let valid_cold_range = attr_i64_pair(&rad_attrs, "valid_cold_range");

                let prefix = format!("data/{ch_name}/measured");
                let solar_irradiance = read_valid_scalar_f64(
                    &file,
                    path,
                    &format!("{prefix}/channel_effective_solar_irradiance"),
                )?;
                let vc = read_valid_scalar_f64(
                    &file,
                    path,
                    &format!("{prefix}/radiance_to_bt_conversion_coefficient_wavenumber"),
                )?;
                let a = read_valid_scalar_f64(
                    &file,
                    path,
                    &format!("{prefix}/radiance_to_bt_conversion_coefficient_a"),
                )?;
                let b = read_valid_scalar_f64(
                    &file,
                    path,
                    &format!("{prefix}/radiance_to_bt_conversion_coefficient_b"),
                )?;
                let c1 = read_valid_scalar_f64(
                    &file,
                    path,
                    &format!("{prefix}/radiance_to_bt_conversion_constant_c1"),
                )?;
                let c2 = read_valid_scalar_f64(
                    &file,
                    path,
                    &format!("{prefix}/radiance_to_bt_conversion_constant_c2"),
                )?;
                let radiance_unit_conversion = read_valid_scalar_f64(
                    &file,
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
                    nominal_wavelength_um(&ch_name).ok_or_else(|| {
                        h5_err(
                            path,
                            format!("cannot determine central wavelength for FCI channel '{ch_name}'"),
                        )
                    })?
                };

                let calib = FciCalibParams {
                    band: BandKey::new(&ch_name),
                    is_vnir,
                    central_wavelength_um,
                    scale_factor,
                    add_offset,
                    warm_scale_factor,
                    warm_add_offset,
                    fill_value,
                    valid_range,
                    valid_cold_range,
                    signed_raw,
                    radiance_unit_conversion,
                    solar_irradiance,
                    earth_sun_distance_au: 1.0,
                    vc,
                    a,
                    b,
                    c1,
                    c2,
                };

                pending.insert(
                    bucket_key,
                    PendingBand {
                        ch_name,
                        dataset_path: rad_path,
                        full_width,
                        full_height,
                        x0_rad,
                        y0_rad,
                        dx_rad,
                        dy_rad,
                        sub_lon_deg: proj.sub_lon_deg,
                        r_s_km: proj.r_s_km,
                        r_eq_km: proj.r_eq_km,
                        r_pol_km: proj.r_pol_km,
                        sweep: proj.sweep,
                        byte_order,
                        fill_value_u16,
                        flip_y,
                        calib,
                        chunks: vec![FciBandChunk {
                            path: path.to_path_buf(),
                            row_start_0,
                            row_end_0,
                            height: chunk_h,
                            width: chunk_w,
                            chunk_shape,
                        }],
                    },
                );
            }
        }

        if pending.is_empty() {
            return Err(ComposatError::Store(
                "no FCI spectral channels with measured/effective_radiance found".to_string(),
            ));
        }

        let obs_time_midpoint_mjd = if min_time_sec.is_finite() && max_time_sec.is_finite() {
            FCI_EPOCH_MJD + 0.5 * (min_time_sec + max_time_sec) / 86_400.0
        } else if min_fallback_mjd.is_finite() && max_fallback_mjd.is_finite() {
            0.5 * (min_fallback_mjd + max_fallback_mjd)
        } else if min_fallback_mjd.is_finite() {
            min_fallback_mjd
        } else if max_fallback_mjd.is_finite() {
            max_fallback_mjd
        } else {
            return Err(ComposatError::Store(
                "unable to determine observation time from FCI dataset".to_string(),
            ));
        };

        let earth_sun_distance_au = if esd_count > 0 {
            let mean = esd_sum / (esd_count as f64);
            if esd_is_km || mean > 1e6 {
                mean / AU_KM
            } else {
                mean
            }
        } else {
            1.0
        };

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
                let key_str = if idx == 0 {
                    ch_name.clone()
                } else if multi && idx == 1 {
                    format!("{ch_name}_fdhsi")
                } else {
                    format!("{ch_name}_{}px", pb.full_width)
                };
                let band_key = BandKey::new(key_str);

                // Sort chunks by row_start_0 (never by filename creation timestamp!).
                pb.chunks.sort_by_key(|c| c.row_start_0);
                for win in pb.chunks.windows(2) {
                    if win[1].row_start_0 < win[0].row_end_0 {
                        return Err(ComposatError::Store(format!(
                            "overlapping FCI chunks for band {band_key}: rows {}..{} and {}..{}",
                            win[0].row_start_0,
                            win[0].row_end_0,
                            win[1].row_start_0,
                            win[1].row_end_0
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
                    key: band_key.clone(),
                    area,
                    central_wavelength_um: pb.calib.central_wavelength_um,
                    nominal_resolution_m,
                    quantity,
                };

                bands.insert(
                    band_key,
                    FciBandEntry {
                        meta,
                        dataset_path: pb.dataset_path,
                        calib: pb.calib,
                        byte_order: pb.byte_order,
                        fill_value_u16: pb.fill_value_u16,
                        flip_y: pb.flip_y,
                        is_complete_coverage,
                        chunks: pb.chunks,
                    },
                );
            }
        }

        let first = bands.values().next().expect("non-empty validated above");
        let geos = first.meta.area.projection().as_geos().ok_or_else(|| {
            ComposatError::Projection("expected GEOS projection in FCI band metadata".to_string())
        })?;
        let sat_pos = SatellitePosition::from_geos(geos);

        Ok(Self {
            bands,
            platform: platform.unwrap_or_else(|| "MTG-FCI".to_string()),
            product_id: product_id.unwrap_or_else(|| "FCI-1C-RRAD".to_string()),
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

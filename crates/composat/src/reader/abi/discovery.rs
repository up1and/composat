use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::band::{BandKey, BandMeta, ByteOrder, PhysicalQuantity, SensorKind};
use crate::error::{ComposatError, Result};
use crate::geo::{AreaDefinition, GeosProjection, SatellitePosition, SweepAxis};
use crate::reader::abi::calibration::AbiCalibParams;
use crate::reader::abi::source::AbiBandSource;
use crate::reader::hdf5_util::{
    attr_f64, attr_i64, attr_i64_pair, attr_string, chunk_shape_2d, h5_err,
    nominal_resolution_from_step_m, open_hdf5_streaming, parse_cf_geos_projection,
    parse_u16_encoding, read_dataset_f64, read_dataset_i32, read_valid_scalar_f64,
};
use crate::reader::{BandAccessPattern, BandSource, SatelliteDataset};
use crate::store::BandStoreContext;

/// MJD epoch of J2000.0 noon (`2000-01-01T12:00:00Z`), the GOES-R ABI `t` variable epoch.
const J2000_NOON_MJD: f64 = 51_544.5;

/// Return `true` if `path` looks like a GOES-R ABI L1b Radiance NetCDF-4 file.
pub fn is_abi_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    path.is_file() && lower.ends_with(".nc") && lower.contains("abi-l1b-rad")
}

/// Return `true` if `dir` is a directory containing at least one GOES-R ABI L1b Radiance `.nc` file.
pub fn is_abi_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.filter_map(|e| e.ok()).any(|e| is_abi_file(&e.path()))
}

fn read_required_scalar_f64(file: &hdf5_reader::Hdf5File, path: &Path, name: &str) -> Result<f64> {
    read_valid_scalar_f64(file, path, name)?.ok_or_else(|| {
        h5_err(
            path,
            format!("missing or invalid required scalar dataset '{name}'"),
        )
    })
}

fn read_band_number(file: &hdf5_reader::Hdf5File, path: &Path) -> Result<u8> {
    let ds = file.dataset("band_id").map_err(|e| h5_err(path, e))?;
    let vals = read_dataset_i32(&ds, path)?;
    let num = *vals
        .first()
        .ok_or_else(|| h5_err(path, "band_id dataset is empty"))?;
    if !(1..=16).contains(&num) {
        return Err(h5_err(
            path,
            format!("unexpected ABI band_id {num} (expected 1..=16)"),
        ));
    }
    Ok(num as u8)
}

fn map_platform_name(raw: Option<&str>) -> String {
    match raw.map(str::trim) {
        Some("G16") => "GOES-16".to_string(),
        Some("G17") => "GOES-17".to_string(),
        Some("G18") => "GOES-18".to_string(),
        Some("G19") => "GOES-19".to_string(),
        Some(other) if !other.is_empty() => other.to_string(),
        _ => "GOES-ABI".to_string(),
    }
}

/// Discovered metadata for a single GOES-R ABI L1b band NetCDF-4 file.
#[derive(Clone, Debug)]
pub struct AbiBandFile {
    pub path: PathBuf,
    pub platform: String,
    pub scene_id: String,
    pub obs_time_mjd: f64,
    pub meta: BandMeta,
    pub calib: AbiCalibParams,
    pub byte_order: ByteOrder,
    pub chunk_shape: Option<(usize, usize)>,
}

/// Parse metadata from a single GOES-R ABI L1b Radiance NetCDF-4 file without reading pixel data.
pub fn parse_abi_band_file(path: impl AsRef<Path>) -> Result<AbiBandFile> {
    let path = path.as_ref();
    let file = open_hdf5_streaming(path)?;

    let root_attrs = file
        .root_group()
        .map_err(|e| h5_err(path, e))?
        .attributes()
        .map_err(|e| h5_err(path, e))?;
    let platform = map_platform_name(attr_string(&root_attrs, "platform_ID").as_deref());
    let scene_id = attr_string(&root_attrs, "scene_id")
        .unwrap_or_else(|| "Unknown".to_string())
        .trim()
        .to_string();

    let band_num = read_band_number(&file, path)?;
    let band_key = BandKey::new(format!("C{band_num:02}"));
    let central_wavelength_um = read_required_scalar_f64(&file, path, "band_wavelength")?;
    let t_j2000_sec = read_required_scalar_f64(&file, path, "t")?;
    let obs_time_mjd = J2000_NOON_MJD + t_j2000_sec / 86_400.0;

    // Projection parameters from `goes_imager_projection`.
    let proj = parse_cf_geos_projection(&file, path, "goes_imager_projection", SweepAxis::X)?;

    // Raster shape, raw integer layout, chunk geometry, and calibration attributes from `Rad`.
    let rad_ds = file.dataset("Rad").map_err(|e| h5_err(path, e))?;
    let rad_shape = rad_ds.shape();
    if rad_shape.len() != 2 {
        return Err(h5_err(
            path,
            format!("expected 2D Rad dataset, got shape {rad_shape:?}"),
        ));
    }
    let height = rad_shape[0] as usize;
    let width = rad_shape[1] as usize;
    if width == 0 || height == 0 {
        return Err(h5_err(
            path,
            format!("empty Rad dataset shape {width}x{height}"),
        ));
    }

    let rad_dt = rad_ds.dtype();
    let chunk_shape = chunk_shape_2d(&rad_ds);
    let rad_attrs = rad_ds.attributes();
    let (byte_order, signed_raw) = parse_u16_encoding(path, rad_dt, &rad_attrs, "Rad")?;

    let scale_factor = attr_f64(&rad_attrs, "scale_factor").unwrap_or(1.0);
    let add_offset = attr_f64(&rad_attrs, "add_offset").unwrap_or(0.0);
    let fill_value = attr_i64(&rad_attrs, "_FillValue");
    let valid_range = attr_i64_pair(&rad_attrs, "valid_range");
    let units = attr_string(&rad_attrs, "units").unwrap_or_default();
    let rad_is_wavenumber = units.contains("cm-1");

    // Fixed-grid scan-angle coordinates `x` and `y`.
    let x_ds = file.dataset("x").map_err(|e| h5_err(path, e))?;
    let x_attrs = x_ds.attributes();
    let x_scale_attr = attr_f64(&x_attrs, "scale_factor");
    let x_scale = x_scale_attr.unwrap_or(1.0);
    let x_offset = attr_f64(&x_attrs, "add_offset").unwrap_or(0.0);
    let x_raw = read_dataset_f64(&x_ds, path)?;
    if x_raw.len() != width {
        return Err(h5_err(
            path,
            format!("x coordinate length {} does not match width {width}", x_raw.len()),
        ));
    }
    let x_first_rad = x_raw[0] * x_scale + x_offset;
    let x_last_rad = x_raw[width - 1] * x_scale + x_offset;

    let y_ds = file.dataset("y").map_err(|e| h5_err(path, e))?;
    let y_attrs = y_ds.attributes();
    let y_scale_attr = attr_f64(&y_attrs, "scale_factor");
    let y_scale = y_scale_attr.unwrap_or(1.0);
    let y_offset = attr_f64(&y_attrs, "add_offset").unwrap_or(0.0);
    let y_raw = read_dataset_f64(&y_ds, path)?;
    if y_raw.len() != height {
        return Err(h5_err(
            path,
            format!("y coordinate length {} does not match height {height}", y_raw.len()),
        ));
    }
    let y_first_rad = y_raw[0] * y_scale + y_offset;
    let y_last_rad = y_raw[height - 1] * y_scale + y_offset;

    if width > 1 && x_last_rad <= x_first_rad {
        return Err(h5_err(
            path,
            format!(
                "unsupported descending x coordinate axis ({x_first_rad} -> {x_last_rad})"
            ),
        ));
    }
    if height > 1 && y_first_rad <= y_last_rad {
        return Err(h5_err(
            path,
            format!(
                "unsupported ascending y coordinate axis ({y_first_rad} -> {y_last_rad})"
            ),
        ));
    }

    let dx_rad = match x_scale_attr {
        Some(s) if s.is_finite() && s.abs() > 0.0 => s.abs(),
        _ if width > 1 => (x_last_rad - x_first_rad) / ((width - 1) as f64),
        _ => {
            return Err(h5_err(path, "cannot determine x scan-angle increment dx_rad"));
        }
    };
    let dy_rad = match y_scale_attr {
        Some(s) if s.is_finite() && s.abs() > 0.0 => s.abs(),
        _ if height > 1 => (y_first_rad - y_last_rad) / ((height - 1) as f64),
        _ => {
            return Err(h5_err(path, "cannot determine y scan-angle increment dy_rad"));
        }
    };

    let geos = GeosProjection::from_fixed_grid(
        proj.sub_lon_deg,
        proj.r_s_km,
        proj.r_eq_km,
        proj.r_pol_km,
        x_first_rad,
        y_first_rad,
        dx_rad,
        dy_rad,
        proj.sweep,
    )?;
    let area = AreaDefinition::from_geos_grid(
        format!("abi_{}", band_key.as_str().to_ascii_lowercase()),
        geos,
        width,
        height,
        0,
    )?;
    let nominal_resolution_m = nominal_resolution_from_step_m(dx_rad * proj.h_m);

    // Calibration datasets (VNIR: kappa0 / esun + d; IR: planck_fk1/fk2/bc1/bc2).
    let mut kappa0 = read_valid_scalar_f64(&file, path, "kappa0")?;
    let planck_fk1 = read_valid_scalar_f64(&file, path, "planck_fk1")?;
    let planck_fk2 = read_valid_scalar_f64(&file, path, "planck_fk2")?;
    let planck_bc1 = read_valid_scalar_f64(&file, path, "planck_bc1")?;
    let planck_bc2 = read_valid_scalar_f64(&file, path, "planck_bc2")?;

    let has_valid_kappa0 = kappa0.is_some_and(|k| k.is_finite() && k > 0.0);
    let has_valid_planck = planck_fk1.is_some_and(|v| v.is_finite() && v > 0.0)
        && planck_fk2.is_some_and(|v| v.is_finite() && v > 0.0);
    let is_vnir = if has_valid_planck || rad_is_wavenumber {
        false
    } else {
        has_valid_kappa0 || band_num <= 6
    };
    if is_vnir && !has_valid_kappa0 {
        if let (Some(esun), Some(d_au)) = (
            read_valid_scalar_f64(&file, path, "esun")?,
            read_valid_scalar_f64(&file, path, "earth_sun_distance_anomaly_in_AU")?,
        ) {
            if esun.is_finite() && esun > 0.0 && d_au.is_finite() && d_au > 0.0 {
                kappa0 = Some(PI * d_au * d_au / esun);
            }
        }
    }

    let quantity = if is_vnir {
        PhysicalQuantity::ReflectancePercent
    } else {
        PhysicalQuantity::BrightnessTemperatureK
    };

    let calib = AbiCalibParams {
        band: band_key.clone(),
        is_vnir,
        central_wavelength_um,
        scale_factor,
        add_offset,
        fill_value,
        valid_range,
        signed_raw,
        rad_is_wavenumber,
        kappa0,
        planck_fk1,
        planck_fk2,
        planck_bc1,
        planck_bc2,
    };

    let meta = BandMeta {
        key: band_key,
        area,
        central_wavelength_um,
        nominal_resolution_m,
        quantity,
    };

    Ok(AbiBandFile {
        path: path.to_path_buf(),
        platform,
        scene_id,
        obs_time_mjd,
        meta,
        calib,
        byte_order,
        chunk_shape,
    })
}

/// Discovered GOES-R ABI L1b multi-band dataset backed by NetCDF-4/HDF5 files.
#[derive(Clone, Debug)]
pub struct AbiDataset {
    bands: BTreeMap<BandKey, AbiBandFile>,
    platform: String,
    scene_id: String,
    obs_time_midpoint_mjd: f64,
    sat_pos: SatellitePosition,
}

impl AbiDataset {
    /// Discover all GOES-R ABI L1b Radiance `.nc` files inside `dir`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if is_abi_file(&path) {
                paths.push(path);
            }
        }
        paths.sort();
        Self::from_files(&paths)
    }

    /// Build an `AbiDataset` from an explicit list of GOES-R ABI L1b `.nc` files.
    pub fn from_files(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(ComposatError::Store(
                "no GOES ABI L1b NetCDF-4 (.nc) files found".to_string(),
            ));
        }

        let mut bands: BTreeMap<BandKey, AbiBandFile> = BTreeMap::new();
        let mut mjd_sum = 0.0f64;
        let mut mjd_count = 0usize;

        for path in paths {
            let bf = parse_abi_band_file(path)?;
            let key = bf.meta.key.clone();
            if let Some(existing) = bands.get(&key) {
                return Err(ComposatError::Store(format!(
                    "duplicate ABI band {key} found in '{}' and '{}'",
                    existing.path.display(),
                    bf.path.display()
                )));
            }
            if bf.obs_time_mjd.is_finite() {
                mjd_sum += bf.obs_time_mjd;
                mjd_count += 1;
            }
            bands.insert(key, bf);
        }

        let first = bands
            .values()
            .next()
            .expect("non-empty validated above");
        let geos = first.meta.area.projection().as_geos().ok_or_else(|| {
            ComposatError::Projection("expected GEOS projection in ABI band metadata".to_string())
        })?;
        let sat_pos = SatellitePosition::from_geos(geos);
        let obs_time_midpoint_mjd = if mjd_count > 0 {
            mjd_sum / (mjd_count as f64)
        } else {
            first.obs_time_mjd
        };

        Ok(Self {
            platform: first.platform.clone(),
            scene_id: first.scene_id.clone(),
            obs_time_midpoint_mjd,
            sat_pos,
            bands,
        })
    }

    #[inline]
    pub fn bands(&self) -> &BTreeMap<BandKey, AbiBandFile> {
        &self.bands
    }

    #[inline]
    pub fn scene_id(&self) -> &str {
        &self.scene_id
    }
}

impl SatelliteDataset for AbiDataset {
    #[inline]
    fn sensor(&self) -> SensorKind {
        SensorKind::Abi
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
        Ok(Arc::new(AbiBandSource::open(entry, store_ctx)?))
    }
}

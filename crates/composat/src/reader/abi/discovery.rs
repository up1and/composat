use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hdf5_reader::Hdf5File;
use rayon::prelude::*;

use crate::band::{BandKey, BandMeta, ByteOrder, SensorKind};
use crate::error::{ComposatError, Result};
use crate::geo::{SatellitePosition, SweepAxis};
use crate::reader::abi::calibration::{has_valid_planck_constants, AbiCalibParams};
use crate::reader::abi::source::AbiBandSource;
use crate::reader::hdf5_util::{
    attr_f64, attr_i64, attr_i64_pair, attr_string, build_geos_band_meta, chunk_shape_2d,
    collect_sorted_files, dir_has_matching_file, h5_err, open_hdf5_streaming,
    parse_cf_geos_projection, parse_u16_encoding, read_dataset_f64, read_dataset_i32,
    read_valid_scalar_f64,
};
use crate::reader::{BandAccessPattern, BandSource, SatelliteDataset};
use crate::store::BandStoreContext;

/// MJD epoch of J2000.0 noon (`2000-01-01T12:00:00Z`), the GOES-R ABI `t` variable epoch.
const J2000_NOON_MJD: f64 = 51_544.5;

/// Return `true` if `path` looks like a GOES-R ABI L1b Radiance NetCDF-4 file.
pub fn is_abi_file(path: &Path) -> bool {
    path.is_file()
        && path.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
            let lower = n.to_ascii_lowercase();
            lower.ends_with(".nc") && lower.contains("abi-l1b-rad")
        })
}

/// Return `true` if `dir` is a directory containing at least one GOES-R ABI L1b Radiance `.nc` file.
pub fn is_abi_dir(dir: &Path) -> bool { dir_has_matching_file(dir, is_abi_file) }

fn read_required_scalar_f64(file: &Hdf5File, path: &Path, name: &str) -> Result<f64> {
    read_valid_scalar_f64(file, path, name)?
        .ok_or_else(|| h5_err(path, format!("missing or invalid required scalar dataset '{name}'")))
}

fn read_band_number(file: &Hdf5File, path: &Path) -> Result<u8> {
    let ds = file.dataset("band_id").map_err(|e| h5_err(path, e))?;
    let num = *read_dataset_i32(&ds, path)?.first().ok_or_else(|| h5_err(path, "band_id dataset is empty"))?;
    if !(1..=16).contains(&num) {
        return Err(h5_err(path, format!("unexpected ABI band_id {num} (expected 1..=16)")));
    }
    Ok(num as u8)
}

fn read_scan_axis(file: &Hdf5File, path: &Path, name: &str, expected_len: usize) -> Result<(f64, f64, Option<f64>)> {
    let ds = file.dataset(name).map_err(|e| h5_err(path, e))?;
    let attrs = ds.attributes();
    let scale_attr = attr_f64(&attrs, "scale_factor");
    let (scale, offset) = (scale_attr.unwrap_or(1.0), attr_f64(&attrs, "add_offset").unwrap_or(0.0));
    let raw = read_dataset_f64(&ds, path)?;
    if raw.len() != expected_len {
        return Err(h5_err(path, format!("{name} coordinate length {} does not match {expected_len}", raw.len())));
    }
    Ok((raw[0] * scale + offset, raw[expected_len - 1] * scale + offset, scale_attr))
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
    let root_attrs = file.root_group().map_err(|e| h5_err(path, e))?.attributes().map_err(|e| h5_err(path, e))?;
    let platform = map_platform_name(attr_string(&root_attrs, "platform_ID").as_deref());
    let scene_id = attr_string(&root_attrs, "scene_id").unwrap_or_else(|| "Unknown".to_string()).trim().to_string();

    let band_num = read_band_number(&file, path)?;
    let band_key = BandKey::new(format!("C{band_num:02}"));
    let central_wavelength_um = read_required_scalar_f64(&file, path, "band_wavelength")?;
    let obs_time_mjd = J2000_NOON_MJD + read_required_scalar_f64(&file, path, "t")? / 86_400.0;
    let proj = parse_cf_geos_projection(&file, path, "goes_imager_projection", SweepAxis::X)?;

    let rad_ds = file.dataset("Rad").map_err(|e| h5_err(path, e))?;
    let shape = rad_ds.shape();
    if shape.len() != 2 {
        return Err(h5_err(path, format!("expected 2D Rad dataset, got shape {shape:?}")));
    }
    let (height, width) = (shape[0] as usize, shape[1] as usize);
    if width == 0 || height == 0 {
        return Err(h5_err(path, format!("empty Rad dataset shape {width}x{height}")));
    }
    let chunk_shape = chunk_shape_2d(&rad_ds);
    let rad_attrs = rad_ds.attributes();
    let (byte_order, signed_raw) = parse_u16_encoding(path, rad_ds.dtype(), &rad_attrs, "Rad")?;
    let scale_factor = attr_f64(&rad_attrs, "scale_factor").unwrap_or(1.0);
    let add_offset = attr_f64(&rad_attrs, "add_offset").unwrap_or(0.0);
    let fill_value = attr_i64(&rad_attrs, "_FillValue");
    let valid_range = attr_i64_pair(&rad_attrs, "valid_range");
    let rad_is_wavenumber = attr_string(&rad_attrs, "units").is_some_and(|u| u.contains("cm-1"));

    let (x_first, x_last, x_scale) = read_scan_axis(&file, path, "x", width)?;
    let (y_first, y_last, y_scale) = read_scan_axis(&file, path, "y", height)?;
    if width > 1 && x_last <= x_first {
        return Err(h5_err(path, format!("unsupported descending x coordinate axis ({x_first} -> {x_last})")));
    }
    if height > 1 && y_first <= y_last {
        return Err(h5_err(path, format!("unsupported ascending y coordinate axis ({y_first} -> {y_last})")));
    }
    let resolve_step = |axis: &str, scale: Option<f64>, len: usize, span: f64| -> Result<f64> {
        match scale {
            Some(s) if s.is_finite() && s.abs() > 0.0 => Ok(s.abs()),
            _ if len > 1 => Ok(span / ((len - 1) as f64)),
            _ => Err(h5_err(path, format!("cannot determine {axis} scan-angle increment d{axis}_rad"))),
        }
    };
    let dx_rad = resolve_step("x", x_scale, width, x_last - x_first)?;
    let dy_rad = resolve_step("y", y_scale, height, y_first - y_last)?;

    let mut kappa0 = read_valid_scalar_f64(&file, path, "kappa0")?;
    let planck_fk1 = read_valid_scalar_f64(&file, path, "planck_fk1")?;
    let planck_fk2 = read_valid_scalar_f64(&file, path, "planck_fk2")?;
    let planck_bc1 = read_valid_scalar_f64(&file, path, "planck_bc1")?;
    let planck_bc2 = read_valid_scalar_f64(&file, path, "planck_bc2")?;
    let has_valid_kappa0 = kappa0.is_some_and(|k| k.is_finite() && k > 0.0);
    let has_valid_planck = has_valid_planck_constants(planck_fk1, planck_fk2, planck_bc1, planck_bc2);
    let is_vnir = !(has_valid_planck || rad_is_wavenumber) && (has_valid_kappa0 || band_num <= 6);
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

    let meta = build_geos_band_meta("abi", band_key.clone(), &proj, x_first, y_first, dx_rad, dy_rad, width, height, central_wavelength_um, is_vnir)?;
    let calib = AbiCalibParams {
        band: band_key, is_vnir, central_wavelength_um, scale_factor, add_offset, fill_value, valid_range,
        signed_raw, rad_is_wavenumber, kappa0, planck_fk1, planck_fk2, planck_bc1, planck_bc2,
    };
    Ok(AbiBandFile { path: path.to_path_buf(), platform, scene_id, obs_time_mjd, meta, calib, byte_order, chunk_shape })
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
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_files(&collect_sorted_files(dir.as_ref(), is_abi_file)?)
    }

    pub fn from_files(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(ComposatError::Store("no GOES ABI L1b NetCDF-4 (.nc) files found".to_string()));
        }
        let parsed = if paths.len() <= 1 {
            paths.iter().map(parse_abi_band_file).collect::<Result<Vec<_>>>()?
        } else {
            paths.par_iter().map(parse_abi_band_file).collect::<Result<Vec<_>>>()?
        };
        let mut bands: BTreeMap<BandKey, AbiBandFile> = BTreeMap::new();
        let (mut mjd_sum, mut mjd_count) = (0.0f64, 0usize);
        for bf in parsed {
            let key = bf.meta.key.clone();
            if let Some(existing) = bands.get(&key) {
                return Err(ComposatError::Store(format!("duplicate ABI band {key} found in '{}' and '{}'", existing.path.display(), bf.path.display())));
            }
            if bf.obs_time_mjd.is_finite() { mjd_sum += bf.obs_time_mjd; mjd_count += 1; }
            bands.insert(key, bf);
        }
        let first = bands.values().next().expect("non-empty validated above");
        let geos = first.meta.area.projection().as_geos()
            .ok_or_else(|| ComposatError::Projection("expected GEOS projection in ABI band metadata".to_string()))?;
        Ok(Self {
            platform: first.platform.clone(),
            scene_id: first.scene_id.clone(),
            obs_time_midpoint_mjd: if mjd_count > 0 { mjd_sum / (mjd_count as f64) } else { first.obs_time_mjd },
            sat_pos: SatellitePosition::from_geos(geos),
            bands,
        })
    }

    #[inline]
    pub fn bands(&self) -> &BTreeMap<BandKey, AbiBandFile> { &self.bands }

    #[inline]
    pub fn scene_id(&self) -> &str { &self.scene_id }
}

impl SatelliteDataset for AbiDataset {
    #[inline]
    fn sensor(&self) -> SensorKind { SensorKind::Abi }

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
        Ok(Arc::new(AbiBandSource::open(entry, store_ctx)?))
    }
}

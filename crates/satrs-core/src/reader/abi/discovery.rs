use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hdf5_pure::{
    AttrValue, ChunkCacheConfig, Datatype, DatatypeByteOrder, Error as H5Error, File as H5File,
    FileAccessProperties, FormatError as H5FormatError, Layout, MetadataCacheConfig,
};

use crate::band::{BandKey, BandMeta, ByteOrder, PhysicalQuantity, SensorKind};
use crate::error::{Result, SatrsError};
use crate::geo::{AreaDefinition, GeosProjection, SatellitePosition, SweepAxis};
use crate::reader::abi::calibration::AbiCalibParams;
use crate::reader::abi::source::AbiBandSource;
use crate::reader::{BandAccessPattern, BandSource, SatelliteDataset};
use crate::store::BandStoreContext;

/// MJD epoch of J2000.0 noon (`2000-01-01T12:00:00Z`), the GOES-R ABI `t` variable epoch.
const J2000_NOON_MJD: f64 = 51_544.5;

/// Metadata budget per open HDF5 file handle (2 MiB, sufficient for NetCDF-4 metadata and chunk indexes).
const HDF5_METADATA_CACHE_BYTES: usize = 2 * 1024 * 1024;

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

/// Open an HDF5/NetCDF-4 file in streaming mode with `hdf5-pure`'s raw chunk cache disabled
/// so decoded `u16` chunks live exclusively in `satrs`'s global `SharedBlockCache`.
pub(crate) fn open_hdf5_streaming(path: &Path) -> Result<H5File> {
    let props = FileAccessProperties::new()
        .with_metadata_cache(MetadataCacheConfig::new(HDF5_METADATA_CACHE_BYTES))
        .with_chunk_cache(
            ChunkCacheConfig::new()
                .with_max_bytes(0)
                .with_max_slots(0)
                .with_index_cache(true),
        );
    H5File::open_streaming_with_options(path, props).map_err(|e| h5_err(path, e))
}

#[inline]
pub(crate) fn h5_err(path: &Path, err: impl std::fmt::Display) -> SatrsError {
    SatrsError::Hdf5 {
        path: path.to_path_buf(),
        message: err.to_string(),
    }
}

fn attr_f64(attrs: &HashMap<String, AttrValue>, key: &str) -> Option<f64> {
    let v = attrs.get(key)?;
    v.as_f64()
        .or_else(|| v.as_i64().map(|x| x as f64))
        .or_else(|| v.as_u64().map(|x| x as f64))
}

fn attr_i64(attrs: &HashMap<String, AttrValue>, key: &str) -> Option<i64> {
    let v = attrs.get(key)?;
    v.as_i64().or_else(|| {
        v.as_u64()
            .and_then(|u| i64::try_from(u).ok())
    })
}

fn attr_i64_pair(attrs: &HashMap<String, AttrValue>, key: &str) -> Option<(i64, i64)> {
    let v = attrs.get(key)?;
    let vals = v.to_i64s()?;
    if vals.len() == 2 {
        Some((vals[0], vals[1]))
    } else {
        None
    }
}

fn attr_str<'a>(attrs: &'a HashMap<String, AttrValue>, key: &str) -> Option<&'a str> {
    attrs.get(key)?.as_str()
}

fn read_scalar_f64(file: &H5File, path: &Path, name: &str) -> Result<Option<f64>> {
    match file.dataset(name) {
        Ok(ds) => {
            let vals = ds.read_f64().map_err(|e| h5_err(path, e))?;
            Ok(vals.first().copied())
        }
        Err(H5Error::Format(H5FormatError::PathNotFound(_))) => Ok(None),
        Err(e) => Err(h5_err(path, e)),
    }
}

fn read_required_scalar_f64(file: &H5File, path: &Path, name: &str) -> Result<f64> {
    read_scalar_f64(file, path, name)?.ok_or_else(|| {
        h5_err(path, format!("missing required scalar dataset '{name}'"))
    })
}

fn read_band_number(file: &H5File, path: &Path) -> Result<u8> {
    let ds = file.dataset("band_id").map_err(|e| h5_err(path, e))?;
    let vals = ds.read_i32().map_err(|e| h5_err(path, e))?;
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

fn nominal_resolution_from_step_m(step_m: f64) -> u32 {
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

    let root_attrs = file.root().attrs().map_err(|e| h5_err(path, e))?;
    let platform = map_platform_name(attr_str(&root_attrs, "platform_ID"));
    let scene_id = attr_str(&root_attrs, "scene_id")
        .unwrap_or("Unknown")
        .trim()
        .to_string();

    let band_num = read_band_number(&file, path)?;
    let band_key = BandKey::new(format!("C{band_num:02}"));
    let central_wavelength_um = read_required_scalar_f64(&file, path, "band_wavelength")?;
    let t_j2000_sec = read_required_scalar_f64(&file, path, "t")?;
    let obs_time_mjd = J2000_NOON_MJD + t_j2000_sec / 86_400.0;

    // Projection parameters from `goes_imager_projection`.
    let proj_ds = file
        .dataset("goes_imager_projection")
        .map_err(|e| h5_err(path, e))?;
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
        None => SweepAxis::X,
    };
    let r_eq_km = a_m / 1000.0;
    let r_pol_km = b_m / 1000.0;
    let r_s_km = (h_m + a_m) / 1000.0;

    // Raster shape, raw integer layout, chunk geometry, and calibration attributes from `Rad`.
    let rad_ds = file.dataset("Rad").map_err(|e| h5_err(path, e))?;
    let rad_shape = rad_ds.shape().map_err(|e| h5_err(path, e))?;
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

    let rad_dt = rad_ds.datatype().map_err(|e| h5_err(path, e))?;
    let (byte_order, dt_signed) = match rad_dt {
        Datatype::FixedPoint(fp) => {
            if fp.size().get() != 2 {
                return Err(h5_err(
                    path,
                    format!("expected 16-bit integer Rad datatype, got {} bytes", fp.size()),
                ));
            }
            let bo = match fp.byte_order() {
                DatatypeByteOrder::LittleEndian => ByteOrder::LittleEndian,
                DatatypeByteOrder::BigEndian => ByteOrder::BigEndian,
                other => {
                    return Err(h5_err(
                        path,
                        format!("unsupported Rad byte order {other:?}"),
                    ));
                }
            };
            (bo, fp.layout().signed())
        }
        other => {
            return Err(h5_err(
                path,
                format!("expected FixedPoint Rad datatype, got {other:?}"),
            ));
        }
    };

    let chunk_shape = match rad_ds.layout().map_err(|e| h5_err(path, e))? {
        Layout::Chunked { chunk_shape, .. } if chunk_shape.len() == 2 => {
            let ch = chunk_shape[0] as usize;
            let cw = chunk_shape[1] as usize;
            if ch > 0 && cw > 0 {
                Some((ch, cw))
            } else {
                None
            }
        }
        _ => None,
    };

    let rad_attrs = rad_ds.attrs().map_err(|e| h5_err(path, e))?;
    let unsigned_attr = attr_str(&rad_attrs, "_Unsigned")
        .map(|s| s.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let signed_raw = dt_signed && !unsigned_attr;

    let scale_factor = attr_f64(&rad_attrs, "scale_factor").unwrap_or(1.0);
    let add_offset = attr_f64(&rad_attrs, "add_offset").unwrap_or(0.0);
    let fill_value = attr_i64(&rad_attrs, "_FillValue");
    let valid_range = attr_i64_pair(&rad_attrs, "valid_range");
    let units = attr_str(&rad_attrs, "units").unwrap_or("");
    let rad_is_wavenumber = units.contains("cm-1");

    // Fixed-grid scan-angle coordinates `x` and `y`.
    let x_ds = file.dataset("x").map_err(|e| h5_err(path, e))?;
    let x_attrs = x_ds.attrs().map_err(|e| h5_err(path, e))?;
    let x_scale_attr = attr_f64(&x_attrs, "scale_factor");
    let x_scale = x_scale_attr.unwrap_or(1.0);
    let x_offset = attr_f64(&x_attrs, "add_offset").unwrap_or(0.0);
    let x_raw = x_ds.read_f64().map_err(|e| h5_err(path, e))?;
    if x_raw.len() != width {
        return Err(h5_err(
            path,
            format!("x coordinate length {} does not match width {width}", x_raw.len()),
        ));
    }
    let x_first_rad = x_raw[0] * x_scale + x_offset;
    let x_last_rad = x_raw[width - 1] * x_scale + x_offset;

    let y_ds = file.dataset("y").map_err(|e| h5_err(path, e))?;
    let y_attrs = y_ds.attrs().map_err(|e| h5_err(path, e))?;
    let y_scale_attr = attr_f64(&y_attrs, "scale_factor");
    let y_scale = y_scale_attr.unwrap_or(1.0);
    let y_offset = attr_f64(&y_attrs, "add_offset").unwrap_or(0.0);
    let y_raw = y_ds.read_f64().map_err(|e| h5_err(path, e))?;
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
        sub_lon_deg,
        r_s_km,
        r_eq_km,
        r_pol_km,
        x_first_rad,
        y_first_rad,
        dx_rad,
        dy_rad,
        sweep,
    )?;
    let area = AreaDefinition::from_geos_grid(
        format!("abi_{}", band_key.as_str().to_ascii_lowercase()),
        geos,
        width,
        height,
        0,
    )?;
    let nominal_resolution_m = nominal_resolution_from_step_m(dx_rad * h_m);

    // Calibration datasets (VNIR: kappa0 / esun + d; IR: planck_fk1/fk2/bc1/bc2).
    let mut kappa0 = read_scalar_f64(&file, path, "kappa0")?;
    let planck_fk1 = read_scalar_f64(&file, path, "planck_fk1")?;
    let planck_fk2 = read_scalar_f64(&file, path, "planck_fk2")?;
    let planck_bc1 = read_scalar_f64(&file, path, "planck_bc1")?;
    let planck_bc2 = read_scalar_f64(&file, path, "planck_bc2")?;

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
            read_scalar_f64(&file, path, "esun")?,
            read_scalar_f64(&file, path, "earth_sun_distance_anomaly_in_AU")?,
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
            return Err(SatrsError::Store(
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
                return Err(SatrsError::Store(format!(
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
            SatrsError::Projection("expected GEOS projection in ABI band metadata".to_string())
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
            .ok_or_else(|| SatrsError::BandNotFound(band.clone()))
    }

    fn ensure_band_complete(&self, band: &BandKey) -> Result<()> {
        if self.bands.contains_key(band) {
            Ok(())
        } else {
            Err(SatrsError::BandNotFound(band.clone()))
        }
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
            .ok_or_else(|| SatrsError::BandNotFound(band.clone()))?;
        Ok(Arc::new(AbiBandSource::open(entry, store_ctx)?))
    }
}

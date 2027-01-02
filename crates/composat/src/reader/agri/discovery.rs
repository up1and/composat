use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hdf5_reader::{Attribute as H5Attribute, Hdf5File};
use rayon::prelude::*;

use crate::band::{BandKey, BandMeta, ByteOrder, SensorKind};
use crate::error::{ComposatError, Result};
use crate::geo::{SatellitePosition, SweepAxis};
use crate::reader::agri::calibration::AgriCalibParams;
use crate::reader::agri::source::{is_subtiled_small_chunk, AgriBandSource};
use crate::reader::hdf5_util::{
    attr_f64, attr_i64, attr_i64_pair, attr_string, build_geos_band_meta, chunk_shape_2d,
    collect_sorted_files, dir_has_matching_file, h5_err, is_h5_not_found,
    open_hdf5_streaming_with_limits, parse_u16_encoding, read_dataset_f64, Hdf5ChunkedBandSource,
    Hdf5GeosProjAttrs,
};
use crate::reader::time::{parse_iso_date_time_to_mjd, parse_ymd_hms_to_mjd};
use crate::reader::{BandAccessPattern, BandSource, SatelliteDataset};
use crate::store::BandStoreContext;

/// Full-disk angular span in radians shared across all four FY-4B AGRI resolutions:
/// `21984 * 14e-6 == 10992 * 28e-6 == 5496 * 56e-6 == 2748 * 112e-6 == 0.307776 rad`.
const FY4B_FULL_DISK_SPAN_RAD: f64 = 0.307_776;

/// Tolerance for cross-file satellite height and ellipsoid radius matching (10 m = 1e-2 km).
const GEOM_RADIUS_TOL_KM: f64 = 1e-2;

/// Maximum decoded chunk bytes allowed for FY-4B AGRI HDF5 handles (1.5 GiB).
/// Required because FY-4B 500 m `NOMChannel02` stores the entire 21984x21984 frame as one 922 MiB chunk.
pub(crate) const AGRI_MAX_CHUNK_BYTES: usize = 1536 * 1024 * 1024;

/// Maximum decoded selection bytes allowed for FY-4B AGRI HDF5 handles (1.5 GiB).
pub(crate) const AGRI_MAX_READ_BYTES: usize = 1536 * 1024 * 1024;

/// Default center wavelengths (µm) for FY-4B AGRI channels `C01`..`C15`.
const CANONICAL_WAVELENGTHS_UM: [f64; 15] = [
    0.47, 0.65, 0.825, 1.379, 1.61, 2.225, 3.75, 3.75, 6.25, 6.95, 7.42, 8.55, 10.8, 12.0, 13.3,
];

/// Return `true` if `path` looks like a FY-4B AGRI L1 FDI nominal HDF5 file.
pub fn is_agri_file(path: &Path) -> bool {
    path.is_file()
        && path.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
            let lower = n.to_ascii_lowercase();
            lower.ends_with(".hdf")
                && lower.contains("agri")
                && lower.contains("fdi")
                && lower.contains("_nom_")
                && !lower.contains("_geo_")
                && !lower.contains("_geo-")
        })
}

/// Return `true` if `dir` is a directory containing at least one FY-4B AGRI L1 HDF5 file.
pub fn is_agri_dir(dir: &Path) -> bool {
    dir_has_matching_file(dir, is_agri_file)
}

fn parse_channel_num(name: &str) -> Option<u8> {
    let base = name.rsplit('/').next().unwrap_or(name);
    let rest = base.strip_prefix("NOMChannel")?;
    if rest.len() != 2 || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let ch: u8 = rest.parse().ok()?;
    (1..=15).contains(&ch).then_some(ch)
}

fn parse_filename_timestamps(path: &Path) -> Option<(String, f64, f64)> {
    let stem = path.file_stem()?.to_str()?;
    let tokens: Vec<&str> = stem.split('_').collect();
    for pair in tokens.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if a.len() == 14
            && b.len() == 14
            && a.bytes().all(|c| c.is_ascii_digit())
            && b.bytes().all(|c| c.is_ascii_digit())
        {
            if let (Some(mjd_a), Some(mjd_b)) = (parse_ymd_hms_to_mjd(a), parse_ymd_hms_to_mjd(b)) {
                return Some((a.to_string(), mjd_a, mjd_b));
            }
        }
    }
    None
}

fn parse_wavelength_um(attrs: &[H5Attribute], ch_num: u8) -> f64 {
    if let Some(raw) = attr_string(attrs, "center_wavelength") {
        let cleaned = raw.trim().trim_end_matches("um").trim_end_matches("µm").trim();
        if let Ok(v) = cleaned.parse::<f64>() {
            if v.is_finite() && v > 0.0 {
                return v;
            }
        }
    }
    CANONICAL_WAVELENGTHS_UM[(ch_num - 1) as usize]
}

fn attr_fill_f32(attrs: &[H5Attribute], default: f32) -> f32 {
    attr_f64(attrs, "FillValue")
        .or_else(|| attr_f64(attrs, "_FillValue"))
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn attr_fill_u16(attrs: &[H5Attribute], default: Option<u16>) -> Option<u16> {
    attr_i64(attrs, "FillValue")
        .or_else(|| attr_i64(attrs, "_FillValue"))
        .and_then(|v| u16::try_from(v).ok())
        .or(default)
}

fn read_optional_vec_f64(file: &Hdf5File, path: &Path, name: &str) -> Result<Option<Vec<f64>>> {
    let ds = match file.dataset(name) {
        Ok(ds) => ds,
        Err(e) if is_h5_not_found(&e) => return Ok(None),
        Err(e) => return Err(h5_err(path, e)),
    };
    Ok(Some(read_dataset_f64(&ds, path)?))
}

/// Discovered metadata and calibration parameters for a single `(band, resolution)` FY-4B AGRI entry.
#[derive(Clone, Debug)]
pub struct AgriBandEntry {
    pub path: PathBuf,
    pub dataset_path: String,
    pub meta: BandMeta,
    pub calib: AgriCalibParams,
    pub byte_order: ByteOrder,
    pub chunk_shape: Option<(usize, usize)>,
}

struct ParsedAgriFile {
    platform: String,
    obi_type: String,
    sub_lon_deg: f64,
    r_s_km: f64,
    r_eq_km: f64,
    r_pol_km: f64,
    outer_nw_rad: (f64, f64),
    step_rad: (f64, f64),
    nominal_start_key: String,
    obs_time_midpoint_mjd: f64,
    entries: Vec<AgriBandEntry>,
}

fn parse_agri_file(path: &Path) -> Result<ParsedAgriFile> {
    let file = open_hdf5_streaming_with_limits(path, AGRI_MAX_CHUNK_BYTES, AGRI_MAX_READ_BYTES)?;
    let root = file.root_group().map_err(|e| h5_err(path, e))?;
    let root_attrs = root.attributes().map_err(|e| h5_err(path, e))?;

    let platform = attr_string(&root_attrs, "Satellite Name")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "FY-4B".to_string());
    let obi_type = attr_string(&root_attrs, "OBIType")
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "DISK".to_string());

    let req_f64 = |k: &str| {
        attr_f64(&root_attrs, k)
            .filter(|v| v.is_finite())
            .ok_or_else(|| h5_err(path, format!("missing or invalid root attribute '{k}'")))
    };
    let sub_lon_deg = req_f64("NOMCenterLon")?;
    let h_m = req_f64("NOMSatHeight")?;
    let a_m = attr_f64(&root_attrs, "Semimajor axis of ellipsoid").unwrap_or(6_378_137.0);
    let b_m = attr_f64(&root_attrs, "Semiminor axis of ellipsoid").unwrap_or(6_356_752.0);
    let dx_urad = req_f64("dSamplingAngle")?;
    let dy_urad = attr_f64(&root_attrs, "dSteppingAngle").unwrap_or(dx_urad);
    if dx_urad <= 0.0 || dy_urad <= 0.0 {
        return Err(h5_err(path, format!("invalid sampling/stepping angle ({dx_urad}, {dy_urad}) urad")));
    }
    let dx_rad = dx_urad * 1e-6;
    let dy_rad = dy_urad * 1e-6;

    let begin_line = attr_i64(&root_attrs, "Begin Line Number").unwrap_or(0);
    let begin_pixel = attr_i64(&root_attrs, "Begin Pixel Number").unwrap_or(0);
    let earth_sun_distance_au = attr_f64(&root_attrs, "Earth/Sun Distance Ratio")
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);

    let full_cols = (FY4B_FULL_DISK_SPAN_RAD / dx_rad).round().max(1.0);
    let full_rows = (FY4B_FULL_DISK_SPAN_RAD / dy_rad).round().max(1.0);
    let coff = (full_cols - 1.0) * 0.5;
    let loff = (full_rows - 1.0) * 0.5;
    let x0_rad = (begin_pixel as f64 - coff) * dx_rad;
    let y0_rad = (loff - begin_line as f64) * dy_rad;

    let proj = Hdf5GeosProjAttrs {
        sub_lon_deg,
        r_eq_km: a_m / 1000.0,
        r_pol_km: b_m / 1000.0,
        r_s_km: (h_m + a_m) / 1000.0,
        sweep: SweepAxis::Y,
    };

    let fn_ts = parse_filename_timestamps(path);
    let attr_start = match (
        attr_string(&root_attrs, "Observing Beginning Date"),
        attr_string(&root_attrs, "Observing Beginning Time"),
    ) {
        (Some(d), Some(t)) => parse_iso_date_time_to_mjd(&d, &t),
        _ => None,
    };
    let attr_end = match (
        attr_string(&root_attrs, "Observing Ending Date"),
        attr_string(&root_attrs, "Observing Ending Time"),
    ) {
        (Some(d), Some(t)) => parse_iso_date_time_to_mjd(&d, &t),
        _ => None,
    };
    let obs_time_midpoint_mjd = match (attr_start.as_ref(), attr_end.as_ref()) {
        (Some((s, _)), Some((e, _))) => 0.5 * (*s + *e),
        (Some((s, _)), None) => *s,
        _ => match fn_ts {
            Some((_, s, e)) => 0.5 * (s + e),
            None => return Err(h5_err(path, "unable to determine valid observation timestamp from attrs or filename")),
        },
    };
    let nominal_start_key = if let Some((start_tok, _, _)) = fn_ts {
        start_tok
    } else if let Some((_, key)) = attr_start {
        key
    } else {
        return Err(h5_err(path, "unable to determine valid nominal start key"));
    };

    let data_grp = file.group("Data").map_err(|e| h5_err(path, e))?;
    let (_, ds_names) = data_grp.member_names().map_err(|e| h5_err(path, e))?;
    let mut channels: Vec<(u8, String)> = ds_names
        .into_iter()
        .filter_map(|name| {
            let ch = parse_channel_num(&name)?;
            let base = name.rsplit('/').next().unwrap_or(&name);
            Some((ch, format!("Data/{base}")))
        })
        .collect();
    channels.sort_by_key(|(ch, _)| *ch);
    if channels.is_empty() {
        return Err(h5_err(path, "no Data/NOMChannelXX datasets found"));
    }

    // `CALIBRATION_COEF(SCALE+OFFSET)` has shape `[N_channels_in_file, 2]`, so row index MUST
    // be the sorted local position within this file — never `ch_num - 1`.
    let coef_vals = read_optional_vec_f64(&file, path, "Calibration/CALIBRATION_COEF(SCALE+OFFSET)")?;
    let esun_vals = read_optional_vec_f64(&file, path, "Calibration/ESUN")?;

    let mut entries = Vec::with_capacity(channels.len());
    for (local_idx, (ch_num, dataset_path)) in channels.into_iter().enumerate() {
        let data_ds = file.dataset(&dataset_path).map_err(|e| h5_err(path, e))?;
        let shape = data_ds.shape();
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
            return Err(h5_err(path, format!("invalid 2D shape {shape:?} for '{dataset_path}'")));
        }
        let (height, width) = (shape[0] as usize, shape[1] as usize);
        let chunk_shape = chunk_shape_2d(&data_ds);
        let data_attrs = data_ds.attributes();
        let (byte_order, _signed) = parse_u16_encoding(path, data_ds.dtype(), &data_attrs, &dataset_path)?;
        let dn_fill_value = attr_fill_u16(&data_attrs, Some(65_535));
        let valid_range = attr_i64_pair(&data_attrs, "valid_range").or(Some((0, 4095)));

        let cal_path = format!("Calibration/CALChannel{ch_num:02}");
        let cal_ds = file.dataset(&cal_path).map_err(|e| h5_err(path, e))?;
        let cal_attrs = cal_ds.attributes();
        let cal_fill_value = attr_fill_f32(&cal_attrs, -65_535.0);
        let cal_table: Arc<[f32]> = read_dataset_f64(&cal_ds, path)?
            .into_iter()
            .map(|v| v as f32)
            .collect();

        // Classify VNIR vs IR strictly by channel number; CALChannel07/08 `long_name` is swapped in 2000M files.
        let is_vnir = ch_num <= 6;
        let central_wavelength_um = parse_wavelength_um(&data_attrs, ch_num);
        let band_key = BandKey::new(format!("C{ch_num:02}"));

        let scale_offset = coef_vals.as_ref().and_then(|vals| {
            let base = local_idx * 2;
            (base + 1 < vals.len()).then_some((vals[base], vals[base + 1]))
        });
        let esun = if is_vnir {
            esun_vals.as_ref().and_then(|vals| vals.get((ch_num - 1) as usize).copied())
        } else {
            None
        };

        let meta = build_geos_band_meta(
            "agri",
            band_key.clone(),
            &proj,
            x0_rad,
            y0_rad,
            dx_rad,
            dy_rad,
            width,
            height,
            central_wavelength_um,
            is_vnir,
        )?;
        let calib = AgriCalibParams {
            band: band_key,
            channel_num: ch_num,
            is_vnir,
            central_wavelength_um,
            cal_table,
            cal_fill_value,
            dn_fill_value,
            valid_range,
            scale_offset,
            esun,
            earth_sun_distance_au,
        };
        entries.push(AgriBandEntry {
            path: path.to_path_buf(),
            dataset_path,
            meta,
            calib,
            byte_order,
            chunk_shape,
        });
    }

    Ok(ParsedAgriFile {
        platform,
        obi_type,
        sub_lon_deg,
        r_s_km: proj.r_s_km,
        r_eq_km: proj.r_eq_km,
        r_pol_km: proj.r_pol_km,
        outer_nw_rad: (x0_rad - 0.5 * dx_rad, y0_rad + 0.5 * dy_rad),
        step_rad: (dx_rad, dy_rad),
        nominal_start_key,
        obs_time_midpoint_mjd,
        entries,
    })
}

/// Discovered multi-resolution FY-4B AGRI L1 HDF5 dataset.
#[derive(Clone, Debug)]
pub struct AgriDataset {
    bands: BTreeMap<BandKey, Vec<AgriBandEntry>>,
    platform: String,
    obi_type: String,
    obs_time_midpoint_mjd: f64,
    sat_pos: SatellitePosition,
    has_monolithic_band: bool,
}

impl AgriDataset {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_files(&collect_sorted_files(dir.as_ref(), is_agri_file)?)
    }

    pub fn from_files(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(ComposatError::Store("no FY-4B AGRI L1 HDF5 (.HDF) files found".to_string()));
        }
        let parsed = if paths.len() <= 1 {
            paths.iter().map(|p| parse_agri_file(p)).collect::<Result<Vec<_>>>()?
        } else {
            paths.par_iter().map(|p| parse_agri_file(p)).collect::<Result<Vec<_>>>()?
        };

        let first = &parsed[0];
        let platform = first.platform.clone();
        let obi_type = first.obi_type.clone();
        let sub_lon_deg = first.sub_lon_deg;
        let r_s_km = first.r_s_km;
        let r_eq_km = first.r_eq_km;
        let r_pol_km = first.r_pol_km;
        let outer_nw_rad = first.outer_nw_rad;
        let step_rad = first.step_rad;
        let nominal_start_key = first.nominal_start_key.clone();
        let obs_time_midpoint_mjd = first.obs_time_midpoint_mjd;

        let mut bands: BTreeMap<BandKey, Vec<AgriBandEntry>> = BTreeMap::new();
        let mut has_monolithic_band = false;
        for file_data in parsed {
            if file_data.platform != platform
                || file_data.obi_type != obi_type
                || (file_data.sub_lon_deg - sub_lon_deg).abs() > 0.1
                || file_data.nominal_start_key != nominal_start_key
            {
                return Err(ComposatError::Store(format!(
                    "inconsistent AGRI files: expected ({platform}, {obi_type}, {sub_lon_deg}E, {nominal_start_key}), got ({}, {}, {}E, {})",
                    file_data.platform, file_data.obi_type, file_data.sub_lon_deg, file_data.nominal_start_key
                )));
            }
            if (file_data.r_s_km - r_s_km).abs() > GEOM_RADIUS_TOL_KM
                || (file_data.r_eq_km - r_eq_km).abs() > GEOM_RADIUS_TOL_KM
                || (file_data.r_pol_km - r_pol_km).abs() > GEOM_RADIUS_TOL_KM
            {
                return Err(ComposatError::Store(format!(
                    "inconsistent AGRI ellipsoid/orbit geometry: expected (r_s={r_s_km}, r_eq={r_eq_km}, r_pol={r_pol_km}) km, got (r_s={}, r_eq={}, r_pol={}) km",
                    file_data.r_s_km, file_data.r_eq_km, file_data.r_pol_km
                )));
            }
            if obi_type == "REGC" {
                let tol_x = step_rad.0.max(file_data.step_rad.0) * 1.01;
                let tol_y = step_rad.1.max(file_data.step_rad.1) * 1.01;
                if (file_data.outer_nw_rad.0 - outer_nw_rad.0).abs() > tol_x
                    || (file_data.outer_nw_rad.1 - outer_nw_rad.1).abs() > tol_y
                {
                    return Err(ComposatError::Store(format!(
                        "inconsistent AGRI REGC outer NW corner: expected ({:.6}, {:.6}) rad, got ({:.6}, {:.6}) rad (tol=({tol_x:.6}, {tol_y:.6}))",
                        outer_nw_rad.0, outer_nw_rad.1, file_data.outer_nw_rad.0, file_data.outer_nw_rad.1
                    )));
                }
            }
            for entry in file_data.entries {
                if is_subtiled_small_chunk(&entry).is_none() {
                    has_monolithic_band = true;
                }
                let res_m = entry.meta.nominal_resolution_m;
                let variants = bands.entry(entry.meta.key.clone()).or_default();
                if let Some(existing) = variants.iter().find(|v| v.meta.nominal_resolution_m == res_m) {
                    return Err(ComposatError::Store(format!(
                        "duplicate AGRI band {} at {}m found in '{}' and '{}'",
                        entry.meta.key, res_m, existing.path.display(), entry.path.display()
                    )));
                }
                variants.push(entry);
            }
        }

        for variants in bands.values_mut() {
            variants.sort_by_key(|v| v.meta.nominal_resolution_m);
        }

        let first_entry = bands
            .values()
            .next()
            .and_then(|v| v.first())
            .ok_or_else(|| ComposatError::Store("no AGRI bands discovered".to_string()))?;
        let geos = first_entry
            .meta
            .area
            .projection()
            .as_geos()
            .ok_or_else(|| ComposatError::Projection("expected GEOS projection in AGRI band metadata".to_string()))?;
        let sat_pos = SatellitePosition::from_geos(geos);

        Ok(Self {
            bands,
            platform,
            obi_type,
            obs_time_midpoint_mjd,
            sat_pos,
            has_monolithic_band,
        })
    }

    #[inline]
    pub fn obi_type(&self) -> &str {
        &self.obi_type
    }

    #[inline]
    pub fn band_variants(&self, band: &BandKey) -> Option<&[AgriBandEntry]> {
        self.bands.get(band).map(Vec::as_slice)
    }

    fn select_variant(&self, band: &BandKey, target_res_m: Option<u32>) -> Result<&AgriBandEntry> {
        let variants = self
            .bands
            .get(band)
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))?;
        let Some(target) = target_res_m else {
            return Ok(&variants[0]);
        };
        Ok(variants
            .iter()
            .rev()
            .find(|v| v.meta.nominal_resolution_m <= target)
            .unwrap_or(&variants[0]))
    }

    fn open_entry(&self, entry: &AgriBandEntry, store_ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
        if is_subtiled_small_chunk(entry).is_some() {
            let file = open_hdf5_streaming_with_limits(
                &entry.path,
                AGRI_MAX_CHUNK_BYTES,
                AGRI_MAX_READ_BYTES,
            )?;
            let dataset = file
                .dataset(&entry.dataset_path)
                .map_err(|e| h5_err(&entry.path, e))?;
            return Ok(Arc::new(Hdf5ChunkedBandSource::single(
                entry.meta.clone(),
                entry.calib.clone(),
                entry.path.clone(),
                dataset,
                entry.dataset_path.clone(),
                entry.chunk_shape,
                store_ctx,
            )));
        }
        Ok(Arc::new(AgriBandSource::new(entry.clone(), store_ctx)))
    }
}

impl SatelliteDataset for AgriDataset {
    #[inline]
    fn sensor(&self) -> SensorKind {
        SensorKind::Agri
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
        Ok(&self.select_variant(band, None)?.meta)
    }

    fn band_resolutions(&self, band: &BandKey) -> Result<Vec<u32>> {
        let variants = self
            .bands
            .get(band)
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))?;
        Ok(variants.iter().map(|v| v.meta.nominal_resolution_m).collect())
    }

    fn band_meta_for_resolution(&self, band: &BandKey, target_res_m: u32) -> Result<&BandMeta> {
        Ok(&self.select_variant(band, Some(target_res_m))?.meta)
    }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern {
        if self.has_monolithic_band {
            BandAccessPattern::SequentialSegments
        } else {
            BandAccessPattern::RandomChunks
        }
    }

    fn open_band(&self, band: &BandKey, store_ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
        let entry = self.select_variant(band, None)?;
        self.open_entry(entry, store_ctx)
    }

    fn open_band_for_resolution(
        &self,
        band: &BandKey,
        target_res_m: u32,
        store_ctx: &BandStoreContext,
    ) -> Result<Arc<dyn BandSource>> {
        let entry = self.select_variant(band, Some(target_res_m))?;
        self.open_entry(entry, store_ctx)
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    use std::fs;
    use std::path::{Path, PathBuf};

    use hdf5_writer::{AttributeBuilder, DatasetBuilder, Hdf5Builder, WriteOptions};

    pub(crate) fn write_synth_agri_file(
        dir: &Path,
        name: &str,
        obi_type: &str,
        sub_lon: f64,
        dx_urad: f64,
        dim: usize,
        begin_line: i64,
        begin_pixel: i64,
        channels: &[(u8, u16)],
        chunk_shape: Option<(usize, usize)>,
    ) -> PathBuf {
        let path = dir.join(name);
        let mut fb = Hdf5Builder::new()
            .attribute(AttributeBuilder::fixed_string("Satellite Name", "FY-4B"))
            .attribute(AttributeBuilder::fixed_string("OBIType", obi_type))
            .attribute(AttributeBuilder::fixed_string("Observing Beginning Date", "2026-12-31"))
            .attribute(AttributeBuilder::fixed_string("Observing Beginning Time", "01:00:02.000"))
            .attribute(AttributeBuilder::fixed_string("Observing Ending Date", "2026-12-31"))
            .attribute(AttributeBuilder::fixed_string("Observing Ending Time", "01:12:54.000"))
            .attribute(AttributeBuilder::scalar("NOMCenterLon", sub_lon).unwrap())
            .attribute(AttributeBuilder::scalar("NOMSatHeight", 35_786_000.0_f64).unwrap())
            .attribute(AttributeBuilder::scalar("Semimajor axis of ellipsoid", 6_378_137.0_f64).unwrap())
            .attribute(AttributeBuilder::scalar("Semiminor axis of ellipsoid", 6_356_752.0_f64).unwrap())
            .attribute(AttributeBuilder::scalar("dSamplingAngle", dx_urad).unwrap())
            .attribute(AttributeBuilder::scalar("dSteppingAngle", dx_urad).unwrap())
            .attribute(AttributeBuilder::scalar("Begin Line Number", begin_line).unwrap())
            .attribute(AttributeBuilder::scalar("Begin Pixel Number", begin_pixel).unwrap())
            .attribute(AttributeBuilder::scalar("Earth/Sun Distance Ratio", 0.9833547124_f64).unwrap());

        let mut sorted: Vec<(u8, u16)> = channels.to_vec();
        sorted.sort_by_key(|(ch, _)| *ch);

        // Local-indexed `[N, 2]` coefficients with distinct row values to prove local indexing.
        let mut coefs = Vec::with_capacity(sorted.len() * 2);
        for (local_idx, &(ch, _)) in sorted.iter().enumerate() {
            coefs.push(0.001_f32 * (local_idx as f32 + 1.0));
            coefs.push(if ch <= 6 { -0.01_f32 } else { 10.0_f32 + local_idx as f32 });
        }
        fb = fb.dataset(
            DatasetBuilder::typed_data(
                "Calibration/CALIBRATION_COEF(SCALE+OFFSET)",
                vec![sorted.len() as u64, 2],
                &coefs,
            )
            .unwrap(),
        );
        let esun = [1995.5_f32, 1607.5, 1081.8, 365.9, 244.4, 73.8, 11.4, 11.4];
        fb = fb.dataset(DatasetBuilder::typed_data("Calibration/ESUN", vec![8], &esun).unwrap());

        for &(ch, base_dn) in &sorted {
            let mut cal = vec![0.0_f32; 4096];
            for (dn, slot) in cal.iter_mut().enumerate() {
                *slot = if ch <= 6 {
                    (dn as f32) * 0.001
                } else {
                    200.0 + (dn as f32) * 0.05
                };
            }
            let cal_ds = DatasetBuilder::typed_data(format!("Calibration/CALChannel{ch:02}"), vec![4096], &cal)
                .unwrap()
                .attribute(AttributeBuilder::scalar("FillValue", -65_535.0_f32).unwrap());
            fb = fb.dataset(cal_ds);

            let pixels: Vec<u16> = (0..(dim * dim)).map(|i| base_dn + (i as u16 % 10)).collect();
            let mut ds = DatasetBuilder::typed_data(format!("Data/NOMChannel{ch:02}"), vec![dim as u64, dim as u64], &pixels)
                .unwrap()
                .attribute(AttributeBuilder::scalar("FillValue", 65_535_u16).unwrap())
                .attribute(AttributeBuilder::fixed_string(
                    "center_wavelength",
                    format!("{}um", super::CANONICAL_WAVELENGTHS_UM[(ch - 1) as usize]),
                ));
            if let Some((ch_h, ch_w)) = chunk_shape {
                ds = ds.chunked(vec![ch_h as u64, ch_w as u64]);
            }
            fb = fb.dataset(ds);
        }

        let bytes = fb.into_plan().unwrap().encode(WriteOptions::default()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resample::{detect_strategy, ResampleStrategy};

    fn fname(start: &str, res: &str) -> String {
        format!("FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_{start}_20261231011459_{res}_V0001.HDF")
    }

    #[test]
    fn is_agri_file_filters_nom_fdi_hdf_only() {
        let dir = tempfile::TempDir::new().unwrap();
        let ok = dir.path().join(fname("20261231010000", "4000M"));
        let geo = dir.path().join("FY4B-_AGRI--_N_DISK_1050E_L1-_GEO-_MULT_NOM_20261231010000_20261231011459_4000M_V0001.HDF");
        let geo_tok = dir.path().join("FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_GEO_20261231010000_20261231011459_4000M_V0001.HDF");
        let nc = dir.path().join("OR_ABI-L1b-RadF.nc");
        for p in [&ok, &geo, &geo_tok, &nc] {
            std::fs::write(p, b"").unwrap();
        }
        assert!(is_agri_file(&ok));
        assert!(!is_agri_file(&geo));
        assert!(!is_agri_file(&geo_tok));
        assert!(!is_agri_file(&nc));
        assert!(is_agri_dir(dir.path()));
    }

    #[test]
    fn four_file_multires_discovery_alignment_local_coef_and_fallbacks() {
        let dir = tempfile::TempDir::new().unwrap();
        // Scaled down 1:2:4:8 grid sharing exact FY4B_FULL_DISK_SPAN_RAD = 0.307776.
        // 64*4809 = 307776, 32*9618, 16*19236, 8*38472 (use real dx_urad=14/28/56/112 with scaled dim?
        // Use exact span: 0.307776 / 4 = 76944 urad (dim 4), / 8 = 38472 (dim 8), / 16 = 19236 (dim 16), / 32 = 9618 (dim 32)
        //Wait: nominal_resolution_from_step_m expects 14/28/56/112 urad for 500/1000/2000/4000m,
        // so test real 14/28/56/112 urad with smaller dims centered/aligned via REGC-style offset!
        let p500 = test_util::write_synth_agri_file(dir.path(), &fname("20261231010000", "0500M"), "DISK", 105.0, 14.0, 16, 0, 0, &[(2, 100)], None);
        let p1000 = test_util::write_synth_agri_file(dir.path(), &fname("20261231010000", "1000M"), "DISK", 105.0, 28.0, 8, 0, 0, &[(1, 10), (2, 200), (3, 30)], None);
        let p2000 = test_util::write_synth_agri_file(dir.path(), &fname("20261231010000", "2000M"), "DISK", 105.0, 56.0, 4, 0, 0, &[(1, 11), (2, 300), (3, 31), (7, 400), (8, 500)], None);
        let p4000 = test_util::write_synth_agri_file(dir.path(), &fname("20261231010000", "4000M"), "DISK", 105.0, 112.0, 2, 0, 0, &[(1, 12), (2, 400), (3, 32), (7, 410), (8, 510), (13, 600)], None);

        let ds = AgriDataset::from_dir(dir.path()).unwrap();
        assert_eq!(ds.sensor(), SensorKind::Agri);
        assert_eq!(ds.platform(), "FY-4B");
        assert_eq!(ds.obi_type(), "DISK");
        assert_eq!(ds.access_pattern(), BandAccessPattern::SequentialSegments);

        let c02 = BandKey::new("C02");
        let variants = ds.band_variants(&c02).unwrap();
        let res_list: Vec<u32> = variants.iter().map(|v| v.meta.nominal_resolution_m).collect();
        assert_eq!(res_list, vec![500, 1000, 2000, 4000]);
        assert_eq!(ds.band_meta(&c02).unwrap().nominal_resolution_m, 500);
        assert_eq!(ds.band_meta_for_resolution(&c02, 2000).unwrap().nominal_resolution_m, 2000);
        assert_eq!(ds.band_meta_for_resolution(&c02, 3500).unwrap().nominal_resolution_m, 2000);
        assert_eq!(ds.band_meta_for_resolution(&c02, 4000).unwrap().nominal_resolution_m, 4000);
        assert_eq!(ds.band_meta_for_resolution(&c02, 250).unwrap().nominal_resolution_m, 500);

        // Verify local CALIBRATION_COEF row index on 2000M C07 (sorted local index 3 -> scale 0.004, offset 13.0).
        let c07_2000 = ds.band_variants(&BandKey::new("C07")).unwrap().iter().find(|v| v.meta.nominal_resolution_m == 2000).unwrap();
        assert!((c07_2000.calib.scale_offset.unwrap().0 - 0.004).abs() < 1e-6);
        assert!((c07_2000.calib.scale_offset.unwrap().1 - 13.0).abs() < 1e-5);

        // All 4 sub-grids share exact NW outer corner and 1:2:4:8 ratio => fast native strategies!
        assert_eq!(detect_strategy(&variants[0].meta.area, &variants[0].meta.area), ResampleStrategy::NativeDirect);
        assert_eq!(detect_strategy(&variants[1].meta.area, &variants[0].meta.area), ResampleStrategy::NativeUpsample { ratio: 2 });
        assert_eq!(detect_strategy(&variants[2].meta.area, &variants[0].meta.area), ResampleStrategy::NativeUpsample { ratio: 4 });
        assert_eq!(detect_strategy(&variants[0].meta.area, &variants[3].meta.area), ResampleStrategy::NativeDownsample { ratio: 8 });

        // Missing 0500M falls back to 1000M for C02.
        let ds_no500 = AgriDataset::from_files(&[p1000, p2000, p4000.clone()]).unwrap();
        assert_eq!(ds_no500.band_meta(&c02).unwrap().nominal_resolution_m, 1000);

        // 4000M-only falls back to 4000M.
        let ds_4000 = AgriDataset::from_files(&[p4000]).unwrap();
        assert_eq!(ds_4000.band_meta(&c02).unwrap().nominal_resolution_m, 4000);
        let _ = p500;
    }

    #[test]
    fn regc_offset_and_consistency_rejections() {
        let dir = tempfile::TempDir::new().unwrap();
        let a = test_util::write_synth_agri_file(dir.path(), &fname("20261231010000", "4000M"), "REGC", 105.0, 112.0, 4, 100, 200, &[(13, 100)], None);
        let ds_regc = AgriDataset::from_files(std::slice::from_ref(&a)).unwrap();
        let c13_area = &ds_regc.band_meta(&BandKey::new("C13")).unwrap().area;
        let geos = c13_area.projection().as_geos().unwrap();
        assert_eq!(geos.sweep(), SweepAxis::Y);
        assert!(geos.x0_rad() > -FY4B_FULL_DISK_SPAN_RAD * 0.5);
        assert!(geos.y0_rad() < FY4B_FULL_DISK_SPAN_RAD * 0.5);

        // Reject mixed timestamp.
        let b_time = test_util::write_synth_agri_file(dir.path(), &fname("20261231011500", "2000M"), "REGC", 105.0, 56.0, 4, 100, 200, &[(2, 100)], None);
        assert!(AgriDataset::from_files(&[a.clone(), b_time]).is_err());

        // Reject mixed OBI type.
        let b_obi = test_util::write_synth_agri_file(dir.path(), &fname("20261231010000", "2000M"), "DISK", 105.0, 56.0, 4, 100, 200, &[(2, 100)], None);
        assert!(AgriDataset::from_files(&[a.clone(), b_obi]).is_err());

        // Reject mixed sub-satellite longitude.
        let b_lon = test_util::write_synth_agri_file(dir.path(), &fname("20261231010000", "2000M"), "REGC", 104.7, 56.0, 4, 100, 200, &[(2, 100)], None);
        assert!(AgriDataset::from_files(&[a.clone(), b_lon]).is_err());

        // Reject shifted REGC outer NW corner (different begin_line/begin_pixel beyond 1 coarse pixel).
        let b_shift = test_util::write_synth_agri_file(dir.path(), &fname("20261231010000", "2000M"), "REGC", 105.0, 56.0, 4, 210, 410, &[(2, 100)], None);
        assert!(AgriDataset::from_files(&[a.clone(), b_shift]).is_err());

        // Accept valid multi-res REGC whose outer NW corner matches (begin_line/pixel scaled by 2x,
        // pixel centers differ by 0.5 px but outer corners coincide).
        let b_ok = test_util::write_synth_agri_file(dir.path(), &fname("20261231010000", "2000M"), "REGC", 105.0, 56.0, 4, 200, 400, &[(2, 100)], None);
        assert!(AgriDataset::from_files(&[a, b_ok]).is_ok());

        // Reject invalid attribute date / accept millisecond-differing attribute timestamps when no filename timestamp exists.
        let write_attr_only = |name: &str, date: &str, time: &str, sat_h: f64, req: f64, rpol: f64, ch: u8, dx: f64| {
            use hdf5_writer::{AttributeBuilder, DatasetBuilder, Hdf5Builder, WriteOptions};
            let path = dir.path().join(name);
            let coefs = [0.001_f32, 0.0];
            let cal = vec![250.0_f32; 4096];
            let px = vec![10_u16; 16];
            let bytes = Hdf5Builder::new()
                .attribute(AttributeBuilder::fixed_string("Satellite Name", "FY-4B"))
                .attribute(AttributeBuilder::fixed_string("OBIType", "DISK"))
                .attribute(AttributeBuilder::fixed_string("Observing Beginning Date", date))
                .attribute(AttributeBuilder::fixed_string("Observing Beginning Time", time))
                .attribute(AttributeBuilder::fixed_string("Observing Ending Date", date))
                .attribute(AttributeBuilder::fixed_string("Observing Ending Time", time))
                .attribute(AttributeBuilder::scalar("NOMCenterLon", 105.0_f64).unwrap())
                .attribute(AttributeBuilder::scalar("NOMSatHeight", sat_h).unwrap())
                .attribute(AttributeBuilder::scalar("Semimajor axis of ellipsoid", req).unwrap())
                .attribute(AttributeBuilder::scalar("Semiminor axis of ellipsoid", rpol).unwrap())
                .attribute(AttributeBuilder::scalar("dSamplingAngle", dx).unwrap())
                .attribute(AttributeBuilder::scalar("dSteppingAngle", dx).unwrap())
                .dataset(DatasetBuilder::typed_data("Calibration/CALIBRATION_COEF(SCALE+OFFSET)", vec![1, 2], &coefs).unwrap())
                .dataset(DatasetBuilder::typed_data(format!("Calibration/CALChannel{ch:02}"), vec![4096], &cal).unwrap())
                .dataset(DatasetBuilder::typed_data(format!("Data/NOMChannel{ch:02}"), vec![4, 4], &px).unwrap())
                .into_plan().unwrap().encode(WriteOptions::default()).unwrap();
            std::fs::write(&path, bytes).unwrap();
            path
        };

        let bad_date = write_attr_only("agri_bad_date.HDF", "2026-02-30", "01:00:00.000", 35_786_000.0, 6_378_137.0, 6_356_752.0, 13, 112.0);
        assert!(AgriDataset::from_files(&[bad_date]).is_err());

        let ms_a = write_attr_only("agri_ms_a.HDF", "2026-12-31", "01:00:02.100", 35_786_000.0, 6_378_137.0, 6_356_752.0, 13, 112.0);
        let ms_b = write_attr_only("agri_ms_b.HDF", "2026-12-31", "01:00:02.900", 35_786_000.0, 6_378_137.0, 6_356_752.0, 2, 56.0);
        assert!(AgriDataset::from_files(&[ms_a.clone(), ms_b]).is_ok());

        let bad_h = write_attr_only("agri_bad_h.HDF", "2026-12-31", "01:00:02.000", 35_787_000.0, 6_378_137.0, 6_356_752.0, 2, 56.0);
        let bad_eq = write_attr_only("agri_bad_eq.HDF", "2026-12-31", "01:00:02.000", 35_786_000.0, 6_378_200.0, 6_356_752.0, 2, 56.0);
        let bad_pol = write_attr_only("agri_bad_pol.HDF", "2026-12-31", "01:00:02.000", 35_786_000.0, 6_378_137.0, 6_356_800.0, 2, 56.0);
        assert!(AgriDataset::from_files(&[ms_a.clone(), bad_h]).is_err());
        assert!(AgriDataset::from_files(&[ms_a.clone(), bad_eq]).is_err());
        assert!(AgriDataset::from_files(&[ms_a, bad_pol]).is_err());
    }

    #[test]
    fn real_fy4b_disk_discovery_and_4000m_smoke_if_present() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/fy4b/FY4B_20261231_0100_DISK");
        if !is_agri_dir(&dir) {
            return;
        }
        let ds = AgriDataset::from_dir(&dir).unwrap();
        assert_eq!(ds.sensor(), SensorKind::Agri);
        assert_eq!(ds.platform(), "FY-4B");
        assert_eq!(ds.obi_type(), "DISK");
        assert_eq!(ds.available_bands().len(), 15);

        let c02 = BandKey::new("C02");
        let c13 = BandKey::new("C13");
        let c02_vars = ds.band_variants(&c02).unwrap();
        assert_eq!(
            c02_vars.iter().map(|v| v.meta.nominal_resolution_m).collect::<Vec<_>>(),
            vec![500, 1000, 2000, 4000]
        );
        for v in &c02_vars[1..] {
            assert_eq!(detect_strategy(&v.meta.area, &c02_vars[0].meta.area), ResampleStrategy::NativeUpsample { ratio: c02_vars[0].meta.area.width() / v.meta.area.width() });
        }

        // Read a small center window strictly from 4000M files so debug test stays fast.
        let store = crate::store::BandStore::new(Arc::new(ds) as Arc<dyn SatelliteDataset>, crate::store::BandStoreMode::auto());
        for (band, lo, hi) in [(c02, 0.0_f32, 120.0_f32), (c13, 180.0_f32, 340.0_f32)] {
            let src = store.open_band_for_resolution(&band, 4000).unwrap();
            assert_eq!(src.meta().nominal_resolution_m, 4000);
            let mut raw = vec![0u16; 16 * 16];
            src.read_rect_raw(1360, 1360, 16, 16, &mut raw).unwrap();
            let lut = src.build_calibrator(crate::band::CalibMode::Nominal, crate::band::CalibrationTarget::Physical).unwrap();
            let vals: Vec<f32> = raw.iter().map(|&dn| lut.calibrate_pixel(dn)).collect();
            assert!(vals.iter().all(|v| v.is_finite() && *v >= lo && *v <= hi), "unexpected {band} values: {:?}", &vals[..4]);
        }
    }
}

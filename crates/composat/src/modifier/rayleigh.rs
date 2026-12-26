use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use crate::band::{BandKey, SensorKind};
use crate::error::{Result, ComposatError};
use crate::geo::TileAngles;

pub const RLUT_MAGIC: [u8; 4] = *b"SRLT";
pub const RLUT_VERSION: u16 = 1;
pub const RLUT_FLAG_HAS_CRC32: u16 = 0x0001;
pub const DEFAULT_ATMOSPHERE: &str = "us-standard";

const RLUT_HEADER_LEN: usize = 30;

/// Compute standard IEEE 802.3 reflected CRC-32 (`0xEDB88320`), matching Python `zlib.crc32`.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Policy controlling how Rayleigh scattering correction data is resolved.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum RayleighMode {
    /// Require `.rlut` lookup tables; fail with an actionable error if any required file is missing.
    #[default]
    LutRequired,
    /// Use `.rlut` lookup tables when present; otherwise warn and fall back to analytic single-scattering.
    LutOrAnalytic,
    /// Always use the analytic single-scattering approximation (never search disk for `.rlut`).
    AnalyticOnly,
}

impl FromStr for RayleighMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "lut_required" => Ok(Self::LutRequired),
            "lut_or_analytic" => Ok(Self::LutOrAnalytic),
            "analytic_only" => Ok(Self::AnalyticOnly),
            other => Err(format!(
                "unsupported rayleigh mode '{other}' (expected lut_required, lut_or_analytic, or analytic_only)"
            )),
        }
    }
}

/// Parameters controlling Rayleigh path reflectance subtraction and high-zenith damping.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayleighConfig {
    /// Red-band reflectance threshold (%) above which cloud attenuation smoothly reduces Rayleigh subtraction.
    pub redband_threshold_pct: f32,
    /// Lower solar zenith angle (degrees) where high-zenith damping starts.
    pub reduce_lim_low_deg: f32,
    /// Upper solar zenith angle (degrees) where high-zenith damping reaches `reduce_strength`.
    pub reduce_lim_high_deg: f32,
    /// Maximum fractional reduction applied at `reduce_lim_high_deg`.
    /// Default is `0.0` (no high-zenith damping).
    pub reduce_strength: f32,
}

impl Default for RayleighConfig {
    fn default() -> Self {
        Self {
            redband_threshold_pct: 20.0,
            reduce_lim_low_deg: 70.0,
            reduce_lim_high_deg: 105.0,
            reduce_strength: 0.0,
        }
    }
}

/// Pre-computed 3D Rayleigh path reflectance lookup table loaded from a `.rlut` binary file.
///
/// Reflectance values are stored in C-order `[i_sunz, i_satz, i_azi]` in percent (`0..=100+`).
#[derive(Clone, Debug, PartialEq)]
pub struct RayleighLut {
    pub atmosphere: String,
    pub sensor: String,
    pub band: String,
    pub flags: u16,
    pub sun_zenith_secant: Vec<f32>,
    pub sat_zenith_secant: Vec<f32>,
    pub azimuth_difference: Vec<f32>,
    pub reflectance: Vec<f32>,
}

impl RayleighLut {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        atmosphere: impl Into<String>,
        sensor: impl Into<String>,
        band: impl Into<String>,
        flags: u16,
        sun_zenith_secant: Vec<f32>,
        sat_zenith_secant: Vec<f32>,
        azimuth_difference: Vec<f32>,
        reflectance: Vec<f32>,
    ) -> Result<Self> {
        let atmosphere = atmosphere.into();
        let sensor = sensor.into();
        let band = band.into();

        validate_axis("sun_zenith_secant", &sun_zenith_secant)?;
        validate_axis("sat_zenith_secant", &sat_zenith_secant)?;
        validate_axis("azimuth_difference", &azimuth_difference)?;

        let expected = sun_zenith_secant
            .len()
            .checked_mul(sat_zenith_secant.len())
            .and_then(|v| v.checked_mul(azimuth_difference.len()))
            .ok_or_else(|| ComposatError::Modifier("RLUT dimensions overflow usize".to_string()))?;
        if reflectance.len() != expected {
            return Err(ComposatError::Modifier(format!(
                "RLUT reflectance length {} does not match {}x{}x{} ({expected})",
                reflectance.len(),
                sun_zenith_secant.len(),
                sat_zenith_secant.len(),
                azimuth_difference.len()
            )));
        }

        Ok(Self {
            atmosphere,
            sensor,
            band,
            flags,
            sun_zenith_secant,
            sat_zenith_secant,
            azimuth_difference,
            reflectance,
        })
    }

    /// Deserialize and validate an `SRLT` v1 little-endian `.rlut` byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < RLUT_HEADER_LEN {
            return Err(ComposatError::Modifier(format!(
                "RLUT file too short: {} bytes (minimum {RLUT_HEADER_LEN})",
                bytes.len()
            )));
        }
        if bytes[0..4] != RLUT_MAGIC {
            return Err(ComposatError::Modifier(format!(
                "invalid RLUT magic {:?} (expected {:?})",
                &bytes[0..4],
                RLUT_MAGIC
            )));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != RLUT_VERSION {
            return Err(ComposatError::Modifier(format!(
                "unsupported RLUT version {version} (expected {RLUT_VERSION})"
            )));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let atm_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let sensor_len = u16::from_le_bytes([bytes[10], bytes[11]]) as usize;
        let band_len = u16::from_le_bytes([bytes[12], bytes[13]]) as usize;
        let n_sunz = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]) as usize;
        let n_satz = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) as usize;
        let n_azi = u32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]) as usize;
        let stored_crc = u32::from_le_bytes([bytes[26], bytes[27], bytes[28], bytes[29]]);

        if (flags & RLUT_FLAG_HAS_CRC32) != 0 {
            let computed = crc32_ieee(&bytes[RLUT_HEADER_LEN..]);
            if computed != stored_crc {
                return Err(ComposatError::Modifier(format!(
                    "RLUT CRC-32 mismatch: stored=0x{stored_crc:08X}, computed=0x{computed:08X}"
                )));
            }
        }

        let mut pos = RLUT_HEADER_LEN;
        let atm_end = pos
            .checked_add(atm_len)
            .and_then(|v| if v <= bytes.len() { Some(v) } else { None })
            .ok_or_else(|| ComposatError::Modifier("RLUT truncated in atmosphere metadata".to_string()))?;
        let atmosphere = std::str::from_utf8(&bytes[pos..atm_end])
            .map_err(|e| ComposatError::Modifier(format!("invalid UTF-8 atmosphere string: {e}")))?
            .to_string();
        pos = atm_end;

        let sensor_end = pos
            .checked_add(sensor_len)
            .and_then(|v| if v <= bytes.len() { Some(v) } else { None })
            .ok_or_else(|| ComposatError::Modifier("RLUT truncated in sensor metadata".to_string()))?;
        let sensor = std::str::from_utf8(&bytes[pos..sensor_end])
            .map_err(|e| ComposatError::Modifier(format!("invalid UTF-8 sensor string: {e}")))?
            .to_string();
        pos = sensor_end;

        let band_end = pos
            .checked_add(band_len)
            .and_then(|v| if v <= bytes.len() { Some(v) } else { None })
            .ok_or_else(|| ComposatError::Modifier("RLUT truncated in band metadata".to_string()))?;
        let band = std::str::from_utf8(&bytes[pos..band_end])
            .map_err(|e| ComposatError::Modifier(format!("invalid UTF-8 band string: {e}")))?
            .to_string();
        pos = band_end;

        // Align payload float arrays to a 4-byte boundary.
        let rem = pos % 4;
        if rem != 0 {
            let pad = 4 - rem;
            if pos + pad > bytes.len() {
                return Err(ComposatError::Modifier("RLUT truncated in alignment padding".to_string()));
            }
            pos += pad;
        }

        let n_refl = n_sunz
            .checked_mul(n_satz)
            .and_then(|v| v.checked_mul(n_azi))
            .ok_or_else(|| ComposatError::Modifier("RLUT dimensions overflow".to_string()))?;
        let total_floats = n_sunz
            .checked_add(n_satz)
            .and_then(|v| v.checked_add(n_azi))
            .and_then(|v| v.checked_add(n_refl))
            .ok_or_else(|| ComposatError::Modifier("RLUT float count overflow".to_string()))?;
        let expected_float_bytes = total_floats
            .checked_mul(4)
            .ok_or_else(|| ComposatError::Modifier("RLUT byte size overflow".to_string()))?;
        let remaining = bytes.len() - pos;
        if remaining != expected_float_bytes {
            return Err(ComposatError::Modifier(format!(
                "RLUT payload byte length mismatch: remaining={remaining}, expected={expected_float_bytes}"
            )));
        }

        let read_f32_vec = |cursor: &mut usize, count: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let s = *cursor;
                out.push(f32::from_le_bytes([
                    bytes[s],
                    bytes[s + 1],
                    bytes[s + 2],
                    bytes[s + 3],
                ]));
                *cursor += 4;
            }
            out
        };

        let sun_zenith_secant = read_f32_vec(&mut pos, n_sunz);
        let sat_zenith_secant = read_f32_vec(&mut pos, n_satz);
        let azimuth_difference = read_f32_vec(&mut pos, n_azi);
        let reflectance = read_f32_vec(&mut pos, n_refl);

        Self::new(
            atmosphere,
            sensor,
            band,
            flags,
            sun_zenith_secant,
            sat_zenith_secant,
            azimuth_difference,
            reflectance,
        )
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|e| {
            ComposatError::Modifier(format!("failed to read RLUT '{}': {e}", path.display()))
        })?;
        Self::from_bytes(&bytes).map_err(|e| {
            ComposatError::Modifier(format!("invalid RLUT '{}': {e}", path.display()))
        })
    }

    /// Serialize this LUT into `SRLT` v1 little-endian binary format with CRC-32 enabled.
    pub fn to_bytes(&self) -> Vec<u8> {
        let atm_b = self.atmosphere.as_bytes();
        let sensor_b = self.sensor.as_bytes();
        let band_b = self.band.as_bytes();

        let meta_len = atm_b.len() + sensor_b.len() + band_b.len();
        let after_meta = RLUT_HEADER_LEN + meta_len;
        let pad = (4 - (after_meta % 4)) % 4;
        let n_floats = self.sun_zenith_secant.len()
            + self.sat_zenith_secant.len()
            + self.azimuth_difference.len()
            + self.reflectance.len();

        let mut buf = Vec::with_capacity(after_meta + pad + n_floats * 4);
        let flags = self.flags | RLUT_FLAG_HAS_CRC32;

        buf.extend_from_slice(&RLUT_MAGIC);
        buf.extend_from_slice(&RLUT_VERSION.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&(atm_b.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(sensor_b.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(band_b.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(self.sun_zenith_secant.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.sat_zenith_secant.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.azimuth_difference.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder

        buf.extend_from_slice(atm_b);
        buf.extend_from_slice(sensor_b);
        buf.extend_from_slice(band_b);
        buf.resize(buf.len() + pad, 0);

        for arr in [
            &self.sun_zenith_secant,
            &self.sat_zenith_secant,
            &self.azimuth_difference,
            &self.reflectance,
        ] {
            for &v in arr {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }

        let crc = crc32_ieee(&buf[RLUT_HEADER_LEN..]);
        buf[26..30].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_bytes())?;
        Ok(())
    }

    /// Trilinearly interpolate Rayleigh path reflectance (%) at the given viewing geometry.
    ///
    /// Matches `pyspectral`: angles `>= 90 deg` smoothly clamp to each axis's maximum secant
    /// rather than dropping discontinuously to zero, and output is clamped to `[0.0, 100.0]`.
    #[inline]
    pub fn interpolate(
        &self,
        sun_zenith_deg: f32,
        sat_zenith_deg: f32,
        rel_azimuth_deg: f32,
    ) -> f32 {
        if sun_zenith_deg.is_nan() || sat_zenith_deg.is_nan() || rel_azimuth_deg.is_nan() {
            return f32::NAN;
        }

        let sec_sun = if sun_zenith_deg >= 90.0 {
            *self.sun_zenith_secant.last().unwrap_or(&1.0)
        } else {
            let cos_s = sun_zenith_deg.max(0.0).to_radians().cos();
            if cos_s <= 0.0 {
                *self.sun_zenith_secant.last().unwrap_or(&1.0)
            } else {
                1.0 / cos_s
            }
        };
        let sec_sat = if sat_zenith_deg >= 90.0 {
            *self.sat_zenith_secant.last().unwrap_or(&1.0)
        } else {
            let cos_v = sat_zenith_deg.max(0.0).to_radians().cos();
            if cos_v <= 0.0 {
                *self.sat_zenith_secant.last().unwrap_or(&1.0)
            } else {
                1.0 / cos_v
            }
        };
        let azi = rel_azimuth_deg.clamp(0.0, 180.0);

        let (s0, s1, ws) = find_bracket(&self.sun_zenith_secant, sec_sun);
        let (v0, v1, wv) = find_bracket(&self.sat_zenith_secant, sec_sat);
        let (a0, a1, wa) = find_bracket(&self.azimuth_difference, azi);

        let nv = self.sat_zenith_secant.len();
        let na = self.azimuth_difference.len();
        let idx = |i_s: usize, i_v: usize, i_a: usize| -> usize { (i_s * nv + i_v) * na + i_a };

        let c000 = self.reflectance[idx(s0, v0, a0)];
        let c001 = self.reflectance[idx(s0, v0, a1)];
        let c010 = self.reflectance[idx(s0, v1, a0)];
        let c011 = self.reflectance[idx(s0, v1, a1)];
        let c100 = self.reflectance[idx(s1, v0, a0)];
        let c101 = self.reflectance[idx(s1, v0, a1)];
        let c110 = self.reflectance[idx(s1, v1, a0)];
        let c111 = self.reflectance[idx(s1, v1, a1)];

        let c00 = c000 + (c001 - c000) * wa;
        let c01 = c010 + (c011 - c010) * wa;
        let c10 = c100 + (c101 - c100) * wa;
        let c11 = c110 + (c111 - c110) * wa;

        let c0 = c00 + (c01 - c00) * wv;
        let c1 = c10 + (c11 - c10) * wv;
        (c0 + (c1 - c0) * ws).clamp(0.0, 100.0)
    }
}

fn validate_axis(name: &str, axis: &[f32]) -> Result<()> {
    if axis.is_empty() {
        return Err(ComposatError::Modifier(format!("RLUT axis '{name}' is empty")));
    }
    for &v in axis {
        if !v.is_finite() {
            return Err(ComposatError::Modifier(format!(
                "RLUT axis '{name}' contains non-finite value {v}"
            )));
        }
    }
    for w in axis.windows(2) {
        if w[1] <= w[0] {
            return Err(ComposatError::Modifier(format!(
                "RLUT axis '{name}' must be strictly increasing ({} >= {})",
                w[0], w[1]
            )));
        }
    }
    Ok(())
}

#[inline]
fn find_bracket(axis: &[f32], x: f32) -> (usize, usize, f32) {
    let last = axis.len() - 1;
    if last == 0 || x <= axis[0] {
        return (0, 0, 0.0);
    }
    if x >= axis[last] {
        return (last, last, 0.0);
    }
    let upper = axis.partition_point(|&v| v < x);
    let i0 = upper.saturating_sub(1);
    let i1 = upper.min(last);
    let span = axis[i1] - axis[i0];
    let w = if span > 0.0 {
        ((x - axis[i0]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (i0, i1, w)
}

/// Hansen & Travis (1974) sea-level Rayleigh optical depth approximation for wavelength in um.
#[inline]
pub fn analytic_rayleigh_optical_depth(wavelength_um: f64) -> f32 {
    let l2 = wavelength_um * wavelength_um;
    let l4 = l2 * l2;
    ((0.008_569 / l4) * (1.0 + 0.0113 / l2 + 0.000_13 / l4)) as f32
}

/// Source providing Rayleigh path reflectance (%) for a single band.
#[derive(Clone, Debug)]
pub enum RayleighSource {
    Lut(Arc<RayleighLut>),
    Analytic { optical_depth: f32 },
}

impl RayleighSource {
    #[inline]
    pub fn reflectance_pct(
        &self,
        sun_zenith_deg: f32,
        sat_zenith_deg: f32,
        rel_azimuth_deg: f32,
    ) -> f32 {
        match self {
            Self::Lut(lut) => lut.interpolate(sun_zenith_deg, sat_zenith_deg, rel_azimuth_deg),
            Self::Analytic { optical_depth } => {
                if sun_zenith_deg.is_nan()
                    || sat_zenith_deg.is_nan()
                    || rel_azimuth_deg.is_nan()
                {
                    return f32::NAN;
                }
                const MAX_ANALYTIC_ZENITH_DEG: f32 = 84.260_8; // sec <= 10.0 (mu >= 0.1)
                let (sin_s, cos_s) = sun_zenith_deg
                    .clamp(0.0, MAX_ANALYTIC_ZENITH_DEG)
                    .to_radians()
                    .sin_cos();
                let (sin_v, cos_v) = sat_zenith_deg
                    .clamp(0.0, MAX_ANALYTIC_ZENITH_DEG)
                    .to_radians()
                    .sin_cos();
                let mu_s = cos_s.max(0.1);
                let mu_v = cos_v.max(0.1);
                let cos_azi = rel_azimuth_deg.clamp(0.0, 180.0).to_radians().cos();
                let cos_theta = -mu_s * mu_v - sin_s * sin_v * cos_azi;
                let phase = 0.75 * (1.0 + cos_theta * cos_theta);
                let m = 1.0 / mu_s + 1.0 / mu_v;
                (100.0 * (phase / (4.0 * (mu_s + mu_v))) * (1.0 - (-optical_depth * m).exp()))
                    .clamp(0.0, 100.0)
            }
        }
    }

    #[inline]
    pub fn is_analytic(&self) -> bool {
        matches!(self, Self::Analytic { .. })
    }
}

/// Smooth cloud attenuation weight reducing Rayleigh subtraction over bright clouds (`> threshold_pct`).
#[inline]
pub fn cloud_attenuation_weight(redband_pct: f32, threshold_pct: f32) -> f32 {
    if !redband_pct.is_finite() || redband_pct <= threshold_pct || threshold_pct >= 100.0 {
        1.0
    } else {
        (1.0 - (redband_pct - threshold_pct) / (100.0 - threshold_pct)).clamp(0.0, 1.0)
    }
}

/// High solar-zenith damping factor matching `pyspectral.rayleigh.Rayleigh.reduce_rayleigh_highzenith`.
#[inline]
pub fn high_zenith_reduction(sun_zenith_deg: f32, cfg: RayleighConfig) -> f32 {
    if !sun_zenith_deg.is_finite() {
        0.0
    } else if cfg.reduce_strength <= 0.0 || sun_zenith_deg <= cfg.reduce_lim_low_deg {
        1.0
    } else if cfg.reduce_lim_high_deg <= cfg.reduce_lim_low_deg {
        (1.0 - cfg.reduce_strength).clamp(0.0, 1.0)
    } else {
        let frac = (sun_zenith_deg - cfg.reduce_lim_low_deg)
            / (cfg.reduce_lim_high_deg - cfg.reduce_lim_low_deg);
        (1.0 - cfg.reduce_strength * frac).clamp(0.0, 1.0)
    }
}

/// Subtract Rayleigh path reflectance (with red-band cloud attenuation and high-zenith damping).
pub fn rayleigh_correct_slice(
    src_sunz: &[f32],
    redband_sunz: Option<&[f32]>,
    angles: &TileAngles,
    source: &RayleighSource,
    cfg: RayleighConfig,
    dst: &mut [f32],
) {
    let n = src_sunz.len();
    debug_assert_eq!(angles.sun_zenith.len(), n);
    debug_assert_eq!(angles.sat_zenith.len(), n);
    debug_assert_eq!(angles.relative_azimuth.len(), n);
    debug_assert_eq!(dst.len(), n);
    if let Some(rb) = redband_sunz {
        debug_assert_eq!(rb.len(), n);
    }

    for i in 0..n {
        let v = src_sunz[i];
        let sunz = angles.sun_zenith[i];
        let satz = angles.sat_zenith[i];
        let azi = angles.relative_azimuth[i];
        if v.is_nan() || sunz.is_nan() || satz.is_nan() || azi.is_nan() {
            dst[i] = f32::NAN;
            continue;
        }
        let ray_refl = source.reflectance_pct(sunz, satz, azi);
        if ray_refl.is_nan() {
            dst[i] = f32::NAN;
            continue;
        }
        let w_cloud = match redband_sunz {
            Some(rb) => cloud_attenuation_weight(rb[i], cfg.redband_threshold_pct),
            None => 1.0,
        };
        let w_zen = high_zenith_reduction(sunz, cfg);
        dst[i] = v - ray_refl * w_cloud * w_zen;
    }
}

/// Return ordered `.rlut` search directories:
/// 1. Explicit directory (`explicit`)
/// 2. `$COMPOSAT_LUT_DIR`
/// 3. Platform cache directory (`%LOCALAPPDATA%\composat\luts` on Windows,
///    `$XDG_CACHE_HOME/composat/luts` or `$HOME/.cache/composat/luts` on Unix).
pub fn default_lut_search_dirs(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(p) = explicit {
        dirs.push(p.to_path_buf());
    }
    if let Some(env_dir) = std::env::var_os("COMPOSAT_LUT_DIR") {
        if !env_dir.is_empty() {
            dirs.push(PathBuf::from(env_dir));
        }
    }
    #[cfg(windows)]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            if !local.is_empty() {
                dirs.push(PathBuf::from(local).join("composat").join("luts"));
            }
        } else if let Some(home) = std::env::var_os("USERPROFILE") {
            if !home.is_empty() {
                dirs.push(PathBuf::from(home).join(".cache").join("composat").join("luts"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                dirs.push(PathBuf::from(xdg).join("composat").join("luts"));
            }
        } else if let Some(home) = std::env::var_os("HOME") {
            if !home.is_empty() {
                dirs.push(PathBuf::from(home).join(".cache").join("composat").join("luts"));
            }
        }
    }
    dirs
}

/// Loaded Rayleigh scattering sources indexed by `BandKey`.
#[derive(Clone, Debug, Default)]
pub struct RayleighBandSet {
    entries: Vec<(BandKey, RayleighSource)>,
    used_analytic_fallback: bool,
}

impl RayleighBandSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, band: BandKey, source: RayleighSource) {
        if source.is_analytic() {
            self.used_analytic_fallback = true;
        }
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == &band) {
            *existing = source;
        } else {
            self.entries.push((band, source));
        }
    }

    #[inline]
    pub fn get(&self, band: &BandKey) -> Option<&RayleighSource> {
        self.entries
            .iter()
            .find(|(k, _)| k == band)
            .map(|(_, src)| src)
    }

    #[inline]
    pub fn entries(&self) -> &[(BandKey, RayleighSource)] {
        &self.entries
    }

    #[inline]
    pub fn used_analytic_fallback(&self) -> bool {
        self.used_analytic_fallback
    }

    /// Resolve Rayleigh LUTs (or analytic fallback) for all requested bands of `sensor`.
    pub fn load_for_bands(
        sensor: SensorKind,
        bands: &[BandKey],
        atmosphere: &str,
        mode: RayleighMode,
        lut_dir: Option<&Path>,
        wavelengths_um: &[(BandKey, f64)],
    ) -> Result<Self> {
        let mut set = Self::new();
        let search_dirs = default_lut_search_dirs(lut_dir);
        let prefix = sensor.lut_prefix();

        let wavelength_for = |band: &BandKey| -> Result<f64> {
            wavelengths_um
                .iter()
                .find(|(b, _)| b == band)
                .map(|(_, wl)| *wl)
                .ok_or_else(|| {
                    ComposatError::Modifier(format!(
                        "missing central wavelength metadata for {sensor} band '{band}' required for analytic Rayleigh fallback"
                    ))
                })
        };

        for band in bands {
            if mode == RayleighMode::AnalyticOnly {
                let wl = wavelength_for(band)?;
                set.insert(
                    band.clone(),
                    RayleighSource::Analytic {
                        optical_depth: analytic_rayleigh_optical_depth(wl),
                    },
                );
                continue;
            }

            let code = band.as_str();
            let code_lower = code.to_ascii_lowercase();
            let candidates = [
                format!("{prefix}_{code}_{atmosphere}.rlut"),
                format!("{prefix}_{code_lower}_{atmosphere}.rlut"),
                format!("{prefix}_{code}.rlut"),
                format!("{code}.rlut"),
            ];

            let mut found_path: Option<PathBuf> = None;
            'search: for dir in &search_dirs {
                for fname in &candidates {
                    let p = dir.join(fname);
                    if p.is_file() {
                        found_path = Some(p);
                        break 'search;
                    }
                }
            }

            if let Some(path) = found_path {
                let lut = RayleighLut::from_file(&path)?;
                set.insert(band.clone(), RayleighSource::Lut(Arc::new(lut)));
            } else {
                match mode {
                    RayleighMode::LutRequired => {
                        let searched = if search_dirs.is_empty() {
                            "(none)".to_string()
                        } else {
                            search_dirs
                                .iter()
                                .map(|d| d.display().to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        };
                        let hint_dir = search_dirs
                            .first()
                            .map(|d| d.display().to_string())
                            .unwrap_or_else(|| "./luts".to_string());
                        return Err(ComposatError::Modifier(format!(
                            "missing Rayleigh LUT for {sensor} band {code} (atmosphere='{atmosphere}'); \
                             searched [{searched}] for {:?}. Generate it with: \
                             `python scripts/pyspectral_h5_to_rlut.py --sensor {prefix} --atmosphere {atmosphere} --out-dir {hint_dir}` \
                             or select RayleighMode::LutOrAnalytic / AnalyticOnly (`lut_or_analytic` / `analytic_only`) to use the single-scattering approximation.",
                            candidates
                        )));
                    }
                    RayleighMode::LutOrAnalytic => {
                        let wl = wavelength_for(band)?;
                        tracing::warn!(
                            "Rayleigh LUT for {sensor} band {code} (atmosphere='{atmosphere}') not found; \
                             falling back to analytic single-scattering approximation (lambda={wl:.4} um)"
                        );
                        set.insert(
                            band.clone(),
                            RayleighSource::Analytic {
                                optical_depth: analytic_rayleigh_optical_depth(wl),
                            },
                        );
                    }
                    RayleighMode::AnalyticOnly => unreachable!(),
                }
            }
        }

        Ok(set)
    }
}

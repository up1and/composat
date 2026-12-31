use std::cell::RefCell;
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
        if let Some((idx, &val)) = reflectance.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(ComposatError::Modifier(format!(
                "RLUT reflectance contains non-finite value {val} at index {idx}"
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
            let computed = crc32fast::hash(&bytes[RLUT_HEADER_LEN..]);
            if computed != stored_crc {
                return Err(ComposatError::Modifier(format!(
                    "RLUT CRC-32 mismatch: stored=0x{stored_crc:08X}, computed=0x{computed:08X}"
                )));
            }
        }

        let mut pos = RLUT_HEADER_LEN;
        let atmosphere = read_meta_string(bytes, &mut pos, atm_len, "atmosphere")?;
        let sensor = read_meta_string(bytes, &mut pos, sensor_len, "sensor")?;
        let band = read_meta_string(bytes, &mut pos, band_len, "band")?;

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

    /// Serialize this LUT into `SRLT` v1 little-endian binary format with CRC-32 enabled,
    /// returning an error if any metadata string or axis length overflows header fields.
    pub fn try_to_bytes(&self) -> Result<Vec<u8>> {
        let atm_b = self.atmosphere.as_bytes();
        let sensor_b = self.sensor.as_bytes();
        let band_b = self.band.as_bytes();
        let atm_len = u16::try_from(atm_b.len())
            .map_err(|_| ComposatError::Modifier(format!("RLUT atmosphere length {} exceeds u16::MAX", atm_b.len())))?;
        let sensor_len = u16::try_from(sensor_b.len())
            .map_err(|_| ComposatError::Modifier(format!("RLUT sensor length {} exceeds u16::MAX", sensor_b.len())))?;
        let band_len = u16::try_from(band_b.len())
            .map_err(|_| ComposatError::Modifier(format!("RLUT band length {} exceeds u16::MAX", band_b.len())))?;
        let n_sun = u32::try_from(self.sun_zenith_secant.len())
            .map_err(|_| ComposatError::Modifier("RLUT sun_zenith axis exceeds u32::MAX".to_string()))?;
        let n_sat = u32::try_from(self.sat_zenith_secant.len())
            .map_err(|_| ComposatError::Modifier("RLUT sat_zenith axis exceeds u32::MAX".to_string()))?;
        let n_azi = u32::try_from(self.azimuth_difference.len())
            .map_err(|_| ComposatError::Modifier("RLUT azimuth axis exceeds u32::MAX".to_string()))?;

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
        buf.extend_from_slice(&atm_len.to_le_bytes());
        buf.extend_from_slice(&sensor_len.to_le_bytes());
        buf.extend_from_slice(&band_len.to_le_bytes());
        buf.extend_from_slice(&n_sun.to_le_bytes());
        buf.extend_from_slice(&n_sat.to_le_bytes());
        buf.extend_from_slice(&n_azi.to_le_bytes());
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

        let crc = crc32fast::hash(&buf[RLUT_HEADER_LEN..]);
        buf[26..30].copy_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }

    /// Serialize this LUT into `SRLT` v1 little-endian binary format with CRC-32 enabled.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes().expect("RLUT metadata/axis dimensions fit in SRLT v1 header")
    }

    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        crate::writer::atomic::AtomicFile::write_bytes(path, &self.try_to_bytes()?)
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
        if !sun_zenith_deg.is_finite() || !sat_zenith_deg.is_finite() || !rel_azimuth_deg.is_finite()
        {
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

/// Read a length-prefixed UTF-8 metadata string from an `SRLT` header.
fn read_meta_string(bytes: &[u8], pos: &mut usize, len: usize, field: &str) -> Result<String> {
    let end = pos
        .checked_add(len)
        .and_then(|v| if v <= bytes.len() { Some(v) } else { None })
        .ok_or_else(|| ComposatError::Modifier(format!("RLUT truncated in {field} metadata")))?;
    let value = std::str::from_utf8(&bytes[*pos..end])
        .map_err(|e| ComposatError::Modifier(format!("invalid UTF-8 {field} string: {e}")))?
        .to_string();
    *pos = end;
    Ok(value)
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
                if !sun_zenith_deg.is_finite()
                    || !sat_zenith_deg.is_finite()
                    || !rel_azimuth_deg.is_finite()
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
    if !redband_pct.is_finite()
        || !threshold_pct.is_finite()
        || redband_pct <= threshold_pct
        || threshold_pct >= 100.0
    {
        1.0
    } else {
        let w = 1.0 - (redband_pct - threshold_pct) / (100.0 - threshold_pct);
        if w.is_finite() {
            w.clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
}

/// High solar-zenith damping factor matching `pyspectral.rayleigh.Rayleigh.reduce_rayleigh_highzenith`.
#[inline]
pub fn high_zenith_reduction(sun_zenith_deg: f32, cfg: RayleighConfig) -> f32 {
    if !sun_zenith_deg.is_finite() {
        0.0
    } else if !cfg.reduce_strength.is_finite()
        || !cfg.reduce_lim_low_deg.is_finite()
        || !cfg.reduce_lim_high_deg.is_finite()
        || cfg.reduce_strength <= 0.0
        || sun_zenith_deg <= cfg.reduce_lim_low_deg
    {
        1.0
    } else if cfg.reduce_lim_high_deg <= cfg.reduce_lim_low_deg {
        (1.0 - cfg.reduce_strength).clamp(0.0, 1.0)
    } else {
        let frac = (sun_zenith_deg - cfg.reduce_lim_low_deg)
            / (cfg.reduce_lim_high_deg - cfg.reduce_lim_low_deg);
        if frac.is_finite() {
            (1.0 - cfg.reduce_strength * frac).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
}

/// Default coarse-grid stride (pixels) for Rayleigh path reflectance interpolation.
/// On a `512x512` tile this evaluates the 3D LUT / scattering model on a `33x33` grid
/// (~240x fewer evaluations) with curvature and midpoint checks guarding fallback.
pub const RAYLEIGH_COARSE_STEP: usize = 16;

/// Maximum tolerated Rayleigh reflectance interpolation error (percentage points).
/// `0.01%` corresponds to `< 0.25/255` even under the steep low-end CIRA log stretch.
const RAYLEIGH_COARSE_ERR_TOL: f32 = 0.01;

#[derive(Copy, Clone)]
struct CoarseRayNode {
    ray_refl: f32,
    sunz: f32,
    satz: f32,
    azi: f32,
}

#[derive(Default)]
struct RayleighCoarseScratch {
    xs: Vec<usize>,
    ys: Vec<usize>,
    nodes: Vec<CoarseRayNode>,
}

thread_local! {
    static RAYLEIGH_SCRATCH: RefCell<RayleighCoarseScratch> = RefCell::new(RayleighCoarseScratch::default());
}

fn fill_coarse_nodes(dim: usize, step: usize, nodes: &mut Vec<usize>) {
    nodes.clear();
    let step = step.max(1);
    let mut pos = 0usize;
    while pos < dim - 1 {
        nodes.push(pos);
        pos += step;
    }
    nodes.push(dim - 1);
}

/// Upper-bound estimate of linear interpolation error from a non-uniform 3-point 2nd difference.
#[inline]
fn second_diff_err(
    r_prev: f32,
    r_cur: f32,
    r_next: f32,
    h_prev: f32,
    h_next: f32,
    h_cell: f32,
) -> f32 {
    if !r_prev.is_finite() || !r_cur.is_finite() || !r_next.is_finite() {
        return f32::INFINITY;
    }
    let d2 = 2.0 * ((r_next - r_cur) / h_next - (r_cur - r_prev) / h_prev) / (h_prev + h_next);
    (d2.abs() * h_cell * h_cell) * 0.125
}

#[inline]
fn eval_node_rayleigh(
    angles: &TileAngles,
    idx: usize,
    source: &RayleighSource,
) -> CoarseRayNode {
    let sunz = angles.sun_zenith[idx];
    let satz = angles.sat_zenith[idx];
    let azi = angles.relative_azimuth[idx];
    let ray_refl = if sunz.is_finite() && satz.is_finite() && azi.is_finite() {
        let r = source.reflectance_pct(sunz, satz, azi);
        if r.is_finite() {
            r
        } else {
            f32::NAN
        }
    } else {
        f32::NAN
    };
    CoarseRayNode {
        ray_refl,
        sunz,
        satz,
        azi,
    }
}

#[inline]
fn edge_midpoint_ok(
    angles: &TileAngles,
    w: usize,
    mx: usize,
    my: usize,
    a: CoarseRayNode,
    b: CoarseRayNode,
    source: &RayleighSource,
) -> bool {
    let idx = my * w + mx;
    let sunz_m = angles.sun_zenith[idx];
    let satz_m = angles.sat_zenith[idx];
    let azi_m = angles.relative_azimuth[idx];
    if !sunz_m.is_finite() || !satz_m.is_finite() || !azi_m.is_finite() {
        return false;
    }
    let r_m = source.reflectance_pct(sunz_m, satz_m, azi_m);
    if !r_m.is_finite() {
        return false;
    }
    let r_lin = 0.5 * (a.ray_refl + b.ray_refl);
    (r_m - r_lin).abs() <= RAYLEIGH_COARSE_ERR_TOL
        && (sunz_m - 0.5 * (a.sunz + b.sunz)).abs() <= 0.25
        && (satz_m - 0.5 * (a.satz + b.satz)).abs() <= 0.25
        && (azi_m - 0.5 * (a.azi + b.azi)).abs() <= 1.0
}

#[allow(clippy::too_many_arguments)]
fn cell_bilinear_safe(
    nodes: &[CoarseRayNode],
    xs: &[usize],
    ys: &[usize],
    cx: usize,
    cy: usize,
    angles: &TileAngles,
    source: &RayleighSource,
) -> bool {
    let nx = xs.len();
    let ny = ys.len();
    let c00 = nodes[cy * nx + cx];
    let c10 = nodes[cy * nx + (cx + 1)];
    let c01 = nodes[(cy + 1) * nx + cx];
    let c11 = nodes[(cy + 1) * nx + (cx + 1)];

    if !c00.ray_refl.is_finite()
        || !c10.ray_refl.is_finite()
        || !c01.ray_refl.is_finite()
        || !c11.ray_refl.is_finite()
    {
        return false;
    }

    let min_sunz = c00.sunz.min(c10.sunz).min(c01.sunz).min(c11.sunz);
    let max_sunz = c00.sunz.max(c10.sunz).max(c01.sunz).max(c11.sunz);
    let min_satz = c00.satz.min(c10.satz).min(c01.satz).min(c11.satz);
    let max_satz = c00.satz.max(c10.satz).max(c01.satz).max(c11.satz);
    let min_azi = c00.azi.min(c10.azi).min(c01.azi).min(c11.azi);
    let max_azi = c00.azi.max(c10.azi).max(c01.azi).max(c11.azi);

    let d_sunz = max_sunz - min_sunz;
    let d_satz = max_satz - min_satz;
    let d_azi = max_azi - min_azi;

    if d_sunz > 6.0 || d_satz > 6.0 || d_azi > 15.0 {
        return false;
    }
    if !((min_azi >= 2.0 && max_azi <= 178.0) || d_azi <= 3.0) {
        return false;
    }
    if !((min_sunz >= 5.0 || d_sunz <= 1.5) && (min_satz >= 5.0 || d_satz <= 1.5)) {
        return false;
    }

    let x0 = xs[cx];
    let x1 = xs[cx + 1];
    let y0 = ys[cy];
    let y1 = ys[cy + 1];
    let h_x = (x1 - x0) as f32;
    let h_y = (y1 - y0) as f32;

    // Separate x and y 2nd-difference curvature checks prevent saddle cancellation (f_xx = -f_yy).
    for row in [cy, cy + 1] {
        let base = row * nx;
        let r0 = nodes[base + cx].ray_refl;
        let r1 = nodes[base + cx + 1].ray_refl;
        if cx > 0 {
            let h_prev = (xs[cx] - xs[cx - 1]) as f32;
            if second_diff_err(nodes[base + cx - 1].ray_refl, r0, r1, h_prev, h_x, h_x)
                > RAYLEIGH_COARSE_ERR_TOL
            {
                return false;
            }
        }
        if cx + 2 < nx {
            let h_next = (xs[cx + 2] - xs[cx + 1]) as f32;
            if second_diff_err(r0, r1, nodes[base + cx + 2].ray_refl, h_x, h_next, h_x)
                > RAYLEIGH_COARSE_ERR_TOL
            {
                return false;
            }
        }
    }
    for col in [cx, cx + 1] {
        let r0 = nodes[cy * nx + col].ray_refl;
        let r1 = nodes[(cy + 1) * nx + col].ray_refl;
        if cy > 0 {
            let h_prev = (ys[cy] - ys[cy - 1]) as f32;
            if second_diff_err(
                nodes[(cy - 1) * nx + col].ray_refl,
                r0,
                r1,
                h_prev,
                h_y,
                h_y,
            ) > RAYLEIGH_COARSE_ERR_TOL
            {
                return false;
            }
        }
        if cy + 2 < ny {
            let h_next = (ys[cy + 2] - ys[cy + 1]) as f32;
            if second_diff_err(
                r0,
                r1,
                nodes[(cy + 2) * nx + col].ray_refl,
                h_y,
                h_next,
                h_y,
            ) > RAYLEIGH_COARSE_ERR_TOL
            {
                return false;
            }
        }
    }

    let w = angles.width;
    let xm = (x0 + x1) / 2;
    let ym = (y0 + y1) / 2;
    if nx == 2 && !edge_midpoint_ok(angles, w, xm, y0, c00, c10, source) {
        return false;
    }
    if ny == 2 && !edge_midpoint_ok(angles, w, x0, ym, c00, c01, source) {
        return false;
    }

    // Center midpoint verification against actual angle field & exact scattering model.
    let wx = ((xm - x0) as f32) / h_x;
    let wy = ((ym - y0) as f32) / h_y;
    let w00 = (1.0 - wx) * (1.0 - wy);
    let w10 = wx * (1.0 - wy);
    let w01 = (1.0 - wx) * wy;
    let w11 = wx * wy;

    let mid_idx = ym * w + xm;
    let sunz_m = angles.sun_zenith[mid_idx];
    let satz_m = angles.sat_zenith[mid_idx];
    let azi_m = angles.relative_azimuth[mid_idx];
    if !sunz_m.is_finite() || !satz_m.is_finite() || !azi_m.is_finite() {
        return false;
    }
    let bi_sunz = w00 * c00.sunz + w10 * c10.sunz + w01 * c01.sunz + w11 * c11.sunz;
    let bi_satz = w00 * c00.satz + w10 * c10.satz + w01 * c01.satz + w11 * c11.satz;
    let bi_azi = w00 * c00.azi + w10 * c10.azi + w01 * c01.azi + w11 * c11.azi;
    if (sunz_m - bi_sunz).abs() > 0.25
        || (satz_m - bi_satz).abs() > 0.25
        || (azi_m - bi_azi).abs() > 1.0
    {
        return false;
    }

    let r_m = source.reflectance_pct(sunz_m, satz_m, azi_m);
    if !r_m.is_finite() {
        return false;
    }
    let bi_r = w00 * c00.ray_refl + w10 * c10.ray_refl + w01 * c01.ray_refl + w11 * c11.ray_refl;
    (r_m - bi_r).abs() <= RAYLEIGH_COARSE_ERR_TOL
}

#[allow(clippy::too_many_arguments)]
fn rayleigh_correct_rect_exact(
    src_sunz: &[f32],
    redband_sunz: Option<&[f32]>,
    angles: &TileAngles,
    source: &RayleighSource,
    cfg: RayleighConfig,
    dst: &mut [f32],
    w: usize,
    x0: usize,
    x_end: usize,
    y0: usize,
    y_end: usize,
) {
    let span_x = x_end - x0;
    for ly in y0..y_end {
        let off = ly * w + x0;
        let row_src = &src_sunz[off..off + span_x];
        let row_sunz = &angles.sun_zenith[off..off + span_x];
        let row_satz = &angles.sat_zenith[off..off + span_x];
        let row_azi = &angles.relative_azimuth[off..off + span_x];
        let row_dst = &mut dst[off..off + span_x];
        let row_rb = redband_sunz.map(|rb| &rb[off..off + span_x]);
        for k in 0..span_x {
            let v = row_src[k];
            let sunz = row_sunz[k];
            let satz = row_satz[k];
            let azi = row_azi[k];
            if !v.is_finite() || !sunz.is_finite() || !satz.is_finite() || !azi.is_finite() {
                row_dst[k] = f32::NAN;
                continue;
            }
            let ray_refl = source.reflectance_pct(sunz, satz, azi);
            if ray_refl.is_nan() {
                row_dst[k] = f32::NAN;
                continue;
            }
            let w_cloud = row_rb.map_or(1.0, |rb| cloud_attenuation_weight(rb[k], cfg.redband_threshold_pct));
            let w_zen = high_zenith_reduction(sunz, cfg);
            row_dst[k] = v - ray_refl * w_cloud * w_zen;
        }
    }
}

/// Subtract Rayleigh path reflectance (with red-band cloud attenuation and high-zenith damping)
/// and return `(coarse_cells, exact_cells)` counts.
fn rayleigh_correct_slice_with_stats(
    src_sunz: &[f32],
    redband_sunz: Option<&[f32]>,
    angles: &TileAngles,
    source: &RayleighSource,
    cfg: RayleighConfig,
    dst: &mut [f32],
) -> (usize, usize) {
    let n = src_sunz.len();
    debug_assert_eq!(angles.sun_zenith.len(), n);
    debug_assert_eq!(angles.sat_zenith.len(), n);
    debug_assert_eq!(angles.relative_azimuth.len(), n);
    debug_assert_eq!(dst.len(), n);
    if let Some(rb) = redband_sunz {
        debug_assert_eq!(rb.len(), n);
    }

    let (w, h) = (angles.width, angles.height);
    if w < 4 || h < 4 || w.checked_mul(h) != Some(n) {
        rayleigh_correct_rect_exact(src_sunz, redband_sunz, angles, source, cfg, dst, n, 0, n, 0, 1);
        return (0, 1);
    }

    RAYLEIGH_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let RayleighCoarseScratch { xs, ys, nodes } = &mut *scratch;
        fill_coarse_nodes(w, RAYLEIGH_COARSE_STEP, xs);
        fill_coarse_nodes(h, RAYLEIGH_COARSE_STEP, ys);
        let nx = xs.len();
        let ny = ys.len();

        nodes.clear();
        nodes.reserve(nx * ny);
        for &ly in ys.iter() {
            let row_off = ly * w;
            for &lx in xs.iter() {
                nodes.push(eval_node_rayleigh(angles, row_off + lx, source));
            }
        }

        let mut coarse_cells = 0usize;
        let mut exact_cells = 0usize;

        for cy in 0..(ny - 1) {
            let y0 = ys[cy];
            let y1 = ys[cy + 1];
            let y_end = if cy + 1 == ny - 1 { y1 + 1 } else { y1 };
            let dy_inv = 1.0 / ((y1 - y0) as f32);

            for cx in 0..(nx - 1) {
                let x0 = xs[cx];
                let x1 = xs[cx + 1];
                let x_end = if cx + 1 == nx - 1 { x1 + 1 } else { x1 };

                if cell_bilinear_safe(nodes, xs, ys, cx, cy, angles, source) {
                    coarse_cells += 1;
                    let r00 = nodes[cy * nx + cx].ray_refl;
                    let r10 = nodes[cy * nx + (cx + 1)].ray_refl;
                    let r01 = nodes[(cy + 1) * nx + cx].ray_refl;
                    let r11 = nodes[(cy + 1) * nx + (cx + 1)].ray_refl;
                    let dx_inv = 1.0 / ((x1 - x0) as f32);
                    let span_x = x_end - x0;

                    for ly in y0..y_end {
                        let wy = ((ly - y0) as f32) * dy_inv;
                        let r_left = r00 + (r01 - r00) * wy;
                        let r_right = r10 + (r11 - r10) * wy;
                        let r_step = (r_right - r_left) * dx_inv;
                        let off = ly * w + x0;
                        let row_src = &src_sunz[off..off + span_x];
                        let row_rb = redband_sunz.map(|rb| &rb[off..off + span_x]);
                        let row_sunz = &angles.sun_zenith[off..off + span_x];
                        let row_satz = &angles.sat_zenith[off..off + span_x];
                        let row_azi = &angles.relative_azimuth[off..off + span_x];
                        let row_dst = &mut dst[off..off + span_x];
                        for k in 0..span_x {
                            let v = row_src[k];
                            let sunz = row_sunz[k];
                            let finite = v.is_finite()
                                & sunz.is_finite()
                                & row_satz[k].is_finite()
                                & row_azi[k].is_finite();
                            if !finite {
                                row_dst[k] = f32::NAN;
                                continue;
                            }
                            let w_cloud = row_rb.map_or(1.0, |rb| cloud_attenuation_weight(rb[k], cfg.redband_threshold_pct));
                            let w_zen = high_zenith_reduction(sunz, cfg);
                            row_dst[k] = v - (r_left + (k as f32) * r_step) * w_cloud * w_zen;
                        }
                    }
                } else {
                    exact_cells += 1;
                    rayleigh_correct_rect_exact(
                        src_sunz,
                        redband_sunz,
                        angles,
                        source,
                        cfg,
                        dst,
                        w,
                        x0,
                        x_end,
                        y0,
                        y_end,
                    );
                }
            }
        }

        (coarse_cells, exact_cells)
    })
}

/// Subtract Rayleigh path reflectance (with red-band cloud attenuation and high-zenith damping).
///
/// Uses a `RAYLEIGH_COARSE_STEP`-stride coarse grid with curvature and midpoint guards to
/// bilinearly interpolate smooth path reflectance while keeping cloud attenuation, high-zenith
/// damping, and finite checks strictly per-pixel. Limb, singularity, and non-finite cells
/// automatically fall back to exact per-pixel evaluation.
pub fn rayleigh_correct_slice(
    src_sunz: &[f32],
    redband_sunz: Option<&[f32]>,
    angles: &TileAngles,
    source: &RayleighSource,
    cfg: RayleighConfig,
    dst: &mut [f32],
) {
    let _ = rayleigh_correct_slice_with_stats(src_sunz, redband_sunz, angles, source, cfg, dst);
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

        for band in bands {
            let source = resolve_band_source(
                sensor,
                prefix,
                band,
                atmosphere,
                mode,
                &search_dirs,
                wavelengths_um,
            )?;
            set.insert(band.clone(), source);
        }

        Ok(set)
    }
}

/// Resolve the Rayleigh source for one band, falling back to analytic scattering when allowed.
fn resolve_band_source(
    sensor: SensorKind,
    prefix: &str,
    band: &BandKey,
    atmosphere: &str,
    mode: RayleighMode,
    search_dirs: &[PathBuf],
    wavelengths_um: &[(BandKey, f64)],
) -> Result<RayleighSource> {
    let code = band.as_str();
    if mode == RayleighMode::AnalyticOnly {
        let wl = wavelength_um_for(wavelengths_um, sensor, band)?;
        return Ok(RayleighSource::Analytic {
            optical_depth: analytic_rayleigh_optical_depth(wl),
        });
    }

    let candidates = lut_candidates(prefix, code, atmosphere);
    if let Some(path) = find_lut_file(search_dirs, &candidates) {
        let lut = RayleighLut::from_file(&path)?;
        return Ok(RayleighSource::Lut(Arc::new(lut)));
    }

    match mode {
        RayleighMode::LutRequired => Err(missing_lut_error(
            sensor,
            prefix,
            code,
            atmosphere,
            search_dirs,
            &candidates,
        )),
        RayleighMode::LutOrAnalytic => {
            let wl = wavelength_um_for(wavelengths_um, sensor, band)?;
            tracing::warn!(
                "Rayleigh LUT for {sensor} band {code} (atmosphere='{atmosphere}') not found; \
                 falling back to analytic single-scattering approximation (lambda={wl:.4} um)"
            );
            Ok(RayleighSource::Analytic {
                optical_depth: analytic_rayleigh_optical_depth(wl),
            })
        }
        RayleighMode::AnalyticOnly => unreachable!(),
    }
}

fn lut_candidates(prefix: &str, code: &str, atmosphere: &str) -> [String; 4] {
    let code_lower = code.to_ascii_lowercase();
    [
        format!("{prefix}_{code}_{atmosphere}.rlut"),
        format!("{prefix}_{code_lower}_{atmosphere}.rlut"),
        format!("{prefix}_{code}.rlut"),
        format!("{code}.rlut"),
    ]
}

fn find_lut_file(search_dirs: &[PathBuf], candidates: &[String]) -> Option<PathBuf> {
    for dir in search_dirs {
        for fname in candidates {
            let p = dir.join(fname);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn wavelength_um_for(
    wavelengths_um: &[(BandKey, f64)],
    sensor: SensorKind,
    band: &BandKey,
) -> Result<f64> {
    wavelengths_um
        .iter()
        .find(|(b, _)| b == band)
        .map(|(_, wl)| *wl)
        .ok_or_else(|| {
            ComposatError::Modifier(format!(
                "missing central wavelength metadata for {sensor} band '{band}' required for analytic Rayleigh fallback"
            ))
        })
}

fn missing_lut_error(
    sensor: SensorKind,
    prefix: &str,
    code: &str,
    atmosphere: &str,
    search_dirs: &[PathBuf],
    candidates: &[String],
) -> ComposatError {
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
    ComposatError::Modifier(format!(
        "missing Rayleigh LUT for {sensor} band {code} (atmosphere='{atmosphere}'); \
         searched [{searched}] for {:?}. Generate it with: \
         `python scripts/pyspectral_h5_to_rlut.py --sensor {prefix} --atmosphere {atmosphere} --out-dir {hint_dir}` \
         or select RayleighMode::LutOrAnalytic / AnalyticOnly (`lut_or_analytic` / `analytic_only`) to use the single-scattering approximation.",
        candidates
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::{
        fill_tile_angles, AreaDefinition, GeosProjection, SatellitePosition, SolarPosition,
        SweepAxis, DEFAULT_ANGLE_COARSE_STEP,
    };
    use crate::resample::TileRect;

    fn himawari_geos_2km() -> AreaDefinition {
        let geos = GeosProjection::from_fixed_grid(
            140.7,
            42_164.0,
            6_378.137,
            6_356.7523,
            -0.153_714_04,
            0.153_714_04,
            5.588_799e-5,
            5.588_799e-5,
            SweepAxis::Y,
        )
        .expect("valid GEOS 2km");
        AreaDefinition::from_geos_grid("himawari_2km", geos, 5500, 5500, 0).expect("valid area")
    }

    fn nonlinear_rayleigh_lut() -> RayleighLut {
        let sunz: Vec<f32> = (0..16).map(|i| 1.0 + i as f32 * 0.6).collect();
        let satz: Vec<f32> = (0..16).map(|i| 1.0 + i as f32 * 0.4).collect();
        let azi: Vec<f32> = (0..19).map(|i| i as f32 * 10.0).collect();
        let mut refl = Vec::with_capacity(sunz.len() * satz.len() * azi.len());
        for &s in &sunz {
            for &v in &satz {
                for &a in &azi {
                    let phase = 0.75 * (1.0 + (a.to_radians().cos() * 0.5).powi(2));
                    let val = (100.0 * phase / (s + v) * (1.0 - (-0.18 * (s + v)).exp()))
                        .clamp(0.0, 100.0);
                    refl.push(val);
                }
            }
        }
        RayleighLut::new(DEFAULT_ATMOSPHERE, "ahi", "B01", 0, sunz, satz, azi, refl)
            .expect("valid synthetic RLUT")
    }

    fn assert_matches_exact(
        label: &str,
        src: &[f32],
        red: Option<&[f32]>,
        angles: &TileAngles,
        source: &RayleighSource,
        cfg: RayleighConfig,
        expect_pure_coarse: bool,
    ) {
        let n = src.len();
        let mut got = vec![0.0f32; n];
        let mut exact = vec![0.0f32; n];
        let (coarse_cells, exact_cells) =
            rayleigh_correct_slice_with_stats(src, red, angles, source, cfg, &mut got);
        rayleigh_correct_rect_exact(src, red, angles, source, cfg, &mut exact, src.len(), 0, src.len(), 0, 1);

        if expect_pure_coarse {
            assert!(
                coarse_cells > 0 && exact_cells == 0,
                "{label}: expected pure coarse path, got coarse={coarse_cells} exact={exact_cells}"
            );
        }

        let mut max_err = 0.0f32;
        for i in 0..n {
            let (g, e) = (got[i], exact[i]);
            assert_eq!(
                g.is_nan(),
                e.is_nan(),
                "{label}: NaN mismatch at idx={i}: got={g}, exact={e}"
            );
            if g.is_finite() {
                let err = (g - e).abs();
                if err > max_err {
                    max_err = err;
                }
            } else {
                assert_eq!(g.to_bits(), e.to_bits(), "{label}: non-finite mismatch at {i}");
            }
        }
        assert!(
            max_err <= 0.02,
            "{label}: max abs error {max_err} exceeded 0.02% (coarse={coarse_cells}, exact={exact_cells})"
        );
    }

    #[test]
    fn rayleigh_coarse_matches_exact_across_geometry_and_lut() {
        let area = himawari_geos_2km();
        let sat = SatellitePosition {
            lon_deg: 140.7,
            lat_deg: 0.0,
            r_s_km: 42_164.0,
            r_eq_km: 6_378.137,
            r_pol_km: 6_356.7523,
        };
        let sun_day = SolarPosition {
            sub_solar_lon_deg: 144.8,
            declination_deg: -23.4,
        };
        let sun_term = SolarPosition {
            sub_solar_lon_deg: 72.0,
            declination_deg: -23.4,
        };
        let analytic = RayleighSource::Analytic {
            optical_depth: analytic_rayleigh_optical_depth(0.4706),
        };
        let lut = RayleighSource::Lut(Arc::new(nonlinear_rayleigh_lut()));

        let custom_cfg = RayleighConfig {
            redband_threshold_pct: 20.0,
            reduce_lim_low_deg: 70.0,
            reduce_lim_high_deg: 95.0,
            reduce_strength: 0.6,
        };

        let tile_specs = [
            ("interior_512", TileRect::new(2048, 2048, 512, 512), sun_day, true),
            ("limb_256", TileRect::new(0, 2048, 256, 256), sun_day, false),
            ("terminator_256", TileRect::new(2048, 2048, 256, 256), sun_term, false),
            ("sub_sat_256", TileRect::new(2622, 2622, 256, 256), sun_day, false),
            ("odd_73x59", TileRect::new(2100, 2100, 73, 59), sun_day, true),
        ];

        let mut angles = TileAngles::new();
        for (name, rect, sun, pure_coarse) in tile_specs {
            fill_tile_angles(&area, rect, sun, sat, DEFAULT_ANGLE_COARSE_STEP, &mut angles);
            let n = rect.pixel_count();
            let src: Vec<f32> = (0..n).map(|i| 10.0 + (i % 80) as f32).collect();
            let red: Vec<f32> = (0..n).map(|i| 5.0 + (i % 90) as f32).collect();

            for (src_name, ray_src) in [("analytic", &analytic), ("lut", &lut)] {
                let expect_pure = pure_coarse && src_name == "analytic";
                assert_matches_exact(
                    &format!("{name}/{src_name}/default"),
                    &src,
                    Some(&red),
                    &angles,
                    ray_src,
                    RayleighConfig::default(),
                    expect_pure,
                );
                assert_matches_exact(
                    &format!("{name}/{src_name}/custom_nored"),
                    &src,
                    None,
                    &angles,
                    ray_src,
                    custom_cfg,
                    false,
                );
            }

            if name == "odd_73x59" {
                let mut src_nan = src.clone();
                let mut angles_nan = angles.clone();
                src_nan[10 * rect.width + 11] = f32::NAN;
                angles_nan.sun_zenith[20 * rect.width + 21] = f32::NAN;
                angles_nan.relative_azimuth[30 * rect.width + 31] = f32::INFINITY;
                assert_matches_exact(
                    "odd_73x59/injected_nan",
                    &src_nan,
                    Some(&red),
                    &angles_nan,
                    &analytic,
                    RayleighConfig::default(),
                    false,
                );
            }
        }
    }
}

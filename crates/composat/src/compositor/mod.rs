pub mod background;
mod night;
mod sharpen;
mod true_color;

pub use background::NightBackground;

use crate::band::BandKey;
use crate::enhancer::{encode_rgb_tile, encode_scalar_tile, PixelFormat};
use crate::error::{Result, ComposatError};
use crate::geo::{AreaDefinition, TileAngles};
use crate::modifier::{
    nir_reflectance_slice, sunz_correct_pixel, sunz_reduce_in_place, RayleighBandSet,
    SunZenithConfig, SunZenithReducerConfig,
};
use crate::recipe::{ChannelExpr, ChannelSpec, CompositeKind, CompositeRecipe, ModifierKind};

/// Lightweight borrowed lookup of calibrated `f32` tile planes keyed by `BandKey`.
/// Composite recipes typically reference 1–8 bands, so linear scan stays in L1 cache.
#[derive(Clone, Debug, Default)]
pub struct BandTileMap<'a> {
    entries: Vec<(BandKey, &'a [f32])>,
}

impl<'a> BandTileMap<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn insert(&mut self, band: BandKey, data: &'a [f32]) {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == &band) {
            *existing = data;
        } else {
            self.entries.push((band, data));
        }
    }

    #[inline]
    pub fn get(&self, band: &BandKey) -> Result<&'a [f32]> {
        self.entries
            .iter()
            .find(|(k, _)| k == band)
            .map(|(_, data)| *data)
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))
    }
}

/// Optional per-tile runtime context required by angle-aware modifiers, spatial sharpening,
/// and nighttime background compositing.
#[derive(Copy, Clone, Debug)]
pub struct CompositeContext<'a> {
    pub tile_width: usize,
    pub tile_height: usize,
    pub angles: Option<&'a TileAngles>,
    pub rayleigh: Option<&'a RayleighBandSet>,
    pub enable_sharpen: bool,
    pub target_area: Option<&'a AreaDefinition>,
    pub tile_origin: (usize, usize),
    pub night_background: Option<&'a NightBackground>,
    /// Central wavelength (microns) of the 3.9 um NIR band (typically B07 ~ 3.83–3.89 um).
    pub nir_wavelength_um: f64,
    /// Earth–Sun distance in Astronomical Units (AU) for 3.9 um solar irradiance scaling.
    pub sun_earth_distance_au: f64,
}

impl Default for CompositeContext<'_> {
    fn default() -> Self {
        Self {
            tile_width: 0,
            tile_height: 0,
            angles: None,
            rayleigh: None,
            enable_sharpen: false,
            target_area: None,
            tile_origin: (0, 0),
            night_background: None,
            nir_wavelength_um: 3.885,
            sun_earth_distance_au: 1.0,
        }
    }
}

/// Evaluate a parsed `ChannelExpr` across one tile into `out`.
/// `NaN` values propagate naturally through IEEE-754 arithmetic.
pub fn eval_channel_expr(
    expr: &ChannelExpr,
    bands: &BandTileMap<'_>,
    out: &mut [f32],
) -> Result<()> {
    let n = out.len();
    match expr {
        ChannelExpr::Band(b) => {
            let src = require_band_plane(bands, b, n)?;
            out.copy_from_slice(src);
        }
        ChannelExpr::Difference(a, b) => {
            let sa = require_band_plane(bands, a, n)?;
            let sb = require_band_plane(bands, b, n)?;
            for i in 0..n {
                out[i] = sa[i] - sb[i];
            }
        }
        ChannelExpr::Linear(terms) => {
            out.fill(0.0);
            for (w, b) in terms {
                let src = require_band_plane(bands, b, n)?;
                for i in 0..n {
                    out[i] += *w * src[i];
                }
            }
        }
        ChannelExpr::NirReflectance { .. } => {
            return Err(ComposatError::Modifier(
                "nir_reflectance channel expression requires CompositeContext angles".to_string(),
            ));
        }
    }
    Ok(())
}

fn eval_channel_expr_with_context(
    expr: &ChannelExpr,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    out: &mut [f32],
) -> Result<()> {
    let n = out.len();
    match expr {
        ChannelExpr::NirReflectance {
            nir_band,
            thermal_band,
            co2_band,
            config,
        } => {
            let angles = require_angles(ctx, n)?;
            let tb_nir = require_band_plane(bands, nir_band, n)?;
            let tb_th = require_band_plane(bands, thermal_band, n)?;
            let tb_co2 = match co2_band {
                Some(b) => Some(require_band_plane(bands, b, n)?),
                None => None,
            };
            nir_reflectance_slice(
                tb_nir,
                tb_th,
                tb_co2,
                &angles.sun_zenith[..n],
                ctx.nir_wavelength_um,
                ctx.sun_earth_distance_au,
                *config,
                out,
            );
            Ok(())
        }
        other => eval_channel_expr(other, bands, out),
    }
}

fn eval_channel_spec_with_context(
    ch: &ChannelSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    out: &mut [f32],
) -> Result<()> {
    eval_channel_expr_with_context(&ch.expr, bands, ctx, out)?;
    if !ch.modifiers.is_empty() {
        let n = out.len();
        let angles = require_angles(ctx, n)?;
        let sunz_cfg = SunZenithConfig::default();
        let red_cfg = SunZenithReducerConfig::default();
        for &m in &ch.modifiers {
            match m {
                ModifierKind::SunzCorrected => {
                    for i in 0..n {
                        out[i] = sunz_correct_pixel(out[i], angles.sun_zenith[i], sunz_cfg);
                    }
                }
                ModifierKind::SunzReduced => {
                    sunz_reduce_in_place(out, &angles.sun_zenith[..n], red_cfg);
                }
                ModifierKind::RayleighCorrected => {
                    return Err(ComposatError::Modifier(
                        "rayleigh_corrected is only supported inside true_color / day_night recipes"
                            .to_string(),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Reusable per-worker scratch buffers for composite evaluation.
#[derive(Clone, Debug, Default)]
pub struct CompositeScratch {
    pub r: Vec<f32>,
    pub g: Vec<f32>,
    pub b: Vec<f32>,
    pub tmp: Vec<f32>,
    pub aux_red_sunz: Vec<f32>,
    pub aux_nir: Vec<f32>,
    pub aux_ndvi_red: Vec<f32>,
    pub aux_syn_blue: Vec<f32>,
    pub guide_low: Vec<f32>,
    pub night_r: Vec<f32>,
    pub night_g: Vec<f32>,
    pub night_b: Vec<f32>,
    pub night_aux: Vec<f32>,
}

impl CompositeScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resize(&mut self, pixel_count: usize) {
        self.r.resize(pixel_count, 0.0);
        self.g.resize(pixel_count, 0.0);
        self.b.resize(pixel_count, 0.0);
    }

    fn resize_true_color(&mut self, pixel_count: usize) {
        self.resize(pixel_count);
        self.tmp.resize(pixel_count, 0.0);
        self.aux_red_sunz.resize(pixel_count, 0.0);
    }

    fn resize_day_night(&mut self, pixel_count: usize) {
        self.resize_true_color(pixel_count);
        self.night_r.resize(pixel_count, 0.0);
        self.night_g.resize(pixel_count, 0.0);
        self.night_b.resize(pixel_count, 0.0);
        self.night_aux.resize(pixel_count, 0.0);
    }
}

/// Evaluate a validated `CompositeRecipe` over one tile without angle/Rayleigh context.
pub fn evaluate_composite_tile(
    recipe: &CompositeRecipe,
    bands: &BandTileMap<'_>,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    evaluate_composite_tile_with_context(
        recipe,
        bands,
        CompositeContext::default(),
        format,
        scratch,
        out_bytes,
    )
}

/// Evaluate a validated `CompositeRecipe` over one tile with optional viewing angles,
/// Rayleigh scattering sources, 500 m ratio-sharpening control, and nighttime background.
pub fn evaluate_composite_tile_with_context(
    recipe: &CompositeRecipe,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    recipe.validate_format(format)?;
    let bpp = format.bytes_per_pixel();
    if out_bytes.len() % bpp != 0 {
        return Err(ComposatError::Resample(format!(
            "output byte slice length {} not divisible by bytes_per_pixel {bpp}",
            out_bytes.len()
        )));
    }
    let pixel_count = out_bytes.len() / bpp;

    match &recipe.kind {
        CompositeKind::RgbDiff {
            red,
            green,
            blue,
            enhancement,
        } => {
            scratch.resize(pixel_count);
            eval_channel_spec_with_context(red, bands, ctx, &mut scratch.r[..pixel_count])?;
            eval_channel_spec_with_context(green, bands, ctx, &mut scratch.g[..pixel_count])?;
            eval_channel_spec_with_context(blue, bands, ctx, &mut scratch.b[..pixel_count])?;
            encode_rgb_tile(
                &scratch.r[..pixel_count],
                &scratch.g[..pixel_count],
                &scratch.b[..pixel_count],
                enhancement,
                format,
                out_bytes,
            );
        }
        CompositeKind::SingleBand {
            channel,
            enhancement,
        } => {
            scratch.resize(pixel_count);
            eval_channel_spec_with_context(channel, bands, ctx, &mut scratch.r[..pixel_count])?;
            encode_scalar_tile(&scratch.r[..pixel_count], enhancement, format, out_bytes);
        }
        CompositeKind::TrueColor(spec) => {
            true_color::eval_true_color_planes(spec, bands, ctx, pixel_count, scratch)?;
            encode_rgb_tile(
                &scratch.r[..pixel_count],
                &scratch.g[..pixel_count],
                &scratch.b[..pixel_count],
                &spec.enhancement,
                format,
                out_bytes,
            );
        }
        CompositeKind::DayNight(spec) => {
            night::eval_day_night_tile(spec, bands, ctx, pixel_count, format, scratch, out_bytes)?;
        }
    }
    Ok(())
}

#[inline]
fn has_mod(mods: &[ModifierKind], target: ModifierKind) -> bool {
    mods.iter().any(|&m| m == target)
}

fn require_angles<'a>(ctx: CompositeContext<'a>, pixel_count: usize) -> Result<&'a TileAngles> {
    let angles = ctx.angles.ok_or_else(|| {
        ComposatError::Modifier(
            "modifiers and day/night composites require per-tile observation angles in CompositeContext"
                .to_string(),
        )
    })?;
    if angles.sun_zenith.len() != pixel_count
        || angles.sat_zenith.len() != pixel_count
        || angles.relative_azimuth.len() != pixel_count
    {
        return Err(ComposatError::Modifier(format!(
            "TileAngles length {} != tile pixel count {pixel_count}",
            angles.sun_zenith.len()
        )));
    }
    Ok(angles)
}

fn require_band_plane<'a>(bands: &BandTileMap<'a>, band: &BandKey, n: usize) -> Result<&'a [f32]> {
    let src = bands.get(band)?;
    if src.len() != n {
        return Err(ComposatError::Resample(format!(
            "band {band} tile length {} != output length {n}",
            src.len()
        )));
    }
    Ok(src)
}

pub mod background;
mod night;
mod sharpen;
mod true_color;

pub use background::NightBackground;

use std::borrow::Cow;

use crate::band::BandKey;
use crate::enhancer::{encode_rgb_tile, encode_scalar_tile, PixelFormat};
use crate::error::{ComposatError, Result};
use crate::geo::{AreaDefinition, TileAngles};
use crate::modifier::{nir_reflectance_slice, sunz_correct_pixel, sunz_reduce_in_place, RayleighBandSet, SunZenithConfig, SunZenithReducerConfig};
use crate::recipe::{ChannelExpr, ChannelSpec, CompositeKind, CompositeRecipe, ModifierKind};

/// Lightweight borrowed lookup of calibrated `f32` tile planes keyed by `BandKey`.
#[derive(Clone, Debug, Default)]
pub struct BandTileMap<'a> {
    entries: Vec<(Cow<'a, BandKey>, &'a [f32])>,
}

impl<'a> BandTileMap<'a> {
    pub fn new() -> Self { Self::default() }

    #[inline]
    pub fn insert(&mut self, band: BandKey, data: &'a [f32]) {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k.as_ref() == &band) {
            *existing = data;
        } else {
            self.entries.push((Cow::Owned(band), data));
        }
    }

    #[inline]
    pub(crate) fn insert_ref(&mut self, band: &'a BandKey, data: &'a [f32]) {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k.as_ref() == band) {
            *existing = data;
        } else {
            self.entries.push((Cow::Borrowed(band), data));
        }
    }

    #[inline]
    pub fn get(&self, band: &BandKey) -> Result<&'a [f32]> {
        self.entries
            .iter()
            .find(|(k, _)| k.as_ref() == band)
            .map(|(_, data)| *data)
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))
    }
}

/// Optional per-tile runtime context for angle-aware modifiers, sharpening, and night backgrounds.
#[derive(Copy, Clone, Debug)]
pub struct CompositeContext<'a> {
    pub tile_width: usize,
    pub tile_height: usize,
    pub angles: Option<&'a TileAngles>,
    pub rayleigh: Option<&'a RayleighBandSet>,
    pub enable_sharpen: bool,
    pub sharpen_ratio: usize,
    pub target_area: Option<&'a AreaDefinition>,
    pub tile_origin: (usize, usize),
    pub night_background: Option<&'a NightBackground>,
    pub nir_wavelength_um: f64,
    pub sun_earth_distance_au: f64,
    pub guide_wavelength_um: Option<f64>,
}

impl Default for CompositeContext<'_> {
    fn default() -> Self {
        Self {
            tile_width: 0, tile_height: 0, angles: None, rayleigh: None, enable_sharpen: false,
            sharpen_ratio: 2, target_area: None, tile_origin: (0, 0), night_background: None,
            nir_wavelength_um: 3.885, sun_earth_distance_au: 1.0, guide_wavelength_um: None,
        }
    }
}

/// Evaluate a parsed `ChannelExpr` across one tile into `out`.
pub fn eval_channel_expr(expr: &ChannelExpr, bands: &BandTileMap<'_>, out: &mut [f32]) -> Result<()> {
    let n = out.len();
    match expr {
        ChannelExpr::Band(b) => out.copy_from_slice(require_band_plane(bands, b, n)?),
        ChannelExpr::Difference(a, b) => {
            let (sa, sb) = (require_band_plane(bands, a, n)?, require_band_plane(bands, b, n)?);
            for i in 0..n { out[i] = sa[i] - sb[i]; }
        }
        ChannelExpr::Linear(terms) => {
            out.fill(0.0);
            for (w, b) in terms {
                let src = require_band_plane(bands, b, n)?;
                for i in 0..n { out[i] += *w * src[i]; }
            }
        }
        ChannelExpr::NirReflectance { .. } => {
            return Err(ComposatError::Modifier("nir_reflectance channel expression requires CompositeContext angles".to_string()));
        }
    }
    Ok(())
}

fn eval_channel_spec_with_context(ch: &ChannelSpec, bands: &BandTileMap<'_>, ctx: CompositeContext<'_>, out: &mut [f32]) -> Result<()> {
    let n = out.len();
    match &ch.expr {
        ChannelExpr::NirReflectance { nir_band, thermal_band, co2_band, config } => {
            let angles = require_angles(ctx, n)?;
            let (tb_nir, tb_th) = (require_band_plane(bands, nir_band, n)?, require_band_plane(bands, thermal_band, n)?);
            let tb_co2 = match co2_band { Some(b) => Some(require_band_plane(bands, b, n)?), None => None };
            nir_reflectance_slice(tb_nir, tb_th, tb_co2, &angles.sun_zenith[..n], ctx.nir_wavelength_um, ctx.sun_earth_distance_au, *config, out);
        }
        other => eval_channel_expr(other, bands, out)?,
    }
    if !ch.modifiers.is_empty() {
        let angles = require_angles(ctx, n)?;
        let (sunz_cfg, red_cfg) = (SunZenithConfig::default(), SunZenithReducerConfig::default());
        for &m in &ch.modifiers {
            match m {
                ModifierKind::SunzCorrected => for i in 0..n { out[i] = sunz_correct_pixel(out[i], angles.sun_zenith[i], sunz_cfg); },
                ModifierKind::SunzReduced => sunz_reduce_in_place(out, &angles.sun_zenith[..n], red_cfg),
                ModifierKind::RayleighCorrected => return Err(ComposatError::Modifier("rayleigh_corrected is only supported inside true_color / day_night recipes".to_string())),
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
    pub fn new() -> Self { Self::default() }

    pub fn resize(&mut self, n: usize) { self.r.resize(n, 0.0); self.g.resize(n, 0.0); self.b.resize(n, 0.0); }

    fn resize_true_color(&mut self, n: usize) { self.resize(n); self.tmp.resize(n, 0.0); self.aux_red_sunz.resize(n, 0.0); }

    fn resize_day_night(&mut self, n: usize) {
        self.resize_true_color(n);
        self.night_r.resize(n, 0.0); self.night_g.resize(n, 0.0); self.night_b.resize(n, 0.0); self.night_aux.resize(n, 0.0);
    }
}

/// Evaluate a validated `CompositeRecipe` over one tile without angle/Rayleigh context.
pub fn evaluate_composite_tile(recipe: &CompositeRecipe, bands: &BandTileMap<'_>, format: PixelFormat, scratch: &mut CompositeScratch, out_bytes: &mut [u8]) -> Result<()> {
    evaluate_composite_tile_with_context(recipe, bands, CompositeContext::default(), format, scratch, out_bytes)
}

/// Evaluate a validated `CompositeRecipe` over one tile with optional viewing angles and context.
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
        return Err(ComposatError::Resample(format!("output byte slice length {} not divisible by bytes_per_pixel {bpp}", out_bytes.len())));
    }
    let n = out_bytes.len() / bpp;
    match &recipe.kind {
        CompositeKind::RgbDiff { red, green, blue, enhancement } => {
            scratch.resize(n);
            eval_channel_spec_with_context(red, bands, ctx, &mut scratch.r[..n])?;
            eval_channel_spec_with_context(green, bands, ctx, &mut scratch.g[..n])?;
            eval_channel_spec_with_context(blue, bands, ctx, &mut scratch.b[..n])?;
            encode_rgb_tile(&scratch.r[..n], &scratch.g[..n], &scratch.b[..n], enhancement, format, out_bytes);
        }
        CompositeKind::SingleBand { channel, enhancement } => {
            scratch.resize(n);
            eval_channel_spec_with_context(channel, bands, ctx, &mut scratch.r[..n])?;
            encode_scalar_tile(&scratch.r[..n], enhancement, format, out_bytes);
        }
        CompositeKind::TrueColor(spec) => {
            true_color::eval_true_color_planes(spec, bands, ctx, n, scratch)?;
            encode_rgb_tile(&scratch.r[..n], &scratch.g[..n], &scratch.b[..n], &spec.enhancement, format, out_bytes);
        }
        CompositeKind::DayNight(spec) => night::eval_day_night_tile(spec, bands, ctx, n, format, scratch, out_bytes)?,
    }
    Ok(())
}

#[inline]
fn has_mod(mods: &[ModifierKind], target: ModifierKind) -> bool { mods.iter().any(|&m| m == target) }

fn require_angles<'a>(ctx: CompositeContext<'a>, n: usize) -> Result<&'a TileAngles> {
    let angles = ctx.angles.ok_or_else(|| ComposatError::Modifier("modifiers and day/night composites require per-tile observation angles in CompositeContext".to_string()))?;
    if angles.sun_zenith.len() != n || angles.sat_zenith.len() != n || angles.relative_azimuth.len() != n {
        return Err(ComposatError::Modifier(format!("TileAngles length {} != tile pixel count {n}", angles.sun_zenith.len())));
    }
    Ok(angles)
}

fn require_band_plane<'a>(bands: &BandTileMap<'a>, band: &BandKey, n: usize) -> Result<&'a [f32]> {
    let src = bands.get(band)?;
    if src.len() != n {
        return Err(ComposatError::Resample(format!("band {band} tile length {} != output length {n}", src.len())));
    }
    Ok(src)
}

use super::true_color::eval_true_color_planes;
use super::{eval_channel_expr, require_angles, require_band_plane, BandTileMap, CompositeContext, CompositeScratch};
use crate::enhancer::{apply_enhancement_in_place, encode_unit_rgb_tile, PixelFormat};
use crate::error::{ComposatError, Result};
use crate::geo::TileAngles;
use crate::recipe::{DayNightSpec, GeoColorNightSpec, NightIrAlphaSpec, NightLayerSpec};

macro_rules! ensure_recipe {
    ($cond:expr, $($arg:tt)*) => {
        if !($cond) { return Err(ComposatError::Recipe(format!($($arg)*))); }
    };
}

const BG_COARSE_STEP: usize = 16;

struct BgLonLatGrid {
    tw: usize,
    th: usize,
    xs: Vec<usize>,
    ys: Vec<usize>,
    nodes: Vec<Option<(f64, f64)>>,
}

impl BgLonLatGrid {
    fn build(ctx: CompositeContext<'_>) -> Option<Self> {
        let _bg = ctx.night_background?;
        let area = ctx.target_area?;
        let (tw, th) = (ctx.tile_width, ctx.tile_height);
        if tw < 4 || th < 4 {
            return None;
        }
        let build_axis = |dim: usize| {
            let mut v = Vec::with_capacity((dim + BG_COARSE_STEP - 1) / BG_COARSE_STEP + 1);
            let mut p = 0usize;
            while p < dim - 1 {
                v.push(p);
                p += BG_COARSE_STEP;
            }
            v.push(dim - 1);
            v
        };
        let xs = build_axis(tw);
        let ys = build_axis(th);
        let mut nodes = Vec::with_capacity(xs.len() * ys.len());
        for &ly in &ys {
            let py = (ctx.tile_origin.1 + ly) as f64;
            for &lx in &xs {
                let px = (ctx.tile_origin.0 + lx) as f64;
                nodes.push(area.pixel_to_lonlat(px, py).filter(|(lo, la)| lo.is_finite() && la.is_finite()));
            }
        }
        Some(Self { tw, th, xs, ys, nodes })
    }

    #[inline]
    fn sample_rgb(&self, ctx: CompositeContext<'_>, idx: usize, fallback: [f32; 3]) -> [f32; 3] {
        let (Some(bg), Some(area)) = (ctx.night_background, ctx.target_area) else {
            return fallback;
        };
        let (lx, ly) = (idx % self.tw, idx / self.tw);
        debug_assert!(ly < self.th);
        let cx = self.xs.partition_point(|&v| v <= lx).saturating_sub(1).min(self.xs.len() - 2);
        let cy = self.ys.partition_point(|&v| v <= ly).saturating_sub(1).min(self.ys.len() - 2);
        let nx = self.xs.len();
        if let (Some(p00), Some(p10), Some(p01), Some(p11)) = (
            self.nodes[cy * nx + cx],
            self.nodes[cy * nx + cx + 1],
            self.nodes[(cy + 1) * nx + cx],
            self.nodes[(cy + 1) * nx + cx + 1],
        ) {
            let lons = [p00.0, p10.0, p01.0, p11.0];
            let no_wrap = (lons[0] - lons[1]).abs() < 90.0
                && (lons[0] - lons[2]).abs() < 90.0
                && (lons[0] - lons[3]).abs() < 90.0
                && (lons[1] - lons[2]).abs() < 90.0
                && (lons[1] - lons[3]).abs() < 90.0
                && (lons[2] - lons[3]).abs() < 90.0;
            if no_wrap {
                let ux = (lx - self.xs[cx]) as f64 / (self.xs[cx + 1] - self.xs[cx]) as f64;
                let uy = (ly - self.ys[cy]) as f64 / (self.ys[cy + 1] - self.ys[cy]) as f64;
                let (w00, w10, w01, w11) = ((1.0 - ux) * (1.0 - uy), ux * (1.0 - uy), (1.0 - ux) * uy, ux * uy);
                let lon = w00 * p00.0 + w10 * p10.0 + w01 * p01.0 + w11 * p11.0;
                let lat = w00 * p00.1 + w10 * p10.1 + w01 * p01.1 + w11 * p11.1;
                return bg.sample_lonlat(lon, lat);
            }
        }
        let (px, py) = ((ctx.tile_origin.0 + lx) as f64, (ctx.tile_origin.1 + ly) as f64);
        area.pixel_to_lonlat(px, py)
            .map_or(fallback, |(lon, lat)| bg.sample_lonlat(lon, lat))
    }
}

#[inline]
fn sample_background_rgb(ctx: CompositeContext<'_>, grid: Option<&BgLonLatGrid>, idx: usize, fallback: [f32; 3]) -> [f32; 3] {
    if let Some(g) = grid {
        return g.sample_rgb(ctx, idx, fallback);
    }
    if let (Some(bg), Some(area)) = (ctx.night_background, ctx.target_area) {
        if ctx.tile_width > 0 {
            let (px, py) = ((ctx.tile_origin.0 + idx % ctx.tile_width) as f64, (ctx.tile_origin.1 + idx / ctx.tile_width) as f64);
            if let Some((lon, lat)) = area.pixel_to_lonlat(px, py) {
                return bg.sample_lonlat(lon, lat);
            }
        }
    }
    fallback
}

fn eval_night_ir_alpha(spec: &NightIrAlphaSpec, bands: &BandTileMap<'_>, ctx: CompositeContext<'_>, n: usize, scratch: &mut CompositeScratch) -> Result<()> {
    ensure_recipe!(spec.background_rgb.iter().all(|c| c.is_finite()), "night_ir_alpha background_rgb must be finite (got {:?})", spec.background_rgb);
    eval_channel_expr(&spec.red.expr, bands, &mut scratch.night_r[..n])?;
    eval_channel_expr(&spec.green.expr, bands, &mut scratch.night_g[..n])?;
    eval_channel_expr(&spec.blue.expr, bands, &mut scratch.night_b[..n])?;
    eval_channel_expr(&spec.alpha.expr, bands, &mut scratch.night_aux[..n])?;
    let bg_grid = BgLonLatGrid::build(ctx);
    for i in 0..n {
        let (rv, gv, bv, av) = (
            spec.red.stretch.apply_pixel(scratch.night_r[i]),
            spec.green.stretch.apply_pixel(scratch.night_g[i]),
            spec.blue.stretch.apply_pixel(scratch.night_b[i]),
            spec.alpha.stretch.apply_pixel(scratch.night_aux[i]),
        );
        if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() || !av.is_finite() {
            scratch.night_r[i] = f32::NAN;
            scratch.night_g[i] = f32::NAN;
            scratch.night_b[i] = f32::NAN;
            continue;
        }
        let (bg, oma) = (sample_background_rgb(ctx, bg_grid.as_ref(), i, spec.background_rgb), 1.0 - av);
        scratch.night_r[i] = rv * av + bg[0] * oma;
        scratch.night_g[i] = gv * av + bg[1] * oma;
        scratch.night_b[i] = bv * av + bg[2] * oma;
    }
    Ok(())
}

fn eval_geo_color_night(spec: &GeoColorNightSpec, bands: &BandTileMap<'_>, angles: &TileAngles, ctx: CompositeContext<'_>, n: usize, scratch: &mut CompositeScratch) -> Result<()> {
    if angles.latitude.len() != n {
        return Err(ComposatError::Modifier(format!("TileAngles latitude length {} != tile pixel count {n}", angles.latitude.len())));
    }
    eval_channel_expr(&spec.low_btd, bands, &mut scratch.night_aux[..n])?;
    let win = require_band_plane(bands, &spec.window_band, n)?;

    let low_inv_span = 1.0 / (spec.low_range[1] - spec.low_range[0]);
    let (lat_lo, lat_span) = (spec.high_lat_limits[0], spec.high_lat_limits[1] - spec.high_lat_limits[0]);
    let lat_inv_span = 1.0 / lat_span;
    let (bt_min_lo, bt_min_hi) = (spec.high_bt_min_limits[0], spec.high_bt_min_limits[1]);
    let bt_min_span = bt_min_hi - bt_min_lo;
    let min_high_bt_denom = spec.high_bt_max - bt_min_lo.max(bt_min_hi);
    let high_stretch_span = spec.high_stretch_max - spec.high_stretch_min;
    let high_stretch_inv_span = 1.0 / high_stretch_span;

    ensure_recipe!(spec.low_range[0].is_finite() && spec.low_range[1].is_finite() && spec.low_range[1] > spec.low_range[0] && low_inv_span.is_finite(), "geo_color_night low_range requires finite low_range[1] > low_range[0] (got {:?})", spec.low_range);
    ensure_recipe!(spec.low_gamma.is_finite() && spec.low_gamma > 0.0, "geo_color_night low_gamma must be finite and > 0 (got {})", spec.low_gamma);
    ensure_recipe!(spec.low_min_bt_k.is_finite(), "geo_color_night low_min_bt_k must be finite (got {})", spec.low_min_bt_k);
    ensure_recipe!(spec.low_color_rgb.iter().all(|c| c.is_finite()), "geo_color_night low_color_rgb must be finite (got {:?})", spec.low_color_rgb);
    ensure_recipe!(spec.background_rgb.iter().all(|c| c.is_finite()), "geo_color_night background_rgb must be finite (got {:?})", spec.background_rgb);
    ensure_recipe!(lat_lo.is_finite() && spec.high_lat_limits[1].is_finite() && lat_span > 0.0 && lat_inv_span.is_finite(), "geo_color_night high_lat_limits requires finite high_lat_limits[1] > high_lat_limits[0] (got {:?})", spec.high_lat_limits);
    ensure_recipe!(bt_min_lo.is_finite() && bt_min_hi.is_finite() && bt_min_span.is_finite() && spec.high_bt_max.is_finite() && spec.high_bt_max > bt_min_lo && spec.high_bt_max > bt_min_hi && min_high_bt_denom.is_finite() && (1.0 / min_high_bt_denom).is_finite(), "geo_color_night high_bt_max ({}) must be finite and exceed both high_bt_min_limits ({:?})", spec.high_bt_max, spec.high_bt_min_limits);
    ensure_recipe!(spec.high_gamma.is_finite() && spec.high_gamma > 0.0, "geo_color_night high_gamma must be finite and > 0 (got {})", spec.high_gamma);
    ensure_recipe!(spec.high_stretch_min.is_finite() && spec.high_stretch_max.is_finite() && high_stretch_span != 0.0 && high_stretch_inv_span.is_finite(), "geo_color_night high_stretch_min/max must be finite and distinct (got {}, {})", spec.high_stretch_min, spec.high_stretch_max);

    let (use_low_gamma, use_high_gamma) = ((spec.low_gamma - 1.0).abs() > 1e-6, (spec.high_gamma - 1.0).abs() > 1e-6);
    let bg_grid = BgLonLatGrid::build(ctx);
    for i in 0..n {
        let (btd, bt_win, lat) = (scratch.night_aux[i], win[i], angles.latitude[i]);
        if !btd.is_finite() || !bt_win.is_finite() || !lat.is_finite() {
            scratch.night_r[i] = f32::NAN;
            scratch.night_g[i] = f32::NAN;
            scratch.night_b[i] = f32::NAN;
            continue;
        }
        let bg = sample_background_rgb(ctx, bg_grid.as_ref(), i, spec.background_rgb);
        let mut a_low = if bt_win < spec.low_min_bt_k { 0.0 } else { ((btd - spec.low_range[0]) * low_inv_span).clamp(0.0, 1.0) };
        if use_low_gamma && a_low > 0.0 { a_low = a_low.powf(spec.low_gamma); }
        let om_low = 1.0 - a_low;
        let (mid_r, mid_g, mid_b) = (
            spec.low_color_rgb[0] * a_low + bg[0] * om_low,
            spec.low_color_rgb[1] * a_low + bg[1] * om_low,
            spec.low_color_rgb[2] * a_low + bg[2] * om_low,
        );
        let t_min = bt_min_lo + ((lat.abs() - lat_lo) * lat_inv_span).clamp(0.0, 1.0) * bt_min_span;
        let high_bt_denom = spec.high_bt_max - t_min;
        let mut a_high = if high_bt_denom > 0.0 && high_bt_denom.is_finite() { ((spec.high_bt_max - bt_win) / high_bt_denom).clamp(0.0, 1.0) } else { 0.0 };
        if use_high_gamma && a_high > 0.0 { a_high = a_high.powf(spec.high_gamma); }
        let (lum, om_high) = (((bt_win - spec.high_stretch_min) * high_stretch_inv_span).clamp(0.0, 1.0), 1.0 - a_high);
        scratch.night_r[i] = lum * a_high + mid_r * om_high;
        scratch.night_g[i] = lum * a_high + mid_g * om_high;
        scratch.night_b[i] = lum * a_high + mid_b * om_high;
    }
    Ok(())
}

pub(super) fn eval_day_night_tile(
    spec: &DayNightSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    n: usize,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    ensure_recipe!(
        spec.lim_low_deg.is_finite() && spec.lim_high_deg.is_finite()
            && (0.0..=180.0).contains(&spec.lim_low_deg) && (0.0..=180.0).contains(&spec.lim_high_deg)
            && spec.lim_low_deg < spec.lim_high_deg,
        "day_night requires 0 <= lim_low_deg < lim_high_deg <= 180 (got {}, {})", spec.lim_low_deg, spec.lim_high_deg
    );
    let cos_high = spec.lim_high_deg.to_radians().cos();
    let cos_span = spec.lim_low_deg.to_radians().cos() - cos_high;
    let inv_span = 1.0 / cos_span;
    ensure_recipe!(cos_span.is_finite() && cos_span > 0.0 && inv_span.is_finite(), "day_night lim_low_deg/lim_high_deg cosine span must be finite and > 0 (got {}, {})", spec.lim_low_deg, spec.lim_high_deg);

    let angles = require_angles(ctx, n)?;
    scratch.resize_day_night(n);
    eval_true_color_planes(&spec.day, bands, ctx, n, scratch)?;
    apply_enhancement_in_place(&mut scratch.r[..n], &mut scratch.g[..n], &mut scratch.b[..n], &spec.day.enhancement);
    match &spec.night {
        NightLayerSpec::NightIrAlpha(layer) => eval_night_ir_alpha(layer, bands, ctx, n, scratch)?,
        NightLayerSpec::GeoColorNight(layer) => eval_geo_color_night(layer, bands, angles, ctx, n, scratch)?,
    }
    for i in 0..n {
        let sunz = angles.sun_zenith[i];
        let (dr, dg, db) = (scratch.r[i], scratch.g[i], scratch.b[i]);
        let (nr, ng, nb) = (scratch.night_r[i], scratch.night_g[i], scratch.night_b[i]);
        let w = if sunz.is_finite() { ((sunz.to_radians().cos() - cos_high) * inv_span).clamp(0.0, 1.0) } else { f32::NAN };
        let (day_ok, night_ok) = (dr.is_finite() && dg.is_finite() && db.is_finite(), nr.is_finite() && ng.is_finite() && nb.is_finite());
        if !w.is_finite() || (!day_ok && !night_ok) || (w >= 1.0 && !day_ok) || (w <= 0.0 && !night_ok) {
            scratch.r[i] = f32::NAN;
            scratch.g[i] = f32::NAN;
            scratch.b[i] = f32::NAN;
        } else if day_ok && night_ok {
            let omw = 1.0 - w;
            scratch.r[i] = dr * w + nr * omw;
            scratch.g[i] = dg * w + ng * omw;
            scratch.b[i] = db * w + nb * omw;
        } else if night_ok {
            scratch.r[i] = nr;
            scratch.g[i] = ng;
            scratch.b[i] = nb;
        }
    }
    encode_unit_rgb_tile(&scratch.r[..n], &scratch.g[..n], &scratch.b[..n], format, out_bytes);
    Ok(())
}

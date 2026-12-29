use super::true_color::eval_true_color_planes;
use super::{
    eval_channel_expr, require_angles, require_band_plane, BandTileMap, CompositeContext,
    CompositeScratch,
};
use crate::enhancer::{apply_enhancement_in_place, encode_unit_rgb_tile, PixelFormat};
use crate::error::{ComposatError, Result};
use crate::geo::TileAngles;
use crate::recipe::{DayNightSpec, GeoColorNightSpec, NightIrAlphaSpec, NightLayerSpec};

#[inline]
fn sample_background_rgb(
    ctx: CompositeContext<'_>,
    idx: usize,
    fallback: [f32; 3],
) -> [f32; 3] {
    if let (Some(bg), Some(area)) = (ctx.night_background, ctx.target_area) {
        if ctx.tile_width > 0 {
            let lx = idx % ctx.tile_width;
            let ly = idx / ctx.tile_width;
            let px = (ctx.tile_origin.0 + lx) as f64;
            let py = (ctx.tile_origin.1 + ly) as f64;
            if let Some((lon, lat)) = area.pixel_to_lonlat(px, py) {
                return bg.sample_lonlat(lon, lat);
            }
        }
    }
    fallback
}

fn eval_night_ir_alpha(
    spec: &NightIrAlphaSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    eval_channel_expr(&spec.red.expr, bands, &mut scratch.night_r[..pixel_count])?;
    eval_channel_expr(&spec.green.expr, bands, &mut scratch.night_g[..pixel_count])?;
    eval_channel_expr(&spec.blue.expr, bands, &mut scratch.night_b[..pixel_count])?;
    eval_channel_expr(&spec.alpha.expr, bands, &mut scratch.night_aux[..pixel_count])?;

    for i in 0..pixel_count {
        let rv = spec.red.stretch.apply_pixel(scratch.night_r[i]);
        let gv = spec.green.stretch.apply_pixel(scratch.night_g[i]);
        let bv = spec.blue.stretch.apply_pixel(scratch.night_b[i]);
        let av = spec.alpha.stretch.apply_pixel(scratch.night_aux[i]);
        if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() || !av.is_finite() {
            scratch.night_r[i] = f32::NAN;
            scratch.night_g[i] = f32::NAN;
            scratch.night_b[i] = f32::NAN;
            continue;
        }
        let bg = sample_background_rgb(ctx, i, spec.background_rgb);
        let one_minus_a = 1.0 - av;
        scratch.night_r[i] = rv * av + bg[0] * one_minus_a;
        scratch.night_g[i] = gv * av + bg[1] * one_minus_a;
        scratch.night_b[i] = bv * av + bg[2] * one_minus_a;
    }
    Ok(())
}

fn eval_geo_color_night(
    spec: &GeoColorNightSpec,
    bands: &BandTileMap<'_>,
    angles: &TileAngles,
    ctx: CompositeContext<'_>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    if angles.latitude.len() != pixel_count {
        return Err(ComposatError::Modifier(format!(
            "TileAngles latitude length {} != tile pixel count {pixel_count}",
            angles.latitude.len()
        )));
    }
    eval_channel_expr(&spec.low_btd, bands, &mut scratch.night_aux[..pixel_count])?;
    let win = require_band_plane(bands, &spec.window_band, pixel_count)?;

    let low_inv_span = 1.0 / (spec.low_range[1] - spec.low_range[0]);
    let use_low_gamma = (spec.low_gamma - 1.0).abs() > 1e-6;
    let use_high_gamma = (spec.high_gamma - 1.0).abs() > 1e-6;
    let lat_lo = spec.high_lat_limits[0];
    let lat_inv_span = 1.0 / (spec.high_lat_limits[1] - lat_lo);
    let bt_min_lo = spec.high_bt_min_limits[0];
    let bt_min_span = spec.high_bt_min_limits[1] - bt_min_lo;
    let high_stretch_inv_span = 1.0 / (spec.high_stretch_max - spec.high_stretch_min);

    for i in 0..pixel_count {
        let btd = scratch.night_aux[i];
        let bt_win = win[i];
        let lat = angles.latitude[i];
        if !btd.is_finite() || !bt_win.is_finite() || !lat.is_finite() {
            scratch.night_r[i] = f32::NAN;
            scratch.night_g[i] = f32::NAN;
            scratch.night_b[i] = f32::NAN;
            continue;
        }

        let bg = sample_background_rgb(ctx, i, spec.background_rgb);

        // Low-level cloud layer (suppressed over very cold tops where 3.9 um is noisy).
        let mut a_low = if bt_win < spec.low_min_bt_k {
            0.0
        } else {
            ((btd - spec.low_range[0]) * low_inv_span).clamp(0.0, 1.0)
        };
        if use_low_gamma && a_low > 0.0 {
            a_low = a_low.powf(spec.low_gamma);
        }
        let om_low = 1.0 - a_low;
        let mid_r = spec.low_color_rgb[0] * a_low + bg[0] * om_low;
        let mid_g = spec.low_color_rgb[1] * a_low + bg[1] * om_low;
        let mid_b = spec.low_color_rgb[2] * a_low + bg[2] * om_low;

        // Latitude-dependent high-level cloud layer.
        let t_lat = ((lat.abs() - lat_lo) * lat_inv_span).clamp(0.0, 1.0);
        let t_min = bt_min_lo + t_lat * bt_min_span;
        let mut a_high = ((spec.high_bt_max - bt_win) / (spec.high_bt_max - t_min)).clamp(0.0, 1.0);
        if use_high_gamma && a_high > 0.0 {
            a_high = a_high.powf(spec.high_gamma);
        }
        let lum = ((bt_win - spec.high_stretch_min) * high_stretch_inv_span).clamp(0.0, 1.0);
        let om_high = 1.0 - a_high;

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
    pixel_count: usize,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    let angles = require_angles(ctx, pixel_count)?;
    scratch.resize_day_night(pixel_count);

    // 1. Evaluate daytime true-color planes and enhance into normalized [0, 1].
    eval_true_color_planes(&spec.day, bands, ctx, pixel_count, scratch)?;
    apply_enhancement_in_place(
        &mut scratch.r[..pixel_count],
        &mut scratch.g[..pixel_count],
        &mut scratch.b[..pixel_count],
        &spec.day.enhancement,
    );

    // 2. Evaluate nighttime RGB layer into normalized [0, 1].
    match &spec.night {
        NightLayerSpec::NightIrAlpha(n) => {
            eval_night_ir_alpha(n, bands, ctx, pixel_count, scratch)?;
        }
        NightLayerSpec::GeoColorNight(n) => {
            eval_geo_color_night(n, bands, angles, ctx, pixel_count, scratch)?;
        }
    }

    // 3. Blend day and night layers via cosine solar zenith angle weight.
    let cos_low = spec.lim_low_deg.to_radians().cos();
    let cos_high = spec.lim_high_deg.to_radians().cos();
    let inv_span = 1.0 / (cos_low - cos_high);

    for i in 0..pixel_count {
        let sunz = angles.sun_zenith[i];
        if !sunz.is_finite() {
            scratch.r[i] = f32::NAN;
            scratch.g[i] = f32::NAN;
            scratch.b[i] = f32::NAN;
            continue;
        }
        let w = ((sunz.to_radians().cos() - cos_high) * inv_span).clamp(0.0, 1.0);
        let dr = scratch.r[i];
        let dg = scratch.g[i];
        let db = scratch.b[i];
        let nr = scratch.night_r[i];
        let ng = scratch.night_g[i];
        let nb = scratch.night_b[i];

        let day_ok = dr.is_finite() && dg.is_finite() && db.is_finite();
        let night_ok = nr.is_finite() && ng.is_finite() && nb.is_finite();

        if (!day_ok && !night_ok) || (w >= 1.0 && !day_ok) || (w <= 0.0 && !night_ok) {
            scratch.r[i] = f32::NAN;
            scratch.g[i] = f32::NAN;
            scratch.b[i] = f32::NAN;
            continue;
        }

        if day_ok && night_ok {
            let omw = 1.0 - w;
            scratch.r[i] = dr * w + nr * omw;
            scratch.g[i] = dg * w + ng * omw;
            scratch.b[i] = db * w + nb * omw;
        } else if day_ok {
            scratch.r[i] = dr;
            scratch.g[i] = dg;
            scratch.b[i] = db;
        } else {
            scratch.r[i] = nr;
            scratch.g[i] = ng;
            scratch.b[i] = nb;
        }
    }

    encode_unit_rgb_tile(
        &scratch.r[..pixel_count],
        &scratch.g[..pixel_count],
        &scratch.b[..pixel_count],
        format,
        out_bytes,
    );
    Ok(())
}

use std::str::FromStr;
use std::sync::Arc;

use crate::band::{BandKey, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::{Result, ComposatError};
use crate::geo::area::AreaDefinition;
use crate::reader::BandSource;
use crate::store::BandStore;

/// Axis-aligned pixel rectangle within a source or destination raster grid.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TileRect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl TileRect {
    #[inline]
    pub const fn new(x: usize, y: usize, width: usize, height: usize) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub const fn end_x(self) -> usize {
        self.x + self.width
    }

    #[inline]
    pub const fn end_y(self) -> usize {
        self.y + self.height
    }

    #[inline]
    pub const fn pixel_count(self) -> usize {
        self.width * self.height
    }
}

/// Interpolation kernel for resampling.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResampleMethod {
    Nearest,
    #[default]
    Bilinear,
}

impl FromStr for ResampleMethod {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "nearest" => Ok(Self::Nearest),
            "bilinear" => Ok(Self::Bilinear),
            other => Err(format!(
                "unsupported resample method '{other}' (expected nearest or bilinear)"
            )),
        }
    }
}

/// Execution strategy selected for mapping a source grid to a target grid.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ResampleStrategy {
    /// Identical native GEOS grids (zero interpolation overhead).
    NativeDirect,
    /// Native GEOS integer-ratio upsample (e.g., 1 km/2 km -> 0.5 km).
    NativeUpsample { ratio: usize },
    /// Native GEOS integer-ratio downsample (e.g., 0.5 km -> 1 km/2 km).
    NativeDownsample { ratio: usize },
    /// General cross-projection or cropped inverse resampling.
    InverseProjection,
}

/// Detect the fastest exact resampling path between `src_area` and `dst_area`.
pub fn detect_strategy(src_area: &AreaDefinition, dst_area: &AreaDefinition) -> ResampleStrategy {
    let (Some(sg), Some(dg)) = (
        src_area.projection().as_geos(),
        dst_area.projection().as_geos(),
    ) else {
        return ResampleStrategy::InverseProjection;
    };

    if !sg.is_compatible_nominal(dg) {
        return ResampleStrategy::InverseProjection;
    }

    let se = src_area.extent();
    let de = dst_area.extent();
    let tol = 0.05 * dst_area.pixel_size_x().min(dst_area.pixel_size_y());
    let extents_match = (se[0] - de[0]).abs() <= tol
        && (se[1] - de[1]).abs() <= tol
        && (se[2] - de[2]).abs() <= tol
        && (se[3] - de[3]).abs() <= tol;
    if !extents_match {
        return ResampleStrategy::InverseProjection;
    }

    let sw = src_area.width();
    let sh = src_area.height();
    let dw = dst_area.width();
    let dh = dst_area.height();

    if sw == dw && sh == dh {
        ResampleStrategy::NativeDirect
    } else if dw % sw == 0 && dh % sh == 0 && (dw / sw) == (dh / sh) {
        ResampleStrategy::NativeUpsample { ratio: dw / sw }
    } else if sw % dw == 0 && sh % dh == 0 && (sw / dw) == (sh / dh) {
        ResampleStrategy::NativeDownsample { ratio: sw / dw }
    } else {
        ResampleStrategy::InverseProjection
    }
}

/// Reusable inverse-projection coordinate lookup table for a destination tile.
///
/// Multiple bands sharing the same source `AreaDefinition` (e.g., B01/B02/B04 at 1 km or
/// B05..B16 at 2 km) reuse a single `TileCoordMap`, avoiding redundant projection math.
#[derive(Clone, Debug)]
pub struct TileCoordMap {
    tile: TileRect,
    src_bounds: Option<TileRect>,
    local_cols: Vec<f32>,
    local_lines: Vec<f32>,
}

impl TileCoordMap {
    /// Compute the inverse coordinate mapping from `dst_area[tile]` into `src_area`.
    pub fn compute(
        src_area: &AreaDefinition,
        dst_area: &AreaDefinition,
        tile: TileRect,
        method: ResampleMethod,
    ) -> Result<Self> {
        validate_tile_in_area(tile, dst_area)?;

        let n = tile.pixel_count();
        if n == 0 {
            return Ok(Self {
                tile,
                src_bounds: None,
                local_cols: Vec::new(),
                local_lines: Vec::new(),
            });
        }

        let src_w = src_area.width();
        let src_h = src_area.height();
        let max_c = (src_w - 1) as f64;
        let max_l = (src_h - 1) as f64;
        let edge_max_c = (src_w as f64) - 0.5;
        let edge_max_l = (src_h as f64) - 0.5;

        let mut abs_cols = vec![f64::NAN; n];
        let mut abs_lines = vec![f64::NAN; n];
        let mut min_sx = usize::MAX;
        let mut min_sy = usize::MAX;
        let mut max_sx = 0usize;
        let mut max_sy = 0usize;
        let mut any_valid = false;

        for ly in 0..tile.height {
            let py = (tile.y + ly) as f64;
            let row_off = ly * tile.width;
            for lx in 0..tile.width {
                let px = (tile.x + lx) as f64;
                let Some((lon, lat)) = dst_area.pixel_to_lonlat(px, py) else {
                    continue;
                };
                let Some((sc, sl)) = src_area.lonlat_to_pixel(lon, lat) else {
                    continue;
                };
                if !sc.is_finite()
                    || !sl.is_finite()
                    || sc < -0.5
                    || sc > edge_max_c
                    || sl < -0.5
                    || sl > edge_max_l
                {
                    continue;
                }

                let cc = sc.clamp(0.0, max_c);
                let cl = sl.clamp(0.0, max_l);
                let idx = row_off + lx;
                abs_cols[idx] = cc;
                abs_lines[idx] = cl;

                let (ix0, iy0, ix1, iy1) = match method {
                    ResampleMethod::Nearest => {
                        let ix = cc.round() as usize;
                        let iy = cl.round() as usize;
                        (ix, iy, ix, iy)
                    }
                    ResampleMethod::Bilinear => {
                        let ix0 = cc.floor() as usize;
                        let iy0 = cl.floor() as usize;
                        let ix1 = (ix0 + 1).min(src_w - 1);
                        let iy1 = (iy0 + 1).min(src_h - 1);
                        (ix0, iy0, ix1, iy1)
                    }
                };
                min_sx = min_sx.min(ix0);
                min_sy = min_sy.min(iy0);
                max_sx = max_sx.max(ix1);
                max_sy = max_sy.max(iy1);
                any_valid = true;
            }
        }

        if !any_valid {
            return Ok(Self {
                tile,
                src_bounds: None,
                local_cols: vec![f32::NAN; n],
                local_lines: vec![f32::NAN; n],
            });
        }

        let bounds = TileRect::new(min_sx, min_sy, max_sx - min_sx + 1, max_sy - min_sy + 1);
        let ox = bounds.x as f64;
        let oy = bounds.y as f64;
        let mut local_cols = vec![f32::NAN; n];
        let mut local_lines = vec![f32::NAN; n];
        for i in 0..n {
            let c = abs_cols[i];
            if !c.is_nan() {
                local_cols[i] = (c - ox) as f32;
                local_lines[i] = (abs_lines[i] - oy) as f32;
            }
        }

        Ok(Self {
            tile,
            src_bounds: Some(bounds),
            local_cols,
            local_lines,
        })
    }

    #[inline]
    pub fn tile(&self) -> TileRect {
        self.tile
    }

    #[inline]
    pub fn src_bounds(&self) -> Option<TileRect> {
        self.src_bounds
    }
}

/// Reusable worker scratch buffer to eliminate per-tile heap allocations.
#[derive(Clone, Debug, Default)]
pub struct ResampleScratch {
    raw_u16: Vec<u16>,
}

impl ResampleScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Low-memory band resampler reading minimal source windows from a `BandSource`
/// and calibrating inline via `CalibrationLut`.
pub struct BandResampler {
    source: Arc<dyn BandSource>,
    band: BandKey,
    src_area: AreaDefinition,
    lut: CalibrationLut,
}

impl BandResampler {
    pub fn new(store: &BandStore, band: &BandKey, calib_mode: CalibMode) -> Result<Self> {
        Self::new_with_target(store, band, calib_mode, CalibrationTarget::Physical)
    }

    pub fn new_with_target(
        store: &BandStore,
        band: &BandKey,
        calib_mode: CalibMode,
        target: CalibrationTarget,
    ) -> Result<Self> {
        let source = store.open_band(band)?;
        let src_area = source.meta().area.clone();
        let lut = source.build_calibrator(calib_mode, target)?;
        Ok(Self {
            source,
            band: band.clone(),
            src_area,
            lut,
        })
    }

    #[inline]
    pub fn band(&self) -> &BandKey {
        &self.band
    }

    #[inline]
    pub fn src_area(&self) -> &AreaDefinition {
        &self.src_area
    }

    #[inline]
    pub fn strategy_for(&self, dst_area: &AreaDefinition) -> ResampleStrategy {
        detect_strategy(&self.src_area, dst_area)
    }

    /// Resample `dst_area[tile]` into `out` (row-major, length `tile.pixel_count()`).
    pub fn resample_tile(
        &self,
        dst_area: &AreaDefinition,
        tile: TileRect,
        method: ResampleMethod,
        scratch: &mut ResampleScratch,
        out: &mut [f32],
    ) -> Result<()> {
        validate_tile_in_area(tile, dst_area)?;
        let expected = tile.pixel_count();
        if out.len() != expected {
            return Err(ComposatError::Resample(format!(
                "output slice length {} != tile pixel count {expected}",
                out.len()
            )));
        }
        if expected == 0 {
            return Ok(());
        }

        match self.strategy_for(dst_area) {
            ResampleStrategy::NativeDirect => {
                scratch.raw_u16.resize(expected, 0);
                self.source.read_rect_raw(
                    tile.x,
                    tile.y,
                    tile.width,
                    tile.height,
                    &mut scratch.raw_u16[..expected],
                )?;
                self.lut.calibrate_slice(&scratch.raw_u16[..expected], out);
                Ok(())
            }
            ResampleStrategy::NativeUpsample { ratio } => {
                self.resample_native_ratio(tile, ratio, true, method, scratch, out)
            }
            ResampleStrategy::NativeDownsample { ratio } => match method {
                ResampleMethod::Bilinear => {
                    self.resample_native_downsample_box(tile, ratio, scratch, out)
                }
                ResampleMethod::Nearest => {
                    self.resample_native_ratio(tile, ratio, false, method, scratch, out)
                }
            },
            ResampleStrategy::InverseProjection => {
                let map = TileCoordMap::compute(&self.src_area, dst_area, tile, method)?;
                self.resample_tile_with_map(&map, method, scratch, out)
            }
        }
    }

    /// Resample using a precomputed `TileCoordMap` (shared across bands on the same source grid).
    pub fn resample_tile_with_map(
        &self,
        map: &TileCoordMap,
        method: ResampleMethod,
        scratch: &mut ResampleScratch,
        out: &mut [f32],
    ) -> Result<()> {
        let expected = map.tile.pixel_count();
        if out.len() != expected {
            return Err(ComposatError::Resample(format!(
                "output slice length {} != map tile pixel count {expected}",
                out.len()
            )));
        }
        if expected == 0 {
            return Ok(());
        }

        let Some(bounds) = map.src_bounds else {
            out.fill(f32::NAN);
            return Ok(());
        };

        let raw_len = bounds.pixel_count();
        scratch.raw_u16.resize(raw_len, 0);
        self.source.read_rect_raw(
            bounds.x,
            bounds.y,
            bounds.width,
            bounds.height,
            &mut scratch.raw_u16[..raw_len],
        )?;

        let raw = &scratch.raw_u16[..raw_len];
        let bw = bounds.width;
        let bh = bounds.height;

        match method {
            ResampleMethod::Nearest => {
                for i in 0..expected {
                    let lc = map.local_cols[i];
                    if lc.is_nan() {
                        out[i] = f32::NAN;
                    } else {
                        let ix = (lc.round() as isize).clamp(0, (bw - 1) as isize) as usize;
                        let iy = (map.local_lines[i].round() as isize)
                            .clamp(0, (bh - 1) as isize) as usize;
                        out[i] = self.lut.calibrate_pixel(raw[iy * bw + ix]);
                    }
                }
            }
            ResampleMethod::Bilinear => {
                for i in 0..expected {
                    let lc = map.local_cols[i];
                    if lc.is_nan() {
                        out[i] = f32::NAN;
                    } else {
                        out[i] = sample_bilinear_u16_lut(
                            raw,
                            bw,
                            bh,
                            lc as f64,
                            map.local_lines[i] as f64,
                            &self.lut,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn resample_native_ratio(
        &self,
        tile: TileRect,
        ratio: usize,
        is_upsample: bool,
        method: ResampleMethod,
        scratch: &mut ResampleScratch,
        out: &mut [f32],
    ) -> Result<()> {
        let src_w = self.src_area.width();
        let src_h = self.src_area.height();
        let max_sx = (src_w - 1) as f64;
        let max_sy = (src_h - 1) as f64;
        let r_f = ratio as f64;

        let map_coord = |d: usize, max_s: f64| -> f64 {
            let v = if is_upsample {
                ((d as f64) + 0.5) / r_f - 0.5
            } else {
                ((d as f64) + 0.5) * r_f - 0.5
            };
            v.clamp(0.0, max_s)
        };

        let (sx0, sx1, sy0, sy1) = match method {
            ResampleMethod::Nearest => {
                let x0 = if is_upsample {
                    tile.x / ratio
                } else {
                    map_coord(tile.x, max_sx).round() as usize
                };
                let x1 = if is_upsample {
                    (tile.end_x() - 1) / ratio
                } else {
                    map_coord(tile.end_x() - 1, max_sx).round() as usize
                };
                let y0 = if is_upsample {
                    tile.y / ratio
                } else {
                    map_coord(tile.y, max_sy).round() as usize
                };
                let y1 = if is_upsample {
                    (tile.end_y() - 1) / ratio
                } else {
                    map_coord(tile.end_y() - 1, max_sy).round() as usize
                };
                (
                    x0.min(src_w - 1),
                    x1.min(src_w - 1),
                    y0.min(src_h - 1),
                    y1.min(src_h - 1),
                )
            }
            ResampleMethod::Bilinear => {
                let fx0 = map_coord(tile.x, max_sx);
                let fx1 = map_coord(tile.end_x() - 1, max_sx);
                let fy0 = map_coord(tile.y, max_sy);
                let fy1 = map_coord(tile.end_y() - 1, max_sy);
                let x0 = fx0.floor() as usize;
                let x1 = ((fx1.floor() as usize) + 1).min(src_w - 1);
                let y0 = fy0.floor() as usize;
                let y1 = ((fy1.floor() as usize) + 1).min(src_h - 1);
                (x0, x1, y0, y1)
            }
        };

        let bw = sx1 - sx0 + 1;
        let bh = sy1 - sy0 + 1;
        let raw_len = bw * bh;
        scratch.raw_u16.resize(raw_len, 0);
        self.source
            .read_rect_raw(sx0, sy0, bw, bh, &mut scratch.raw_u16[..raw_len])?;
        let raw = &scratch.raw_u16[..raw_len];

        match method {
            ResampleMethod::Nearest => {
                for ly in 0..tile.height {
                    let dy = tile.y + ly;
                    let sy = if is_upsample {
                        (dy / ratio).min(src_h - 1)
                    } else {
                        map_coord(dy, max_sy).round() as usize
                    } - sy0;
                    let src_row = sy * bw;
                    let dst_row = ly * tile.width;
                    for lx in 0..tile.width {
                        let dx = tile.x + lx;
                        let sx = if is_upsample {
                            (dx / ratio).min(src_w - 1)
                        } else {
                            map_coord(dx, max_sx).round() as usize
                        } - sx0;
                        out[dst_row + lx] = self.lut.calibrate_pixel(raw[src_row + sx]);
                    }
                }
            }
            ResampleMethod::Bilinear => {
                let ox = sx0 as f64;
                let oy = sy0 as f64;
                for ly in 0..tile.height {
                    let l_y = map_coord(tile.y + ly, max_sy) - oy;
                    let dst_row = ly * tile.width;
                    for lx in 0..tile.width {
                        let l_x = map_coord(tile.x + lx, max_sx) - ox;
                        out[dst_row + lx] =
                            sample_bilinear_u16_lut(raw, bw, bh, l_x, l_y, &self.lut);
                    }
                }
            }
        }
        Ok(())
    }

    /// NaN-safe `ratio × ratio` box-mean downsampling for native integer-ratio GEOS grids.
    ///
    /// Covers the full `ratio × ratio` source footprint of each destination pixel (preventing
    /// 2×2 bilinear aliasing for `ratio >= 3` and eliminating corner-selection asymmetry at
    /// Space Mask boundaries for `ratio == 2`).
    fn resample_native_downsample_box(
        &self,
        tile: TileRect,
        ratio: usize,
        scratch: &mut ResampleScratch,
        out: &mut [f32],
    ) -> Result<()> {
        let sx0 = tile.x * ratio;
        let sy0 = tile.y * ratio;
        let bw = tile.width * ratio;
        let bh = tile.height * ratio;
        debug_assert!(
            sx0 + bw <= self.src_area.width() && sy0 + bh <= self.src_area.height(),
            "native downsample source rect [{sx0}..{}, {sy0}..{}] exceeds {}x{}",
            sx0 + bw,
            sy0 + bh,
            self.src_area.width(),
            self.src_area.height(),
        );

        let raw_len = bw * bh;
        scratch.raw_u16.resize(raw_len, 0);
        self.source
            .read_rect_raw(sx0, sy0, bw, bh, &mut scratch.raw_u16[..raw_len])?;
        let raw = &scratch.raw_u16[..raw_len];

        for ly in 0..tile.height {
            let src_y0 = ly * ratio;
            let dst_row = ly * tile.width;
            for lx in 0..tile.width {
                let src_x0 = lx * ratio;
                let mut sum = 0.0f64;
                let mut valid = 0usize;
                for ky in 0..ratio {
                    let row_off = (src_y0 + ky) * bw + src_x0;
                    for kx in 0..ratio {
                        let v = self.lut.calibrate_pixel(raw[row_off + kx]) as f64;
                        if v.is_finite() {
                            sum += v;
                            valid += 1;
                        }
                    }
                }
                out[dst_row + lx] = if valid > 0 {
                    (sum / valid as f64) as f32
                } else {
                    f32::NAN
                };
            }
        }
        Ok(())
    }
}

fn validate_tile_in_area(tile: TileRect, area: &AreaDefinition) -> Result<()> {
    let end_x = tile
        .x
        .checked_add(tile.width)
        .ok_or_else(|| ComposatError::Resample("tile end_x overflow".to_string()))?;
    let end_y = tile
        .y
        .checked_add(tile.height)
        .ok_or_else(|| ComposatError::Resample("tile end_y overflow".to_string()))?;
    if end_x > area.width() || end_y > area.height() {
        return Err(ComposatError::Resample(format!(
            "tile [{}..{}, {}..{}] exceeds area '{}' ({}x{})",
            tile.x,
            end_x,
            tile.y,
            end_y,
            area.name(),
            area.width(),
            area.height()
        )));
    }
    Ok(())
}

/// NaN-safe bilinear sample over a local raw `u16` window using inline `CalibrationLut`.
///
/// When all 4 neighbors are finite, computes standard bilinear interpolation.
/// At Space Mask / error boundaries, preserves `NaN` if the nearest corner is `NaN`;
/// otherwise renormalizes weights across the finite neighbors.
#[inline]
fn sample_bilinear_u16_lut(
    raw: &[u16],
    bw: usize,
    bh: usize,
    lx: f64,
    ly: f64,
    lut: &CalibrationLut,
) -> f32 {
    let max_x = (bw - 1) as f64;
    let max_y = (bh - 1) as f64;
    let cx = lx.clamp(0.0, max_x);
    let cy = ly.clamp(0.0, max_y);

    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(bw - 1);
    let y1 = (y0 + 1).min(bh - 1);
    let wx = cx - (x0 as f64);
    let wy = cy - (y0 as f64);

    let v00 = lut.calibrate_pixel(raw[y0 * bw + x0]) as f64;
    let v10 = lut.calibrate_pixel(raw[y0 * bw + x1]) as f64;
    let v01 = lut.calibrate_pixel(raw[y1 * bw + x0]) as f64;
    let v11 = lut.calibrate_pixel(raw[y1 * bw + x1]) as f64;

    let w00 = (1.0 - wx) * (1.0 - wy);
    let w10 = wx * (1.0 - wy);
    let w01 = (1.0 - wx) * wy;
    let w11 = wx * wy;

    if !v00.is_nan() && !v10.is_nan() && !v01.is_nan() && !v11.is_nan() {
        return (w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11) as f32;
    }

    let nearest = match (wx >= 0.5, wy >= 0.5) {
        (false, false) => v00,
        (true, false) => v10,
        (false, true) => v01,
        (true, true) => v11,
    };
    if nearest.is_nan() {
        return f32::NAN;
    }

    let mut w_sum = 0.0;
    let mut v_sum = 0.0;
    for (w, v) in [(w00, v00), (w10, v10), (w01, v01), (w11, v11)] {
        if !v.is_nan() && w > 0.0 {
            w_sum += w;
            v_sum += w * v;
        }
    }
    if w_sum > 0.0 {
        (v_sum / w_sum) as f32
    } else {
        f32::NAN
    }
}

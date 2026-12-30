use std::str::FromStr;
use std::sync::Arc;

use crate::band::{BandKey, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::{ComposatError, Result};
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
    pub const fn new(x: usize, y: usize, width: usize, height: usize) -> Self { Self { x, y, width, height } }

    #[inline]
    pub const fn end_x(self) -> usize { self.x + self.width }

    #[inline]
    pub const fn end_y(self) -> usize { self.y + self.height }

    #[inline]
    pub const fn pixel_count(self) -> usize { self.width * self.height }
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
            other => Err(format!("unsupported resample method '{other}' (expected nearest or bilinear)")),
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
    let (Some(sg), Some(dg)) = (src_area.projection().as_geos(), dst_area.projection().as_geos()) else {
        return ResampleStrategy::InverseProjection;
    };
    if !sg.is_compatible_nominal(dg) {
        return ResampleStrategy::InverseProjection;
    }
    let (se, de) = (src_area.extent(), dst_area.extent());
    let tol = 0.05 * dst_area.pixel_size_x().min(dst_area.pixel_size_y());
    if (0..4).any(|i| (se[i] - de[i]).abs() > tol) {
        return ResampleStrategy::InverseProjection;
    }
    let (sw, sh, dw, dh) = (src_area.width(), src_area.height(), dst_area.width(), dst_area.height());
    if sw == dw && sh == dh { ResampleStrategy::NativeDirect }
    else if dw % sw == 0 && dh % sh == 0 && dw / sw == dh / sh { ResampleStrategy::NativeUpsample { ratio: dw / sw } }
    else if sw % dw == 0 && sh % dh == 0 && sw / dw == sh / dh { ResampleStrategy::NativeDownsample { ratio: sw / dw } }
    else { ResampleStrategy::InverseProjection }
}

/// Compute the inclusive source pixel footprint `(x0, y0, x1, y1)` for a fractional coordinate `(c, l)`.
#[inline]
fn coord_footprint(c: f64, l: f64, w: usize, h: usize, method: ResampleMethod) -> (usize, usize, usize, usize) {
    let (max_x, max_y) = (w - 1, h - 1);
    match method {
        ResampleMethod::Nearest => {
            let ix = (c.round() as isize).clamp(0, max_x as isize) as usize;
            let iy = (l.round() as isize).clamp(0, max_y as isize) as usize;
            (ix, iy, ix, iy)
        }
        ResampleMethod::Bilinear => {
            let ix0 = c.clamp(0.0, max_x as f64).floor() as usize;
            let iy0 = l.clamp(0.0, max_y as f64).floor() as usize;
            (ix0, iy0, (ix0 + 1).min(max_x), (iy0 + 1).min(max_y))
        }
    }
}

/// Reusable inverse-projection coordinate lookup table for a destination tile.
#[derive(Clone, Debug)]
pub struct TileCoordMap {
    tile: TileRect,
    src_bounds: Option<TileRect>,
    local_cols: Vec<f32>,
    local_lines: Vec<f32>,
    valid_count: usize,
}

impl TileCoordMap {
    #[inline]
    pub fn empty() -> Self {
        Self { tile: TileRect::new(0, 0, 0, 0), src_bounds: None, local_cols: Vec::new(), local_lines: Vec::new(), valid_count: 0 }
    }

    /// Compute the inverse coordinate mapping from `dst_area[tile]` into `src_area`.
    pub fn compute(src_area: &AreaDefinition, dst_area: &AreaDefinition, tile: TileRect, method: ResampleMethod) -> Result<Self> {
        let mut map = Self::empty();
        map.compute_into(src_area, dst_area, tile, method)?;
        Ok(map)
    }

    /// Recompute this coordinate mapping in place, reusing its internal `Vec` allocations.
    pub fn compute_into(&mut self, src_area: &AreaDefinition, dst_area: &AreaDefinition, tile: TileRect, method: ResampleMethod) -> Result<()> {
        let mut scratch = ResampleScratch::new();
        self.compute_into_with_scratch(src_area, dst_area, tile, method, &mut scratch)
    }

    /// Recompute this coordinate mapping in place, reusing both `self` and `scratch` allocations.
    pub(crate) fn compute_into_with_scratch(
        &mut self,
        src_area: &AreaDefinition,
        dst_area: &AreaDefinition,
        tile: TileRect,
        method: ResampleMethod,
        scratch: &mut ResampleScratch,
    ) -> Result<()> {
        validate_tile_in_area(tile, dst_area)?;
        self.tile = tile;
        self.src_bounds = None;
        self.valid_count = 0;

        let n = tile.pixel_count();
        if n == 0 {
            self.local_cols.clear();
            self.local_lines.clear();
            return Ok(());
        }
        let (src_w, src_h) = (src_area.width(), src_area.height());
        let (max_c, max_l) = ((src_w - 1) as f64, (src_h - 1) as f64);
        let (edge_max_c, edge_max_l) = ((src_w as f64) - 0.5, (src_h as f64) - 0.5);

        scratch.coord_abs_cols.clear();
        scratch.coord_abs_cols.resize(n, f64::NAN);
        scratch.coord_abs_lines.clear();
        scratch.coord_abs_lines.resize(n, f64::NAN);

        let (mut min_sx, mut min_sy, mut max_sx, mut max_sy) = (usize::MAX, usize::MAX, 0usize, 0usize);
        let mut valid_count = 0usize;
        for ly in 0..tile.height {
            let py = (tile.y + ly) as f64;
            let row_off = ly * tile.width;
            for lx in 0..tile.width {
                let Some((lon, lat)) = dst_area.pixel_to_lonlat((tile.x + lx) as f64, py) else { continue; };
                let Some((sc, sl)) = src_area.lonlat_to_pixel(lon, lat) else { continue; };
                if !sc.is_finite() || !sl.is_finite() || sc < -0.5 || sc > edge_max_c || sl < -0.5 || sl > edge_max_l {
                    continue;
                }
                let (cc, cl) = (sc.clamp(0.0, max_c), sl.clamp(0.0, max_l));
                let idx = row_off + lx;
                scratch.coord_abs_cols[idx] = cc;
                scratch.coord_abs_lines[idx] = cl;
                let (ix0, iy0, ix1, iy1) = coord_footprint(cc, cl, src_w, src_h, method);
                min_sx = min_sx.min(ix0);
                min_sy = min_sy.min(iy0);
                max_sx = max_sx.max(ix1);
                max_sy = max_sy.max(iy1);
                valid_count += 1;
            }
        }

        self.local_cols.clear();
        self.local_cols.resize(n, f32::NAN);
        self.local_lines.clear();
        self.local_lines.resize(n, f32::NAN);
        if valid_count == 0 { return Ok(()); }

        let bounds = TileRect::new(min_sx, min_sy, max_sx - min_sx + 1, max_sy - min_sy + 1);
        let (ox, oy) = (bounds.x as f64, bounds.y as f64);
        for i in 0..n {
            let c = scratch.coord_abs_cols[i];
            if !c.is_nan() {
                self.local_cols[i] = (c - ox) as f32;
                self.local_lines[i] = (scratch.coord_abs_lines[i] - oy) as f32;
            }
        }
        self.src_bounds = Some(bounds);
        self.valid_count = valid_count;
        Ok(())
    }

    #[inline]
    pub fn tile(&self) -> TileRect { self.tile }

    #[inline]
    pub fn src_bounds(&self) -> Option<TileRect> { self.src_bounds }
}

/// Reusable worker scratch buffer to eliminate per-tile heap allocations.
#[derive(Clone, Debug, Default)]
pub struct ResampleScratch {
    raw_u16: Vec<u16>,
    cal_f32: Vec<f32>,
    blocked_coords: Vec<(usize, usize)>,
    coord_abs_cols: Vec<f64>,
    coord_abs_lines: Vec<f64>,
}

impl ResampleScratch {
    pub fn new() -> Self { Self::default() }
}

/// Maximum source window pixel count for a single contiguous `read_rect_raw` call (4 Mi px).
const MAX_SINGLE_READ_PIXELS: usize = 4 * 1024 * 1024;
/// Source block edge length (pixels) for bounded fallback reads in `resample_tile_with_map`.
const SOURCE_BLOCK_SIZE: usize = 512;

/// Low-memory band resampler reading minimal source windows from a `BandSource`.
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

    pub fn new_with_target(store: &BandStore, band: &BandKey, calib_mode: CalibMode, target: CalibrationTarget) -> Result<Self> {
        let source = store.open_band(band)?;
        let src_area = source.meta().area.clone();
        let lut = source.build_calibrator(calib_mode, target)?;
        Ok(Self { source, band: band.clone(), src_area, lut })
    }

    #[inline]
    pub fn band(&self) -> &BandKey { &self.band }

    #[inline]
    pub fn src_area(&self) -> &AreaDefinition { &self.src_area }

    #[inline]
    pub fn strategy_for(&self, dst_area: &AreaDefinition) -> ResampleStrategy { detect_strategy(&self.src_area, dst_area) }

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
            return Err(ComposatError::Resample(format!("output slice length {} != tile pixel count {expected}", out.len())));
        }
        if expected == 0 { return Ok(()); }

        match self.strategy_for(dst_area) {
            ResampleStrategy::NativeDirect => {
                scratch.raw_u16.resize(expected, 0);
                self.source.read_rect_raw(tile.x, tile.y, tile.width, tile.height, &mut scratch.raw_u16[..expected])?;
                self.lut.calibrate_slice(&scratch.raw_u16[..expected], out);
                Ok(())
            }
            ResampleStrategy::NativeUpsample { ratio } => self.resample_native_ratio(tile, ratio, true, method, scratch, out),
            ResampleStrategy::NativeDownsample { ratio } => match method {
                ResampleMethod::Bilinear => self.resample_native_downsample_box(tile, ratio, scratch, out),
                ResampleMethod::Nearest => self.resample_native_ratio(tile, ratio, false, method, scratch, out),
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
            return Err(ComposatError::Resample(format!("output slice length {} != map tile pixel count {expected}", out.len())));
        }
        if expected == 0 { return Ok(()); }
        let Some(bounds) = map.src_bounds else {
            out.fill(f32::NAN);
            return Ok(());
        };
        if bounds.pixel_count() > MAX_SINGLE_READ_PIXELS {
            return self.resample_tile_with_map_blocked(map, bounds, method, SOURCE_BLOCK_SIZE, scratch, out);
        }
        self.sample_mapped_window(map, bounds, bounds, 0, 0, 0..expected, map.valid_count, method, scratch, out)
    }

    /// Shared read + Nearest / dense-precalibrated-Bilinear / sparse-LUT-Bilinear sampling core.
    #[allow(clippy::too_many_arguments)]
    fn sample_mapped_window(
        &self,
        map: &TileCoordMap,
        full_bounds: TileRect,
        win: TileRect,
        origin_x: usize,
        origin_y: usize,
        indices: impl Iterator<Item = usize> + Clone,
        valid_count: usize,
        method: ResampleMethod,
        scratch: &mut ResampleScratch,
        out: &mut [f32],
    ) -> Result<()> {
        let (rw, rh) = (win.width, win.height);
        let raw_len = rw * rh;
        scratch.raw_u16.resize(raw_len, 0);
        self.source.read_rect_raw(win.x, win.y, rw, rh, &mut scratch.raw_u16[..raw_len])?;
        let raw = &scratch.raw_u16[..raw_len];
        let (max_x_i, max_y_i) = ((full_bounds.width - 1) as isize, (full_bounds.height - 1) as isize);
        let (max_x_f, max_y_f) = ((full_bounds.width - 1) as f64, (full_bounds.height - 1) as f64);

        match method {
            ResampleMethod::Nearest => {
                for i in indices {
                    let lc = map.local_cols[i];
                    out[i] = if lc.is_nan() {
                        f32::NAN
                    } else {
                        let ix = (lc.round() as isize).clamp(0, max_x_i) as usize - origin_x;
                        let iy = (map.local_lines[i].round() as isize).clamp(0, max_y_i) as usize - origin_y;
                        self.lut.calibrate_pixel(raw[iy * rw + ix])
                    };
                }
            }
            ResampleMethod::Bilinear => {
                let (ox, oy) = (origin_x as f64, origin_y as f64);
                if raw_len <= valid_count.saturating_mul(2) {
                    scratch.cal_f32.resize(raw_len, 0.0);
                    self.lut.calibrate_slice(raw, &mut scratch.cal_f32[..raw_len]);
                    let cal = &scratch.cal_f32[..raw_len];
                    for i in indices {
                        let lc = map.local_cols[i];
                        out[i] = if lc.is_nan() {
                            f32::NAN
                        } else {
                            let cx = (lc as f64).clamp(0.0, max_x_f) - ox;
                            let cy = (map.local_lines[i] as f64).clamp(0.0, max_y_f) - oy;
                            sample_bilinear_with(rw, rh, cx, cy, |idx| cal[idx])
                        };
                    }
                } else {
                    for i in indices {
                        let lc = map.local_cols[i];
                        out[i] = if lc.is_nan() {
                            f32::NAN
                        } else {
                            let cx = (lc as f64).clamp(0.0, max_x_f) - ox;
                            let cy = (map.local_lines[i] as f64).clamp(0.0, max_y_f) - oy;
                            sample_bilinear_with(rw, rh, cx, cy, |idx| self.lut.calibrate_pixel(raw[idx]))
                        };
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
        let (src_w, src_h) = (self.src_area.width(), self.src_area.height());
        let (max_sx, max_sy, r_f) = ((src_w - 1) as f64, (src_h - 1) as f64, ratio as f64);
        let map_coord = |d: usize, max_s: f64| -> f64 {
            let v = if is_upsample { (d as f64 + 0.5) / r_f - 0.5 } else { (d as f64 + 0.5) * r_f - 0.5 };
            v.clamp(0.0, max_s)
        };
        let nearest_idx = |d: usize, max_s: usize| -> usize {
            if is_upsample { (d / ratio).min(max_s) } else { map_coord(d, max_s as f64).round() as usize }
        };

        let (sx0, sy0, sx1, sy1) = match method {
            ResampleMethod::Nearest => (
                nearest_idx(tile.x, src_w - 1),
                nearest_idx(tile.y, src_h - 1),
                nearest_idx(tile.end_x() - 1, src_w - 1),
                nearest_idx(tile.end_y() - 1, src_h - 1),
            ),
            ResampleMethod::Bilinear => {
                let (x0, y0, _, _) = coord_footprint(map_coord(tile.x, max_sx), map_coord(tile.y, max_sy), src_w, src_h, method);
                let (_, _, x1, y1) = coord_footprint(map_coord(tile.end_x() - 1, max_sx), map_coord(tile.end_y() - 1, max_sy), src_w, src_h, method);
                (x0, y0, x1, y1)
            }
        };

        let (bw, bh) = (sx1 - sx0 + 1, sy1 - sy0 + 1);
        let raw_len = bw.checked_mul(bh).ok_or_else(|| ComposatError::Resample(format!("native ratio source window overflow: {bw}x{bh}")))?;
        scratch.raw_u16.resize(raw_len, 0);
        self.source.read_rect_raw(sx0, sy0, bw, bh, &mut scratch.raw_u16[..raw_len])?;
        let raw = &scratch.raw_u16[..raw_len];

        match method {
            ResampleMethod::Nearest => {
                for ly in 0..tile.height {
                    let src_row = (nearest_idx(tile.y + ly, src_h - 1) - sy0) * bw;
                    let dst_row = ly * tile.width;
                    for lx in 0..tile.width {
                        let sx = nearest_idx(tile.x + lx, src_w - 1) - sx0;
                        out[dst_row + lx] = self.lut.calibrate_pixel(raw[src_row + sx]);
                    }
                }
            }
            ResampleMethod::Bilinear => {
                scratch.cal_f32.resize(raw_len, 0.0);
                self.lut.calibrate_slice(raw, &mut scratch.cal_f32[..raw_len]);
                let cal = &scratch.cal_f32[..raw_len];
                let (ox, oy) = (sx0 as f64, sy0 as f64);
                for ly in 0..tile.height {
                    let cy = map_coord(tile.y + ly, max_sy) - oy;
                    let dst_row = ly * tile.width;
                    for lx in 0..tile.width {
                        let cx = map_coord(tile.x + lx, max_sx) - ox;
                        out[dst_row + lx] = sample_bilinear_with(bw, bh, cx, cy, |idx| cal[idx]);
                    }
                }
            }
        }
        Ok(())
    }

    fn resample_native_downsample_box(&self, tile: TileRect, ratio: usize, scratch: &mut ResampleScratch, out: &mut [f32]) -> Result<()> {
        self.resample_native_downsample_box_with_limit(tile, ratio, MAX_SINGLE_READ_PIXELS, scratch, out)
    }

    fn resample_native_downsample_box_with_limit(
        &self,
        tile: TileRect,
        ratio: usize,
        max_read_pixels: usize,
        scratch: &mut ResampleScratch,
        out: &mut [f32],
    ) -> Result<()> {
        if ratio == 0 {
            return Err(ComposatError::Resample("native downsample ratio must be > 0".to_string()));
        }
        let mul = |v: usize, label: &str| {
            v.checked_mul(ratio).ok_or_else(|| ComposatError::Resample(format!("native downsample {label} overflow: {v} * {ratio}")))
        };
        let (sx0, sy0, bw, bh) = (mul(tile.x, "source x")?, mul(tile.y, "source y")?, mul(tile.width, "source width")?, mul(tile.height, "source height")?);
        if sx0.checked_add(bw).is_none_or(|e| e > self.src_area.width()) || sy0.checked_add(bh).is_none_or(|e| e > self.src_area.height()) {
            return Err(ComposatError::Resample(format!("native downsample source rect [{sx0}..+{bw}, {sy0}..+{bh}] exceeds {}x{}", self.src_area.width(), self.src_area.height())));
        }
        let px_footprint = mul(ratio, "ratio")?;
        let max_px = max_read_pixels.max(1);
        let (chunk_dst_w, chunk_dst_h) = match bw.checked_mul(ratio) {
            Some(row_src_px) if row_src_px > 0 && row_src_px <= max_px => (tile.width, (max_px / row_src_px).max(1).min(tile.height)),
            _ => (1.max(max_px / px_footprint).min(tile.width), 1),
        };

        for dy0 in (0..tile.height).step_by(chunk_dst_h) {
            let (cur_dh, cur_sy) = ((tile.height - dy0).min(chunk_dst_h), sy0 + dy0 * ratio);
            let cur_bh = cur_dh * ratio;
            for dx0 in (0..tile.width).step_by(chunk_dst_w) {
                let (cur_dw, cur_sx) = ((tile.width - dx0).min(chunk_dst_w), sx0 + dx0 * ratio);
                let cur_bw = cur_dw * ratio;
                let cur_len = cur_bw.checked_mul(cur_bh).ok_or_else(|| ComposatError::Resample(format!("native downsample chunk size overflow: {cur_bw}x{cur_bh}")))?;
                scratch.raw_u16.resize(cur_len, 0);
                self.source.read_rect_raw(cur_sx, cur_sy, cur_bw, cur_bh, &mut scratch.raw_u16[..cur_len])?;
                let raw = &scratch.raw_u16[..cur_len];

                for ly in 0..cur_dh {
                    let (src_y0, dst_row) = (ly * ratio, (dy0 + ly) * tile.width + dx0);
                    for lx in 0..cur_dw {
                        let (src_x0, mut sum, mut valid) = (lx * ratio, 0.0f64, 0usize);
                        for ky in 0..ratio {
                            let row_off = (src_y0 + ky) * cur_bw + src_x0;
                            for kx in 0..ratio {
                                let v = self.lut.calibrate_pixel(raw[row_off + kx]) as f64;
                                if v.is_finite() { sum += v; valid += 1; }
                            }
                        }
                        out[dst_row + lx] = if valid > 0 { (sum / valid as f64) as f32 } else { f32::NAN };
                    }
                }
            }
        }
        Ok(())
    }

    fn resample_tile_with_map_blocked(
        &self,
        map: &TileCoordMap,
        bounds: TileRect,
        method: ResampleMethod,
        block_size: usize,
        scratch: &mut ResampleScratch,
        out: &mut [f32],
    ) -> Result<()> {
        let (bw, bh) = (bounds.width, bounds.height);
        let nbx = bw.div_ceil(block_size);
        out.fill(f32::NAN);

        scratch.blocked_coords.clear();
        for i in 0..map.local_cols.len() {
            let lc = map.local_cols[i];
            if lc.is_nan() { continue; }
            let (sx, sy, _, _) = coord_footprint(lc as f64, map.local_lines[i] as f64, bw, bh, method);
            scratch.blocked_coords.push(((sy / block_size) * nbx + (sx / block_size), i));
        }
        if scratch.blocked_coords.is_empty() { return Ok(()); }
        scratch.blocked_coords.sort_unstable_by_key(|&(bid, _)| bid);

        let mut start = 0;
        while start < scratch.blocked_coords.len() {
            let bid = scratch.blocked_coords[start].0;
            let mut end = start + 1;
            while end < scratch.blocked_coords.len() && scratch.blocked_coords[end].0 == bid { end += 1; }

            let (mut min_x, mut min_y, mut max_x, mut max_y) = (usize::MAX, usize::MAX, 0usize, 0usize);
            for &(_, idx) in &scratch.blocked_coords[start..end] {
                let (x0, y0, x1, y1) = coord_footprint(map.local_cols[idx] as f64, map.local_lines[idx] as f64, bw, bh, method);
                min_x = min_x.min(x0);
                min_y = min_y.min(y0);
                max_x = max_x.max(x1);
                max_y = max_y.max(y1);
            }
            let win = TileRect::new(bounds.x + min_x, bounds.y + min_y, max_x - min_x + 1, max_y - min_y + 1);
            let run = std::mem::take(&mut scratch.blocked_coords);
            let res = self.sample_mapped_window(
                map, bounds, win, min_x, min_y,
                run[start..end].iter().map(|&(_, idx)| idx),
                end - start, method, scratch, out,
            );
            scratch.blocked_coords = run;
            res?;
            start = end;
        }
        Ok(())
    }
}

fn validate_tile_in_area(tile: TileRect, area: &AreaDefinition) -> Result<()> {
    let end_x = tile.x.checked_add(tile.width).ok_or_else(|| ComposatError::Resample("tile end_x overflow".to_string()))?;
    let end_y = tile.y.checked_add(tile.height).ok_or_else(|| ComposatError::Resample("tile end_y overflow".to_string()))?;
    if end_x > area.width() || end_y > area.height() {
        return Err(ComposatError::Resample(format!("tile [{}..{end_x}, {}..{end_y}] exceeds area '{}' ({}x{})", tile.x, tile.y, area.name(), area.width(), area.height())));
    }
    Ok(())
}

/// NaN-safe bilinear interpolation from four pre-calibrated corner samples (exact in `f64`).
#[inline]
fn interpolate_bilinear_f32(v00: f32, v10: f32, v01: f32, v11: f32, wx: f64, wy: f64) -> f32 {
    let (v00, v10, v01, v11) = (v00 as f64, v10 as f64, v01 as f64, v11 as f64);
    let (w00, w10, w01, w11) = ((1.0 - wx) * (1.0 - wy), wx * (1.0 - wy), (1.0 - wx) * wy, wx * wy);
    if !v00.is_nan() && !v10.is_nan() && !v01.is_nan() && !v11.is_nan() {
        return (w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11) as f32;
    }
    let nearest = match (wx >= 0.5, wy >= 0.5) {
        (false, false) => v00,
        (true, false) => v10,
        (false, true) => v01,
        (true, true) => v11,
    };
    if nearest.is_nan() { return f32::NAN; }
    let (mut w_sum, mut v_sum) = (0.0, 0.0);
    for (w, v) in [(w00, v00), (w10, v10), (w01, v01), (w11, v11)] {
        if !v.is_nan() && w > 0.0 { w_sum += w; v_sum += w * v; }
    }
    if w_sum > 0.0 { (v_sum / w_sum) as f32 } else { f32::NAN }
}

/// NaN-safe bilinear sample over a local `(bw x bh)` window fetched through `fetch(idx)`.
#[inline]
fn sample_bilinear_with(bw: usize, bh: usize, lx: f64, ly: f64, mut fetch: impl FnMut(usize) -> f32) -> f32 {
    let cx = lx.clamp(0.0, (bw - 1) as f64);
    let cy = ly.clamp(0.0, (bh - 1) as f64);
    let (x0, y0) = (cx.floor() as usize, cy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(bw - 1), (y0 + 1).min(bh - 1));
    let (row0, row1) = (y0 * bw, y1 * bw);
    interpolate_bilinear_f32(fetch(row0 + x0), fetch(row0 + x1), fetch(row1 + x0), fetch(row1 + x1), cx - x0 as f64, cy - y0 as f64)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::band::{BandMeta, PhysicalQuantity};

    struct MockBandSource { meta: BandMeta, reads: Mutex<Vec<TileRect>> }

    impl MockBandSource {
        fn new(width: usize, height: usize) -> Self {
            let area = AreaDefinition::from_proj4("mock", "EPSG:4326", width, height, [0.0, 0.0, width as f64, height as f64]).unwrap();
            let meta = BandMeta { key: BandKey::new("B01"), area, central_wavelength_um: 0.64, nominal_resolution_m: 1000, quantity: PhysicalQuantity::ReflectancePercent };
            Self { meta, reads: Mutex::new(Vec::new()) }
        }
        fn pixel_dn(sx: usize, sy: usize) -> u16 { if (sx + sy * 3) % 17 == 0 { 65534 } else { ((sx * 7 + sy * 13) % 1000) as u16 } }
        fn take_reads(&self) -> Vec<TileRect> { std::mem::take(&mut *self.reads.lock().unwrap()) }
    }

    impl BandSource for MockBandSource {
        fn meta(&self) -> &BandMeta { &self.meta }
        fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
            self.reads.lock().unwrap().push(TileRect::new(x, y, w, h));
            for ly in 0..h { for lx in 0..w { dst[ly * w + lx] = Self::pixel_dn(x + lx, y + ly); } }
            Ok(())
        }
        fn build_calibrator(&self, _mode: CalibMode, _target: CalibrationTarget) -> Result<CalibrationLut> {
            Ok(CalibrationLut::from_fn(self.meta.key.clone(), self.meta.quantity, |c| if c == 65534 { f32::NAN } else { c as f32 * 0.1 }))
        }
    }

    fn make_resampler(width: usize, height: usize) -> (Arc<MockBandSource>, BandResampler) {
        let src = Arc::new(MockBandSource::new(width, height));
        let lut = src.build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
        let resampler = BandResampler { source: Arc::clone(&src) as Arc<dyn BandSource>, band: src.meta.key.clone(), src_area: src.meta.area.clone(), lut };
        (src, resampler)
    }

    fn make_map(tile: TileRect, bounds: TileRect, samples: &[(f32, f32)]) -> TileCoordMap {
        TileCoordMap {
            tile, src_bounds: Some(bounds),
            local_cols: samples.iter().map(|&(c, _)| c).collect(),
            local_lines: samples.iter().map(|&(_, l)| l).collect(),
            valid_count: samples.iter().filter(|&&(c, _)| !c.is_nan()).count(),
        }
    }

    fn assert_f32_bit_exact(a: &[f32], b: &[f32], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(), "{label} idx={i}: {x} ({:#x}) vs {y} ({:#x})", x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn blocked_fallback_matches_single_read_bit_exact() {
        let (_src, resampler) = make_resampler(256, 256);
        let samples: &[(f32, f32)] = &[
            (0.0, 0.0), (0.5, 0.5), (31.7, 15.2), (32.0, 31.9), (31.99, 32.01), (63.5, 63.5), (f32::NAN, f32::NAN), (127.3, 200.8),
            (191.6, 31.4), (254.6, 254.8), (255.0, 255.0), (0.0, 255.0), (255.0, 0.0), (f32::NAN, f32::NAN), (17.0, 0.0), (16.6, 0.2),
        ];
        let tile = TileRect::new(0, 0, 4, 4);
        let map = make_map(tile, TileRect::new(0, 0, 256, 256), samples);
        for method in [ResampleMethod::Nearest, ResampleMethod::Bilinear] {
            let (mut s1, mut s2) = (ResampleScratch::new(), ResampleScratch::new());
            let (mut o1, mut o2) = (vec![0.0f32; 16], vec![0.0f32; 16]);
            resampler.resample_tile_with_map(&map, method, &mut s1, &mut o1).unwrap();
            resampler.resample_tile_with_map_blocked(&map, map.src_bounds.unwrap(), method, 32, &mut s2, &mut o2).unwrap();
            assert_f32_bit_exact(&o1, &o2, &format!("{method:?}"));
        }
    }

    #[test]
    fn large_sparse_bounds_uses_bounded_blocked_reads() {
        let dim = 4096usize;
        assert!(dim * dim > MAX_SINGLE_READ_PIXELS);
        let (src, resampler) = make_resampler(dim, dim);
        let samples: &[(f32, f32)] = &[(0.25, 0.75), (4094.6, 4094.2), (f32::NAN, f32::NAN), (4095.0, 0.0), (0.0, 4095.0), (f32::NAN, f32::NAN)];
        let (tile, bounds) = (TileRect::new(0, 0, 3, 2), TileRect::new(0, 0, dim, dim));
        let map = make_map(tile, bounds, samples);
        let max_block_buf = (SOURCE_BLOCK_SIZE + 1) * (SOURCE_BLOCK_SIZE + 1);
        for method in [ResampleMethod::Bilinear, ResampleMethod::Nearest] {
            let _ = src.take_reads();
            let (mut scratch, mut out) = (ResampleScratch::new(), vec![0.0f32; 6]);
            resampler.resample_tile_with_map(&map, method, &mut scratch, &mut out).unwrap();
            let reads = src.take_reads();
            assert_eq!(reads.len(), 4);
            assert!(reads.iter().all(|r| r.width <= SOURCE_BLOCK_SIZE + 1 && r.height <= SOURCE_BLOCK_SIZE + 1 && r.pixel_count() <= 4));
            assert!(scratch.raw_u16.capacity() <= max_block_buf);
            let expected: Vec<f32> = samples.iter().map(|&(lc, ll)| {
                if lc.is_nan() { return f32::NAN; }
                let (x0, y0, x1, y1) = coord_footprint(lc as f64, ll as f64, dim, dim, method);
                match method {
                    ResampleMethod::Nearest => resampler.lut.calibrate_pixel(MockBandSource::pixel_dn(x0, y0)),
                    ResampleMethod::Bilinear => {
                        let (rw, rh) = (x1 - x0 + 1, y1 - y0 + 1);
                        let mini: Vec<u16> = (0..rh).flat_map(|ly| (0..rw).map(move |lx| MockBandSource::pixel_dn(x0 + lx, y0 + ly))).collect();
                        sample_bilinear_with(rw, rh, lc as f64 - x0 as f64, ll as f64 - y0 as f64, |i| resampler.lut.calibrate_pixel(mini[i]))
                    }
                }
            }).collect();
            assert_f32_bit_exact(&out, &expected, &format!("{method:?}"));
        }
    }

    #[test]
    fn native_downsample_box_chunked_matches_single_read_bit_exact() {
        let (ratio, dim) = (4usize, 128usize);
        let (src, resampler) = make_resampler(dim, dim);
        let tile = TileRect::new(0, 0, dim / ratio, dim / ratio);
        let n = tile.pixel_count();
        let _ = src.take_reads();
        let (mut s_full, mut out_full) = (ResampleScratch::new(), vec![0.0f32; n]);
        resampler.resample_native_downsample_box_with_limit(tile, ratio, MAX_SINGLE_READ_PIXELS, &mut s_full, &mut out_full).unwrap();
        assert_eq!(src.take_reads().len(), 1);
        let mut prev_reads = 1;
        for (label, limit) in [("row", 1024usize), ("row_col", 90usize)] {
            let (mut scratch, mut out) = (ResampleScratch::new(), vec![0.0f32; n]);
            resampler.resample_native_downsample_box_with_limit(tile, ratio, limit, &mut scratch, &mut out).unwrap();
            let reads = src.take_reads();
            assert!(reads.len() > prev_reads && reads.iter().all(|r| r.pixel_count() <= limit));
            assert!(scratch.raw_u16.capacity() <= limit);
            assert_f32_bit_exact(&out_full, &out, label);
            prev_reads = reads.len();
        }
    }

    #[test]
    fn native_downsample_box_rejects_overflow_and_oob() {
        let (_src, resampler) = make_resampler(64, 64);
        let (mut scratch, mut out) = (ResampleScratch::new(), vec![0.0f32; 16]);
        for (tile, ratio) in [(TileRect::new(0, 0, 4, 4), 0), (TileRect::new(0, 0, 4, 4), usize::MAX), (TileRect::new(15, 0, 4, 4), 4)] {
            assert!(matches!(resampler.resample_native_downsample_box(tile, ratio, &mut scratch, &mut out), Err(ComposatError::Resample(_))));
        }
    }

    #[test]
    fn native_upsample_bilinear_precalibrated_matches_lut_bit_exact_and_reuses_scratch() {
        let src_dim = 48usize;
        let (_src, resampler) = make_resampler(src_dim, src_dim);
        let mut full_raw = vec![0u16; src_dim * src_dim];
        resampler.source.read_rect_raw(0, 0, src_dim, src_dim, &mut full_raw).unwrap();
        let (mut scratch, mut prev): (ResampleScratch, Option<(*const f32, usize)>) = (ResampleScratch::new(), None);
        for ratio in [2usize, 4usize] {
            let (tile, r_f) = (TileRect::new(5, 7, 29, 23), ratio as f64);
            let mut out = vec![0.0f32; tile.pixel_count()];
            resampler.resample_native_ratio(tile, ratio, true, ResampleMethod::Bilinear, &mut scratch, &mut out).unwrap();
            if let Some((p, c)) = prev { assert_eq!((scratch.cal_f32.as_ptr(), scratch.cal_f32.capacity()), (p, c)); }
            prev = Some((scratch.cal_f32.as_ptr(), scratch.cal_f32.capacity()));
            let expected: Vec<f32> = (0..tile.height).flat_map(|ly| {
                let sy = ((tile.y + ly) as f64 + 0.5) / r_f - 0.5;
                (0..tile.width).map(|lx| sample_bilinear_with(src_dim, src_dim, ((tile.x + lx) as f64 + 0.5) / r_f - 0.5, sy, |i| resampler.lut.calibrate_pixel(full_raw[i]))).collect::<Vec<_>>()
            }).collect();
            assert_f32_bit_exact(&out, &expected, &format!("ratio={ratio}"));
        }
    }

    #[test]
    fn blocked_fallback_reuses_scratch_blocked_coords() {
        let (_src, resampler) = make_resampler(256, 256);
        let samples: &[(f32, f32)] = &[(1.2, 3.4), (40.5, 10.2), (90.1, 120.7), (200.4, 210.9), (f32::NAN, f32::NAN), (254.0, 12.0), (12.0, 254.0), (128.5, 128.5), (64.2, 64.2)];
        let (tile, bounds) = (TileRect::new(0, 0, 3, 3), TileRect::new(0, 0, 256, 256));
        let map = make_map(tile, bounds, samples);
        let (mut scratch, mut o1, mut o2) = (ResampleScratch::new(), vec![0.0f32; 9], vec![0.0f32; 9]);
        resampler.resample_tile_with_map_blocked(&map, bounds, ResampleMethod::Bilinear, 32, &mut scratch, &mut o1).unwrap();
        let (ptr, cap) = (scratch.blocked_coords.as_ptr(), scratch.blocked_coords.capacity());
        assert!(cap >= map.valid_count);
        resampler.resample_tile_with_map_blocked(&map, bounds, ResampleMethod::Bilinear, 32, &mut scratch, &mut o2).unwrap();
        assert_eq!((scratch.blocked_coords.as_ptr(), scratch.blocked_coords.capacity()), (ptr, cap));
        assert_f32_bit_exact(&o1, &o2, "blocked_reuse");
    }

    #[test]
    fn tile_coord_map_compute_into_matches_compute_and_reuses_buffers() {
        let src_area = AreaDefinition::from_lonlat_bbox("src", "EPSG:4326", [100.0, 0.0, 120.0, 20.0], 64, 64).unwrap();
        let dst_valid = AreaDefinition::from_lonlat_bbox("dst_in", "EPSG:4326", [102.0, 2.0, 118.0, 18.0], 16, 12).unwrap();
        let dst_off = AreaDefinition::from_lonlat_bbox("dst_off", "EPSG:4326", [-50.0, -40.0, -30.0, -20.0], 16, 12).unwrap();
        let tile = TileRect::new(0, 0, 16, 12);
        let (mut map, mut scratch) = (TileCoordMap::empty(), ResampleScratch::new());
        map.compute_into_with_scratch(&src_area, &dst_valid, tile, ResampleMethod::Bilinear, &mut scratch).unwrap();
        let saved = (map.local_cols.as_ptr(), map.local_lines.as_ptr(), scratch.coord_abs_cols.as_ptr(), scratch.coord_abs_lines.as_ptr(), map.local_cols.capacity(), map.local_lines.capacity(), scratch.coord_abs_cols.capacity(), scratch.coord_abs_lines.capacity());
        let ref_valid = TileCoordMap::compute(&src_area, &dst_valid, tile, ResampleMethod::Bilinear).unwrap();
        assert_eq!((map.src_bounds, map.valid_count), (ref_valid.src_bounds, ref_valid.valid_count));
        assert_f32_bit_exact(&map.local_cols, &ref_valid.local_cols, "cols");
        assert_f32_bit_exact(&map.local_lines, &ref_valid.local_lines, "lines");
        map.compute_into_with_scratch(&src_area, &dst_off, tile, ResampleMethod::Bilinear, &mut scratch).unwrap();
        assert_eq!((map.src_bounds, map.valid_count), (None, 0));
        assert!(map.local_cols.iter().all(|v| v.is_nan()) && map.local_lines.iter().all(|v| v.is_nan()));
        assert_eq!((map.local_cols.as_ptr(), map.local_lines.as_ptr(), scratch.coord_abs_cols.as_ptr(), scratch.coord_abs_lines.as_ptr(), map.local_cols.capacity(), map.local_lines.capacity(), scratch.coord_abs_cols.capacity(), scratch.coord_abs_lines.capacity()), saved);
    }
}

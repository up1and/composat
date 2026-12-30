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
    valid_count: usize,
}

impl TileCoordMap {
    /// Construct an empty reusable `TileCoordMap` with no allocated buffers.
    #[inline]
    pub fn empty() -> Self {
        Self {
            tile: TileRect::new(0, 0, 0, 0),
            src_bounds: None,
            local_cols: Vec::new(),
            local_lines: Vec::new(),
            valid_count: 0,
        }
    }

    /// Compute the inverse coordinate mapping from `dst_area[tile]` into `src_area`.
    pub fn compute(
        src_area: &AreaDefinition,
        dst_area: &AreaDefinition,
        tile: TileRect,
        method: ResampleMethod,
    ) -> Result<Self> {
        let mut map = Self::empty();
        map.compute_into(src_area, dst_area, tile, method)?;
        Ok(map)
    }

    /// Recompute this coordinate mapping in place, reusing its internal `Vec` allocations.
    pub fn compute_into(
        &mut self,
        src_area: &AreaDefinition,
        dst_area: &AreaDefinition,
        tile: TileRect,
        method: ResampleMethod,
    ) -> Result<()> {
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

        let src_w = src_area.width();
        let src_h = src_area.height();
        let max_c = (src_w - 1) as f64;
        let max_l = (src_h - 1) as f64;
        let edge_max_c = (src_w as f64) - 0.5;
        let edge_max_l = (src_h as f64) - 0.5;

        scratch.coord_abs_cols.clear();
        scratch.coord_abs_cols.resize(n, f64::NAN);
        scratch.coord_abs_lines.clear();
        scratch.coord_abs_lines.resize(n, f64::NAN);
        let abs_cols = &mut scratch.coord_abs_cols[..n];
        let abs_lines = &mut scratch.coord_abs_lines[..n];

        let mut min_sx = usize::MAX;
        let mut min_sy = usize::MAX;
        let mut max_sx = 0usize;
        let mut max_sy = 0usize;
        let mut valid_count = 0usize;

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
                valid_count += 1;
            }
        }

        self.local_cols.clear();
        self.local_cols.resize(n, f32::NAN);
        self.local_lines.clear();
        self.local_lines.resize(n, f32::NAN);

        if valid_count == 0 {
            return Ok(());
        }

        let bounds = TileRect::new(min_sx, min_sy, max_sx - min_sx + 1, max_sy - min_sy + 1);
        let ox = bounds.x as f64;
        let oy = bounds.y as f64;
        for i in 0..n {
            let c = abs_cols[i];
            if !c.is_nan() {
                self.local_cols[i] = (c - ox) as f32;
                self.local_lines[i] = (abs_lines[i] - oy) as f32;
            }
        }

        self.src_bounds = Some(bounds);
        self.valid_count = valid_count;
        Ok(())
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
    cal_f32: Vec<f32>,
    blocked_coords: Vec<(usize, usize)>,
    coord_abs_cols: Vec<f64>,
    coord_abs_lines: Vec<f64>,
}

impl ResampleScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Maximum source window pixel count for a single contiguous `read_rect_raw` call
/// in `BandResampler::resample_tile_with_map` (4 Mi pixels = 8 MiB `u16` buffer).
/// Larger/sparser bounding boxes fall back to bounded source-block reads.
const MAX_SINGLE_READ_PIXELS: usize = 4 * 1024 * 1024;

/// Source block edge length (pixels) for bounded fallback reads in `resample_tile_with_map`.
/// Each block read covers at most `(SOURCE_BLOCK_SIZE + 1)^2` pixels (~526 KiB `u16`).
const SOURCE_BLOCK_SIZE: usize = 512;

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

        if bounds.pixel_count() > MAX_SINGLE_READ_PIXELS {
            return self.resample_tile_with_map_blocked(
                map,
                bounds,
                method,
                SOURCE_BLOCK_SIZE,
                scratch,
                out,
            );
        }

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
                if raw_len <= map.valid_count.saturating_mul(2) {
                    scratch.cal_f32.resize(raw_len, 0.0);
                    self.lut
                        .calibrate_slice(raw, &mut scratch.cal_f32[..raw_len]);
                    let cal = &scratch.cal_f32[..raw_len];
                    for i in 0..expected {
                        let lc = map.local_cols[i];
                        if lc.is_nan() {
                            out[i] = f32::NAN;
                        } else {
                            out[i] = sample_bilinear_f32(
                                cal,
                                bw,
                                bh,
                                lc as f64,
                                map.local_lines[i] as f64,
                            );
                        }
                    }
                } else {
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
        let raw_len = bw.checked_mul(bh).ok_or_else(|| {
            ComposatError::Resample(format!("native ratio source window overflow: {bw}x{bh}"))
        })?;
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
                scratch.cal_f32.resize(raw_len, 0.0);
                self.lut
                    .calibrate_slice(raw, &mut scratch.cal_f32[..raw_len]);
                let cal = &scratch.cal_f32[..raw_len];
                let max_x = (bw - 1) as f64;
                let max_y = (bh - 1) as f64;
                let ox = sx0 as f64;
                let oy = sy0 as f64;
                for ly in 0..tile.height {
                    let cy = (map_coord(tile.y + ly, max_sy) - oy).clamp(0.0, max_y);
                    let y0 = cy.floor() as usize;
                    let y1 = (y0 + 1).min(bh - 1);
                    let wy = cy - (y0 as f64);
                    let row0 = y0 * bw;
                    let row1 = y1 * bw;
                    let dst_row = ly * tile.width;
                    for lx in 0..tile.width {
                        let cx = (map_coord(tile.x + lx, max_sx) - ox).clamp(0.0, max_x);
                        let x0 = cx.floor() as usize;
                        let x1 = (x0 + 1).min(bw - 1);
                        let wx = cx - (x0 as f64);
                        out[dst_row + lx] = interpolate_bilinear_f32(
                            cal[row0 + x0],
                            cal[row0 + x1],
                            cal[row1 + x0],
                            cal[row1 + x1],
                            wx,
                            wy,
                        );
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
        self.resample_native_downsample_box_with_limit(
            tile,
            ratio,
            MAX_SINGLE_READ_PIXELS,
            scratch,
            out,
        )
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
            return Err(ComposatError::Resample(
                "native downsample ratio must be > 0".to_string(),
            ));
        }
        let sx0 = tile.x.checked_mul(ratio).ok_or_else(|| {
            ComposatError::Resample(format!(
                "native downsample source x overflow: {} * {ratio}",
                tile.x
            ))
        })?;
        let sy0 = tile.y.checked_mul(ratio).ok_or_else(|| {
            ComposatError::Resample(format!(
                "native downsample source y overflow: {} * {ratio}",
                tile.y
            ))
        })?;
        let bw = tile.width.checked_mul(ratio).ok_or_else(|| {
            ComposatError::Resample(format!(
                "native downsample source width overflow: {} * {ratio}",
                tile.width
            ))
        })?;
        let bh = tile.height.checked_mul(ratio).ok_or_else(|| {
            ComposatError::Resample(format!(
                "native downsample source height overflow: {} * {ratio}",
                tile.height
            ))
        })?;
        if sx0.checked_add(bw).is_none_or(|end| end > self.src_area.width())
            || sy0.checked_add(bh).is_none_or(|end| end > self.src_area.height())
        {
            return Err(ComposatError::Resample(format!(
                "native downsample source rect [{sx0}..+{bw}, {sy0}..+{bh}] exceeds {}x{}",
                self.src_area.width(),
                self.src_area.height(),
            )));
        }
        let px_footprint = ratio.checked_mul(ratio).ok_or_else(|| {
            ComposatError::Resample(format!("native downsample ratio overflow: {ratio}x{ratio}"))
        })?;

        let max_px = max_read_pixels.max(1);
        let (chunk_dst_w, chunk_dst_h) = match bw.checked_mul(ratio) {
            Some(row_src_px) if row_src_px > 0 && row_src_px <= max_px => (
                tile.width,
                (max_px / row_src_px).max(1).min(tile.height),
            ),
            _ => (1.max(max_px / px_footprint).min(tile.width), 1),
        };

        for dy0 in (0..tile.height).step_by(chunk_dst_h) {
            let cur_dh = (tile.height - dy0).min(chunk_dst_h);
            let cur_bh = cur_dh * ratio;
            let cur_sy = sy0 + dy0 * ratio;
            for dx0 in (0..tile.width).step_by(chunk_dst_w) {
                let cur_dw = (tile.width - dx0).min(chunk_dst_w);
                let cur_bw = cur_dw * ratio;
                let cur_sx = sx0 + dx0 * ratio;
                let cur_len = cur_bw.checked_mul(cur_bh).ok_or_else(|| {
                    ComposatError::Resample(format!(
                        "native downsample chunk size overflow: {cur_bw}x{cur_bh}"
                    ))
                })?;

                scratch.raw_u16.resize(cur_len, 0);
                self.source.read_rect_raw(
                    cur_sx,
                    cur_sy,
                    cur_bw,
                    cur_bh,
                    &mut scratch.raw_u16[..cur_len],
                )?;
                let raw = &scratch.raw_u16[..cur_len];

                for ly in 0..cur_dh {
                    let src_y0 = ly * ratio;
                    let dst_row = (dy0 + ly) * tile.width + dx0;
                    for lx in 0..cur_dw {
                        let src_x0 = lx * ratio;
                        let mut sum = 0.0f64;
                        let mut valid = 0usize;
                        for ky in 0..ratio {
                            let row_off = (src_y0 + ky) * cur_bw + src_x0;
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
            }
        }
        Ok(())
    }

    /// Fallback for large/sparse inverse-projection bounding boxes.
    ///
    /// Groups valid destination pixels by `block_size × block_size` source block so each
    /// `read_rect_raw` call and `scratch.raw_u16` allocation stays bounded by
    /// `(block_size + 1)^2` pixels while skipping empty interior blocks completely.
    fn resample_tile_with_map_blocked(
        &self,
        map: &TileCoordMap,
        bounds: TileRect,
        method: ResampleMethod,
        block_size: usize,
        scratch: &mut ResampleScratch,
        out: &mut [f32],
    ) -> Result<()> {
        let bw = bounds.width;
        let bh = bounds.height;
        let nbx = bw.div_ceil(block_size);
        let max_x_i = (bw - 1) as isize;
        let max_y_i = (bh - 1) as isize;
        let max_x_f = (bw - 1) as f64;
        let max_y_f = (bh - 1) as f64;

        out.fill(f32::NAN);

        scratch.blocked_coords.clear();
        for i in 0..map.local_cols.len() {
            let lc = map.local_cols[i];
            if lc.is_nan() {
                continue;
            }
            let ll = map.local_lines[i];
            let (sx, sy) = match method {
                ResampleMethod::Nearest => (
                    (lc.round() as isize).clamp(0, max_x_i) as usize,
                    (ll.round() as isize).clamp(0, max_y_i) as usize,
                ),
                ResampleMethod::Bilinear => (
                    (lc as f64).clamp(0.0, max_x_f).floor() as usize,
                    (ll as f64).clamp(0.0, max_y_f).floor() as usize,
                ),
            };
            let bid = (sy / block_size) * nbx + (sx / block_size);
            scratch.blocked_coords.push((bid, i));
        }

        if scratch.blocked_coords.is_empty() {
            return Ok(());
        }

        scratch.blocked_coords.sort_unstable_by_key(|&(bid, _)| bid);
        let entries = &scratch.blocked_coords;

        let mut start = 0;
        while start < entries.len() {
            let bid = entries[start].0;
            let mut end = start + 1;
            while end < entries.len() && entries[end].0 == bid {
                end += 1;
            }
            let run = &entries[start..end];

            let mut min_x = usize::MAX;
            let mut min_y = usize::MAX;
            let mut max_x = 0usize;
            let mut max_y = 0usize;
            for &(_, idx) in run {
                let lc = map.local_cols[idx];
                let ll = map.local_lines[idx];
                let (x0, y0, x1, y1) = match method {
                    ResampleMethod::Nearest => {
                        let ix = (lc.round() as isize).clamp(0, max_x_i) as usize;
                        let iy = (ll.round() as isize).clamp(0, max_y_i) as usize;
                        (ix, iy, ix, iy)
                    }
                    ResampleMethod::Bilinear => {
                        let ix0 = (lc as f64).clamp(0.0, max_x_f).floor() as usize;
                        let iy0 = (ll as f64).clamp(0.0, max_y_f).floor() as usize;
                        (ix0, iy0, (ix0 + 1).min(bw - 1), (iy0 + 1).min(bh - 1))
                    }
                };
                min_x = min_x.min(x0);
                min_y = min_y.min(y0);
                max_x = max_x.max(x1);
                max_y = max_y.max(y1);
            }

            let rw = max_x - min_x + 1;
            let rh = max_y - min_y + 1;
            let raw_len = rw * rh;
            scratch.raw_u16.resize(raw_len, 0);
            self.source.read_rect_raw(
                bounds.x + min_x,
                bounds.y + min_y,
                rw,
                rh,
                &mut scratch.raw_u16[..raw_len],
            )?;
            let raw = &scratch.raw_u16[..raw_len];

            match method {
                ResampleMethod::Nearest => {
                    for &(_, idx) in run {
                        let ix = (map.local_cols[idx].round() as isize).clamp(0, max_x_i) as usize
                            - min_x;
                        let iy = (map.local_lines[idx].round() as isize).clamp(0, max_y_i) as usize
                            - min_y;
                        out[idx] = self.lut.calibrate_pixel(raw[iy * rw + ix]);
                    }
                }
                ResampleMethod::Bilinear => {
                    let ox = min_x as f64;
                    let oy = min_y as f64;
                    if raw_len <= run.len().saturating_mul(2) {
                        scratch.cal_f32.resize(raw_len, 0.0);
                        self.lut
                            .calibrate_slice(raw, &mut scratch.cal_f32[..raw_len]);
                        let cal = &scratch.cal_f32[..raw_len];
                        for &(_, idx) in run {
                            let cx = (map.local_cols[idx] as f64).clamp(0.0, max_x_f) - ox;
                            let cy = (map.local_lines[idx] as f64).clamp(0.0, max_y_f) - oy;
                            out[idx] = sample_bilinear_f32(cal, rw, rh, cx, cy);
                        }
                    } else {
                        for &(_, idx) in run {
                            let cx = (map.local_cols[idx] as f64).clamp(0.0, max_x_f) - ox;
                            let cy = (map.local_lines[idx] as f64).clamp(0.0, max_y_f) - oy;
                            out[idx] = sample_bilinear_u16_lut(raw, rw, rh, cx, cy, &self.lut);
                        }
                    }
                }
            }

            start = end;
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

/// NaN-safe bilinear interpolation from four pre-calibrated corner samples.
///
/// When all 4 neighbors are finite, computes standard bilinear interpolation.
/// At Space Mask / error boundaries, preserves `NaN` if the nearest corner is `NaN`;
/// otherwise renormalizes weights across the finite neighbors.
#[inline]
fn interpolate_bilinear_f32(
    v00: f32,
    v10: f32,
    v01: f32,
    v11: f32,
    wx: f64,
    wy: f64,
) -> f32 {
    let v00 = v00 as f64;
    let v10 = v10 as f64;
    let v01 = v01 as f64;
    let v11 = v11 as f64;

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

/// NaN-safe bilinear sample over a pre-calibrated local `f32` window.
#[inline]
fn sample_bilinear_f32(cal: &[f32], bw: usize, bh: usize, lx: f64, ly: f64) -> f32 {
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

    let row0 = y0 * bw;
    let row1 = y1 * bw;
    interpolate_bilinear_f32(
        cal[row0 + x0],
        cal[row0 + x1],
        cal[row1 + x0],
        cal[row1 + x1],
        wx,
        wy,
    )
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

    let row0 = y0 * bw;
    let row1 = y1 * bw;
    interpolate_bilinear_f32(
        lut.calibrate_pixel(raw[row0 + x0]),
        lut.calibrate_pixel(raw[row0 + x1]),
        lut.calibrate_pixel(raw[row1 + x0]),
        lut.calibrate_pixel(raw[row1 + x1]),
        wx,
        wy,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::band::{BandMeta, PhysicalQuantity};

    struct MockBandSource {
        meta: BandMeta,
        reads: Mutex<Vec<TileRect>>,
    }

    impl MockBandSource {
        fn new(width: usize, height: usize) -> Self {
            let area = AreaDefinition::from_proj4(
                "mock",
                "EPSG:4326",
                width,
                height,
                [0.0, 0.0, width as f64, height as f64],
            )
            .unwrap();
            let meta = BandMeta {
                key: BandKey::new("B01"),
                area,
                central_wavelength_um: 0.64,
                nominal_resolution_m: 1000,
                quantity: PhysicalQuantity::ReflectancePercent,
            };
            Self {
                meta,
                reads: Mutex::new(Vec::new()),
            }
        }

        fn pixel_dn(sx: usize, sy: usize) -> u16 {
            // Periodic Space Mask pixels to exercise NaN-safe interpolation across blocks.
            if (sx + sy * 3) % 17 == 0 {
                65534
            } else {
                ((sx * 7 + sy * 13) % 1000) as u16
            }
        }

        fn take_reads(&self) -> Vec<TileRect> {
            std::mem::take(&mut *self.reads.lock().unwrap())
        }
    }

    impl BandSource for MockBandSource {
        fn meta(&self) -> &BandMeta {
            &self.meta
        }

        fn read_rect_raw(
            &self,
            x: usize,
            y: usize,
            w: usize,
            h: usize,
            dst: &mut [u16],
        ) -> Result<()> {
            self.reads.lock().unwrap().push(TileRect::new(x, y, w, h));
            for ly in 0..h {
                for lx in 0..w {
                    dst[ly * w + lx] = Self::pixel_dn(x + lx, y + ly);
                }
            }
            Ok(())
        }

        fn build_calibrator(
            &self,
            _mode: CalibMode,
            _target: CalibrationTarget,
        ) -> Result<CalibrationLut> {
            Ok(CalibrationLut::from_fn(
                self.meta.key.clone(),
                self.meta.quantity,
                |c| if c == 65534 { f32::NAN } else { c as f32 * 0.1 },
            ))
        }
    }

    fn make_resampler(width: usize, height: usize) -> (Arc<MockBandSource>, BandResampler) {
        let src = Arc::new(MockBandSource::new(width, height));
        let lut = src
            .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
            .unwrap();
        let resampler = BandResampler {
            source: Arc::clone(&src) as Arc<dyn BandSource>,
            band: src.meta.key.clone(),
            src_area: src.meta.area.clone(),
            lut,
        };
        (src, resampler)
    }

    #[test]
    fn blocked_fallback_matches_single_read_bit_exact() {
        let (_src, resampler) = make_resampler(256, 256);
        let samples: &[(f32, f32)] = &[
            (0.0, 0.0),
            (0.5, 0.5),
            (31.7, 15.2),
            (32.0, 31.9),
            (31.99, 32.01),
            (63.5, 63.5),
            (f32::NAN, f32::NAN),
            (127.3, 200.8),
            (191.6, 31.4),
            (254.6, 254.8),
            (255.0, 255.0),
            (0.0, 255.0),
            (255.0, 0.0),
            (f32::NAN, f32::NAN),
            (17.0, 0.0), // Space Mask hit
            (16.6, 0.2), // Adjacent to Space Mask
        ];
        let tile = TileRect::new(0, 0, 4, 4);
        assert_eq!(samples.len(), tile.pixel_count());
        let map = TileCoordMap {
            tile,
            src_bounds: Some(TileRect::new(0, 0, 256, 256)),
            local_cols: samples.iter().map(|&(c, _)| c).collect(),
            local_lines: samples.iter().map(|&(_, l)| l).collect(),
            valid_count: samples.iter().filter(|&&(c, _)| !c.is_nan()).count(),
        };

        for method in [ResampleMethod::Nearest, ResampleMethod::Bilinear] {
            let mut scratch_single = ResampleScratch::new();
            let mut scratch_blocked = ResampleScratch::new();
            let mut out_single = vec![0.0f32; tile.pixel_count()];
            let mut out_blocked = vec![0.0f32; tile.pixel_count()];

            resampler
                .resample_tile_with_map(&map, method, &mut scratch_single, &mut out_single)
                .unwrap();
            resampler
                .resample_tile_with_map_blocked(
                    &map,
                    map.src_bounds.unwrap(),
                    method,
                    32,
                    &mut scratch_blocked,
                    &mut out_blocked,
                )
                .unwrap();

            for (i, (&a, &b)) in out_single.iter().zip(out_blocked.iter()).enumerate() {
                assert!(
                    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
                    "method={method:?} idx={i}: single={a} ({:#x}) vs blocked={b} ({:#x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
    }

    #[test]
    fn large_sparse_bounds_uses_bounded_blocked_reads() {
        let dim = 4096usize;
        assert!(dim * dim > MAX_SINGLE_READ_PIXELS);
        let (src, resampler) = make_resampler(dim, dim);
        let samples: &[(f32, f32)] = &[
            (0.25, 0.75),
            (4094.6, 4094.2),
            (f32::NAN, f32::NAN),
            (4095.0, 0.0),
            (0.0, 4095.0),
            (f32::NAN, f32::NAN),
        ];
        let tile = TileRect::new(0, 0, 3, 2);
        let bounds = TileRect::new(0, 0, dim, dim);
        let map = TileCoordMap {
            tile,
            src_bounds: Some(bounds),
            local_cols: samples.iter().map(|&(c, _)| c).collect(),
            local_lines: samples.iter().map(|&(_, l)| l).collect(),
            valid_count: samples.iter().filter(|&&(c, _)| !c.is_nan()).count(),
        };

        let max_block_buf = (SOURCE_BLOCK_SIZE + 1) * (SOURCE_BLOCK_SIZE + 1);
        for method in [ResampleMethod::Bilinear, ResampleMethod::Nearest] {
            let _ = src.take_reads();
            let mut scratch = ResampleScratch::new();
            let mut out = vec![0.0f32; tile.pixel_count()];
            resampler
                .resample_tile_with_map(&map, method, &mut scratch, &mut out)
                .unwrap();

            let reads = src.take_reads();
            assert_eq!(reads.len(), 4, "expected 4 corner block reads for {method:?}");
            for r in &reads {
                assert!(
                    r.width <= SOURCE_BLOCK_SIZE + 1 && r.height <= SOURCE_BLOCK_SIZE + 1,
                    "oversized block read {r:?}"
                );
                assert!(
                    r.pixel_count() <= 4,
                    "expected isolated corner read <= 4 px, got {r:?}"
                );
            }
            assert!(
                scratch.raw_u16.capacity() <= max_block_buf,
                "scratch buffer grew beyond bound: {} > {max_block_buf}",
                scratch.raw_u16.capacity()
            );

            for (i, &(lc, ll)) in samples.iter().enumerate() {
                if lc.is_nan() {
                    assert!(out[i].is_nan(), "slot {i} expected NaN, got {}", out[i]);
                } else {
                    let expected = match method {
                        ResampleMethod::Nearest => {
                            let ix = (lc.round() as isize).clamp(0, (dim - 1) as isize) as usize;
                            let iy = (ll.round() as isize).clamp(0, (dim - 1) as isize) as usize;
                            resampler.lut.calibrate_pixel(MockBandSource::pixel_dn(ix, iy))
                        }
                        ResampleMethod::Bilinear => {
                            let ix0 = (lc as f64).floor() as usize;
                            let iy0 = (ll as f64).floor() as usize;
                            let ix1 = (ix0 + 1).min(dim - 1);
                            let iy1 = (iy0 + 1).min(dim - 1);
                            let rw = ix1 - ix0 + 1;
                            let rh = iy1 - iy0 + 1;
                            let mut mini = vec![0u16; rw * rh];
                            for ly in 0..rh {
                                for lx in 0..rw {
                                    mini[ly * rw + lx] =
                                        MockBandSource::pixel_dn(ix0 + lx, iy0 + ly);
                                }
                            }
                            sample_bilinear_u16_lut(
                                &mini,
                                rw,
                                rh,
                                lc as f64 - ix0 as f64,
                                ll as f64 - iy0 as f64,
                                &resampler.lut,
                            )
                        }
                    };
                    assert!(
                        (out[i].is_nan() && expected.is_nan())
                            || out[i].to_bits() == expected.to_bits(),
                        "method={method:?} slot {i}: got {}, expected {expected}",
                        out[i]
                    );
                }
            }
        }
    }

    #[test]
    fn native_downsample_box_chunked_matches_single_read_bit_exact() {
        let ratio = 4usize;
        let dim = 128usize;
        let (src, resampler) = make_resampler(dim, dim);
        let tile = TileRect::new(0, 0, dim / ratio, dim / ratio);
        let n = tile.pixel_count();

        let _ = src.take_reads();
        let mut scratch_full = ResampleScratch::new();
        let mut out_full = vec![0.0f32; n];
        resampler
            .resample_native_downsample_box_with_limit(
                tile,
                ratio,
                MAX_SINGLE_READ_PIXELS,
                &mut scratch_full,
                &mut out_full,
            )
            .unwrap();
        let full_reads = src.take_reads();
        assert_eq!(full_reads.len(), 1);

        // (a) Row-chunking limit: one destination row = 128 * 4 = 512 src px -> 2 rows per chunk = 1024 px.
        let row_limit = 1024usize;
        let mut scratch_row = ResampleScratch::new();
        let mut out_row = vec![0.0f32; n];
        resampler
            .resample_native_downsample_box_with_limit(
                tile,
                ratio,
                row_limit,
                &mut scratch_row,
                &mut out_row,
            )
            .unwrap();
        let row_reads = src.take_reads();
        assert!(row_reads.len() > 1);
        for r in &row_reads {
            assert!(r.pixel_count() <= row_limit, "oversized row read {r:?}");
        }
        assert!(
            scratch_row.raw_u16.capacity() <= row_limit,
            "row scratch exceeded limit: {}",
            scratch_row.raw_u16.capacity()
        );

        // (b) Row + col chunking limit: smaller than 1 full row (512 px), fits 5 dst cols (5 * 16 = 80 <= 90).
        let rc_limit = 90usize;
        let mut scratch_rc = ResampleScratch::new();
        let mut out_rc = vec![0.0f32; n];
        resampler
            .resample_native_downsample_box_with_limit(
                tile,
                ratio,
                rc_limit,
                &mut scratch_rc,
                &mut out_rc,
            )
            .unwrap();
        let rc_reads = src.take_reads();
        assert!(rc_reads.len() > row_reads.len());
        for r in &rc_reads {
            assert!(r.pixel_count() <= rc_limit, "oversized rc read {r:?}");
        }
        assert!(
            scratch_rc.raw_u16.capacity() <= rc_limit,
            "rc scratch exceeded limit: {}",
            scratch_rc.raw_u16.capacity()
        );

        for (label, got) in [("row", &out_row), ("row_col", &out_rc)] {
            for (i, (&exp, &act)) in out_full.iter().zip(got.iter()).enumerate() {
                assert!(
                    (exp.is_nan() && act.is_nan()) || exp.to_bits() == act.to_bits(),
                    "{label} mismatch at idx {i}: exp={exp} act={act}"
                );
            }
        }
    }

    #[test]
    fn native_downsample_box_rejects_overflow_and_oob() {
        let (_src, resampler) = make_resampler(64, 64);
        let mut scratch = ResampleScratch::new();
        let mut out = vec![0.0f32; 16];

        assert!(matches!(
            resampler.resample_native_downsample_box(
                TileRect::new(0, 0, 4, 4),
                0,
                &mut scratch,
                &mut out,
            ),
            Err(ComposatError::Resample(_))
        ));
        assert!(matches!(
            resampler.resample_native_downsample_box(
                TileRect::new(0, 0, 4, 4),
                usize::MAX,
                &mut scratch,
                &mut out,
            ),
            Err(ComposatError::Resample(_))
        ));
        assert!(matches!(
            resampler.resample_native_downsample_box(
                TileRect::new(15, 0, 4, 4),
                4,
                &mut scratch,
                &mut out,
            ),
            Err(ComposatError::Resample(_))
        ));
    }

    #[test]
    fn native_upsample_bilinear_precalibrated_matches_lut_bit_exact_and_reuses_scratch() {
        let src_dim = 48usize;
        let (_src, resampler) = make_resampler(src_dim, src_dim);
        let max_sx = (src_dim - 1) as f64;
        let max_sy = (src_dim - 1) as f64;
        let mut scratch = ResampleScratch::new();
        let mut prev_ptr: Option<*const f32> = None;
        let mut prev_cap = 0usize;

        for ratio in [2usize, 4usize] {
            let r_f = ratio as f64;
            let tile = TileRect::new(5, 7, 29, 23);
            let mut out = vec![0.0f32; tile.pixel_count()];
            resampler
                .resample_native_ratio(tile, ratio, true, ResampleMethod::Bilinear, &mut scratch, &mut out)
                .unwrap();

            if let Some(p) = prev_ptr {
                assert_eq!(
                    scratch.cal_f32.as_ptr(),
                    p,
                    "expected scratch.cal_f32 allocation to be reused across ratio={ratio}"
                );
                assert_eq!(scratch.cal_f32.capacity(), prev_cap);
            }
            prev_ptr = Some(scratch.cal_f32.as_ptr());
            prev_cap = scratch.cal_f32.capacity();

            // Reference using full source window and per-pixel LUT bilinear lookup.
            let mut full_raw = vec![0u16; src_dim * src_dim];
            resampler
                .source
                .read_rect_raw(0, 0, src_dim, src_dim, &mut full_raw)
                .unwrap();
            for ly in 0..tile.height {
                let sy = (((tile.y + ly) as f64 + 0.5) / r_f - 0.5).clamp(0.0, max_sy);
                for lx in 0..tile.width {
                    let sx = (((tile.x + lx) as f64 + 0.5) / r_f - 0.5).clamp(0.0, max_sx);
                    let expected = sample_bilinear_u16_lut(
                        &full_raw,
                        src_dim,
                        src_dim,
                        sx,
                        sy,
                        &resampler.lut,
                    );
                    let got = out[ly * tile.width + lx];
                    assert!(
                        (got.is_nan() && expected.is_nan()) || got.to_bits() == expected.to_bits(),
                        "ratio={ratio} ({lx},{ly}): got={got} ({:#x}) vs expected={expected} ({:#x})",
                        got.to_bits(),
                        expected.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn blocked_fallback_reuses_scratch_blocked_coords() {
        let (_src, resampler) = make_resampler(256, 256);
        let samples: &[(f32, f32)] = &[
            (1.2, 3.4),
            (40.5, 10.2),
            (90.1, 120.7),
            (200.4, 210.9),
            (f32::NAN, f32::NAN),
            (254.0, 12.0),
            (12.0, 254.0),
            (128.5, 128.5),
            (64.2, 64.2),
        ];
        let tile = TileRect::new(0, 0, 3, 3);
        let bounds = TileRect::new(0, 0, 256, 256);
        let map = TileCoordMap {
            tile,
            src_bounds: Some(bounds),
            local_cols: samples.iter().map(|&(c, _)| c).collect(),
            local_lines: samples.iter().map(|&(_, l)| l).collect(),
            valid_count: samples.iter().filter(|&&(c, _)| !c.is_nan()).count(),
        };

        let mut scratch = ResampleScratch::new();
        let mut out1 = vec![0.0f32; tile.pixel_count()];
        let mut out2 = vec![0.0f32; tile.pixel_count()];
        resampler
            .resample_tile_with_map_blocked(
                &map,
                bounds,
                ResampleMethod::Bilinear,
                32,
                &mut scratch,
                &mut out1,
            )
            .unwrap();
        let ptr_after_first = scratch.blocked_coords.as_ptr();
        let cap_after_first = scratch.blocked_coords.capacity();
        assert!(cap_after_first >= map.valid_count);

        resampler
            .resample_tile_with_map_blocked(
                &map,
                bounds,
                ResampleMethod::Bilinear,
                32,
                &mut scratch,
                &mut out2,
            )
            .unwrap();
        assert_eq!(scratch.blocked_coords.as_ptr(), ptr_after_first);
        assert_eq!(scratch.blocked_coords.capacity(), cap_after_first);
        for (i, (&a, &b)) in out1.iter().zip(out2.iter()).enumerate() {
            assert!(
                (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
                "idx={i}: out1={a} vs out2={b}"
            );
        }
    }

    #[test]
    fn tile_coord_map_compute_into_matches_compute_and_reuses_buffers() {
        let src_area =
            AreaDefinition::from_lonlat_bbox("src", "EPSG:4326", [100.0, 0.0, 120.0, 20.0], 64, 64)
                .unwrap();
        let dst_valid =
            AreaDefinition::from_lonlat_bbox("dst_in", "EPSG:4326", [102.0, 2.0, 118.0, 18.0], 16, 12)
                .unwrap();
        let dst_off =
            AreaDefinition::from_lonlat_bbox("dst_off", "EPSG:4326", [-50.0, -40.0, -30.0, -20.0], 16, 12)
                .unwrap();
        let tile = TileRect::new(0, 0, 16, 12);

        let mut map = TileCoordMap::empty();
        let mut scratch = ResampleScratch::new();

        map.compute_into_with_scratch(&src_area, &dst_valid, tile, ResampleMethod::Bilinear, &mut scratch)
            .unwrap();
        let cols_ptr = map.local_cols.as_ptr();
        let lines_ptr = map.local_lines.as_ptr();
        let abs_cols_ptr = scratch.coord_abs_cols.as_ptr();
        let abs_lines_ptr = scratch.coord_abs_lines.as_ptr();
        let cols_cap = map.local_cols.capacity();
        let lines_cap = map.local_lines.capacity();
        let abs_cols_cap = scratch.coord_abs_cols.capacity();
        let abs_lines_cap = scratch.coord_abs_lines.capacity();

        let ref_valid = TileCoordMap::compute(&src_area, &dst_valid, tile, ResampleMethod::Bilinear).unwrap();
        assert_eq!(map.src_bounds, ref_valid.src_bounds);
        assert_eq!(map.valid_count, ref_valid.valid_count);
        for (&a, &b) in map.local_cols.iter().zip(ref_valid.local_cols.iter()) {
            assert!((a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits());
        }
        for (&a, &b) in map.local_lines.iter().zip(ref_valid.local_lines.iter()) {
            assert!((a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits());
        }

        // Reuse for an off-grid tile (must clear bounds/valid_count without reallocating).
        map.compute_into_with_scratch(&src_area, &dst_off, tile, ResampleMethod::Bilinear, &mut scratch)
            .unwrap();
        assert_eq!(map.src_bounds, None);
        assert_eq!(map.valid_count, 0);
        assert!(map.local_cols.iter().all(|v| v.is_nan()));
        assert!(map.local_lines.iter().all(|v| v.is_nan()));
        assert_eq!(map.local_cols.as_ptr(), cols_ptr);
        assert_eq!(map.local_lines.as_ptr(), lines_ptr);
        assert_eq!(scratch.coord_abs_cols.as_ptr(), abs_cols_ptr);
        assert_eq!(scratch.coord_abs_lines.as_ptr(), abs_lines_ptr);
        assert_eq!(map.local_cols.capacity(), cols_cap);
        assert_eq!(map.local_lines.capacity(), lines_cap);
        assert_eq!(scratch.coord_abs_cols.capacity(), abs_cols_cap);
        assert_eq!(scratch.coord_abs_lines.capacity(), abs_lines_cap);
    }
}

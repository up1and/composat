use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use quick_cache::sync::{Cache as QuickCache, DefaultLifecycle, GuardResult};
use quick_cache::{DefaultHashBuilder, OptionsBuilder, Weighter};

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

/// Coarse-grid stride (pixels) used for the initial inverse-projection lattice.
const COARSE_STEP_LARGE: usize = 16;
/// Cell span threshold (pixels) at or below which `refine_cell` falls back to exact projection.
const MIN_SUBDIV_SPAN: usize = 2;
/// Maximum allowed approximation error in source pixels (tighter than `< 0.01 px`).
const COARSE_ERR_TOL: f64 = 0.004;

#[derive(Copy, Clone, Debug)]
enum CoarseNode {
    /// `dst_area.pixel_to_lonlat` returned `None`.
    DstNone,
    /// `dst_area` produced `(lon, lat)`, but `src_area.lonlat_to_pixel` returned `None` or non-finite.
    SrcNone,
    /// Both projections returned finite source coordinates (may lie outside `src_area`).
    Projected { col: f64, line: f64 },
}

impl CoarseNode {
    #[inline]
    fn interior(self, max_c: f64, max_l: f64) -> Option<(f64, f64)> {
        match self {
            Self::Projected { col, line }
                if col >= 0.0 && col <= max_c && line >= 0.0 && line <= max_l =>
            {
                Some((col, line))
            }
            _ => None,
        }
    }
}

struct GridCtx<'a> {
    src_area: &'a AreaDefinition,
    dst_area: &'a AreaDefinition,
    tile: TileRect,
    src_w: usize,
    src_h: usize,
    max_c: f64,
    max_l: f64,
    edge_max_c: f64,
    edge_max_l: f64,
}

impl<'a> GridCtx<'a> {
    #[inline]
    fn new(src_area: &'a AreaDefinition, dst_area: &'a AreaDefinition, tile: TileRect) -> Self {
        let (src_w, src_h) = (src_area.width(), src_area.height());
        Self {
            src_area,
            dst_area,
            tile,
            src_w,
            src_h,
            max_c: (src_w - 1) as f64,
            max_l: (src_h - 1) as f64,
            edge_max_c: (src_w as f64) - 0.5,
            edge_max_l: (src_h as f64) - 0.5,
        }
    }

    #[inline]
    fn sample(&self, lx: usize, ly: usize) -> CoarseNode {
        let Some((lon, lat)) =
            self.dst_area.pixel_to_lonlat((self.tile.x + lx) as f64, (self.tile.y + ly) as f64)
        else {
            return CoarseNode::DstNone;
        };
        let Some((sc, sl)) = self.src_area.lonlat_to_pixel(lon, lat) else {
            return CoarseNode::SrcNone;
        };
        if !sc.is_finite() || !sl.is_finite() {
            return CoarseNode::SrcNone;
        }
        CoarseNode::Projected { col: sc, line: sl }
    }
}

#[derive(Copy, Clone, Debug)]
struct BilinearCell {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    x_end: usize,
    y_end: usize,
    c00: f64,
    c10: f64,
    c01: f64,
    c11: f64,
    l00: f64,
    l10: f64,
    l01: f64,
    l11: f64,
}

#[inline]
fn fill_coarse_axis(dim: usize, step: usize, out: &mut Vec<usize>) {
    out.clear();
    let step = step.max(1);
    let mut pos = 0usize;
    while pos < dim - 1 {
        out.push(pos);
        pos += step;
    }
    out.push(dim - 1);
}

/// Exact fast-skip when all 4 corners lie off the Earth disk in the same GEOS quadrant.
#[inline]
fn all_corners_off_geos_disk(
    ctx: &GridCtx<'_>,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    corners: [CoarseNode; 4],
) -> bool {
    if !corners.iter().all(|n| matches!(n, CoarseNode::DstNone)) {
        return false;
    }
    let Some(dg) = ctx.dst_area.projection().as_geos() else {
        return false;
    };
    let (xa, ya) = dg.pixel_to_scan_rad((ctx.tile.x + x0) as f64, (ctx.tile.y + y0) as f64);
    let (xb, yb) = dg.pixel_to_scan_rad((ctx.tile.x + x1) as f64, (ctx.tile.y + y1) as f64);
    xa * xb > 0.0 && ya * yb > 0.0
}

struct MapAccum {
    min_sx: usize,
    min_sy: usize,
    max_sx: usize,
    max_sy: usize,
    valid_count: usize,
}

impl MapAccum {
    #[inline]
    fn new() -> Self {
        Self {
            min_sx: usize::MAX,
            min_sy: usize::MAX,
            max_sx: 0,
            max_sy: 0,
            valid_count: 0,
        }
    }

    #[inline]
    fn update_bounds(
        &mut self,
        c_min: f64,
        l_min: f64,
        c_max: f64,
        l_max: f64,
        src_w: usize,
        src_h: usize,
    ) {
        let (ix0, iy0, _, _) =
            coord_footprint(c_min, l_min, src_w, src_h, ResampleMethod::Bilinear);
        let (_, _, ix1, iy1) =
            coord_footprint(c_max, l_max, src_w, src_h, ResampleMethod::Bilinear);
        self.min_sx = self.min_sx.min(ix0);
        self.min_sy = self.min_sy.min(iy0);
        self.max_sx = self.max_sx.max(ix1);
        self.max_sy = self.max_sy.max(iy1);
    }

    #[inline]
    fn add_bilinear_cell(
        &mut self,
        cell: BilinearCell,
        src_w: usize,
        src_h: usize,
        cells: &mut Vec<BilinearCell>,
    ) {
        let c_min = cell.c00.min(cell.c10).min(cell.c01).min(cell.c11);
        let c_max = cell.c00.max(cell.c10).max(cell.c01).max(cell.c11);
        let l_min = cell.l00.min(cell.l10).min(cell.l01).min(cell.l11);
        let l_max = cell.l00.max(cell.l10).max(cell.l01).max(cell.l11);
        self.update_bounds(c_min, l_min, c_max, l_max, src_w, src_h);
        self.valid_count += (cell.x_end - cell.x0) * (cell.y_end - cell.y0);
        cells.push(cell);
    }

    fn eval_exact_rect(
        &mut self,
        ctx: &GridCtx<'_>,
        x0: usize,
        y0: usize,
        x_end: usize,
        y_end: usize,
        exact_pixels: &mut Vec<(usize, f64, f64)>,
    ) {
        for ly in y0..y_end {
            let py = (ctx.tile.y + ly) as f64;
            let row_off = ly * ctx.tile.width;
            for lx in x0..x_end {
                let Some((lon, lat)) = ctx.dst_area.pixel_to_lonlat((ctx.tile.x + lx) as f64, py) else {
                    continue;
                };
                let Some((sc, sl)) = ctx.src_area.lonlat_to_pixel(lon, lat) else {
                    continue;
                };
                if !sc.is_finite()
                    || !sl.is_finite()
                    || sc < -0.5
                    || sc > ctx.edge_max_c
                    || sl < -0.5
                    || sl > ctx.edge_max_l
                {
                    continue;
                }
                let (cc, cl) = (sc.clamp(0.0, ctx.max_c), sl.clamp(0.0, ctx.max_l));
                exact_pixels.push((row_off + lx, cc, cl));
                let (ix0, iy0, ix1, iy1) =
                    coord_footprint(cc, cl, ctx.src_w, ctx.src_h, ResampleMethod::Bilinear);
                self.min_sx = self.min_sx.min(ix0);
                self.min_sy = self.min_sy.min(iy0);
                self.max_sx = self.max_sx.max(ix1);
                self.max_sy = self.max_sy.max(iy1);
                self.valid_count += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn refine_cell(
    ctx: &GridCtx<'_>,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    x_end: usize,
    y_end: usize,
    corners: [CoarseNode; 4],
    accum: &mut MapAccum,
    cells: &mut Vec<BilinearCell>,
    exact_pixels: &mut Vec<(usize, f64, f64)>,
) {
    let [n00, n10, n01, n11] = corners;
    if all_corners_off_geos_disk(ctx, x0, y0, x1, y1, corners) {
        return;
    }
    if x1 - x0 <= MIN_SUBDIV_SPAN || y1 - y0 <= MIN_SUBDIV_SPAN {
        accum.eval_exact_rect(ctx, x0, y0, x_end, y_end, exact_pixels);
        return;
    }

    let xm = x0 + (x1 - x0) / 2;
    let ym = y0 + (y1 - y0) / 2;
    let m_top = ctx.sample(xm, y0);
    let m_bot = ctx.sample(xm, y1);
    let m_left = ctx.sample(x0, ym);
    let m_right = ctx.sample(x1, ym);
    let m_center = ctx.sample(xm, ym);

    if let (
        Some(p00), Some(p10), Some(p01), Some(p11),
        Some(pt), Some(pb), Some(pl), Some(pr), Some(pc),
    ) = (
        n00.interior(ctx.max_c, ctx.max_l),
        n10.interior(ctx.max_c, ctx.max_l),
        n01.interior(ctx.max_c, ctx.max_l),
        n11.interior(ctx.max_c, ctx.max_l),
        m_top.interior(ctx.max_c, ctx.max_l),
        m_bot.interior(ctx.max_c, ctx.max_l),
        m_left.interior(ctx.max_c, ctx.max_l),
        m_right.interior(ctx.max_c, ctx.max_l),
        m_center.interior(ctx.max_c, ctx.max_l),
    ) {
        let ux = (xm - x0) as f64 / (x1 - x0) as f64;
        let uy = (ym - y0) as f64 / (y1 - y0) as f64;
        let err_lerp = |m: (f64, f64), a: (f64, f64), b: (f64, f64), t: f64| -> (f64, f64) {
            ((m.0 - (a.0 + t * (b.0 - a.0))).abs(), (m.1 - (a.1 + t * (b.1 - a.1))).abs())
        };
        let e_top = err_lerp(pt, p00, p10, ux);
        let e_bot = err_lerp(pb, p01, p11, ux);
        let e_left = err_lerp(pl, p00, p01, uy);
        let e_right = err_lerp(pr, p10, p11, uy);
        let e_mid_h = err_lerp(pc, pl, pr, ux);
        let e_mid_v = err_lerp(pc, pt, pb, uy);
        let bilerp_c = (1.0 - ux) * (1.0 - uy) * p00.0 + ux * (1.0 - uy) * p10.0
            + (1.0 - ux) * uy * p01.0 + ux * uy * p11.0;
        let bilerp_l = (1.0 - ux) * (1.0 - uy) * p00.1 + ux * (1.0 - uy) * p10.1
            + (1.0 - ux) * uy * p01.1 + ux * uy * p11.1;
        let e_center = ((pc.0 - bilerp_c).abs(), (pc.1 - bilerp_l).abs());

        let ex_c = e_top.0.max(e_bot.0).max(e_mid_h.0);
        let ey_c = e_left.0.max(e_right.0).max(e_mid_v.0);
        let ex_l = e_top.1.max(e_bot.1).max(e_mid_h.1);
        let ey_l = e_left.1.max(e_right.1).max(e_mid_v.1);

        let max_src_span = (p10.0 - p00.0)
            .abs()
            .max((p11.0 - p01.0).abs())
            .max((p01.0 - p00.0).abs())
            .max((p11.0 - p10.0).abs())
            .max((p10.1 - p00.1).abs())
            .max((p11.1 - p01.1).abs())
            .max((p01.1 - p00.1).abs())
            .max((p11.1 - p10.1).abs());
        let min_src_dim = ctx.src_w.min(ctx.src_h) as f64;
        let cubic_safe = 0.02 * max_src_span * max_src_span * max_src_span
            <= COARSE_ERR_TOL * min_src_dim * min_src_dim;
        let child_tol = 2.0 * COARSE_ERR_TOL;
        if cubic_safe
            && ex_c + ey_c <= child_tol
            && ex_l + ey_l <= child_tol
            && e_center.0 <= child_tol
            && e_center.1 <= child_tol
        {
            for cell in [
                BilinearCell { x0, y0, x1: xm, y1: ym, x_end: xm, y_end: ym, c00: p00.0, c10: pt.0, c01: pl.0, c11: pc.0, l00: p00.1, l10: pt.1, l01: pl.1, l11: pc.1 },
                BilinearCell { x0: xm, y0, x1, y1: ym, x_end, y_end: ym, c00: pt.0, c10: p10.0, c01: pc.0, c11: pr.0, l00: pt.1, l10: p10.1, l01: pc.1, l11: pr.1 },
                BilinearCell { x0, y0: ym, x1: xm, y1, x_end: xm, y_end, c00: pl.0, c10: pc.0, c01: p01.0, c11: pb.0, l00: pl.1, l10: pc.1, l01: p01.1, l11: pb.1 },
                BilinearCell { x0: xm, y0: ym, x1, y1, x_end, y_end, c00: pc.0, c10: pr.0, c01: pb.0, c11: p11.0, l00: pc.1, l10: pr.1, l01: pb.1, l11: p11.1 },
            ] {
                accum.add_bilinear_cell(cell, ctx.src_w, ctx.src_h, cells);
            }
            return;
        }
    }

    for (qx0, qy0, qx1, qy1, qxe, qye, q_corners) in [
        (x0, y0, xm, ym, xm, ym, [n00, m_top, m_left, m_center]),
        (xm, y0, x1, ym, x_end, ym, [m_top, n10, m_center, m_right]),
        (x0, ym, xm, y1, xm, y_end, [m_left, m_center, n01, m_bot]),
        (xm, ym, x1, y1, x_end, y_end, [m_center, m_right, m_bot, n11]),
    ] {
        refine_cell(ctx, qx0, qy0, qx1, qy1, qxe, qye, q_corners, accum, cells, exact_pixels);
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
        let _ = method;
        if src_area.width() == 0 || src_area.height() == 0 {
            self.local_cols.clear();
            self.local_cols.resize(n, f32::NAN);
            self.local_lines.clear();
            self.local_lines.resize(n, f32::NAN);
            return Ok(());
        }
        let ctx = GridCtx::new(src_area, dst_area, tile);

        scratch.bilinear_cells.clear();
        scratch.exact_pixels.clear();
        let mut accum = MapAccum::new();

        if tile.width <= MIN_SUBDIV_SPAN || tile.height <= MIN_SUBDIV_SPAN {
            accum.eval_exact_rect(&ctx, 0, 0, tile.width, tile.height, &mut scratch.exact_pixels);
        } else {
            fill_coarse_axis(tile.width, COARSE_STEP_LARGE, &mut scratch.coarse_xs);
            fill_coarse_axis(tile.height, COARSE_STEP_LARGE, &mut scratch.coarse_ys);
            let nx = scratch.coarse_xs.len();
            let ny = scratch.coarse_ys.len();
            scratch.coarse_nodes.clear();
            scratch.coarse_nodes.reserve(nx * ny);
            for &ly in &scratch.coarse_ys {
                for &lx in &scratch.coarse_xs {
                    scratch.coarse_nodes.push(ctx.sample(lx, ly));
                }
            }

            let xs = &scratch.coarse_xs;
            let ys = &scratch.coarse_ys;
            let nodes = &scratch.coarse_nodes;
            for cy in 0..(ny - 1) {
                let y0 = ys[cy];
                let y1 = ys[cy + 1];
                let y_end = if cy + 1 == ny - 1 { y1 + 1 } else { y1 };
                for cx in 0..(nx - 1) {
                    let x0 = xs[cx];
                    let x1 = xs[cx + 1];
                    let x_end = if cx + 1 == nx - 1 { x1 + 1 } else { x1 };
                    let corners = [
                        nodes[cy * nx + cx],
                        nodes[cy * nx + (cx + 1)],
                        nodes[(cy + 1) * nx + cx],
                        nodes[(cy + 1) * nx + (cx + 1)],
                    ];
                    refine_cell(
                        &ctx,
                        x0,
                        y0,
                        x1,
                        y1,
                        x_end,
                        y_end,
                        corners,
                        &mut accum,
                        &mut scratch.bilinear_cells,
                        &mut scratch.exact_pixels,
                    );
                }
            }
        }

        if accum.valid_count == 0 {
            self.local_cols.clear();
            self.local_cols.resize(n, f32::NAN);
            self.local_lines.clear();
            self.local_lines.resize(n, f32::NAN);
            return Ok(());
        }

        let bounds = TileRect::new(
            accum.min_sx,
            accum.min_sy,
            accum.max_sx - accum.min_sx + 1,
            accum.max_sy - accum.min_sy + 1,
        );
        let (ox, oy) = (bounds.x as f64, bounds.y as f64);
        let (max_lx, max_ly) = ((bounds.width - 1) as f32, (bounds.height - 1) as f32);
        let w = tile.width;

        if accum.valid_count == n {
            self.local_cols.resize(n, f32::NAN);
            self.local_lines.resize(n, f32::NAN);
        } else {
            self.local_cols.clear();
            self.local_cols.resize(n, f32::NAN);
            self.local_lines.clear();
            self.local_lines.resize(n, f32::NAN);
        }

        for cell in &scratch.bilinear_cells {
            let (c00, c10, c01, c11) = (cell.c00 - ox, cell.c10 - ox, cell.c01 - ox, cell.c11 - ox);
            let (l00, l10, l01, l11) = (cell.l00 - oy, cell.l10 - oy, cell.l01 - oy, cell.l11 - oy);
            let dx_inv = 1.0 / (cell.x1 - cell.x0) as f64;
            let dy_inv = 1.0 / (cell.y1 - cell.y0) as f64;
            let span_x = cell.x_end - cell.x0;
            for ly in cell.y0..cell.y_end {
                let wy = (ly - cell.y0) as f64 * dy_inv;
                let c_left = c00 + wy * (c01 - c00);
                let c_right = c10 + wy * (c11 - c10);
                let dc = (c_right - c_left) * dx_inv;
                let l_left = l00 + wy * (l01 - l00);
                let l_right = l10 + wy * (l11 - l10);
                let dl = (l_right - l_left) * dx_inv;
                let row_start = ly * w + cell.x0;
                let row_end = ly * w + cell.x_end;
                let row_c = &mut self.local_cols[row_start..row_end];
                let row_l = &mut self.local_lines[row_start..row_end];
                for k in 0..span_x {
                    let kf = k as f64;
                    row_c[k] = ((c_left + kf * dc) as f32).clamp(0.0, max_lx);
                    row_l[k] = ((l_left + kf * dl) as f32).clamp(0.0, max_ly);
                }
            }
        }

        for &(idx, cc, cl) in &scratch.exact_pixels {
            self.local_cols[idx] = ((cc - ox) as f32).clamp(0.0, max_lx);
            self.local_lines[idx] = ((cl - oy) as f32).clamp(0.0, max_ly);
        }

        self.src_bounds = Some(bounds);
        self.valid_count = accum.valid_count;
        Ok(())
    }

    #[inline]
    pub fn tile(&self) -> TileRect { self.tile }

    #[inline]
    pub fn src_bounds(&self) -> Option<TileRect> { self.src_bounds }

    /// Approximate heap and inline byte footprint of this coordinate map.
    #[inline]
    pub fn estimated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.local_cols.capacity() + self.local_lines.capacity()) * std::mem::size_of::<f32>()
    }

    /// Return the mapped source `(col, line)` for destination tile pixel `(lx, ly)`, or `None` if outside coverage.
    #[inline]
    pub fn src_pixel_at(&self, lx: usize, ly: usize) -> Option<(f64, f64)> {
        let bounds = self.src_bounds?;
        if lx >= self.tile.width || ly >= self.tile.height {
            return None;
        }
        let idx = ly * self.tile.width + lx;
        let lc = self.local_cols[idx];
        if lc.is_nan() {
            return None;
        }
        Some((bounds.x as f64 + lc as f64, bounds.y as f64 + self.local_lines[idx] as f64))
    }
}

/// Default byte budget (128 MiB) for the shared `TileCoordMapCache`.
pub const DEFAULT_COORD_MAP_CACHE_BYTES: usize = 128 * 1024 * 1024;

/// Hit/miss counters for [`TileCoordMapCache`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CoordMapCacheStats {
    pub hits: u64,
    pub misses: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct CoordMapCacheKey {
    src_fp: u128,
    dst_fp: u128,
    tile: TileRect,
}

fn area_fingerprint(area: &AreaDefinition) -> u128 {
    use crate::geo::CrsDescriptor;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h1 = (h1 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = (h2 ^ u64::from(b)).wrapping_mul(0x9e37_79b1_85eb_ca87);
        }
        h1 = (h1 ^ 0xff).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = (h2 ^ 0xff).wrapping_mul(0x9e37_79b1_85eb_ca87);
    };
    let norm_f64 = |v: f64| if v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() };

    feed(&area.width().to_le_bytes());
    feed(&area.height().to_le_bytes());
    for e in area.extent() {
        feed(&norm_f64(e).to_le_bytes());
    }
    match area.projection().crs_descriptor() {
        CrsDescriptor::GeographicWgs84 => feed(&[1]),
        CrsDescriptor::WebMercator => feed(&[2]),
        CrsDescriptor::Geostationary { lon_0, h, a, b, sweep } => {
            feed(&[3, sweep as u8]);
            for v in [lon_0, h, a, b] { feed(&norm_f64(v).to_le_bytes()); }
        }
        CrsDescriptor::Proj4 { proj4, epsg, is_geographic } => {
            feed(&[4, is_geographic as u8]);
            feed(&epsg.unwrap_or(0).to_le_bytes());
            feed(proj4.as_bytes());
        }
    }
    (u128::from(h1) << 64) | u128::from(h2)
}

#[derive(Clone, Default)]
struct CoordMapWeighter;

impl Weighter<CoordMapCacheKey, Arc<TileCoordMap>> for CoordMapWeighter {
    #[inline]
    fn weight(&self, _key: &CoordMapCacheKey, val: &Arc<TileCoordMap>) -> u64 {
        val.estimated_bytes().max(1) as u64
    }
}

type CoordMapQuickCache = QuickCache<CoordMapCacheKey, Arc<TileCoordMap>, CoordMapWeighter>;

/// Bounded, thread-safe, single-flight cache of inverse-projection [`TileCoordMap`]s
/// shared across renders and fused batches on a `Scene`.
pub struct TileCoordMapCache {
    budget_bytes: usize,
    cache: Option<CoordMapQuickCache>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl std::fmt::Debug for TileCoordMapCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileCoordMapCache")
            .field("budget_bytes", &self.budget_bytes)
            .field("enabled", &self.is_enabled())
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .finish()
    }
}

impl TileCoordMapCache {
    /// Construct a cache bounded to `budget_bytes`. A budget of `0` disables caching.
    pub fn new(budget_bytes: usize) -> Self {
        let cache = (budget_bytes > 0).then(|| {
            let target_shards = (budget_bytes / (32 * 1024 * 1024)).clamp(1, 4);
            let shards = 1usize << (usize::BITS - 1 - target_shards.leading_zeros());
            let estimated_items = (budget_bytes / (2 * 1024 * 1024)).max(shards * 4);
            let options = OptionsBuilder::new()
                .shards(shards)
                .estimated_items_capacity(estimated_items)
                .weight_capacity(budget_bytes as u64)
                .build()
                .expect("valid quick_cache options");
            QuickCache::with_options(
                options,
                CoordMapWeighter,
                DefaultHashBuilder::default(),
                DefaultLifecycle::default(),
            )
        });
        Self {
            budget_bytes,
            cache,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Construct a cache using [`DEFAULT_COORD_MAP_CACHE_BYTES`].
    #[inline]
    pub fn with_default_budget() -> Self {
        Self::new(DEFAULT_COORD_MAP_CACHE_BYTES)
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.cache.is_some()
    }

    #[inline]
    pub fn stats(&self) -> CoordMapCacheStats {
        CoordMapCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }

    /// Drop all cached coordinate maps and reset hit/miss counters.
    pub fn clear(&self) {
        if let Some(cache) = &self.cache {
            cache.clear();
        }
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }

    /// Compute a collision-resistant 128-bit grid fingerprint for `area` without retaining clones.
    #[inline]
    pub fn intern_area(&self, area: &AreaDefinition) -> u128 {
        area_fingerprint(area)
    }

    /// Look up or compute the `TileCoordMap` for precomputed `(src_fp, dst_fp, tile)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_or_compute_with_ids(
        &self,
        src_fp: u128,
        dst_fp: u128,
        src_area: &AreaDefinition,
        dst_area: &AreaDefinition,
        tile: TileRect,
        method: ResampleMethod,
        scratch: &mut ResampleScratch,
    ) -> Result<Arc<TileCoordMap>> {
        let Some(cache) = &self.cache else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            let mut map = TileCoordMap::empty();
            map.compute_into_with_scratch(src_area, dst_area, tile, method, scratch)?;
            return Ok(Arc::new(map));
        };
        let key = CoordMapCacheKey { src_fp, dst_fp, tile };
        match cache.get_value_or_guard(&key, None) {
            GuardResult::Value(val) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Ok(val)
            }
            GuardResult::Guard(guard) => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                let mut map = TileCoordMap::empty();
                map.compute_into_with_scratch(src_area, dst_area, tile, method, scratch)?;
                let arc = Arc::new(map);
                if arc.estimated_bytes() <= self.budget_bytes {
                    let _ = guard.insert(Arc::clone(&arc));
                }
                Ok(arc)
            }
            GuardResult::Timeout => {
                unreachable!("get_value_or_guard without timeout cannot time out")
            }
        }
    }

    /// Intern `src_area` and `dst_area` and return a cached or freshly computed `TileCoordMap`.
    pub fn get_or_compute(
        &self,
        src_area: &AreaDefinition,
        dst_area: &AreaDefinition,
        tile: TileRect,
        method: ResampleMethod,
    ) -> Result<Arc<TileCoordMap>> {
        if !self.is_enabled() {
            let mut scratch = ResampleScratch::new();
            return self.get_or_compute_with_ids(0, 0, src_area, dst_area, tile, method, &mut scratch);
        }
        let src_id = self.intern_area(src_area);
        let dst_id = self.intern_area(dst_area);
        let mut scratch = ResampleScratch::new();
        self.get_or_compute_with_ids(src_id, dst_id, src_area, dst_area, tile, method, &mut scratch)
    }
}

/// Reusable worker scratch buffer to eliminate per-tile heap allocations.
#[derive(Clone, Debug, Default)]
pub struct ResampleScratch {
    raw_u16: Vec<u16>,
    cal_f32: Vec<f32>,
    blocked_coords: Vec<(usize, usize)>,
    coarse_xs: Vec<usize>,
    coarse_ys: Vec<usize>,
    coarse_nodes: Vec<CoarseNode>,
    bilinear_cells: Vec<BilinearCell>,
    exact_pixels: Vec<(usize, f64, f64)>,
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

    pub fn new_for_resolution(
        store: &BandStore,
        band: &BandKey,
        calib_mode: CalibMode,
        target: CalibrationTarget,
        target_res_m: u32,
    ) -> Result<Self> {
        let source = store.open_band_for_resolution(band, target_res_m)?;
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

/// NaN-safe bilinear interpolation from four pre-calibrated corner samples in `f32`.
#[inline]
fn interpolate_bilinear_f32(v00: f32, v10: f32, v01: f32, v11: f32, wx: f64, wy: f64) -> f32 {
    let (wx, wy) = (wx as f32, wy as f32);
    let (w00, w10, w01, w11) = ((1.0 - wx) * (1.0 - wy), wx * (1.0 - wy), (1.0 - wx) * wy, wx * wy);
    if !v00.is_nan() && !v10.is_nan() && !v01.is_nan() && !v11.is_nan() {
        return w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
    }
    let nearest = match (wx >= 0.5, wy >= 0.5) {
        (false, false) => v00,
        (true, false) => v10,
        (false, true) => v01,
        (true, true) => v11,
    };
    if nearest.is_nan() { return f32::NAN; }
    let (mut w_sum, mut v_sum) = (0.0f32, 0.0f32);
    for (w, v) in [(w00, v00), (w10, v10), (w01, v01), (w11, v11)] {
        if !v.is_nan() && w > 0.0 { w_sum += w; v_sum += w * v; }
    }
    if w_sum > 0.0 { v_sum / w_sum } else { f32::NAN }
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
        let dst_valid = AreaDefinition::from_lonlat_bbox("dst_in", "EPSG:4326", [102.0, 2.0, 118.0, 18.0], 48, 36).unwrap();
        let dst_off = AreaDefinition::from_lonlat_bbox("dst_off", "EPSG:4326", [-50.0, -40.0, -30.0, -20.0], 48, 36).unwrap();
        let tile = TileRect::new(0, 0, 48, 36);
        let (mut map, mut scratch) = (TileCoordMap::empty(), ResampleScratch::new());
        map.compute_into_with_scratch(&src_area, &dst_valid, tile, ResampleMethod::Bilinear, &mut scratch).unwrap();
        let saved = (
            map.local_cols.as_ptr(),
            map.local_lines.as_ptr(),
            scratch.coarse_nodes.as_ptr(),
            scratch.bilinear_cells.as_ptr(),
            map.local_cols.capacity(),
            map.local_lines.capacity(),
            scratch.coarse_nodes.capacity(),
            scratch.bilinear_cells.capacity(),
        );
        let ref_valid = TileCoordMap::compute(&src_area, &dst_valid, tile, ResampleMethod::Bilinear).unwrap();
        assert_eq!((map.src_bounds, map.valid_count), (ref_valid.src_bounds, ref_valid.valid_count));
        assert_f32_bit_exact(&map.local_cols, &ref_valid.local_cols, "cols");
        assert_f32_bit_exact(&map.local_lines, &ref_valid.local_lines, "lines");
        map.compute_into_with_scratch(&src_area, &dst_off, tile, ResampleMethod::Bilinear, &mut scratch).unwrap();
        assert_eq!((map.src_bounds, map.valid_count), (None, 0));
        assert!(map.local_cols.iter().all(|v| v.is_nan()) && map.local_lines.iter().all(|v| v.is_nan()));
        assert_eq!(
            (
                map.local_cols.as_ptr(),
                map.local_lines.as_ptr(),
                scratch.coarse_nodes.as_ptr(),
                scratch.bilinear_cells.as_ptr(),
                map.local_cols.capacity(),
                map.local_lines.capacity(),
                scratch.coarse_nodes.capacity(),
                scratch.bilinear_cells.capacity(),
            ),
            saved
        );
    }

    #[test]
    fn tile_coord_map_coarse_matches_exact_across_projections_and_limb() {
        use crate::geo::{GeosProjection, SweepAxis};

        let dim = 5500usize;
        let step = 0.307_428_08 / (dim as f64);
        let half = 0.5 * 0.307_428_08;
        let geos = GeosProjection::from_fixed_grid(
            140.7,
            42_164.0,
            6_378.137,
            6_356.7523,
            -half + 0.5 * step,
            half - 0.5 * step,
            step,
            step,
            SweepAxis::Y,
        )
        .unwrap();
        let src_area = AreaDefinition::from_geos_grid("himawari_2km", geos, dim, dim, 0).unwrap();

        let east_asia_4326 =
            AreaDefinition::from_lonlat_bbox("ea_4326", "EPSG:4326", [75.0, 0.0, 160.0, 55.0], 2048, 1536)
                .unwrap();
        let east_asia_3857 =
            AreaDefinition::from_lonlat_bbox("ea_3857", "EPSG:3857", [75.0, 0.0, 160.0, 55.0], 2048, 1536)
                .unwrap();
        let china_lcc = AreaDefinition::from_proj4(
            "china_lcc",
            "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=WGS84",
            512,
            512,
            [-2_500_000.0, -1_500_000.0, 2_500_000.0, 2_500_000.0],
        )
        .unwrap();
        let china_lcc_hi = AreaDefinition::from_proj4(
            "china_lcc_hi",
            "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=WGS84",
            2048,
            1536,
            [-2_500_000.0, -1_500_000.0, 2_500_000.0, 2_500_000.0],
        )
        .unwrap();
        let antimeridian_4326 =
            AreaDefinition::from_lonlat_bbox("am_4326", "EPSG:4326", [160.0, -30.0, -160.0, 30.0], 137, 91)
                .unwrap();
        let global_4326 =
            AreaDefinition::from_lonlat_bbox("global_4326", "EPSG:4326", [-180.0, -85.0, 180.0, 85.0], 256, 128)
                .unwrap();
        let north_polar = AreaDefinition::from_proj4(
            "north_polar",
            "+proj=stere +lat_0=90 +lon_0=140.7 +ellps=WGS84",
            128,
            128,
            [-5_000_000.0, -5_000_000.0, 5_000_000.0, 5_000_000.0],
        )
        .unwrap();

        let cases: &[(&str, &AreaDefinition, TileRect, bool)] = &[
            ("ea_4326_interior", &east_asia_4326, TileRect::new(512, 512, 512, 512), true),
            ("ea_4326_limb", &east_asia_4326, TileRect::new(0, 0, 512, 512), false),
            ("ea_4326_strip_v", &east_asia_4326, TileRect::new(600, 600, 3, 64), false),
            ("ea_4326_strip_h", &east_asia_4326, TileRect::new(600, 600, 64, 3), false),
            ("ea_3857_interior", &east_asia_3857, TileRect::new(512, 512, 512, 512), true),
            ("china_lcc_interior", &china_lcc_hi, TileRect::new(512, 512, 512, 512), true),
            ("china_lcc_coarse_limb", &china_lcc, TileRect::new(0, 0, 512, 512), false),
            ("antimeridian_4326", &antimeridian_4326, TileRect::new(0, 0, 137, 91), false),
            ("global_4326", &global_4326, TileRect::new(0, 0, 256, 128), false),
            ("north_polar", &north_polar, TileRect::new(0, 0, 128, 128), false),
        ];

        let (src_w, src_h) = (src_area.width(), src_area.height());
        let (max_c, max_l) = ((src_w - 1) as f64, (src_h - 1) as f64);
        let (edge_max_c, edge_max_l) = (src_w as f64 - 0.5, src_h as f64 - 0.5);
        let mut map = TileCoordMap::empty();
        let mut scratch = ResampleScratch::new();

        for method in [ResampleMethod::Bilinear, ResampleMethod::Nearest] {
            for &(name, dst_area, tile, expect_pure_coarse) in cases {
                map.compute_into_with_scratch(&src_area, dst_area, tile, method, &mut scratch).unwrap();
                if expect_pure_coarse {
                    assert!(
                        scratch.exact_pixels.is_empty(),
                        "{name} ({method:?}): expected pure coarse path, got {} exact pixels",
                        scratch.exact_pixels.len()
                    );
                    assert!(!scratch.bilinear_cells.is_empty(), "{name} ({method:?}): expected bilinear cells");
                }
                if let Some(b) = map.src_bounds() {
                    let (max_lx, max_ly) = ((b.width - 1) as f32, (b.height - 1) as f32);
                    for i in 0..tile.pixel_count() {
                        let lc = map.local_cols[i];
                        let ll = map.local_lines[i];
                        if !lc.is_nan() {
                            assert!((0.0..=max_lx).contains(&lc), "{name}: lc={lc} out of [0, {max_lx}]");
                            assert!((0.0..=max_ly).contains(&ll), "{name}: ll={ll} out of [0, {max_ly}]");
                        }
                    }
                }
                let mut max_err = 0.0f64;
                for ly in 0..tile.height {
                    let py = (tile.y + ly) as f64;
                    for lx in 0..tile.width {
                        let exact = dst_area
                            .pixel_to_lonlat((tile.x + lx) as f64, py)
                            .and_then(|(lon, lat)| src_area.lonlat_to_pixel(lon, lat))
                            .filter(|&(sc, sl)| {
                                sc.is_finite()
                                    && sl.is_finite()
                                    && sc >= -0.5
                                    && sc <= edge_max_c
                                    && sl >= -0.5
                                    && sl <= edge_max_l
                            })
                            .map(|(sc, sl)| (sc.clamp(0.0, max_c), sl.clamp(0.0, max_l)));
                        let got = map.src_pixel_at(lx, ly);
                        match (got, exact) {
                            (Some((gc, gl)), Some((ec, el))) => {
                                let err = (gc - ec).abs().max((gl - el).abs());
                                if err > max_err {
                                    max_err = err;
                                }
                                assert!(
                                    err < 0.01,
                                    "{name} ({method:?}) at ({lx},{ly}): got=({gc},{gl}) exact=({ec},{el}) err={err}"
                                );
                            }
                            (None, None) => {}
                            (g, e) => panic!("{name} ({method:?}) validity mismatch at ({lx},{ly}): got={g:?} exact={e:?}"),
                        }
                    }
                }
                let _ = max_err;
            }
        }

        // Also test an out-of-disk tile produces empty bounds matching exact oracle.
        let off_area =
            AreaDefinition::from_lonlat_bbox("off", "EPSG:4326", [-60.0, -30.0, -10.0, 20.0], 128, 128)
                .unwrap();
        map.compute_into_with_scratch(&src_area, &off_area, TileRect::new(0, 0, 128, 128), ResampleMethod::Bilinear, &mut scratch).unwrap();
        assert!(map.src_bounds().is_none());
    }

    #[test]
    fn tile_coord_map_cache_reuses_entries_and_respects_budget() {
        let src_a = AreaDefinition::from_lonlat_bbox("src_a", "EPSG:4326", [100.0, 0.0, 150.0, 50.0], 256, 256).unwrap();
        let src_a_dup = AreaDefinition::from_lonlat_bbox("src_a_dup", "EPSG:4326", [100.0, 0.0, 150.0, 50.0], 256, 256).unwrap();
        let dst = AreaDefinition::from_lonlat_bbox("dst", "EPSG:4326", [110.0, 10.0, 140.0, 40.0], 64, 64).unwrap();
        let tile = TileRect::new(0, 0, 32, 32);

        // Basic hit/miss and equivalent `is_same_grid` reuse.
        let cache = TileCoordMapCache::new(1024 * 1024);
        assert!(cache.is_enabled());
        assert_eq!(cache.budget_bytes(), 1024 * 1024);
        let m1 = cache.get_or_compute(&src_a, &dst, tile, ResampleMethod::Bilinear).unwrap();
        let m2 = cache.get_or_compute(&src_a_dup, &dst, tile, ResampleMethod::Bilinear).unwrap();
        assert!(Arc::ptr_eq(&m1, &m2));
        assert_eq!(cache.stats(), CoordMapCacheStats { hits: 1, misses: 1 });

        // Concurrent single-flight deduplication returns the same Arc with one miss.
        cache.clear();
        assert_eq!(cache.stats(), CoordMapCacheStats { hits: 0, misses: 0 });
        let shared_cache = Arc::new(TileCoordMapCache::new(1024 * 1024));
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let c = Arc::clone(&shared_cache);
                let b = Arc::clone(&barrier);
                let s = src_a.clone();
                let d = dst.clone();
                std::thread::spawn(move || {
                    b.wait();
                    c.get_or_compute(&s, &d, tile, ResampleMethod::Bilinear).unwrap()
                })
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for r in &results[1..] {
            assert!(Arc::ptr_eq(&results[0], r));
        }
        assert_eq!(shared_cache.stats(), CoordMapCacheStats { hits: 3, misses: 1 });

        // Eviction under a tight 1-entry budget (1 shard).
        let entry_bytes = m1.estimated_bytes();
        let tiny = TileCoordMapCache::new(entry_bytes + 64);
        let t0 = TileRect::new(0, 0, 32, 32);
        let t1 = TileRect::new(32, 0, 32, 32);
        let _ = tiny.get_or_compute(&src_a, &dst, t0, ResampleMethod::Bilinear).unwrap();
        let _ = tiny.get_or_compute(&src_a, &dst, t1, ResampleMethod::Bilinear).unwrap();
        let _ = tiny.get_or_compute(&src_a, &dst, t0, ResampleMethod::Bilinear).unwrap();
        assert_eq!(tiny.stats().misses, 3, "t0 should have been evicted by t1");

        // Zero budget bypasses cache.
        let disabled = TileCoordMapCache::new(0);
        assert!(!disabled.is_enabled());
        let d1 = disabled.get_or_compute(&src_a, &dst, t0, ResampleMethod::Bilinear).unwrap();
        let d2 = disabled.get_or_compute(&src_a, &dst, t0, ResampleMethod::Bilinear).unwrap();
        assert!(!Arc::ptr_eq(&d1, &d2));
        assert_eq!(disabled.stats(), CoordMapCacheStats { hits: 0, misses: 2 });
    }
}

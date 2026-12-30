use std::sync::Arc;

use crate::error::{Result, ComposatError};
use crate::geo::geos::GeosProjection;
use crate::geo::projection::{CrsDescriptor, Proj4Projection, Projection, WGS84_SEMI_MAJOR_M};

/// Raster grid definition describing projection, extent, and raster shape.
///
/// `extent` uses outer pixel-edge bounds `[min_x, min_y, max_x, max_y]`, with row `0`
/// at the northernmost edge (`max_y`).
#[derive(Clone)]
pub struct AreaDefinition {
    name: String,
    projection: Arc<dyn Projection>,
    width: usize,
    height: usize,
    extent: [f64; 4],
    pixel_size_x: f64,
    pixel_size_y: f64,
    x_period: Option<f64>,
}

impl std::fmt::Debug for AreaDefinition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AreaDefinition")
            .field("name", &self.name)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("extent", &self.extent)
            .field("crs", &self.projection.crs_descriptor())
            .finish()
    }
}

impl AreaDefinition {
    pub fn new(
        name: impl Into<String>,
        projection: Arc<dyn Projection>,
        width: usize,
        height: usize,
        extent: [f64; 4],
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ComposatError::InvalidArea(format!(
                "area dimensions must be > 0, got {width}x{height}"
            )));
        }
        let [min_x, min_y, max_x, max_y] = extent;
        if !extent.iter().all(|v| v.is_finite()) {
            return Err(ComposatError::InvalidArea(format!(
                "area extent must be finite, got {extent:?}"
            )));
        }
        if max_x <= min_x || max_y <= min_y {
            return Err(ComposatError::InvalidArea(format!(
                "invalid extent bounds [min_x, min_y, max_x, max_y] = {extent:?}"
            )));
        }
        let pixel_size_x = (max_x - min_x) / (width as f64);
        let pixel_size_y = (max_y - min_y) / (height as f64);
        let x_period = match projection.crs_descriptor() {
            CrsDescriptor::GeographicWgs84
            | CrsDescriptor::Proj4 {
                is_geographic: true,
                ..
            } => Some(360.0),
            CrsDescriptor::WebMercator => Some(2.0 * std::f64::consts::PI * WGS84_SEMI_MAJOR_M),
            _ => None,
        };
        Ok(Self {
            name: name.into(),
            projection,
            width,
            height,
            extent,
            pixel_size_x,
            pixel_size_y,
            x_period,
        })
    }

    pub fn from_proj4(
        name: impl Into<String>,
        proj4_or_epsg: &str,
        width: usize,
        height: usize,
        extent: [f64; 4],
    ) -> Result<Self> {
        let proj = Proj4Projection::from_proj4(proj4_or_epsg)?;
        Self::new(name, Arc::new(proj), width, height, extent)
    }

    /// Build an `AreaDefinition` from a geographic bounding box `[lon_min, lat_min, lon_max, lat_max]`
    /// (WGS84 degrees) projected into `proj4_or_epsg` with explicit pixel dimensions `width x height`.
    ///
    /// Antimeridian-crossing bboxes are supported either as `lon_min > lon_max`
    /// (e.g. `[170.0, -20.0, -170.0, 20.0]`) or using extended longitudes in `[0, 360]`
    /// (e.g. `[170.0, -20.0, 190.0, 20.0]`).
    pub fn from_lonlat_bbox(
        name: impl Into<String>,
        proj4_or_epsg: &str,
        bbox_deg: [f64; 4],
        width: usize,
        height: usize,
    ) -> Result<Self> {
        let proj = Proj4Projection::from_proj4(proj4_or_epsg)?;
        let extent = project_lonlat_bbox(&proj, bbox_deg)?;
        Self::new(name, Arc::new(proj), width, height, extent)
    }

    /// Build an `AreaDefinition` from a geographic bounding box `[lon_min, lat_min, lon_max, lat_max]`
    /// (WGS84 degrees) projected into `proj4_or_epsg`, deriving raster dimensions from `resolution_m`.
    ///
    /// Antimeridian-crossing bboxes are supported either as `lon_min > lon_max`
    /// (e.g. `[170.0, -20.0, -170.0, 20.0]`) or using extended longitudes in `[0, 360]`
    /// (e.g. `[170.0, -20.0, 190.0, 20.0]`).
    pub fn from_lonlat_bbox_resolution(
        name: impl Into<String>,
        proj4_or_epsg: &str,
        bbox_deg: [f64; 4],
        resolution_m: f64,
    ) -> Result<Self> {
        if !resolution_m.is_finite() || resolution_m <= 0.0 {
            return Err(ComposatError::InvalidArea(format!(
                "resolution_m must be finite and > 0, got {resolution_m}"
            )));
        }
        let proj = Proj4Projection::from_proj4(proj4_or_epsg)?;
        let extent = project_lonlat_bbox(&proj, bbox_deg)?;
        let step = match proj.crs_descriptor() {
            CrsDescriptor::GeographicWgs84
            | CrsDescriptor::Proj4 {
                is_geographic: true,
                ..
            } => resolution_m / 111_320.0,
            _ => resolution_m,
        };
        let width = ((extent[2] - extent[0]) / step).round().max(1.0) as usize;
        let height = ((extent[3] - extent[1]) / step).round().max(1.0) as usize;
        Self::new(name, Arc::new(proj), width, height, extent)
    }

    /// Build a sensor-agnostic native GEOS `AreaDefinition` from a `GeosProjection`.
    pub fn from_geos_grid(
        name: impl Into<String>,
        geos: GeosProjection,
        width: usize,
        height: usize,
        first_line_0: usize,
    ) -> Result<Self> {
        let extent = geos.band_extent(width, height, first_line_0);
        Self::new(name, Arc::new(geos), width, height, extent)
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn projection(&self) -> &dyn Projection {
        self.projection.as_ref()
    }

    #[inline]
    pub fn projection_arc(&self) -> Arc<dyn Projection> {
        Arc::clone(&self.projection)
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn extent(&self) -> [f64; 4] {
        self.extent
    }

    #[inline]
    pub fn pixel_size_x(&self) -> f64 {
        self.pixel_size_x
    }

    #[inline]
    pub fn pixel_size_y(&self) -> f64 {
        self.pixel_size_y
    }

    /// Convert 0-based pixel center `(col, line)` to projection coordinates `(x, y)`.
    #[inline]
    pub fn pixel_to_xy(&self, col: f64, line: f64) -> (f64, f64) {
        let x = self.extent[0] + (col + 0.5) * self.pixel_size_x;
        let y = self.extent[3] - (line + 0.5) * self.pixel_size_y;
        (x, y)
    }

    /// Convert projection coordinates `(x, y)` to 0-based pixel center `(col, line)`.
    #[inline]
    pub fn xy_to_pixel(&self, x: f64, y: f64) -> (f64, f64) {
        let col = (x - self.extent[0]) / self.pixel_size_x - 0.5;
        let line = (self.extent[3] - y) / self.pixel_size_y - 0.5;
        (col, line)
    }

    /// Convert 0-based pixel center `(col, line)` to WGS84 `(lon_deg, lat_deg)`.
    #[inline]
    pub fn pixel_to_lonlat(&self, col: f64, line: f64) -> Option<(f64, f64)> {
        let (x, y) = self.pixel_to_xy(col, line);
        self.projection.inverse(x, y)
    }

    /// Convert WGS84 `(lon_deg, lat_deg)` to 0-based pixel center `(col, line)`.
    #[inline]
    pub fn lonlat_to_pixel(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        let (mut x, y) = self.projection.forward(lon_deg, lat_deg)?;
        if let Some(period) = self.x_period {
            x = wrap_x_near_extent(x, self.extent[0], self.extent[2], period);
        }
        Some(self.xy_to_pixel(x, y))
    }

    /// Check whether two `AreaDefinition` grids coincide in dimensions, CRS, and extent.
    pub fn is_same_grid(&self, other: &Self) -> bool {
        if self.width != other.width || self.height != other.height {
            return false;
        }
        if self.projection.crs_descriptor() != other.projection.crs_descriptor() {
            return false;
        }
        let tol_x = 1e-3 * self.pixel_size_x;
        let tol_y = 1e-3 * self.pixel_size_y;
        (self.extent[0] - other.extent[0]).abs() <= tol_x
            && (self.extent[2] - other.extent[2]).abs() <= tol_x
            && (self.extent[1] - other.extent[1]).abs() <= tol_y
            && (self.extent[3] - other.extent[3]).abs() <= tol_y
    }
}

#[inline]
fn wrap_x_near_extent(x: f64, min_x: f64, max_x: f64, period: f64) -> f64 {
    if (min_x..=max_x).contains(&x) {
        return x;
    }
    let mid = 0.5 * (min_x + max_x);
    x - ((x - mid) / period).round() * period
}

fn has_projection_seam_jump(pts: &[(f64, f64)]) -> bool {
    if pts.len() < 3 {
        return false;
    }
    let (mut min_x, mut min_y, mut max_x, mut max_y) =
        (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &(x, y) in pts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let mut steps: Vec<f64> = pts
        .windows(2)
        .map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1))
        .collect();
    steps.sort_by(|a, b| a.total_cmp(b));
    let median_step = steps[steps.len() / 2];
    let max_step = steps[steps.len() - 1];
    let diag = (max_x - min_x).hypot(max_y - min_y);
    median_step > 0.0 && max_step > 8.0 * median_step && max_step > 0.5 * diag
}

/// Validate and normalize a WGS84 geographic bounding box `[lon_min, lat_min, lon_max, lat_max]`.
///
/// Accepts both standard boxes (`-180 <= lon_min < lon_max <= 360` with span `<= 360`)
/// and antimeridian-crossing boxes expressed with `lon_min > lon_max`
/// (e.g. `[170.0, -20.0, -170.0, 20.0]` -> `[170.0, -20.0, 190.0, 20.0]`).
/// When `lon_west >= 180.0`, both longitudes are shifted by `-360.0`.
pub fn normalize_geographic_bbox(bbox_deg: [f64; 4]) -> Result<[f64; 4]> {
    let [lon_min, lat_min, lon_max, lat_max] = bbox_deg;
    if !bbox_deg.iter().all(|v| v.is_finite()) {
        return Err(ComposatError::InvalidArea(format!(
            "geographic bbox must be finite, got {bbox_deg:?}"
        )));
    }
    if lat_min < -90.0 || lat_max > 90.0 || lat_max <= lat_min {
        return Err(ComposatError::InvalidArea(format!(
            "invalid geographic bbox latitudes [{lat_min}, {lat_max}] (expected -90 <= lat_min < lat_max <= 90)"
        )));
    }
    if !(-180.0..=360.0).contains(&lon_min) || !(-180.0..=360.0).contains(&lon_max) {
        return Err(ComposatError::InvalidArea(format!(
            "invalid geographic bbox longitudes [{lon_min}, {lon_max}] (expected longitudes in [-180, 360])"
        )));
    }

    let (mut lon_west, mut lon_east) = if lon_min < lon_max && (lon_max - lon_min) <= 360.0 {
        (lon_min, lon_max)
    } else if lon_min > lon_max && lon_min <= 180.0 && lon_max <= 180.0 && lon_max + 360.0 > lon_min
    {
        (lon_min, lon_max + 360.0)
    } else {
        return Err(ComposatError::InvalidArea(format!(
            "invalid geographic bbox longitudes [{lon_min}, {lon_max}] (expected lon_min < lon_max with span <= 360, or antimeridian wrap with -180 <= lon_max < lon_min <= 180)"
        )));
    };

    if lon_west >= 180.0 {
        lon_west -= 360.0;
        lon_east -= 360.0;
    }
    Ok([lon_west, lat_min, lon_east, lat_max])
}

/// Project a WGS84 geographic bounding box `[lon_min, lat_min, lon_max, lat_max]`
/// into target projection coordinates.
///
/// Antimeridian-crossing bboxes are supported either as `lon_min > lon_max`
/// (e.g. `[170.0, -20.0, -170.0, 20.0]`) or using extended longitudes in `[0, 360]`
/// (e.g. `[170.0, -20.0, 190.0, 20.0]`). Projected `Proj4` CRSs whose cut meridian
/// splits the bbox (such as `+proj=merc +lon_0=0` across `±180°`) return an error.
pub fn project_lonlat_bbox(proj: &dyn Projection, bbox_deg: [f64; 4]) -> Result<[f64; 4]> {
    let [lon_west, lat_min, lon_east, lat_max] = normalize_geographic_bbox(bbox_deg)?;

    let forward_checked = |lon: f64, lat: f64| -> Result<(f64, f64)> {
        let (x, y) = proj.forward(lon, lat).ok_or_else(|| {
            ComposatError::InvalidArea(format!(
                "geographic bbox point ({lon:.4}, {lat:.4}) cannot be projected into target CRS"
            ))
        })?;
        if !x.is_finite() || !y.is_finite() {
            return Err(ComposatError::InvalidArea(format!(
                "geographic bbox point ({lon:.4}, {lat:.4}) projected to non-finite coordinates ({x}, {y})"
            )));
        }
        Ok((x, y))
    };

    let descriptor = proj.crs_descriptor();
    let [min_x, min_y, max_x, max_y] = match descriptor {
        CrsDescriptor::GeographicWgs84 => [lon_west, lat_min, lon_east, lat_max],
        CrsDescriptor::WebMercator => {
            let (_, min_y) = forward_checked(0.0, lat_min)?;
            let (_, max_y) = forward_checked(0.0, lat_max)?;
            [
                WGS84_SEMI_MAJOR_M * lon_west.to_radians(),
                min_y,
                WGS84_SEMI_MAJOR_M * lon_east.to_radians(),
                max_y,
            ]
        }
        _ => {
            let unwrap_geo = matches!(
                descriptor,
                CrsDescriptor::Proj4 {
                    is_geographic: true,
                    ..
                }
            );
            let check_seam = matches!(
                descriptor,
                CrsDescriptor::Proj4 {
                    is_geographic: false,
                    ..
                }
            );
            let lon_span = lon_east - lon_west;
            let lat_span = lat_max - lat_min;
            let lon_samples = (lon_span / 10.0).ceil().clamp(16.0, 72.0) as usize;
            let lat_samples = 16usize;

            let (mut min_x, mut min_y, mut max_x, mut max_y) =
                (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut sample_edge = |samples: usize,
                                   anchor: Option<f64>,
                                   point: &dyn Fn(f64) -> (f64, f64)|
             -> Result<Vec<(f64, f64)>> {
                let mut pts = Vec::with_capacity(samples + 1);
                let mut prev_x = anchor;
                for i in 0..=samples {
                    let (lon, lat) = point((i as f64) / (samples as f64));
                    let (mut x, y) = forward_checked(lon, lat)?;
                    if unwrap_geo {
                        if let Some(ref_x) = prev_x {
                            x -= ((x - ref_x) / 360.0).round() * 360.0;
                        }
                        prev_x = Some(x);
                    }
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                    pts.push((x, y));
                }
                Ok(pts)
            };

            let bottom = sample_edge(lon_samples, None, &|t| (lon_west + t * lon_span, lat_min))?;
            let top = sample_edge(lon_samples, Some(bottom[0].0), &|t| {
                (lon_west + t * lon_span, lat_max)
            })?;
            if check_seam && (has_projection_seam_jump(&bottom) || has_projection_seam_jump(&top)) {
                return Err(ComposatError::InvalidArea(format!(
                    "geographic bbox [{lon_west}, {lat_min}, {lon_east}, {lat_max}] crosses the target projection's cut meridian; use a centered projection (e.g. +lon_0=180) or EPSG:4326 / EPSG:3857"
                )));
            }
            sample_edge(lat_samples, Some(bottom[0].0), &|t| {
                (lon_west, lat_min + t * lat_span)
            })?;
            sample_edge(lat_samples, Some(bottom[lon_samples].0), &|t| {
                (lon_east, lat_min + t * lat_span)
            })?;
            [min_x, min_y, max_x, max_y]
        }
    };

    if !min_x.is_finite()
        || !min_y.is_finite()
        || !max_x.is_finite()
        || !max_y.is_finite()
        || max_x <= min_x
        || max_y <= min_y
    {
        return Err(ComposatError::InvalidArea(format!(
            "projected bbox collapsed to degenerate extent [{min_x}, {min_y}, {max_x}, {max_y}]"
        )));
    }
    Ok([min_x, min_y, max_x, max_y])
}

use std::sync::Arc;

use crate::error::{Result, SatrsError};
use crate::geo::geos::GeosProjection;
use crate::geo::projection::{CrsDescriptor, Proj4Projection, Projection};
use crate::reader::hsd::BandSegments;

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
            return Err(SatrsError::InvalidArea(format!(
                "area dimensions must be > 0, got {width}x{height}"
            )));
        }
        let [min_x, min_y, max_x, max_y] = extent;
        if !extent.iter().all(|v| v.is_finite()) {
            return Err(SatrsError::InvalidArea(format!(
                "area extent must be finite, got {extent:?}"
            )));
        }
        if max_x <= min_x || max_y <= min_y {
            return Err(SatrsError::InvalidArea(format!(
                "invalid extent bounds [min_x, min_y, max_x, max_y] = {extent:?}"
            )));
        }
        let pixel_size_x = (max_x - min_x) / (width as f64);
        let pixel_size_y = (max_y - min_y) / (height as f64);
        Ok(Self {
            name: name.into(),
            projection,
            width,
            height,
            extent,
            pixel_size_x,
            pixel_size_y,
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
    pub fn from_lonlat_bbox_resolution(
        name: impl Into<String>,
        proj4_or_epsg: &str,
        bbox_deg: [f64; 4],
        resolution_m: f64,
    ) -> Result<Self> {
        if !resolution_m.is_finite() || resolution_m <= 0.0 {
            return Err(SatrsError::InvalidArea(format!(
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

    /// Derive the exact native GEOS `AreaDefinition` for a discovered HSD band.
    pub fn from_band_segments(segs: &BandSegments) -> Result<Self> {
        let hdr = segs.first_header();
        let geos = GeosProjection::from_header(hdr)?;
        let first_line_0 = (hdr.segment.first_line_no as usize).saturating_sub(1);
        let width = segs.width();
        let height = segs.height();
        let extent = geos.band_extent(width, height, first_line_0);
        let name = format!("himawari_geos_{width}x{height}");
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
        let (x, y) = self.projection.forward(lon_deg, lat_deg)?;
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

/// Project a WGS84 geographic bounding box `[lon_min, lat_min, lon_max, lat_max]`
/// into target projection coordinates by sampling all four edges (16 points per edge).
pub fn project_lonlat_bbox(proj: &dyn Projection, bbox_deg: [f64; 4]) -> Result<[f64; 4]> {
    let [lon_min, lat_min, lon_max, lat_max] = bbox_deg;
    if !bbox_deg.iter().all(|v| v.is_finite()) {
        return Err(SatrsError::InvalidArea(format!(
            "geographic bbox must be finite, got {bbox_deg:?}"
        )));
    }
    if lon_min < -180.0 || lon_max > 180.0 || lon_max <= lon_min {
        return Err(SatrsError::InvalidArea(format!(
            "invalid geographic bbox longitudes [{lon_min}, {lon_max}] (expected -180 <= lon_min < lon_max <= 180)"
        )));
    }
    if lat_min < -90.0 || lat_max > 90.0 || lat_max <= lat_min {
        return Err(SatrsError::InvalidArea(format!(
            "invalid geographic bbox latitudes [{lat_min}, {lat_max}] (expected -90 <= lat_min < lat_max <= 90)"
        )));
    }

    const SAMPLES: usize = 16;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    let mut push_pt = |lon: f64, lat: f64| -> Result<()> {
        let (x, y) = proj.forward(lon, lat).ok_or_else(|| {
            SatrsError::InvalidArea(format!(
                "geographic bbox point ({lon:.4}, {lat:.4}) cannot be projected into target CRS"
            ))
        })?;
        if !x.is_finite() || !y.is_finite() {
            return Err(SatrsError::InvalidArea(format!(
                "geographic bbox point ({lon:.4}, {lat:.4}) projected to non-finite coordinates ({x}, {y})"
            )));
        }
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        Ok(())
    };

    for i in 0..=SAMPLES {
        let t = (i as f64) / (SAMPLES as f64);
        let lon = lon_min + t * (lon_max - lon_min);
        let lat = lat_min + t * (lat_max - lat_min);
        push_pt(lon, lat_min)?;
        push_pt(lon, lat_max)?;
        push_pt(lon_min, lat)?;
        push_pt(lon_max, lat)?;
    }

    if max_x <= min_x || max_y <= min_y {
        return Err(SatrsError::InvalidArea(format!(
            "projected bbox collapsed to degenerate extent [{min_x}, {min_y}, {max_x}, {max_y}]"
        )));
    }
    Ok([min_x, min_y, max_x, max_y])
}

use proj4rs::proj::Proj;

use crate::error::{Result, ComposatError};
use crate::geo::geos::GeosProjection;

/// Structured CRS description used for grid comparison and GeoTIFF GeoKey emission.
#[derive(Clone, Debug, PartialEq)]
pub enum CrsDescriptor {
    GeographicWgs84,
    WebMercator,
    Geostationary {
        lon_0: f64,
        h: f64,
        a: f64,
        b: f64,
        sweep: char,
    },
    Proj4 {
        proj4: String,
        epsg: Option<u16>,
        is_geographic: bool,
    },
}

/// Pure-Rust bidirectional map projection trait.
///
/// Projected coordinates `(x, y)` are in meters for projected CRSs and degrees `(lon, lat)`
/// for geographic CRSs. Geographic coordinates exchanged with callers are always WGS84 degrees.
pub trait Projection: Send + Sync {
    /// Target projection plane `(x, y)` -> WGS84 `(lon_deg, lat_deg)`.
    fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)>;

    /// WGS84 `(lon_deg, lat_deg)` -> target projection plane `(x, y)`.
    fn forward(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)>;

    /// Structured CRS parameters for equality checks and GeoTIFF GeoKeys.
    fn crs_descriptor(&self) -> CrsDescriptor;

    /// Canonical PROJ4 string representation.
    fn proj4_string(&self) -> String;

    /// Fast downcast hook for native geostationary projections.
    fn as_geos(&self) -> Option<&GeosProjection> {
        None
    }
}

/// Normalize a longitude in degrees into `(-180.0, 180.0]`.
#[inline]
pub fn wrap_lon_180(lon_deg: f64) -> f64 {
    let x = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    if x <= -180.0 {
        180.0
    } else {
        x
    }
}

/// Preserve `-180.0` for forward projection west edges while wrapping out-of-range longitudes.
#[inline]
fn normalize_forward_lon(lon_deg: f64) -> f64 {
    if (-180.0..=180.0).contains(&lon_deg) {
        lon_deg
    } else {
        wrap_lon_180(lon_deg)
    }
}

pub(crate) const WGS84_SEMI_MAJOR_M: f64 = 6_378_137.0;
const WEB_MERCATOR_MAX_LAT_DEG: f64 = 85.051_128_779_806_6;
const WGS84_PROJ4: &str = "+proj=longlat +datum=WGS84 +no_defs";
const EPSG_3857_PROJ4: &str =
    "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs";

enum Proj4Kind {
    GeographicWgs84 {
        proj4: String,
    },
    WebMercator {
        proj4: String,
    },
    Proj4 {
        proj: Proj,
        wgs84: Proj,
        proj4: String,
        epsg: Option<u16>,
        is_geographic: bool,
    },
}

/// Projection backed by pure-Rust `proj4rs`, with exact closed-form fast paths
/// for `EPSG:4326` and `EPSG:3857`.
pub struct Proj4Projection {
    kind: Proj4Kind,
}

impl Proj4Projection {
    /// Construct a projection from a PROJ4 string or EPSG shortcut (`EPSG:4326`, `EPSG:3857`).
    pub fn from_proj4(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(ComposatError::Projection("empty projection string".to_string()));
        }

        let upper = trimmed.to_ascii_uppercase();
        if upper == "EPSG:4326" || upper == "WGS84" {
            return Ok(Self {
                kind: Proj4Kind::GeographicWgs84 {
                    proj4: WGS84_PROJ4.to_string(),
                },
            });
        }
        if upper == "EPSG:3857"
            || upper == "EPSG:900913"
            || upper == "WEB_MERCATOR"
            || upper == "WEBMERCATOR"
            || upper == "MERCATOR"
        {
            return Ok(Self {
                kind: Proj4Kind::WebMercator {
                    proj4: EPSG_3857_PROJ4.to_string(),
                },
            });
        }

        crate::writer::crs_params::validate_proj4_ellipsoid(trimmed)?;

        // Fast path for explicit WGS84 geographic PROJ4 definitions without datum/ellipsoid overrides.
        let lower = trimmed.to_ascii_lowercase();
        let is_plain_wgs84_lonlat = (lower.contains("+proj=longlat") || lower.contains("+proj=latlong"))
            && (lower.contains("+datum=wgs84") || lower.contains("+ellps=wgs84"))
            && !lower.contains("+pm=")
            && !lower.contains("+towgs84=")
            && !lower.contains("+nadgrids=")
            && !lower.contains("+a=")
            && !lower.contains("+b=")
            && !lower.contains("+r=")
            && !lower.contains("+rf=")
            && !lower.contains("+f=");
        if is_plain_wgs84_lonlat {
            return Ok(Self {
                kind: Proj4Kind::GeographicWgs84 {
                    proj4: trimmed.to_string(),
                },
            });
        }

        let proj = Proj::from_proj_string(trimmed)
            .map_err(|e| ComposatError::Projection(format!("invalid PROJ4 '{trimmed}': {e}")))?;
        let wgs84 = Proj::from_proj_string(WGS84_PROJ4)
            .map_err(|e| ComposatError::Projection(format!("failed to create WGS84 CRS: {e}")))?;
        let is_geographic = proj.is_latlong();

        Ok(Self {
            kind: Proj4Kind::Proj4 {
                proj,
                wgs84,
                proj4: trimmed.to_string(),
                epsg: None,
                is_geographic,
            },
        })
    }
}

impl Projection for Proj4Projection {
    fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        match &self.kind {
            Proj4Kind::GeographicWgs84 { .. } => {
                if y.abs() > 90.0 {
                    return None;
                }
                Some((wrap_lon_180(x), y))
            }
            Proj4Kind::WebMercator { .. } => {
                let lon_deg = (x / WGS84_SEMI_MAJOR_M).to_degrees();
                let lat_deg = (2.0 * (y / WGS84_SEMI_MAJOR_M).exp().atan()
                    - std::f64::consts::FRAC_PI_2)
                    .to_degrees();
                if !lon_deg.is_finite() || !lat_deg.is_finite() || lat_deg.abs() > 90.0 {
                    return None;
                }
                Some((wrap_lon_180(lon_deg), lat_deg))
            }
            Proj4Kind::Proj4 {
                proj,
                wgs84,
                is_geographic,
                ..
            } => {
                let mut pt = if *is_geographic {
                    (x.to_radians(), y.to_radians())
                } else {
                    (x, y)
                };
                proj4rs::transform::transform(proj, wgs84, &mut pt).ok()?;
                let lon_deg = pt.0.to_degrees();
                let lat_deg = pt.1.to_degrees();
                if !lon_deg.is_finite() || !lat_deg.is_finite() || lat_deg.abs() > 90.0 {
                    return None;
                }
                Some((wrap_lon_180(lon_deg), lat_deg))
            }
        }
    }

    fn forward(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() || lat_deg.abs() > 90.0 {
            return None;
        }
        match &self.kind {
            Proj4Kind::GeographicWgs84 { .. } => Some((normalize_forward_lon(lon_deg), lat_deg)),
            Proj4Kind::WebMercator { .. } => {
                if lat_deg.abs() > WEB_MERCATOR_MAX_LAT_DEG {
                    return None;
                }
                let lon_rad = normalize_forward_lon(lon_deg).to_radians();
                let lat_rad = lat_deg.to_radians();
                let x = WGS84_SEMI_MAJOR_M * lon_rad;
                let y = WGS84_SEMI_MAJOR_M
                    * (std::f64::consts::FRAC_PI_4 + 0.5 * lat_rad).tan().ln();
                if !x.is_finite() || !y.is_finite() {
                    return None;
                }
                Some((x, y))
            }
            Proj4Kind::Proj4 {
                proj,
                wgs84,
                is_geographic,
                ..
            } => {
                let mut pt = (
                    normalize_forward_lon(lon_deg).to_radians(),
                    lat_deg.to_radians(),
                );
                proj4rs::transform::transform(wgs84, proj, &mut pt).ok()?;
                let (x, y) = if *is_geographic {
                    (pt.0.to_degrees(), pt.1.to_degrees())
                } else {
                    (pt.0, pt.1)
                };
                if !x.is_finite() || !y.is_finite() {
                    return None;
                }
                Some((x, y))
            }
        }
    }

    fn crs_descriptor(&self) -> CrsDescriptor {
        match &self.kind {
            Proj4Kind::GeographicWgs84 { .. } => CrsDescriptor::GeographicWgs84,
            Proj4Kind::WebMercator { .. } => CrsDescriptor::WebMercator,
            Proj4Kind::Proj4 {
                proj4,
                epsg,
                is_geographic,
                ..
            } => CrsDescriptor::Proj4 {
                proj4: proj4.clone(),
                epsg: *epsg,
                is_geographic: *is_geographic,
            },
        }
    }

    fn proj4_string(&self) -> String {
        match &self.kind {
            Proj4Kind::GeographicWgs84 { proj4 }
            | Proj4Kind::WebMercator { proj4 }
            | Proj4Kind::Proj4 { proj4, .. } => proj4.clone(),
        }
    }
}

use std::collections::BTreeMap;

pub(crate) const WGS84_SEMI_MAJOR_M: f64 = 6_378_137.0;
pub(crate) const WGS84_INV_FLATTENING: f64 = 298.257_223_563;
pub(crate) const WGS84_SEMI_MINOR_M: f64 = WGS84_SEMI_MAJOR_M * (1.0 - 1.0 / WGS84_INV_FLATTENING);

pub(crate) const WGS84_WKT: &str = "GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563,AUTHORITY[\"EPSG\",\"7030\"]],AUTHORITY[\"EPSG\",\"6326\"]],PRIMEM[\"Greenwich\",0,AUTHORITY[\"EPSG\",\"8901\"]],UNIT[\"degree\",0.0174532925199433,AUTHORITY[\"EPSG\",\"9122\"]],AUTHORITY[\"EPSG\",\"4326\"]]";
pub(crate) const WEB_MERCATOR_WKT: &str = "PROJCS[\"WGS 84 / Pseudo-Mercator\",GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563,AUTHORITY[\"EPSG\",\"7030\"]],AUTHORITY[\"EPSG\",\"6326\"]],PRIMEM[\"Greenwich\",0,AUTHORITY[\"EPSG\",\"8901\"]],UNIT[\"degree\",0.0174532925199433,AUTHORITY[\"EPSG\",\"9122\"]],AUTHORITY[\"EPSG\",\"4326\"]],PROJECTION[\"Mercator_1SP\"],PARAMETER[\"central_meridian\",0],PARAMETER[\"scale_factor\",1],PARAMETER[\"false_easting\",0],PARAMETER[\"false_northing\",0],UNIT[\"metre\",1,AUTHORITY[\"EPSG\",\"9001\"]],EXTENSION[\"PROJ4\",\"+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs\"],AUTHORITY[\"EPSG\",\"3857\"]]";

/// Escape backslashes and double quotes for WKT 1 quoted strings.
#[inline]
pub(crate) fn escape_wkt(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Lightweight parsed PROJ4 key/value map (keys lowercased).
pub(crate) struct Proj4Params(BTreeMap<String, String>);

impl Proj4Params {
    pub(crate) fn parse(proj4: &str) -> Self {
        let mut map = BTreeMap::new();
        for tok in proj4.split_whitespace() {
            let Some(rest) = tok.strip_prefix('+') else { continue };
            match rest.split_once('=') {
                Some((k, v)) => map.insert(k.to_ascii_lowercase(), v.to_string()),
                None => map.insert(rest.to_ascii_lowercase(), String::new()),
            };
        }
        Self(map)
    }

    #[inline]
    pub(crate) fn str(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(String::as_str)
    }

    #[inline]
    pub(crate) fn str_lower(&self, k: &str) -> Option<String> {
        self.0.get(k).map(|v| v.to_ascii_lowercase())
    }

    #[inline]
    pub(crate) fn opt_f64(&self, k: &str) -> Option<f64> {
        self.0.get(k).and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite())
    }

    #[inline]
    pub(crate) fn f64(&self, k: &str, default: f64) -> f64 {
        self.opt_f64(k).unwrap_or(default)
    }

    #[inline]
    pub(crate) fn scale(&self) -> f64 {
        self.f64("k_0", self.f64("k", 1.0))
    }

    fn parse_positive_opt(&self, k: &str) -> std::result::Result<Option<f64>, String> {
        let Some(raw) = self.str(k) else {
            return Ok(None);
        };
        match raw.parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 => Ok(Some(v)),
            _ => Err(format!("invalid +{k}={raw}: expected finite value > 0")),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Ellipsoid {
    pub name: &'static str,
    pub a: f64,
    pub b: f64,
    /// Inverse flattening (`1/f`), or `None` for a sphere.
    pub inv_f: Option<f64>,
    pub is_wgs84: bool,
}

impl Ellipsoid {
    pub(crate) const fn wgs84() -> Self {
        Self { name: "WGS 84", a: WGS84_SEMI_MAJOR_M, b: WGS84_SEMI_MINOR_M, inv_f: Some(WGS84_INV_FLATTENING), is_wgs84: true }
    }

    const fn sphere(name: &'static str, r: f64) -> Self {
        Self { name, a: r, b: r, inv_f: None, is_wgs84: false }
    }

    fn from_a_rf(name: &'static str, a: f64, rf: f64) -> Self {
        let is_wgs84 = (a - WGS84_SEMI_MAJOR_M).abs() < 1e-3 && (rf - WGS84_INV_FLATTENING).abs() < 1e-6;
        Self { name: if is_wgs84 { "WGS 84" } else { name }, a, b: a * (1.0 - 1.0 / rf), inv_f: Some(rf), is_wgs84 }
    }

    fn from_axes_named(name: &'static str, a: f64, b: f64) -> Self {
        if a > b && b > 0.0 {
            let rf = a / (a - b);
            let is_wgs84 = (a - WGS84_SEMI_MAJOR_M).abs() < 1e-3 && (rf - WGS84_INV_FLATTENING).abs() < 1e-6;
            Self {
                name: if is_wgs84 { "WGS 84" } else { name },
                a,
                b,
                inv_f: Some(rf),
                is_wgs84,
            }
        } else {
            Self { name: "Custom_Sphere", a, b, inv_f: None, is_wgs84: false }
        }
    }

    pub(crate) fn from_axes(a: f64, b: f64) -> Self {
        Self::from_axes_named("Custom_Spheroid", a, b)
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "wgs84" => Some(Self::wgs84()),
            "grs80" | "nad83" => Some(Self::from_a_rf("GRS 1980", WGS84_SEMI_MAJOR_M, 298.257_222_101)),
            "cgcs2000" => Some(Self::from_a_rf("CGCS2000", WGS84_SEMI_MAJOR_M, 298.257_222_101)),
            "sphere" => Some(Self::sphere("Normal Sphere", 6_370_997.0)),
            "wgs72" => Some(Self::from_a_rf("WGS 72", 6_378_135.0, 298.26)),
            "bessel" => Some(Self::from_a_rf("Bessel 1841", 6_377_397.155, 299.152_812_8)),
            "intl" => Some(Self::from_a_rf("International 1909 (Hayford)", 6_378_388.0, 297.0)),
            "clrk66" | "nad27" => Some(Self::from_axes_named("Clarke 1866", 6_378_206.4, 6_356_583.8)),
            "krass" => Some(Self::from_a_rf("Krassovsky, 1942", 6_378_245.0, 298.3)),
            "airy" => Some(Self::from_axes_named("Airy 1830", 6_377_563.396, 6_356_256.910)),
            "wgs66" => Some(Self::from_a_rf("WGS 66", 6_378_145.0, 298.25)),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn wkt_inv_f(&self) -> f64 {
        self.inv_f.unwrap_or(0.0)
    }

    /// Resolve ellipsoid parameters from parsed PROJ4 parameters.
    ///
    /// Returns `Ok(None)` when `+ellps`/`+datum` names an unrecognized ellipsoid (rather than
    /// silently masquerading as WGS84), and `Err(...)` for invalid axis/flattening values.
    pub(crate) fn try_from_proj4(p: &Proj4Params) -> std::result::Result<Option<Self>, String> {
        // In PROJ `pj_ell_set`, `+R` overrides ellipsoid parameters unconditionally.
        if let Some(r) = p.parse_positive_opt("r")? {
            return Ok(Some(Self::sphere("Custom_Sphere", r)));
        }

        let ellps = p.str_lower("ellps");
        let datum = p.str_lower("datum");
        let base: Option<Ellipsoid> = match ellps.as_deref().or(datum.as_deref()) {
            None => Some(Self::wgs84()),
            Some(name) => Self::from_name(name),
        };
        let non_wgs84_datum = datum.as_deref().is_some_and(|d| d != "wgs84")
            || p.str("towgs84").is_some()
            || p.str("nadgrids").is_some_and(|v| !v.eq_ignore_ascii_case("@null"))
            || p.str("pm").is_some();

        let explicit_a = p.parse_positive_opt("a")?;
        let explicit_b = p.parse_positive_opt("b")?;

        let valid_rf = if let Some(raw) = p.str("rf") {
            match raw.parse::<f64>() {
                Ok(v) if v.is_finite() && (v == 0.0 || v > 1.0) => Some(v),
                _ => {
                    return Err(format!(
                        "invalid +rf={raw}: expected 0 or finite value > 1"
                    ));
                }
            }
        } else {
            None
        };
        let valid_f = if let Some(raw) = p.str("f") {
            match raw.parse::<f64>() {
                Ok(v) if v.is_finite() && (0.0..1.0).contains(&v) => Some(v),
                _ => {
                    return Err(format!(
                        "invalid +f={raw}: expected finite value in [0, 1)"
                    ));
                }
            }
        } else {
            None
        };

        let a_opt = explicit_a.or_else(|| base.map(|e| e.a));
        let mut resolved = if let Some(b) = explicit_b {
            a_opt.map(|a| Self::from_axes(a, b))
        } else if let Some(rf) = valid_rf {
            a_opt.map(|a| {
                if rf == 0.0 {
                    Self::sphere("Custom_Sphere", a)
                } else {
                    Self::from_a_rf("Custom_Spheroid", a, rf)
                }
            })
        } else if let Some(f) = valid_f {
            a_opt.map(|a| {
                if f == 0.0 {
                    Self::sphere("Custom_Sphere", a)
                } else {
                    Self::from_a_rf("Custom_Spheroid", a, 1.0 / f)
                }
            })
        } else if let Some(a) = explicit_a {
            base.map(|b_ellps| {
                b_ellps.inv_f.map_or_else(
                    || Self::sphere("Custom_Sphere", a),
                    |rf| Self::from_a_rf("Custom_Spheroid", a, rf),
                )
            })
        } else {
            base
        };

        if non_wgs84_datum {
            if let Some(ref mut e) = resolved {
                e.is_wgs84 = false;
            }
        }
        Ok(resolved)
    }
}

/// Validate ellipsoid axis and flattening parameters in a raw PROJ4 string.
pub(crate) fn validate_proj4_ellipsoid(proj4: &str) -> crate::error::Result<()> {
    Ellipsoid::try_from_proj4(&Proj4Params::parse(proj4))
        .map(|_| ())
        .map_err(|msg| crate::error::ComposatError::Projection(format!("invalid PROJ4 '{proj4}': {msg}")))
}

/// Normalized, case-insensitive projection kind parsed from a PROJ4 definition.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Proj4ProjectionKind {
    Geographic,
    Lcc {
        lat_1: f64,
        lat_2: f64,
        lat_0: f64,
        lon_0: f64,
        x_0: f64,
        y_0: f64,
    },
    PolarStereographic {
        lat_0: f64,
        lat_ts: Option<f64>,
        lon_0: f64,
        k: f64,
        x_0: f64,
        y_0: f64,
    },
    Stereographic {
        lat_0: f64,
        lon_0: f64,
        k: f64,
        x_0: f64,
        y_0: f64,
    },
    Equirectangular {
        lat_ts: f64,
        lat_0: f64,
        lon_0: f64,
        x_0: f64,
        y_0: f64,
    },
    Mercator {
        lat_ts: Option<f64>,
        lat_0: f64,
        lon_0: f64,
        k: f64,
        x_0: f64,
        y_0: f64,
    },
    TransverseMercator {
        lat_0: f64,
        lon_0: f64,
        k: f64,
        x_0: f64,
        y_0: f64,
    },
    Unknown,
}

/// Strongly-typed normalized PROJ4 CRS parameters shared by GeoTIFF and NetCDF writers.
#[derive(Clone, Debug)]
pub(crate) struct NormalizedProj4 {
    pub kind: Proj4ProjectionKind,
    pub ellipsoid: Option<Ellipsoid>,
    pub ellipsoid_error: Option<String>,
}

impl NormalizedProj4 {
    pub(crate) fn parse(proj4: &str, is_geographic: bool) -> Self {
        let p = Proj4Params::parse(proj4);
        let (ellipsoid, ellipsoid_error) = match Ellipsoid::try_from_proj4(&p) {
            Ok(e) => (e, None),
            Err(msg) => (None, Some(msg)),
        };

        let proj = p.str_lower("proj");
        let kind = if is_geographic || matches!(proj.as_deref(), Some("longlat" | "latlong")) {
            Proj4ProjectionKind::Geographic
        } else {
            let (lon_0, lat_0, x_0, y_0, k) = (
                p.f64("lon_0", 0.0),
                p.f64("lat_0", 0.0),
                p.f64("x_0", 0.0),
                p.f64("y_0", 0.0),
                p.scale(),
            );
            match proj.as_deref() {
                Some("lcc") => {
                    let lat_1 = p.f64("lat_1", 0.0);
                    let lat_2 = p.f64("lat_2", lat_1);
                    Proj4ProjectionKind::Lcc {
                        lat_1,
                        lat_2,
                        lat_0,
                        lon_0,
                        x_0,
                        y_0,
                    }
                }
                Some("stere") => {
                    if (lat_0.abs() - 90.0).abs() < 1e-6 {
                        Proj4ProjectionKind::PolarStereographic {
                            lat_0,
                            lat_ts: p.opt_f64("lat_ts"),
                            lon_0,
                            k,
                            x_0,
                            y_0,
                        }
                    } else {
                        Proj4ProjectionKind::Stereographic {
                            lat_0,
                            lon_0,
                            k,
                            x_0,
                            y_0,
                        }
                    }
                }
                Some("eqc") => Proj4ProjectionKind::Equirectangular {
                    lat_ts: p.f64("lat_ts", 0.0),
                    lat_0,
                    lon_0,
                    x_0,
                    y_0,
                },
                Some("merc") => Proj4ProjectionKind::Mercator {
                    lat_ts: p.opt_f64("lat_ts"),
                    lat_0,
                    lon_0,
                    k,
                    x_0,
                    y_0,
                },
                Some("tmerc") => Proj4ProjectionKind::TransverseMercator {
                    lat_0,
                    lon_0,
                    k,
                    x_0,
                    y_0,
                },
                _ => Proj4ProjectionKind::Unknown,
            }
        };

        Self {
            kind,
            ellipsoid,
            ellipsoid_error,
        }
    }

    pub(crate) fn to_wkt(&self, proj4: &str) -> Option<String> {
        let e = self.ellipsoid.as_ref()?;
        let geogcs = geogcs_wkt(e);
        let (name, body) = match self.kind {
            Proj4ProjectionKind::Geographic => return Some(geogcs),
            Proj4ProjectionKind::Lcc { lat_1, lat_2, lat_0, lon_0, x_0, y_0 } => (
                "Lambert_Conformal_Conic_2SP",
                format!(
                    "PARAMETER[\"standard_parallel_1\",{lat_1}],PARAMETER[\"standard_parallel_2\",{lat_2}],PARAMETER[\"latitude_of_origin\",{lat_0}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]"
                ),
            ),
            Proj4ProjectionKind::PolarStereographic { lat_0, lat_ts, lon_0, k, x_0, y_0 } => (
                "Polar_Stereographic",
                format!(
                    "PARAMETER[\"latitude_of_origin\",{}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"scale_factor\",{k}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]",
                    lat_ts.unwrap_or(lat_0)
                ),
            ),
            Proj4ProjectionKind::Stereographic { lat_0, lon_0, k, x_0, y_0 } => (
                "Stereographic",
                format!(
                    "PARAMETER[\"latitude_of_origin\",{lat_0}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"scale_factor\",{k}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]"
                ),
            ),
            Proj4ProjectionKind::Equirectangular { lat_ts, lat_0, lon_0, x_0, y_0 } => (
                "Equirectangular",
                format!(
                    "PARAMETER[\"latitude_of_origin\",{lat_0}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"standard_parallel_1\",{lat_ts}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]"
                ),
            ),
            Proj4ProjectionKind::Mercator { lat_ts, lat_0, lon_0, k, x_0, y_0 } => match lat_ts {
                Some(ts) if ts != 0.0 => (
                    "Mercator_2SP",
                    format!(
                        "PARAMETER[\"standard_parallel_1\",{ts}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]"
                    ),
                ),
                _ => (
                    "Mercator_1SP",
                    format!(
                        "PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"latitude_of_origin\",{lat_0}],PARAMETER[\"scale_factor\",{k}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]"
                    ),
                ),
            },
            Proj4ProjectionKind::TransverseMercator { lat_0, lon_0, k, x_0, y_0 } => (
                "Transverse_Mercator",
                format!(
                    "PARAMETER[\"latitude_of_origin\",{lat_0}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"scale_factor\",{k}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]"
                ),
            ),
            Proj4ProjectionKind::Unknown => return None,
        };
        Some(projcs_wkt(name, &geogcs, &body, proj4))
    }
}

pub(crate) fn geogcs_wkt(e: &Ellipsoid) -> String {
    if e.is_wgs84 {
        return WGS84_WKT.to_string();
    }
    format!(
        "GEOGCS[\"{0}\",DATUM[\"Custom_Datum\",SPHEROID[\"{0}\",{1},{2}]],PRIMEM[\"Greenwich\",0],UNIT[\"degree\",0.0174532925199433]]",
        e.name, e.a, e.wkt_inv_f()
    )
}

fn projcs_wkt(name: &str, geogcs: &str, body: &str, proj4: &str) -> String {
    format!(
        "PROJCS[\"{name}\",{geogcs},PROJECTION[\"{name}\"],{body},UNIT[\"metre\",1],EXTENSION[\"PROJ4\",\"{}\"]]",
        escape_wkt(proj4)
    )
}

pub(crate) fn geostationary_wkt(lon_0: f64, h: f64, e: &Ellipsoid, proj4: &str) -> String {
    let geogcs = format!(
        "GEOGCS[\"Custom_GEOGCS\",DATUM[\"Custom_Datum\",SPHEROID[\"Custom_Spheroid\",{},{}]],PRIMEM[\"Greenwich\",0],UNIT[\"degree\",0.0174532925199433]]",
        e.a, e.wkt_inv_f()
    );
    let body = format!(
        "PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"satellite_height\",{h}],PARAMETER[\"false_easting\",0],PARAMETER[\"false_northing\",0]"
    );
    projcs_wkt("Geostationary_Satellite", &geogcs, &body, proj4)
}

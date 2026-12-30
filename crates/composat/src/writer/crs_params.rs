use std::collections::BTreeMap;

pub(crate) const WGS84_SEMI_MAJOR_M: f64 = 6_378_137.0;
pub(crate) const WGS84_INV_FLATTENING: f64 = 298.257_223_563;
pub(crate) const WGS84_SEMI_MINOR_M: f64 = WGS84_SEMI_MAJOR_M * (1.0 - 1.0 / WGS84_INV_FLATTENING);

pub(crate) const WGS84_WKT: &str = "GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563,AUTHORITY[\"EPSG\",\"7030\"]],AUTHORITY[\"EPSG\",\"6326\"]],PRIMEM[\"Greenwich\",0,AUTHORITY[\"EPSG\",\"8901\"]],UNIT[\"degree\",0.0174532925199433,AUTHORITY[\"EPSG\",\"9122\"]],AUTHORITY[\"EPSG\",\"4326\"]]";
pub(crate) const WEB_MERCATOR_WKT: &str = "PROJCS[\"WGS 84 / Pseudo-Mercator\",GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563,AUTHORITY[\"EPSG\",\"7030\"]],AUTHORITY[\"EPSG\",\"6326\"]],PRIMEM[\"Greenwich\",0,AUTHORITY[\"EPSG\",\"8901\"]],UNIT[\"degree\",0.0174532925199433,AUTHORITY[\"EPSG\",\"9122\"]],AUTHORITY[\"EPSG\",\"4326\"]],PROJECTION[\"Mercator_1SP\"],PARAMETER[\"central_meridian\",0],PARAMETER[\"scale_factor\",1],PARAMETER[\"false_easting\",0],PARAMETER[\"false_northing\",0],UNIT[\"metre\",1,AUTHORITY[\"EPSG\",\"9001\"]],EXTENSION[\"PROJ4\",\"+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs\"],AUTHORITY[\"EPSG\",\"3857\"]]";

// GeoTIFF projection keys and coordinate transform codes (OGC 19-008r4).
const KEY_STD_PARALLEL1: u16 = 3078;
const KEY_STD_PARALLEL2: u16 = 3079;
const KEY_NAT_ORIGIN_LONG: u16 = 3080;
const KEY_NAT_ORIGIN_LAT: u16 = 3081;
const KEY_FALSE_EASTING: u16 = 3082;
const KEY_FALSE_NORTHING: u16 = 3083;
const KEY_FALSE_ORIGIN_LONG: u16 = 3084;
const KEY_FALSE_ORIGIN_LAT: u16 = 3085;
const KEY_FALSE_ORIGIN_EASTING: u16 = 3086;
const KEY_FALSE_ORIGIN_NORTHING: u16 = 3087;
const KEY_CENTER_LONG: u16 = 3088;
const KEY_CENTER_LAT: u16 = 3089;
const KEY_SCALE_AT_NAT_ORIGIN: u16 = 3092;
const KEY_STRAIGHT_VERT_POLE_LONG: u16 = 3095;

const CT_TRANSVERSE_MERCATOR: u16 = 1;
const CT_MERCATOR: u16 = 7;
const CT_LAMBERT_CONF_CONIC_2SP: u16 = 8;
const CT_STEREOGRAPHIC: u16 = 14;
const CT_POLAR_STEREOGRAPHIC: u16 = 15;
const CT_EQUIRECTANGULAR: u16 = 17;

/// Escape backslashes and double quotes for WKT 1 quoted strings.
#[inline]
pub(crate) fn escape_wkt(s: &str) -> String { s.replace('\\', "\\\\").replace('"', "\\\"") }

/// Lightweight parsed PROJ4 key/value map (keys lowercased).
pub(crate) struct Proj4Params(BTreeMap<String, String>);

impl Proj4Params {
    pub(crate) fn parse(proj4: &str) -> Self {
        Self(
            proj4
                .split_whitespace()
                .filter_map(|tok| tok.strip_prefix('+'))
                .map(|rest| match rest.split_once('=') {
                    Some((k, v)) => (k.to_ascii_lowercase(), v.to_string()),
                    None => (rest.to_ascii_lowercase(), String::new()),
                })
                .collect(),
        )
    }
    #[inline] pub(crate) fn str(&self, k: &str) -> Option<&str> { self.0.get(k).map(String::as_str) }
    #[inline] pub(crate) fn str_lower(&self, k: &str) -> Option<String> { self.0.get(k).map(|v| v.to_ascii_lowercase()) }
    #[inline] pub(crate) fn opt_f64(&self, k: &str) -> Option<f64> { self.0.get(k).and_then(|v| v.parse().ok()).filter(|v: &f64| v.is_finite()) }
    #[inline] pub(crate) fn f64(&self, k: &str, default: f64) -> f64 { self.opt_f64(k).unwrap_or(default) }
    #[inline] pub(crate) fn scale(&self) -> f64 { self.f64("k_0", self.f64("k", 1.0)) }

    fn parse_checked_opt(&self, k: &str, pred: impl FnOnce(f64) -> bool, expected: &str) -> std::result::Result<Option<f64>, String> {
        let Some(raw) = self.str(k) else { return Ok(None) };
        match raw.parse::<f64>() {
            Ok(v) if v.is_finite() && pred(v) => Ok(Some(v)),
            _ => Err(format!("invalid +{k}={raw}: expected {expected}")),
        }
    }
}

#[derive(Clone, Copy)]
enum EllipsoidShape { Sphere, InvF(f64), SemiMinor(f64) }

const NAMED_ELLIPSOIDS: &[(&str, &str, f64, EllipsoidShape)] = &[
    ("wgs84", "WGS 84", WGS84_SEMI_MAJOR_M, EllipsoidShape::InvF(WGS84_INV_FLATTENING)),
    ("grs80", "GRS 1980", WGS84_SEMI_MAJOR_M, EllipsoidShape::InvF(298.257_222_101)),
    ("nad83", "GRS 1980", WGS84_SEMI_MAJOR_M, EllipsoidShape::InvF(298.257_222_101)),
    ("cgcs2000", "CGCS2000", WGS84_SEMI_MAJOR_M, EllipsoidShape::InvF(298.257_222_101)),
    ("sphere", "Normal Sphere", 6_370_997.0, EllipsoidShape::Sphere),
    ("wgs72", "WGS 72", 6_378_135.0, EllipsoidShape::InvF(298.26)),
    ("bessel", "Bessel 1841", 6_377_397.155, EllipsoidShape::InvF(299.152_812_8)),
    ("intl", "International 1909 (Hayford)", 6_378_388.0, EllipsoidShape::InvF(297.0)),
    ("clrk66", "Clarke 1866", 6_378_206.4, EllipsoidShape::SemiMinor(6_356_583.8)),
    ("nad27", "Clarke 1866", 6_378_206.4, EllipsoidShape::SemiMinor(6_356_583.8)),
    ("krass", "Krassovsky, 1942", 6_378_245.0, EllipsoidShape::InvF(298.3)),
    ("airy", "Airy 1830", 6_377_563.396, EllipsoidShape::SemiMinor(6_356_256.910)),
    ("wgs66", "WGS 66", 6_378_145.0, EllipsoidShape::InvF(298.25)),
];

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
    const fn sphere(name: &'static str, r: f64) -> Self { Self { name, a: r, b: r, inv_f: None, is_wgs84: false } }
    #[inline] pub(crate) fn wkt_inv_f(&self) -> f64 { self.inv_f.unwrap_or(0.0) }

    fn from_a_rf(name: &'static str, a: f64, rf: f64) -> Self {
        let is_wgs84 = (a - WGS84_SEMI_MAJOR_M).abs() < 1e-3 && (rf - WGS84_INV_FLATTENING).abs() < 1e-6;
        Self { name: if is_wgs84 { "WGS 84" } else { name }, a, b: a * (1.0 - 1.0 / rf), inv_f: Some(rf), is_wgs84 }
    }

    pub(crate) fn from_axes(a: f64, b: f64) -> Self {
        if a > b && b > 0.0 { Self::from_a_rf("Custom_Spheroid", a, a / (a - b)) }
        else { Self { name: "Custom_Sphere", a, b, inv_f: None, is_wgs84: false } }
    }

    fn from_name(alias: &str) -> Option<Self> {
        let (_, name, a, shape) = NAMED_ELLIPSOIDS.iter().copied().find(|(k, ..)| *k == alias)?;
        Some(match shape {
            EllipsoidShape::Sphere => Self::sphere(name, a),
            EllipsoidShape::InvF(rf) => Self::from_a_rf(name, a, rf),
            EllipsoidShape::SemiMinor(b) if a > b && b > 0.0 => Self::from_a_rf(name, a, a / (a - b)),
            EllipsoidShape::SemiMinor(_) => Self::sphere("Custom_Sphere", a),
        })
    }

    /// Resolve ellipsoid parameters from parsed PROJ4 parameters.
    pub(crate) fn try_from_proj4(p: &Proj4Params) -> std::result::Result<Option<Self>, String> {
        if let Some(r) = p.parse_checked_opt("r", |v| v > 0.0, "finite value > 0")? {
            return Ok(Some(Self::sphere("Custom_Sphere", r)));
        }
        let (ellps, datum) = (p.str_lower("ellps"), p.str_lower("datum"));
        let base = ellps.as_deref().or(datum.as_deref()).map_or(Some(Self::wgs84()), Self::from_name);
        let non_wgs84_datum = datum.as_deref().is_some_and(|d| d != "wgs84")
            || p.str("towgs84").is_some()
            || p.str("nadgrids").is_some_and(|v| !v.eq_ignore_ascii_case("@null"))
            || p.str("pm").is_some();

        let explicit_a = p.parse_checked_opt("a", |v| v > 0.0, "finite value > 0")?;
        let explicit_b = p.parse_checked_opt("b", |v| v > 0.0, "finite value > 0")?;
        let valid_rf = p.parse_checked_opt("rf", |v| v == 0.0 || v > 1.0, "0 or finite value > 1")?;
        let valid_f = p.parse_checked_opt("f", |v| (0.0..1.0).contains(&v), "finite value in [0, 1)")?;

        let a_opt = explicit_a.or_else(|| base.map(|e| e.a));
        let from_rf = |a: f64, rf: f64| {
            if rf == 0.0 { Self::sphere("Custom_Sphere", a) } else { Self::from_a_rf("Custom_Spheroid", a, rf) }
        };
        let mut resolved = if let Some(b) = explicit_b { a_opt.map(|a| Self::from_axes(a, b)) }
            else if let Some(rf) = valid_rf { a_opt.map(|a| from_rf(a, rf)) }
            else if let Some(f) = valid_f { a_opt.map(|a| from_rf(a, if f == 0.0 { 0.0 } else { 1.0 / f })) }
            else if let Some(a) = explicit_a { base.map(|e| from_rf(a, e.inv_f.unwrap_or(0.0))) }
            else { base };
        if non_wgs84_datum {
            if let Some(ref mut e) = resolved { e.is_wgs84 = false; }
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

/// Single declarative mapping driving WKT, GeoTIFF GeoKeys, and CF-1.8 NetCDF attributes.
#[derive(Clone, Debug)]
pub(crate) struct ProjectedMeta {
    pub wkt_name: &'static str,
    pub wkt_params: Vec<(&'static str, f64)>,
    pub geokey_ct: u16,
    pub geokey_params: Vec<(u16, f64)>,
    pub cf_grid_mapping: Option<&'static str>,
    pub cf_pair: Option<(&'static str, [f64; 2])>,
    pub cf_scalars: Vec<(&'static str, f64)>,
}

impl ProjectedMeta {
    #[allow(clippy::too_many_arguments)]
    fn new(
        wkt_name: &'static str,
        wkt_head: &[(&'static str, f64)],
        geokey_ct: u16,
        gk_head: &[(u16, f64)],
        cf_grid_mapping: Option<&'static str>,
        cf_pair: Option<(&'static str, [f64; 2])>,
        cf_head: &[(&'static str, f64)],
        x_0: f64,
        y_0: f64,
        false_origin_gk: bool,
    ) -> Self {
        let mut wkt_params = wkt_head.to_vec();
        wkt_params.extend([("false_easting", x_0), ("false_northing", y_0)]);
        let mut geokey_params = gk_head.to_vec();
        let (kx, ky) = if false_origin_gk {
            (KEY_FALSE_ORIGIN_EASTING, KEY_FALSE_ORIGIN_NORTHING)
        } else {
            (KEY_FALSE_EASTING, KEY_FALSE_NORTHING)
        };
        geokey_params.extend([(kx, x_0), (ky, y_0)]);
        let mut cf_scalars = cf_head.to_vec();
        cf_scalars.extend([("false_easting", x_0), ("false_northing", y_0)]);
        Self { wkt_name, wkt_params, geokey_ct, geokey_params, cf_grid_mapping, cf_pair, cf_scalars }
    }
}

/// Normalized, case-insensitive projection kind parsed from a PROJ4 definition.
#[derive(Clone, Debug)]
pub(crate) enum NormalizedProjKind { Geographic, Projected(ProjectedMeta), Unknown }

/// Strongly-typed normalized PROJ4 CRS parameters shared by GeoTIFF and NetCDF writers.
#[derive(Clone, Debug)]
pub(crate) struct NormalizedProj4 {
    pub kind: NormalizedProjKind,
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
            NormalizedProjKind::Geographic
        } else {
            let (lon_0, lat_0, x_0, y_0, k) = (
                p.f64("lon_0", 0.0), p.f64("lat_0", 0.0), p.f64("x_0", 0.0), p.f64("y_0", 0.0), p.scale(),
            );
            let std_gk = [(KEY_NAT_ORIGIN_LONG, lon_0), (KEY_NAT_ORIGIN_LAT, lat_0), (KEY_SCALE_AT_NAT_ORIGIN, k)];
            let std_wkt = |lat: f64| [("latitude_of_origin", lat), ("central_meridian", lon_0), ("scale_factor", k)];
            let ts_or_k = |ts: Option<f64>| ts.map_or(("scale_factor_at_projection_origin", k), |v| ("standard_parallel", v));

            let meta = match proj.as_deref() {
                Some("lcc") => {
                    let lat_1 = p.f64("lat_1", 0.0);
                    let lat_2 = p.f64("lat_2", lat_1);
                    Some(ProjectedMeta::new(
                        "Lambert_Conformal_Conic_2SP",
                        &[("standard_parallel_1", lat_1), ("standard_parallel_2", lat_2), ("latitude_of_origin", lat_0), ("central_meridian", lon_0)],
                        CT_LAMBERT_CONF_CONIC_2SP,
                        &[(KEY_STD_PARALLEL1, lat_1), (KEY_STD_PARALLEL2, lat_2), (KEY_FALSE_ORIGIN_LONG, lon_0), (KEY_FALSE_ORIGIN_LAT, lat_0)],
                        Some("lambert_conformal_conic"),
                        Some(("standard_parallel", [lat_1, lat_2])),
                        &[("longitude_of_central_meridian", lon_0), ("latitude_of_projection_origin", lat_0)],
                        x_0, y_0, true,
                    ))
                }
                Some("stere") if (lat_0.abs() - 90.0).abs() < 1e-6 => {
                    let lat_ts = p.opt_f64("lat_ts");
                    let orig_lat = lat_ts.unwrap_or(lat_0);
                    Some(ProjectedMeta::new(
                        "Polar_Stereographic", &std_wkt(orig_lat), CT_POLAR_STEREOGRAPHIC,
                        &[(KEY_STRAIGHT_VERT_POLE_LONG, lon_0), (KEY_NAT_ORIGIN_LAT, orig_lat), (KEY_SCALE_AT_NAT_ORIGIN, k)],
                        Some("polar_stereographic"), None,
                        &[("straight_vertical_longitude_from_pole", lon_0), ("latitude_of_projection_origin", lat_0), ts_or_k(lat_ts)],
                        x_0, y_0, false,
                    ))
                }
                Some("stere") => Some(ProjectedMeta::new(
                    "Stereographic", &std_wkt(lat_0), CT_STEREOGRAPHIC, &std_gk,
                    Some("stereographic"), None,
                    &[("longitude_of_projection_origin", lon_0), ("latitude_of_projection_origin", lat_0), ("scale_factor_at_projection_origin", k)],
                    x_0, y_0, false,
                )),
                Some("eqc") => {
                    let lat_ts = p.f64("lat_ts", 0.0);
                    Some(ProjectedMeta::new(
                        "Equirectangular",
                        &[("latitude_of_origin", lat_0), ("central_meridian", lon_0), ("standard_parallel_1", lat_ts)],
                        CT_EQUIRECTANGULAR,
                        &[(KEY_CENTER_LONG, lon_0), (KEY_CENTER_LAT, lat_0), (KEY_STD_PARALLEL1, lat_ts)],
                        // CF-1.8 has no `grid_mapping_name` for projected eqc; crs_wkt carries it.
                        None, None,
                        &[("standard_parallel", lat_ts), ("longitude_of_central_meridian", lon_0), ("latitude_of_projection_origin", lat_0)],
                        x_0, y_0, false,
                    ))
                }
                Some("merc") => {
                    let lat_ts = p.opt_f64("lat_ts");
                    let (wkt_name, wkt_head): (&str, Vec<(&str, f64)>) = match lat_ts {
                        Some(ts) if ts != 0.0 => ("Mercator_2SP", vec![("standard_parallel_1", ts), ("central_meridian", lon_0)]),
                        _ => ("Mercator_1SP", vec![("central_meridian", lon_0), ("latitude_of_origin", lat_0), ("scale_factor", k)]),
                    };
                    Some(ProjectedMeta::new(
                        wkt_name, &wkt_head, CT_MERCATOR, &std_gk,
                        Some("mercator"), None,
                        &[("longitude_of_projection_origin", lon_0), ts_or_k(lat_ts)],
                        x_0, y_0, false,
                    ))
                }
                Some("tmerc") => Some(ProjectedMeta::new(
                    "Transverse_Mercator", &std_wkt(lat_0), CT_TRANSVERSE_MERCATOR, &std_gk,
                    Some("transverse_mercator"), None,
                    &[("longitude_of_central_meridian", lon_0), ("latitude_of_projection_origin", lat_0), ("scale_factor_at_central_meridian", k)],
                    x_0, y_0, false,
                )),
                _ => None,
            };
            meta.map_or(NormalizedProjKind::Unknown, NormalizedProjKind::Projected)
        };
        Self { kind, ellipsoid, ellipsoid_error }
    }

    pub(crate) fn to_wkt(&self, proj4: &str) -> Option<String> {
        let geogcs = geogcs_wkt(self.ellipsoid.as_ref()?);
        match &self.kind {
            NormalizedProjKind::Geographic => Some(geogcs),
            NormalizedProjKind::Projected(meta) => {
                let body = meta.wkt_params.iter().map(|(k, v)| format!("PARAMETER[\"{k}\",{v}]")).collect::<Vec<_>>().join(",");
                Some(projcs_wkt(meta.wkt_name, &geogcs, &body, proj4))
            }
            NormalizedProjKind::Unknown => None,
        }
    }
}

pub(crate) fn geogcs_wkt(e: &Ellipsoid) -> String {
    if e.is_wgs84 { return WGS84_WKT.to_string(); }
    format!("GEOGCS[\"{0}\",DATUM[\"Custom_Datum\",SPHEROID[\"{0}\",{1},{2}]],PRIMEM[\"Greenwich\",0],UNIT[\"degree\",0.0174532925199433]]", e.name, e.a, e.wkt_inv_f())
}

fn projcs_wkt(name: &str, geogcs: &str, body: &str, proj4: &str) -> String {
    format!("PROJCS[\"{name}\",{geogcs},PROJECTION[\"{name}\"],{body},UNIT[\"metre\",1],EXTENSION[\"PROJ4\",\"{}\"]]", escape_wkt(proj4))
}

pub(crate) fn geostationary_wkt(lon_0: f64, h: f64, e: &Ellipsoid, proj4: &str) -> String {
    let geogcs = format!("GEOGCS[\"Custom_GEOGCS\",DATUM[\"Custom_Datum\",SPHEROID[\"Custom_Spheroid\",{},{}]],PRIMEM[\"Greenwich\",0],UNIT[\"degree\",0.0174532925199433]]", e.a, e.wkt_inv_f());
    let body = format!("PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"satellite_height\",{h}],PARAMETER[\"false_easting\",0],PARAMETER[\"false_northing\",0]");
    projcs_wkt("Geostationary_Satellite", &geogcs, &body, proj4)
}

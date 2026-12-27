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

    pub(crate) fn from_axes(a: f64, b: f64) -> Self {
        if a > b && b > 0.0 {
            Self::from_a_rf("Custom_Spheroid", a, a / (a - b))
        } else {
            Self { name: "Custom_Sphere", a, b, inv_f: None, is_wgs84: false }
        }
    }

    #[inline]
    pub(crate) fn wkt_inv_f(&self) -> f64 {
        self.inv_f.unwrap_or(0.0)
    }

    pub(crate) fn from_proj4(p: &Proj4Params) -> Self {
        if let Some(r) = p.opt_f64("r").filter(|&v| v > 0.0) {
            return Self::sphere("Custom_Sphere", r);
        }
        let ellps = p.str("ellps").map(str::to_ascii_lowercase);
        let datum = p.str("datum").map(str::to_ascii_lowercase);
        let base = match ellps.as_deref().or(datum.as_deref()) {
            Some("grs80") | Some("nad83") => Self::from_a_rf("GRS 1980", WGS84_SEMI_MAJOR_M, 298.257_222_101),
            Some("cgcs2000") => Self::from_a_rf("CGCS2000", WGS84_SEMI_MAJOR_M, 298.257_222_101),
            Some("sphere") => Self::sphere("Normal Sphere", 6_370_997.0),
            _ => Self::wgs84(),
        };
        let explicit_a = p.opt_f64("a").filter(|&v| v > 0.0);
        let a = explicit_a.unwrap_or(base.a);
        if let Some(b) = p.opt_f64("b").filter(|&v| v > 0.0) {
            return Self::from_axes(a, b);
        }
        if let Some(rf) = p.opt_f64("rf").filter(|&v| v >= 0.0) {
            return if rf == 0.0 { Self::sphere("Custom_Sphere", a) } else if rf > 1.0 { Self::from_a_rf("Custom_Spheroid", a, rf) } else { base };
        }
        if let Some(f) = p.opt_f64("f").filter(|&v| v >= 0.0) {
            return if f == 0.0 { Self::sphere("Custom_Sphere", a) } else if f < 1.0 { Self::from_a_rf("Custom_Spheroid", a, 1.0 / f) } else { base };
        }
        if explicit_a.is_some() {
            return base.inv_f.map_or_else(|| Self::sphere("Custom_Sphere", a), |rf| Self::from_a_rf("Custom_Spheroid", a, rf));
        }
        base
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

pub(crate) fn proj4_wkt(p: &Proj4Params, e: &Ellipsoid, is_geographic: bool, proj4: &str) -> Option<String> {
    let geogcs = geogcs_wkt(e);
    if is_geographic {
        return Some(geogcs);
    }
    let (lon_0, lat_0, x_0, y_0, k) = (p.f64("lon_0", 0.0), p.f64("lat_0", 0.0), p.f64("x_0", 0.0), p.f64("y_0", 0.0), p.scale());
    let (name, body) = match p.str("proj") {
        Some("lcc") => {
            let lat_1 = p.f64("lat_1", 0.0);
            let lat_2 = p.f64("lat_2", lat_1);
            ("Lambert_Conformal_Conic_2SP", format!("PARAMETER[\"standard_parallel_1\",{lat_1}],PARAMETER[\"standard_parallel_2\",{lat_2}],PARAMETER[\"latitude_of_origin\",{lat_0}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]"))
        }
        Some("stere") => {
            let (n, lo) = if (lat_0.abs() - 90.0).abs() < 1e-6 { ("Polar_Stereographic", p.opt_f64("lat_ts").unwrap_or(lat_0)) } else { ("Stereographic", lat_0) };
            (n, format!("PARAMETER[\"latitude_of_origin\",{lo}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"scale_factor\",{k}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]"))
        }
        Some("eqc") => ("Equirectangular", format!("PARAMETER[\"latitude_of_origin\",{lat_0}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"standard_parallel_1\",{}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]", p.f64("lat_ts", 0.0))),
        Some("merc") => match p.opt_f64("lat_ts") {
            Some(ts) if ts != 0.0 => ("Mercator_2SP", format!("PARAMETER[\"standard_parallel_1\",{ts}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]")),
            _ => ("Mercator_1SP", format!("PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"latitude_of_origin\",{lat_0}],PARAMETER[\"scale_factor\",{k}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]")),
        },
        Some("tmerc") => ("Transverse_Mercator", format!("PARAMETER[\"latitude_of_origin\",{lat_0}],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"scale_factor\",{k}],PARAMETER[\"false_easting\",{x_0}],PARAMETER[\"false_northing\",{y_0}]")),
        _ => return None,
    };
    Some(projcs_wkt(name, &geogcs, &body, proj4))
}

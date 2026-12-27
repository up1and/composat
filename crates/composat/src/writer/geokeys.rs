use std::collections::BTreeMap;

use crate::geo::{AreaDefinition, CrsDescriptor};

pub const TAG_MODEL_PIXEL_SCALE: u16 = 33550;
pub const TAG_MODEL_TIEPOINT: u16 = 33922;
pub const TAG_GEO_KEY_DIRECTORY: u16 = 34735;
pub const TAG_GEO_DOUBLE_PARAMS: u16 = 34736;
pub const TAG_GEO_ASCII_PARAMS: u16 = 34737;
pub const TAG_GDAL_NODATA: u16 = 42113;

// GeoKey IDs (GeoTIFF 1.0 / OGC 19-008r4)
const KEY_GT_MODEL_TYPE: u16 = 1024;
const KEY_GT_RASTER_TYPE: u16 = 1025;
const KEY_GEOGRAPHIC_TYPE: u16 = 2048;
const KEY_GEOG_ANGULAR_UNITS: u16 = 2054;
const KEY_GEOG_SEMI_MAJOR_AXIS: u16 = 2057;
const KEY_GEOG_SEMI_MINOR_AXIS: u16 = 2058;
const KEY_PROJECTED_CS_TYPE: u16 = 3072;
const KEY_PCS_CITATION: u16 = 3073;
const KEY_PROJECTION: u16 = 3074;
const KEY_PROJ_COORD_TRANS: u16 = 3075;
const KEY_PROJ_LINEAR_UNITS: u16 = 3076;
const KEY_PROJ_STD_PARALLEL1: u16 = 3078;
const KEY_PROJ_STD_PARALLEL2: u16 = 3079;
const KEY_PROJ_NAT_ORIGIN_LONG: u16 = 3080;
const KEY_PROJ_NAT_ORIGIN_LAT: u16 = 3081;
const KEY_PROJ_FALSE_EASTING: u16 = 3082;
const KEY_PROJ_FALSE_NORTHING: u16 = 3083;
const KEY_PROJ_FALSE_ORIGIN_LONG: u16 = 3084;
const KEY_PROJ_FALSE_ORIGIN_LAT: u16 = 3085;
const KEY_PROJ_FALSE_ORIGIN_EASTING: u16 = 3086;
const KEY_PROJ_FALSE_ORIGIN_NORTHING: u16 = 3087;
const KEY_PROJ_CENTER_LONG: u16 = 3088;
const KEY_PROJ_CENTER_LAT: u16 = 3089;
const KEY_PROJ_SCALE_AT_NAT_ORIGIN: u16 = 3092;
const KEY_PROJ_STRAIGHT_VERT_POLE_LONG: u16 = 3095;

// GeoTIFF code constants
const MODEL_TYPE_PROJECTED: u16 = 1;
const MODEL_TYPE_GEOGRAPHIC: u16 = 2;
const RASTER_PIXEL_IS_AREA: u16 = 1;
const USER_DEFINED: u16 = 32767;
const ANGULAR_DEGREE: u16 = 9102;
const LINEAR_METER: u16 = 9001;
const GCS_WGS84: u16 = 4326;
const PCS_WEB_MERCATOR: u16 = 3857;

const CT_MERCATOR: u16 = 7;
const CT_LAMBERT_CONF_CONIC_2SP: u16 = 8;
const CT_STEREOGRAPHIC: u16 = 14;
const CT_POLAR_STEREOGRAPHIC: u16 = 15;
const CT_EQUIRECTANGULAR: u16 = 17;

/// Complete GeoTIFF tag payload derived from an `AreaDefinition`.
#[derive(Clone, Debug)]
pub struct GeoTiffMetadata {
    pub pixel_scale: [f64; 3],
    pub tiepoint: [f64; 6],
    pub geo_key_directory: Vec<u16>,
    pub geo_double_params: Vec<f64>,
    pub geo_ascii_params: Option<Vec<u8>>,
}

struct GeoKeyBuilder {
    keys: BTreeMap<u16, (u16, u16, u16)>,
    doubles: Vec<f64>,
    ascii: String,
}

impl GeoKeyBuilder {
    fn new() -> Self {
        Self {
            keys: BTreeMap::new(),
            doubles: Vec::new(),
            ascii: String::new(),
        }
    }

    fn set_short(&mut self, key_id: u16, value: u16) {
        self.keys.insert(key_id, (0, 1, value));
    }

    fn set_double(&mut self, key_id: u16, value: f64) {
        let idx = self.doubles.len() as u16;
        self.doubles.push(value);
        self.keys.insert(key_id, (TAG_GEO_DOUBLE_PARAMS, 1, idx));
    }

    fn set_ascii(&mut self, key_id: u16, text: &str) {
        let offset = self.ascii.len() as u16;
        self.ascii.push_str(text);
        self.ascii.push('|');
        let count = (text.len() + 1) as u16;
        self.keys.insert(key_id, (TAG_GEO_ASCII_PARAMS, count, offset));
    }

    fn build(self) -> (Vec<u16>, Vec<f64>, Option<Vec<u8>>) {
        let mut dir = Vec::with_capacity(4 + self.keys.len() * 4);
        dir.extend_from_slice(&[1, 1, 0, self.keys.len() as u16]);
        for (key_id, (loc, count, val_off)) in self.keys {
            dir.extend_from_slice(&[key_id, loc, count, val_off]);
        }
        let ascii_bytes = if self.ascii.is_empty() {
            None
        } else {
            let mut b = self.ascii.into_bytes();
            b.push(0);
            Some(b)
        };
        (dir, self.doubles, ascii_bytes)
    }
}

/// Build GeoTIFF georeferencing tags for `area` (`RasterPixelIsArea` top-left origin).
pub fn build_geotiff_metadata(area: &AreaDefinition) -> GeoTiffMetadata {
    let extent = area.extent();
    let pixel_scale = [area.pixel_size_x(), area.pixel_size_y(), 0.0];
    let tiepoint = [0.0, 0.0, 0.0, extent[0], extent[3], 0.0];

    let mut kb = GeoKeyBuilder::new();
    kb.set_short(KEY_GT_RASTER_TYPE, RASTER_PIXEL_IS_AREA);

    match area.projection().crs_descriptor() {
        CrsDescriptor::GeographicWgs84 => {
            kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_GEOGRAPHIC);
            kb.set_short(KEY_GEOGRAPHIC_TYPE, GCS_WGS84);
            kb.set_short(KEY_GEOG_ANGULAR_UNITS, ANGULAR_DEGREE);
        }
        CrsDescriptor::WebMercator => {
            kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_PROJECTED);
            kb.set_short(KEY_PROJECTED_CS_TYPE, PCS_WEB_MERCATOR);
            kb.set_short(KEY_PROJ_LINEAR_UNITS, LINEAR_METER);
        }
        CrsDescriptor::Geostationary {
            lon_0,
            h,
            a,
            b,
            sweep,
        } => {
            let proj4 = area.projection().proj4_string();
            let inv_f = if a > b {
                a / (a - b)
            } else {
                298.257_223_563
            };
            let pe_string = format!(
                "ESRI PE String = PROJCS[\"Geostationary_Satellite\",GEOGCS[\"Custom_GEOGCS\",DATUM[\"Custom_Datum\",SPHEROID[\"Custom_Spheroid\",{a},{inv_f}]],PRIMEM[\"Greenwich\",0],UNIT[\"degree\",0.0174532925199433]],PROJECTION[\"Geostationary_Satellite\"],PARAMETER[\"central_meridian\",{lon_0}],PARAMETER[\"satellite_height\",{h}],PARAMETER[\"false_easting\",0],PARAMETER[\"false_northing\",0],UNIT[\"metre\",1],EXTENSION[\"PROJ4\",\"{proj4}\"]]"
            );
            let _ = sweep; // Included in EXTENSION["PROJ4", "..."] via GeosProjection::proj4_string().
            kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_PROJECTED);
            kb.set_short(KEY_GEOGRAPHIC_TYPE, GCS_WGS84);
            kb.set_double(KEY_GEOG_SEMI_MAJOR_AXIS, a);
            kb.set_double(KEY_GEOG_SEMI_MINOR_AXIS, b);
            kb.set_short(KEY_PROJECTED_CS_TYPE, USER_DEFINED);
            kb.set_ascii(KEY_PCS_CITATION, &pe_string);
            kb.set_short(KEY_PROJECTION, USER_DEFINED);
            kb.set_short(KEY_PROJ_LINEAR_UNITS, LINEAR_METER);
            kb.set_double(KEY_PROJ_CENTER_LONG, lon_0);
        }
        CrsDescriptor::Proj4 {
            proj4,
            epsg,
            is_geographic,
        } => {
            if is_geographic {
                kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_GEOGRAPHIC);
                kb.set_short(KEY_GEOGRAPHIC_TYPE, epsg.unwrap_or(GCS_WGS84));
                kb.set_short(KEY_GEOG_ANGULAR_UNITS, ANGULAR_DEGREE);
                kb.set_ascii(KEY_PCS_CITATION, &proj4);
            } else {
                let params = parse_proj4_params(&proj4);
                kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_PROJECTED);
                kb.set_short(KEY_GEOGRAPHIC_TYPE, GCS_WGS84);
                kb.set_short(KEY_PROJECTED_CS_TYPE, epsg.unwrap_or(USER_DEFINED));
                kb.set_short(KEY_PROJECTION, USER_DEFINED);
                kb.set_short(KEY_PROJ_LINEAR_UNITS, LINEAR_METER);

                let get_f64 = |k: &str, default: f64| -> f64 {
                    params
                        .get(k)
                        .and_then(|v| v.parse::<f64>().ok())
                        .unwrap_or(default)
                };

                match params.get("proj").map(String::as_str) {
                    Some("lcc") => {
                        let lat_1 = get_f64("lat_1", 0.0);
                        let lat_2 = get_f64("lat_2", lat_1);
                        kb.set_short(KEY_PROJ_COORD_TRANS, CT_LAMBERT_CONF_CONIC_2SP);
                        kb.set_double(KEY_PROJ_STD_PARALLEL1, lat_1);
                        kb.set_double(KEY_PROJ_STD_PARALLEL2, lat_2);
                        kb.set_double(KEY_PROJ_FALSE_ORIGIN_LONG, get_f64("lon_0", 0.0));
                        kb.set_double(KEY_PROJ_FALSE_ORIGIN_LAT, get_f64("lat_0", 0.0));
                        kb.set_double(KEY_PROJ_FALSE_ORIGIN_EASTING, get_f64("x_0", 0.0));
                        kb.set_double(KEY_PROJ_FALSE_ORIGIN_NORTHING, get_f64("y_0", 0.0));
                    }
                    Some("stere") => {
                        let lat_0 = get_f64("lat_0", 0.0);
                        let lon_0 = get_f64("lon_0", 0.0);
                        let scale = get_f64("k_0", get_f64("k", 1.0));
                        if (lat_0.abs() - 90.0).abs() < 1e-6 {
                            kb.set_short(KEY_PROJ_COORD_TRANS, CT_POLAR_STEREOGRAPHIC);
                            kb.set_double(KEY_PROJ_STRAIGHT_VERT_POLE_LONG, lon_0);
                            kb.set_double(KEY_PROJ_NAT_ORIGIN_LAT, get_f64("lat_ts", lat_0));
                        } else {
                            kb.set_short(KEY_PROJ_COORD_TRANS, CT_STEREOGRAPHIC);
                            kb.set_double(KEY_PROJ_NAT_ORIGIN_LONG, lon_0);
                            kb.set_double(KEY_PROJ_NAT_ORIGIN_LAT, lat_0);
                        }
                        kb.set_double(KEY_PROJ_SCALE_AT_NAT_ORIGIN, scale);
                        kb.set_double(KEY_PROJ_FALSE_EASTING, get_f64("x_0", 0.0));
                        kb.set_double(KEY_PROJ_FALSE_NORTHING, get_f64("y_0", 0.0));
                    }
                    Some("eqc") => {
                        kb.set_short(KEY_PROJ_COORD_TRANS, CT_EQUIRECTANGULAR);
                        kb.set_double(KEY_PROJ_CENTER_LONG, get_f64("lon_0", 0.0));
                        kb.set_double(KEY_PROJ_CENTER_LAT, get_f64("lat_0", 0.0));
                        kb.set_double(KEY_PROJ_STD_PARALLEL1, get_f64("lat_ts", 0.0));
                        kb.set_double(KEY_PROJ_FALSE_EASTING, get_f64("x_0", 0.0));
                        kb.set_double(KEY_PROJ_FALSE_NORTHING, get_f64("y_0", 0.0));
                    }
                    Some("merc") => {
                        kb.set_short(KEY_PROJ_COORD_TRANS, CT_MERCATOR);
                        kb.set_double(KEY_PROJ_NAT_ORIGIN_LONG, get_f64("lon_0", 0.0));
                        kb.set_double(KEY_PROJ_NAT_ORIGIN_LAT, get_f64("lat_0", 0.0));
                        kb.set_double(KEY_PROJ_SCALE_AT_NAT_ORIGIN, get_f64("k_0", get_f64("k", 1.0)));
                        kb.set_double(KEY_PROJ_FALSE_EASTING, get_f64("x_0", 0.0));
                        kb.set_double(KEY_PROJ_FALSE_NORTHING, get_f64("y_0", 0.0));
                    }
                    _ => {
                        kb.set_ascii(KEY_PCS_CITATION, &proj4);
                    }
                }
            }
        }
    }

    let (geo_key_directory, geo_double_params, geo_ascii_params) = kb.build();
    GeoTiffMetadata {
        pixel_scale,
        tiepoint,
        geo_key_directory,
        geo_double_params,
        geo_ascii_params,
    }
}

pub(crate) fn parse_proj4_params(proj4: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for tok in proj4.split_whitespace() {
        let Some(rest) = tok.strip_prefix('+') else {
            continue;
        };
        if let Some((k, v)) = rest.split_once('=') {
            map.insert(k.to_ascii_lowercase(), v.to_string());
        } else {
            map.insert(rest.to_ascii_lowercase(), String::new());
        }
    }
    map
}

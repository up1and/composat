use std::collections::BTreeMap;

use crate::geo::{AreaDefinition, CrsDescriptor};
use crate::writer::crs_params::{geostationary_wkt, Ellipsoid, NormalizedProj4, Proj4ProjectionKind};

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
const KEY_GEOG_CITATION: u16 = 2049;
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

const CT_TRANSVERSE_MERCATOR: u16 = 1;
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
            let e = Ellipsoid::from_axes(a, b);
            let pe_string = format!("ESRI PE String = {}", geostationary_wkt(lon_0, h, &e, &proj4));
            let _ = sweep; // Included in EXTENSION["PROJ4", "..."] via GeosProjection::proj4_string().
            kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_PROJECTED);
            if e.is_wgs84 {
                kb.set_short(KEY_GEOGRAPHIC_TYPE, GCS_WGS84);
            } else {
                kb.set_short(KEY_GEOGRAPHIC_TYPE, USER_DEFINED);
                kb.set_double(KEY_GEOG_SEMI_MAJOR_AXIS, e.a);
                kb.set_double(KEY_GEOG_SEMI_MINOR_AXIS, e.b);
            }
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
            let norm = NormalizedProj4::parse(&proj4, is_geographic);
            if is_geographic || matches!(norm.kind, Proj4ProjectionKind::Geographic) {
                kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_GEOGRAPHIC);
                match (epsg, norm.ellipsoid) {
                    (Some(code), _) => kb.set_short(KEY_GEOGRAPHIC_TYPE, code),
                    (None, Some(e)) if e.is_wgs84 => kb.set_short(KEY_GEOGRAPHIC_TYPE, GCS_WGS84),
                    (None, Some(e)) => {
                        kb.set_short(KEY_GEOGRAPHIC_TYPE, USER_DEFINED);
                        kb.set_double(KEY_GEOG_SEMI_MAJOR_AXIS, e.a);
                        kb.set_double(KEY_GEOG_SEMI_MINOR_AXIS, e.b);
                    }
                    (None, None) => kb.set_short(KEY_GEOGRAPHIC_TYPE, USER_DEFINED),
                }
                kb.set_short(KEY_GEOG_ANGULAR_UNITS, ANGULAR_DEGREE);
                kb.set_ascii(KEY_GEOG_CITATION, &proj4);
            } else {
                kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_PROJECTED);
                match norm.ellipsoid {
                    Some(e) if e.is_wgs84 => kb.set_short(KEY_GEOGRAPHIC_TYPE, GCS_WGS84),
                    Some(e) => {
                        kb.set_short(KEY_GEOGRAPHIC_TYPE, USER_DEFINED);
                        kb.set_double(KEY_GEOG_SEMI_MAJOR_AXIS, e.a);
                        kb.set_double(KEY_GEOG_SEMI_MINOR_AXIS, e.b);
                    }
                    None => kb.set_short(KEY_GEOGRAPHIC_TYPE, USER_DEFINED),
                }
                kb.set_short(KEY_PROJECTED_CS_TYPE, epsg.unwrap_or(USER_DEFINED));
                kb.set_short(KEY_PROJECTION, USER_DEFINED);
                kb.set_short(KEY_PROJ_LINEAR_UNITS, LINEAR_METER);

                match norm.kind {
                    Proj4ProjectionKind::Lcc { lat_1, lat_2, lat_0, lon_0, x_0, y_0 } => {
                        kb.set_short(KEY_PROJ_COORD_TRANS, CT_LAMBERT_CONF_CONIC_2SP);
                        kb.set_double(KEY_PROJ_STD_PARALLEL1, lat_1);
                        kb.set_double(KEY_PROJ_STD_PARALLEL2, lat_2);
                        kb.set_double(KEY_PROJ_FALSE_ORIGIN_LONG, lon_0);
                        kb.set_double(KEY_PROJ_FALSE_ORIGIN_LAT, lat_0);
                        kb.set_double(KEY_PROJ_FALSE_ORIGIN_EASTING, x_0);
                        kb.set_double(KEY_PROJ_FALSE_ORIGIN_NORTHING, y_0);
                    }
                    Proj4ProjectionKind::PolarStereographic { lat_0, lat_ts, lon_0, k, x_0, y_0 } => {
                        kb.set_short(KEY_PROJ_COORD_TRANS, CT_POLAR_STEREOGRAPHIC);
                        kb.set_double(KEY_PROJ_STRAIGHT_VERT_POLE_LONG, lon_0);
                        kb.set_double(KEY_PROJ_NAT_ORIGIN_LAT, lat_ts.unwrap_or(lat_0));
                        kb.set_double(KEY_PROJ_SCALE_AT_NAT_ORIGIN, k);
                        kb.set_double(KEY_PROJ_FALSE_EASTING, x_0);
                        kb.set_double(KEY_PROJ_FALSE_NORTHING, y_0);
                    }
                    Proj4ProjectionKind::Stereographic { lat_0, lon_0, k, x_0, y_0 } => {
                        kb.set_short(KEY_PROJ_COORD_TRANS, CT_STEREOGRAPHIC);
                        kb.set_double(KEY_PROJ_NAT_ORIGIN_LONG, lon_0);
                        kb.set_double(KEY_PROJ_NAT_ORIGIN_LAT, lat_0);
                        kb.set_double(KEY_PROJ_SCALE_AT_NAT_ORIGIN, k);
                        kb.set_double(KEY_PROJ_FALSE_EASTING, x_0);
                        kb.set_double(KEY_PROJ_FALSE_NORTHING, y_0);
                    }
                    Proj4ProjectionKind::Equirectangular { lat_ts, lat_0, lon_0, x_0, y_0 } => {
                        kb.set_short(KEY_PROJ_COORD_TRANS, CT_EQUIRECTANGULAR);
                        kb.set_double(KEY_PROJ_CENTER_LONG, lon_0);
                        kb.set_double(KEY_PROJ_CENTER_LAT, lat_0);
                        kb.set_double(KEY_PROJ_STD_PARALLEL1, lat_ts);
                        kb.set_double(KEY_PROJ_FALSE_EASTING, x_0);
                        kb.set_double(KEY_PROJ_FALSE_NORTHING, y_0);
                    }
                    Proj4ProjectionKind::Mercator { lat_0, lon_0, k, x_0, y_0, .. } => {
                        kb.set_short(KEY_PROJ_COORD_TRANS, CT_MERCATOR);
                        kb.set_double(KEY_PROJ_NAT_ORIGIN_LONG, lon_0);
                        kb.set_double(KEY_PROJ_NAT_ORIGIN_LAT, lat_0);
                        kb.set_double(KEY_PROJ_SCALE_AT_NAT_ORIGIN, k);
                        kb.set_double(KEY_PROJ_FALSE_EASTING, x_0);
                        kb.set_double(KEY_PROJ_FALSE_NORTHING, y_0);
                    }
                    Proj4ProjectionKind::TransverseMercator { lat_0, lon_0, k, x_0, y_0 } => {
                        kb.set_short(KEY_PROJ_COORD_TRANS, CT_TRANSVERSE_MERCATOR);
                        kb.set_double(KEY_PROJ_NAT_ORIGIN_LONG, lon_0);
                        kb.set_double(KEY_PROJ_NAT_ORIGIN_LAT, lat_0);
                        kb.set_double(KEY_PROJ_SCALE_AT_NAT_ORIGIN, k);
                        kb.set_double(KEY_PROJ_FALSE_EASTING, x_0);
                        kb.set_double(KEY_PROJ_FALSE_NORTHING, y_0);
                    }
                    Proj4ProjectionKind::Unknown | Proj4ProjectionKind::Geographic => {}
                }
                if matches!(norm.kind, Proj4ProjectionKind::Unknown | Proj4ProjectionKind::Geographic)
                    || norm.ellipsoid.is_none()
                {
                    kb.set_ascii(KEY_PCS_CITATION, &proj4);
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

use std::collections::BTreeMap;

use crate::error::{ComposatError, Result};
use crate::geo::{AreaDefinition, CrsDescriptor};
use crate::writer::crs_params::{
    geostationary_wkt, Ellipsoid, NormalizedProj4, NormalizedProjKind,
};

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
const KEY_PROJ_CENTER_LONG: u16 = 3088;

// GeoTIFF code constants
const MODEL_TYPE_PROJECTED: u16 = 1;
const MODEL_TYPE_GEOGRAPHIC: u16 = 2;
const RASTER_PIXEL_IS_AREA: u16 = 1;
const USER_DEFINED: u16 = 32767;
const ANGULAR_DEGREE: u16 = 9102;
const LINEAR_METER: u16 = 9001;
const GCS_WGS84: u16 = 4326;
const PCS_WEB_MERCATOR: u16 = 3857;

/// Complete GeoTIFF tag payload derived from an `AreaDefinition`.
#[derive(Clone, Debug)]
pub struct GeoTiffMetadata {
    pub pixel_scale: [f64; 3],
    pub tiepoint: [f64; 6],
    pub geo_key_directory: Vec<u16>,
    pub geo_double_params: Vec<f64>,
    pub geo_ascii_params: Option<Vec<u8>>,
}

#[derive(Default)]
struct GeoKeyBuilder {
    keys: BTreeMap<u16, (u16, u16, u16)>,
    doubles: Vec<f64>,
    ascii: String,
}

impl GeoKeyBuilder {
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
        self.keys.insert(key_id, (TAG_GEO_ASCII_PARAMS, (text.len() + 1) as u16, offset));
    }

    fn set_geographic_cs(&mut self, epsg: Option<u16>, ellipsoid: Option<Ellipsoid>) {
        match (epsg, ellipsoid) {
            (Some(code), _) => self.set_short(KEY_GEOGRAPHIC_TYPE, code),
            (None, Some(e)) if e.is_wgs84 => self.set_short(KEY_GEOGRAPHIC_TYPE, GCS_WGS84),
            (None, Some(e)) => {
                self.set_short(KEY_GEOGRAPHIC_TYPE, USER_DEFINED);
                self.set_double(KEY_GEOG_SEMI_MAJOR_AXIS, e.a);
                self.set_double(KEY_GEOG_SEMI_MINOR_AXIS, e.b);
            }
            (None, None) => self.set_short(KEY_GEOGRAPHIC_TYPE, USER_DEFINED),
        }
    }

    fn build(self) -> (Vec<u16>, Vec<f64>, Option<Vec<u8>>) {
        let mut dir = Vec::with_capacity(4 + self.keys.len() * 4);
        dir.extend_from_slice(&[1, 1, 0, self.keys.len() as u16]);
        for (key_id, (loc, count, val_off)) in self.keys {
            dir.extend_from_slice(&[key_id, loc, count, val_off]);
        }
        let ascii_bytes = (!self.ascii.is_empty()).then(|| {
            let mut b = self.ascii.into_bytes();
            b.push(0);
            b
        });
        (dir, self.doubles, ascii_bytes)
    }
}

/// Build GeoTIFF georeferencing tags for `area` (`RasterPixelIsArea` top-left origin).
pub fn build_geotiff_metadata(area: &AreaDefinition) -> Result<GeoTiffMetadata> {
    let extent = area.extent();
    let pixel_scale = [area.pixel_size_x(), area.pixel_size_y(), 0.0];
    let tiepoint = [0.0, 0.0, 0.0, extent[0], extent[3], 0.0];

    let mut kb = GeoKeyBuilder::default();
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
        CrsDescriptor::Geostationary { lon_0, h, a, b, sweep: _ } => {
            let proj4 = area.projection().proj4_string();
            let e = Ellipsoid::from_axes(a, b);
            // `sweep` is carried in EXTENSION["PROJ4", "..."] via GeosProjection::proj4_string().
            let pe_string = format!("ESRI PE String = {}", geostationary_wkt(lon_0, h, &e, &proj4));
            kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_PROJECTED);
            kb.set_geographic_cs(None, Some(e));
            kb.set_short(KEY_PROJECTED_CS_TYPE, USER_DEFINED);
            kb.set_ascii(KEY_PCS_CITATION, &pe_string);
            kb.set_short(KEY_PROJECTION, USER_DEFINED);
            kb.set_short(KEY_PROJ_LINEAR_UNITS, LINEAR_METER);
            kb.set_double(KEY_PROJ_CENTER_LONG, lon_0);
        }
        CrsDescriptor::Proj4 { proj4, epsg, is_geographic } => {
            let norm = NormalizedProj4::parse(&proj4, is_geographic);
            if let Some(err) = norm.ellipsoid_error {
                return Err(ComposatError::Projection(format!(
                    "invalid ellipsoid parameters in PROJ4 '{proj4}': {err}"
                )));
            }
            if is_geographic || matches!(norm.kind, NormalizedProjKind::Geographic) {
                kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_GEOGRAPHIC);
                kb.set_geographic_cs(epsg, norm.ellipsoid);
                kb.set_short(KEY_GEOG_ANGULAR_UNITS, ANGULAR_DEGREE);
                kb.set_ascii(KEY_GEOG_CITATION, &proj4);
            } else {
                kb.set_short(KEY_GT_MODEL_TYPE, MODEL_TYPE_PROJECTED);
                kb.set_geographic_cs(None, norm.ellipsoid);
                kb.set_short(KEY_PROJECTED_CS_TYPE, epsg.unwrap_or(USER_DEFINED));
                kb.set_short(KEY_PROJECTION, USER_DEFINED);
                kb.set_short(KEY_PROJ_LINEAR_UNITS, LINEAR_METER);
                if let NormalizedProjKind::Projected(meta) = &norm.kind {
                    kb.set_short(KEY_PROJ_COORD_TRANS, meta.geokey_ct);
                    for &(key_id, val) in &meta.geokey_params {
                        kb.set_double(key_id, val);
                    }
                }
                if !matches!(norm.kind, NormalizedProjKind::Projected(_)) || norm.ellipsoid.is_none() {
                    kb.set_ascii(KEY_PCS_CITATION, &proj4);
                }
            }
        }
    }

    let (geo_key_directory, geo_double_params, geo_ascii_params) = kb.build();
    Ok(GeoTiffMetadata {
        pixel_scale,
        tiepoint,
        geo_key_directory,
        geo_double_params,
        geo_ascii_params,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::geo::{GeosProjection, Projection, SweepAxis};

    struct BadEllipsoidProj;

    impl Projection for BadEllipsoidProj {
        fn proj4_string(&self) -> String { "+proj=eqc +a=6378137 +rf=0.5".to_string() }
        fn crs_descriptor(&self) -> CrsDescriptor {
            CrsDescriptor::Proj4 {
                proj4: "+proj=eqc +a=6378137 +rf=0.5".to_string(),
                epsg: None,
                is_geographic: false,
            }
        }
        fn forward(&self, lon: f64, lat: f64) -> Option<(f64, f64)> { Some((lon, lat)) }
        fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> { Some((x, y)) }
        fn as_geos(&self) -> Option<&GeosProjection> { None }
    }

    #[test]
    fn build_geotiff_metadata_propagates_ellipsoid_error() {
        let _ = SweepAxis::Y;
        let area = AreaDefinition::new(
            "bad",
            Arc::new(BadEllipsoidProj),
            4,
            4,
            [0.0, 0.0, 4.0, 4.0],
        )
        .unwrap();
        let err = build_geotiff_metadata(&area).unwrap_err();
        assert!(matches!(err, ComposatError::Projection(_)), "{err:?}");
    }
}

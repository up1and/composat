//! Group 3: CRS normalization, case-insensitive PROJ4, GeoKeys vs NetCDF-4 parity.
//! Covers historical fixes: `3a83436`, `7ad5bd5`.

use std::sync::Arc;

use proptest::prelude::*;

use composat::enhancer::PixelFormat;
use composat::geo::{AreaDefinition, GeosProjection, Proj4Projection, SweepAxis};
use composat::writer::geokeys::build_geotiff_metadata;
use composat::writer::{ImageWriter, NetcdfOptions, NetcdfWriter, TiffLayout};

fn geo_key_u16(dir: &[u16], key_id: u16) -> Option<(u16, u16, u16)> {
    let count = *dir.get(3)? as usize;
    for i in 0..count {
        let base = 4 + i * 4;
        if dir[base] == key_id {
            return Some((dir[base + 1], dir[base + 2], dir[base + 3]));
        }
    }
    None
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn proj4_case_insensitive_and_netcdf_roundtrip(
        proj_name in prop_oneof![
            Just("lcc"), Just("LCC"), Just("Lcc"),
            Just("merc"), Just("MERC"), Just("Merc"),
            Just("eqc"), Just("EQC"),
            Just("tmerc"), Just("TMERC"),
            Just("longlat"), Just("LongLat"),
        ],
    ) {
        let (spec, extent) = match proj_name.to_ascii_lowercase().as_str() {
            "lcc" => (
                format!("+proj={proj_name} +lat_1=30 +lat_2=60 +lat_0=40 +lon_0=110 +datum=WGS84 +units=m +no_defs"),
                [-500_000.0, -500_000.0, 500_000.0, 500_000.0],
            ),
            "merc" => (
                format!("+proj={proj_name} +lon_0=0 +datum=WGS84 +units=m +no_defs"),
                [-1_000_000.0, -1_000_000.0, 1_000_000.0, 1_000_000.0],
            ),
            "eqc" => (
                format!("+proj={proj_name} +lat_ts=0 +lon_0=120 +datum=WGS84 +units=m +no_defs"),
                [-500_000.0, -500_000.0, 500_000.0, 500_000.0],
            ),
            "tmerc" => (
                format!("+proj={proj_name} +lat_0=0 +lon_0=117 +k=0.9996 +datum=WGS84 +units=m +no_defs"),
                [-200_000.0, 1_000_000.0, 200_000.0, 1_400_000.0],
            ),
            _ => (
                format!("+proj={proj_name} +datum=WGS84 +no_defs"),
                [100.0, 10.0, 120.0, 30.0],
            ),
        };
        let proj = Proj4Projection::from_proj4(&spec).expect("valid proj4 regardless of case");
        let area = AreaDefinition::new("crs_test", Arc::new(proj), 16, 16, extent).unwrap();
        let meta = build_geotiff_metadata(&area).unwrap();
        prop_assert!(geo_key_u16(&meta.geo_key_directory, 1024).is_some());

        let tmp = tempfile::tempdir().unwrap();
        let nc_path = tmp.path().join("crs.nc");
        let mut writer = NetcdfWriter::create(
            &nc_path,
            &area,
            NetcdfOptions {
                layout: TiffLayout::tiled(16).unwrap(),
                format: PixelFormat::Gray8 { nodata: 0 },
                deflate_level: None,
                shuffle: false,
                ..NetcdfOptions::default()
            },
        )
        .unwrap();
        writer.write_tile(0, 0, 16, 16, &vec![42u8; 256]).unwrap();
        writer.finish_owned().unwrap();

        let file = netcdf_reader::NcFile::open(&nc_path).expect("valid NetCDF-4");
        prop_assert!(file.variable("crs").is_ok(), "NetCDF missing crs variable for {}", spec);
    }
}

#[test]
fn invalid_flattening_and_custom_ellipsoid_geokeys() {
    use composat::geo::Projection;
    use composat::{ComposatError, CrsDescriptor};

    for bad in [
        "+proj=longlat +a=6378137 +rf=0.5 +no_defs",
        "+proj=longlat +a=6378137 +rf=1.0 +no_defs",
        "+proj=longlat +a=6378137 +f=1.0 +no_defs",
        "+proj=longlat +a=6378137 +f=1.5 +no_defs",
        "+proj=eqc +a=6371000 +rf=0.5",
        "+proj=longlat +ellps=WGS84 +rf=0.5",
        "+proj=eqc +R=0",
        "+proj=eqc +a=-1",
        "+proj=eqc +a=6378137 +b=0",
    ] {
        assert!(
            matches!(Proj4Projection::from_proj4(bad), Err(ComposatError::Projection(_))),
            "expected Projection error for {bad}"
        );
    }

    let custom_sphere =
        Proj4Projection::from_proj4("+proj=longlat +ellps=WGS84 +R=6371000").unwrap();
    assert!(
        !matches!(custom_sphere.crs_descriptor(), CrsDescriptor::GeographicWgs84),
        "+proj=longlat +ellps=WGS84 +R=6371000 must not take GeographicWgs84 fast path"
    );

    // Custom non-WGS84 GEOS ellipsoid must emit USER_DEFINED (32767) instead of GCS_WGS84 (4326).
    let custom_geos = GeosProjection::from_fixed_grid(
        140.7, 42_164.0, 6_378.0, 6_356.0, -0.1, 0.1, 0.01, 0.01, SweepAxis::Y,
    )
    .unwrap();
    let area = AreaDefinition::from_geos_grid("custom_geos", custom_geos, 20, 20, 0).unwrap();
    let meta = build_geotiff_metadata(&area).unwrap();
    let gt = geo_key_u16(&meta.geo_key_directory, 2048).expect("GeographicTypeGeoKey");
    assert_eq!(gt.2, 32767, "custom ellipsoid must not masquerade as GCS_WGS84");

    // Non-WGS84 geographic PROJ4 uses KEY_GEOG_CITATION (2049), not KEY_PCS_CITATION (3073).
    let grs80 = Proj4Projection::from_proj4("+proj=longlat +ellps=GRS80 +no_defs").unwrap();
    let area_g = AreaDefinition::new("grs80", Arc::new(grs80), 8, 8, [0.0, 0.0, 8.0, 8.0]).unwrap();
    let meta_g = build_geotiff_metadata(&area_g).unwrap();
    assert!(geo_key_u16(&meta_g.geo_key_directory, 2049).is_some());
    assert!(geo_key_u16(&meta_g.geo_key_directory, 3073).is_none());
}

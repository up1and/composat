use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use crate::common::hsd::write_synth_ir_centered_bz2;
use crate::common::tiff::{decode_u8_tiff, make_pattern_bytes, write_blocks};
use crate::common::util::{assert_f32_slice_eq_with_nan, f32_to_le_bytes, list_composat_tmp_files};
use composat::geo::{CrsDescriptor, GeosProjection, Projection, SweepAxis};
use composat::writer::geokeys::build_geotiff_metadata;
use composat::writer::{
    ImageWriter, NetcdfMetadata, NetcdfOptions, NetcdfWriter, DEFAULT_NETCDF_DEFLATE_LEVEL,
};
use composat::{
    AreaDefinition, Compression, OutputFormat, PixelFormat, RenderOptions, Scene, TiffLayout,
};
use hdf5_reader::Hdf5File;
use netcdf_reader::{NcAttrValue, NcFile, NcFormat, NcMetadataMode, NcOpenOptions};
use tempfile::TempDir;
use tiff::decoder::{Decoder as TiffDecoder, DecodingResult};

fn open_nc_strict(path: &Path) -> NcFile {
    NcFile::open_with_options(
        path,
        NcOpenOptions { metadata_mode: NcMetadataMode::Strict, ..Default::default() },
    )
    .unwrap()
}

fn interleaved_to_planar(src: &[u8], w: usize, h: usize, bands: usize) -> Vec<u8> {
    let plane = w * h;
    let mut out = vec![0u8; plane * bands];
    for px in 0..plane {
        for b in 0..bands {
            out[b * plane + px] = src[px * bands + b];
        }
    }
    out
}

fn write_single_tile_nc(dir: &Path, name: &str, area: &AreaDefinition, opts: NetcdfOptions, data: &[u8]) -> NcFile {
    let path = dir.join(format!("{name}.nc"));
    let mut writer = NetcdfWriter::create(&path, area, opts).unwrap();
    writer.write_tile(0, 0, area.width(), area.height(), data).unwrap();
    writer.finish_owned().unwrap();
    open_nc_strict(&path)
}

fn attr_str(var: &netcdf_reader::NcVariable, name: &str) -> Option<String> {
    var.attribute(name).and_then(|a| a.value.as_string())
}

struct CustomProj {
    desc: CrsDescriptor,
    proj4: String,
}
impl Projection for CustomProj {
    fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> { Some((x, y)) }
    fn forward(&self, lon: f64, lat: f64) -> Option<(f64, f64)> { Some((lon, lat)) }
    fn crs_descriptor(&self) -> CrsDescriptor { self.desc.clone() }
    fn proj4_string(&self) -> String { self.proj4.clone() }
}

#[test]
fn test_netcdf_writer_roundtrip_all_formats_and_layouts() {
    let dir = TempDir::new().unwrap();
    let (w, h) = (23usize, 19usize);
    let area = AreaDefinition::from_proj4("geo", "EPSG:4326", w, h, [100.0, 10.0, 123.0, 29.0]).unwrap();
    let f32_vals = crate::common::util::make_f32_pattern(w, h);
    let f32_bytes = f32_to_le_bytes(&f32_vals);

    for (label, format, layout, deflate_level, shuffle, expected_chunk) in [
        ("f32_tiled_deflate", PixelFormat::Float32, TiffLayout::Tiled { tile_width: 8, tile_height: 7 }, Some(DEFAULT_NETCDF_DEFLATE_LEVEL), true, vec![7u32, 8]),
        ("f32_stripped_raw", PixelFormat::Float32, TiffLayout::Stripped { rows_per_strip: 5 }, None, false, vec![5, w as u32]),
        ("gray8_tiled_deflate", PixelFormat::Gray8 { nodata: 255 }, TiffLayout::Tiled { tile_width: 8, tile_height: 7 }, Some(4), true, vec![7, 8]),
        ("rgb8_tiled_deflate", PixelFormat::Rgb8 { nodata: 7 }, TiffLayout::Tiled { tile_width: 8, tile_height: 7 }, Some(4), true, vec![1, 7, 8]),
        ("rgba8_stripped_deflate", PixelFormat::Rgba8, TiffLayout::Stripped { rows_per_strip: 6 }, Some(1), false, vec![1, 6, w as u32]),
    ] {
        let path = dir.path().join(format!("{label}.nc"));
        let opts = NetcdfOptions {
            layout,
            format,
            deflate_level,
            shuffle,
            metadata: NetcdfMetadata {
                variable_name: Some("test_var".to_string()),
                long_name: Some(format!("long {label}")),
                units: matches!(format, PixelFormat::Float32).then(|| "K".to_string()),
                platform: Some("TestSat".to_string()),
                sensor: Some("TEST".to_string()),
                observation_time: Some("2026-12-27T00:00:00Z".to_string()),
                composite: Some("test_var".to_string()),
            },
        };
        let bpp = format.bytes_per_pixel();
        let raw = if format == PixelFormat::Float32 { f32_bytes.clone() } else { make_pattern_bytes(w, h, bpp) };
        let mut writer = NetcdfWriter::create(&path, &area, opts).unwrap();
        write_blocks(&mut writer, w, h, bpp, layout, &raw, true);
        writer.finish_owned().unwrap();
        assert!(list_composat_tmp_files(dir.path()).is_empty());

        let nc = open_nc_strict(&path);
        assert_eq!(nc.format(), NcFormat::Nc4);
        for (k, v) in [("Conventions", "CF-1.8"), ("creator", "composat"), ("platform", "TestSat"), ("sensor", "TEST"), ("observation_time", "2026-12-27T00:00:00Z"), ("composite", "test_var")] {
            assert_eq!(nc.global_attribute(k).unwrap().value.as_string().as_deref(), Some(v), "{label}:{k}");
        }
        let (lat, lon) = (nc.read_variable::<f64>("lat").unwrap(), nc.read_variable::<f64>("lon").unwrap());
        assert_eq!((lat.shape(), lon.shape()), (&[h][..], &[w][..]));
        assert!((lat[0] - area.pixel_to_xy(0.0, 0.0).1).abs() < 1e-12 && (lon[0] - area.pixel_to_xy(0.0, 0.0).0).abs() < 1e-12);
        assert_eq!(attr_str(&nc.variable("lat").unwrap(), "units").as_deref(), Some("degrees_north"));
        assert_eq!(attr_str(&nc.variable("lon").unwrap(), "units").as_deref(), Some("degrees_east"));

        let var = nc.variable("test_var").unwrap();
        assert_eq!(attr_str(&var, "grid_mapping").as_deref(), Some("crs"));
        assert_eq!(attr_str(&var, "long_name").as_deref(), Some(format!("long {label}").as_str()));
        match format {
            PixelFormat::Float32 => {
                assert_eq!(var.shape(), &[h as u64, w as u64]);
                assert_eq!(attr_str(&var, "units").as_deref(), Some("K"));
                assert!(matches!(&var.attribute("_FillValue").unwrap().value, NcAttrValue::Floats(v) if v.len() == 1 && v[0].is_nan()));
                assert_f32_slice_eq_with_nan(nc.read_variable::<f32>("test_var").unwrap().as_slice().unwrap(), &f32_vals, label);
            }
            PixelFormat::Gray8 { nodata } => {
                assert_eq!(var.shape(), &[h as u64, w as u64]);
                assert_eq!(var.attribute("_FillValue").unwrap().value, NcAttrValue::UBytes(vec![nodata]));
                assert_eq!(nc.read_variable::<u8>("test_var").unwrap().as_slice().unwrap(), raw.as_slice(), "{label}");
            }
            PixelFormat::Rgb8 { .. } | PixelFormat::Rgba8 => {
                let b = format.bytes_per_pixel();
                assert_eq!(var.shape(), &[b as u64, h as u64, w as u64]);
                assert_eq!(nc.read_variable::<u8>("band").unwrap().as_slice().unwrap(), &(1..=b as u8).collect::<Vec<_>>()[..]);
                match format {
                    PixelFormat::Rgb8 { nodata } => assert_eq!(var.attribute("_FillValue").unwrap().value, NcAttrValue::UBytes(vec![nodata])),
                    PixelFormat::Rgba8 => assert!(var.attribute("_FillValue").is_none()),
                    _ => unreachable!(),
                }
                assert_eq!(nc.read_variable::<u8>("test_var").unwrap().as_slice().unwrap(), interleaved_to_planar(&raw, w, h, b).as_slice(), "{label}");
            }
        }
        assert_eq!(Hdf5File::open(&path).unwrap().dataset("test_var").unwrap().chunks(), Some(expected_chunk), "{label}");
    }
}

#[test]
fn test_netcdf_writer_crs_grid_mappings() {
    let dir = TempDir::new().unwrap();
    let (w, h) = (8usize, 6usize);
    let opts = NetcdfOptions { layout: TiffLayout::Tiled { tile_width: w, tile_height: h }, format: PixelFormat::Gray8 { nodata: 0 }, ..Default::default() };
    let geos_area = |name: &str, lon_0: f64, r_s: f64, r_pol: f64, sweep: SweepAxis| {
        AreaDefinition::from_geos_grid(name, GeosProjection::from_fixed_grid(lon_0, r_s, 6_378.137, r_pol, -0.15, 0.15, 56e-6, 56e-6, sweep).unwrap(), w, h, 0).unwrap()
    };

    for (name, area, gmn, coords, extra_sweep) in [
        ("wgs84", AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 108.0, 16.0]).unwrap(), Some("latitude_longitude"), ("lat", "lon"), None),
        ("webmerc", AreaDefinition::from_proj4("3857", "EPSG:3857", w, h, [0.0, 0.0, 8000.0, 6000.0]).unwrap(), Some("mercator"), ("y", "x"), None),
        ("geos_x", geos_area("goes", -75.2, 42_164.16, 6_356.752_314_14, SweepAxis::X), Some("geostationary"), ("y", "x"), Some("x")),
        ("geos_y", geos_area("ahi", 140.7, 42_164.0, 6_356.752_3, SweepAxis::Y), Some("geostationary"), ("y", "x"), Some("y")),
        ("lcc", AreaDefinition::from_proj4("lcc", "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +x_0=1000 +y_0=2000 +ellps=WGS84", w, h, [-10_000.0, -8_000.0, 10_000.0, 8_000.0]).unwrap(), Some("lambert_conformal_conic"), ("y", "x"), None),
        ("eqc", AreaDefinition::from_proj4("eqc", "+proj=eqc +lat_ts=0 +lon_0=120 +x_0=500 +y_0=1000 +R=6371000", w, h, [-10_000.0, -8_000.0, 10_000.0, 8_000.0]).unwrap(), None, ("y", "x"), None),
        ("tmerc", AreaDefinition::from_proj4("tmerc", "+proj=tmerc +lat_0=0 +lon_0=117 +k=0.9996 +x_0=500000 +a=6378137 +rf=298.257222101", w, h, [490_000.0, 0.0, 510_000.0, 10_000.0]).unwrap(), Some("transverse_mercator"), ("y", "x"), None),
    ] {
        let nc = write_single_tile_nc(dir.path(), name, &area, opts.clone(), &vec![42u8; w * h]);
        let crs = nc.variable("crs").unwrap();
        assert_eq!(attr_str(&crs, "grid_mapping_name").as_deref(), gmn, "{name}");
        assert!(crs.attribute("GeoTransform").is_some() && crs.attribute("proj4").is_some(), "{name}");
        assert!(nc.variable(coords.0).is_ok() && nc.variable(coords.1).is_ok(), "{name}");
        if let Some(sw) = extra_sweep {
            assert_eq!(attr_str(&crs, "sweep_angle_axis").as_deref(), Some(sw), "{name}");
        }
        if name == "lcc" {
            assert_eq!(crs.attribute("standard_parallel").unwrap().value, NcAttrValue::Doubles(vec![25.0, 47.0]));
            assert_eq!(crs.attribute("false_easting").unwrap().value.as_f64(), Some(1000.0));
            assert_eq!(crs.attribute("false_northing").unwrap().value.as_f64(), Some(2000.0));
        }
        if name == "eqc" {
            let wkt = attr_str(&crs, "crs_wkt").unwrap();
            assert!(wkt.contains("PROJECTION[\"Equirectangular\"]") && wkt.contains("SPHEROID[\"Custom_Sphere\",6371000,0]"));
            assert!(crs.attribute("inverse_flattening").is_none());
        }
    }

    // Verify WKT/GeoAscii quote escaping for custom GEOS proj4 notes.
    let proj4 = r#"+proj=geos +lon_0=140.7 +note="quoted""#;
    let desc = CrsDescriptor::Geostationary { lon_0: 140.7, h: 35_786_000.0, a: 6_371_000.0, b: 6_371_000.0, sweep: 'y' };
    let geos = AreaDefinition::new("geos_q", Arc::new(CustomProj { desc, proj4: proj4.to_string() }), w, h, [-10_000.0, -8_000.0, 10_000.0, 8_000.0]).unwrap();
    let nc_g = write_single_tile_nc(dir.path(), "geos_quote", &geos, opts, &vec![7u8; w * h]);
    let wkt = attr_str(&nc_g.variable("crs").unwrap(), "crs_wkt").unwrap();
    assert!(wkt.contains("SPHEROID[\"Custom_Spheroid\",6371000,0]") && wkt.contains(r#"+note=\"quoted\""#));
    let ascii = String::from_utf8(build_geotiff_metadata(&geos).unwrap().geo_ascii_params.unwrap()).unwrap();
    assert!(ascii.contains("SPHEROID[\"Custom_Spheroid\",6371000,0]") && ascii.contains(r#"+note=\"quoted\""#));
}

#[test]
fn test_netcdf_writer_validation_sanitization_and_atomic_cleanup() {
    let dir = TempDir::new().unwrap();
    let area = AreaDefinition::from_proj4("4326", "EPSG:4326", 8, 6, [100.0, 10.0, 108.0, 16.0]).unwrap();
    for (name, opts) in [
        ("bad_deflate.nc", NetcdfOptions { deflate_level: Some(10), ..Default::default() }),
        ("zero_tile.nc", NetcdfOptions { layout: TiffLayout::Tiled { tile_width: 0, tile_height: 4 }, ..Default::default() }),
        ("zero_strip.nc", NetcdfOptions { layout: TiffLayout::Stripped { rows_per_strip: 0 }, ..Default::default() }),
    ] {
        assert!(NetcdfWriter::create(dir.path().join(name), &area, opts).is_err(), "{name}");
    }

    let val_path = dir.path().join("val.nc");
    let mut writer = NetcdfWriter::create(&val_path, &area, NetcdfOptions { layout: TiffLayout::Tiled { tile_width: 4, tile_height: 4 }, format: PixelFormat::Gray8 { nodata: 0 }, ..Default::default() }).unwrap();
    for (tx, ty, w, h, len) in [(2, 0, 4, 4, 16), (0, 2, 4, 2, 8), (0, 0, 3, 4, 12), (0, 0, 4, 3, 12), (0, 0, 4, 4, 15)] {
        assert!(writer.write_tile(tx, ty, w, h, &vec![0u8; len]).is_err());
    }
    writer.write_tile(0, 0, 4, 4, &vec![9u8; 16]).unwrap();
    assert!(writer.write_tile(0, 0, 4, 4, &vec![9u8; 16]).is_err());
    assert!(writer.finish_owned().is_err() && !val_path.exists() && list_composat_tmp_files(dir.path()).is_empty());

    for (input, expected) in [("lat", "lat_data"), ("123-band", "var_123_band"), ("", "var_")] {
        let opts = NetcdfOptions {
            layout: TiffLayout::Tiled { tile_width: 8, tile_height: 6 },
            format: PixelFormat::Gray8 { nodata: 0 },
            metadata: NetcdfMetadata { variable_name: Some(input.to_string()), ..Default::default() },
            ..Default::default()
        };
        assert!(write_single_tile_nc(dir.path(), expected, &area, opts, &vec![1u8; 48]).variable(expected).is_ok());
    }

    let existing = dir.path().join("existing.nc");
    std::fs::write(&existing, b"keep-me-intact").unwrap();
    {
        let mut w = NetcdfWriter::create(&existing, &area, NetcdfOptions { layout: TiffLayout::Stripped { rows_per_strip: 3 }, format: PixelFormat::Gray8 { nodata: 0 }, ..Default::default() }).unwrap();
        w.write_tile(0, 0, 8, 3, &vec![5u8; 24]).unwrap();
    }
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-me-intact");
    assert!(list_composat_tmp_files(dir.path()).is_empty());
}

#[test]
fn test_scene_netcdf_render_parity_and_validation() {
    let dir = TempDir::new().unwrap();
    let (w, h) = (64u16, 48u16);
    let mut pixels: Vec<u16> = (0..(w as usize * h as usize)).map(|i| 500 + (((i % w as usize) * 19 + (i / w as usize) * 37) % 1800) as u16).collect();
    pixels[0] = 65534;
    write_synth_ir_centered_bz2(dir.path(), "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2", 13, 10.4, w, h, &pixels);
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let scene = Scene::open(dir.path()).unwrap();

    for (label, format) in [("float32", PixelFormat::Float32), ("gray8", PixelFormat::Gray8 { nodata: 0 }), ("rgb8", PixelFormat::Rgb8 { nodata: 0 }), ("rgba8", PixelFormat::Rgba8)] {
        let opts = RenderOptions { layout: TiffLayout::Tiled { tile_width: 16, tile_height: 16 }, format: format.into(), threads: 4, ..Default::default() };
        let (tif_out, nc_out) = (out_dir.join(format!("b13_{label}.tif")), out_dir.join(format!("b13_{label}.nc")));
        let r_tif = scene.render("B13", &tif_out, &opts).unwrap();
        let r_nc = scene.render("B13", &nc_out, &opts).unwrap();
        assert_eq!((r_tif.output_format, r_nc.output_format, r_nc.is_bigtiff, r_nc.overview_count, r_nc.width, r_nc.height), (OutputFormat::GeoTiff, OutputFormat::NetCdf, false, 0, w as usize, h as usize));
        let nc = open_nc_strict(&nc_out);
        for (k, v) in [("platform", "Himawari-9"), ("sensor", "AHI"), ("composite", "B13")] {
            assert_eq!(nc.global_attribute(k).unwrap().value.as_string().as_deref(), Some(v));
        }
        match format {
            PixelFormat::Float32 => {
                assert_eq!(attr_str(&nc.variable("B13").unwrap(), "units").as_deref(), Some("K"));
                let nc_vals = nc.read_variable::<f32>("B13").unwrap();
                let DecodingResult::F32(tif_vals) = TiffDecoder::new(File::open(&tif_out).unwrap()).unwrap().read_image().unwrap() else { panic!("expected F32 TIFF"); };
                assert!(nc_vals.as_slice().unwrap()[0].is_nan());
                assert_f32_slice_eq_with_nan(nc_vals.as_slice().unwrap(), &tif_vals, label);
            }
            PixelFormat::Gray8 { .. } => assert_eq!(nc.read_variable::<u8>("B13").unwrap().as_slice().unwrap(), decode_u8_tiff(&tif_out).as_slice()),
            PixelFormat::Rgb8 { .. } | PixelFormat::Rgba8 => {
                assert_eq!(nc.read_variable::<u8>("B13").unwrap().as_slice().unwrap(), interleaved_to_planar(&decode_u8_tiff(&tif_out), w as usize, h as usize, format.bytes_per_pixel()).as_slice());
            }
        }
    }

    let custom_out = out_dir.join("b13.dat");
    let r_exp = scene.render("B13", &custom_out, &RenderOptions {
        output_format: Some(OutputFormat::NetCdf),
        compression: Compression::None,
        format: PixelFormat::Float32.into(),
        target_area: Some(AreaDefinition::from_lonlat_bbox("crop", "EPSG:4326", [139.0, -1.0, 142.0, 1.0], 20, 16).unwrap()),
        ..Default::default()
    }).unwrap();
    assert_eq!(r_exp.output_format, OutputFormat::NetCdf);
    assert_eq!(open_nc_strict(&custom_out).variable("B13").unwrap().shape(), &[16, 20]);

    for bad_opts in [
        RenderOptions { output_format: Some(OutputFormat::NetCdf), cog: true, ..Default::default() },
        RenderOptions { output_format: Some(OutputFormat::NetCdf), compression: Compression::Lzw, ..Default::default() },
        RenderOptions { output_format: Some(OutputFormat::NetCdf), compression: Compression::Zstd, ..Default::default() },
    ] {
        let bad_path = out_dir.join("bad.nc");
        assert!(scene.validate_for_path("B13", &bad_path, &bad_opts).is_err() && scene.render("B13", &bad_path, &bad_opts).is_err() && !bad_path.exists());
    }
}

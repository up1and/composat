mod common;

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use common::geotiff::{make_pattern_bytes, write_blocks};
use common::hsd::write_synth_ir_centered_bz2;
use common::tiff::decode_u8_tiff;
use common::util::{assert_f32_slice_eq_with_nan, f32_to_le_bytes, list_composat_tmp_files};
use composat::geo::{CrsDescriptor, GeosProjection, Projection, SweepAxis};
use composat::writer::geokeys::build_geotiff_metadata;
use composat::writer::{
    ImageWriter, NetcdfMetadata, NetcdfOptions, NetcdfWriter, DEFAULT_NETCDF_DEFLATE_LEVEL,
};
use composat::{
    AreaDefinition, ComposatError, Compression, OutputFormat, PixelFormat, RenderOptions, Scene,
    TiffLayout,
};
use hdf5_reader::Hdf5File;
use netcdf_reader::{NcAttrValue, NcFile, NcFormat, NcMetadataMode, NcOpenOptions};
use tempfile::TempDir;
use tiff::decoder::{Decoder as TiffDecoder, DecodingResult};

fn open_nc_strict(path: &Path) -> NcFile {
    NcFile::open_with_options(
        path,
        NcOpenOptions {
            metadata_mode: NcMetadataMode::Strict,
            ..Default::default()
        },
    )
    .unwrap()
}

fn make_u8_pattern(w: usize, h: usize, bpp: usize) -> Vec<u8> {
    make_pattern_bytes(w, h, bpp)
}

fn make_f32_pattern(w: usize, h: usize) -> (Vec<f32>, Vec<u8>) {
    let vals = common::util::make_f32_pattern(w, h);
    let bytes = f32_to_le_bytes(&vals);
    (vals, bytes)
}

fn interleaved_to_planar(interleaved: &[u8], w: usize, h: usize, bands: usize) -> Vec<u8> {
    let plane = w * h;
    let mut out = vec![0u8; plane * bands];
    for y in 0..h {
        for x in 0..w {
            let px = y * w + x;
            for b in 0..bands {
                out[b * plane + px] = interleaved[px * bands + b];
            }
        }
    }
    out
}

fn write_blocks_out_of_order(
    writer: &mut NetcdfWriter,
    w: usize,
    h: usize,
    bpp: usize,
    layout: TiffLayout,
    data: &[u8],
) {
    write_blocks(writer, w, h, bpp, layout, data, true);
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

fn custom_area(name: &str, proj4: &str, desc: CrsDescriptor, w: usize, h: usize, ext: [f64; 4]) -> AreaDefinition {
    AreaDefinition::new(name, Arc::new(CustomProj { desc, proj4: proj4.to_string() }), w, h, ext).unwrap()
}

fn try_write_single_tile_nc(dir: &Path, name: &str, area: &AreaDefinition, w: usize, h: usize) -> composat::Result<NcFile> {
    let path = dir.join(format!("{name}.nc"));
    let opts = NetcdfOptions {
        layout: TiffLayout::Tiled { tile_width: w, tile_height: h },
        format: PixelFormat::Gray8 { nodata: 0 },
        ..Default::default()
    };
    let mut writer = NetcdfWriter::create(&path, area, opts)?;
    writer.write_tile(0, 0, w, h, &vec![7u8; w * h])?;
    writer.finish_owned()?;
    Ok(open_nc_strict(&path))
}

fn find_geokey(meta: &composat::writer::geokeys::GeoTiffMetadata, id: u16) -> Option<(u16, u16, u16)> {
    meta.geo_key_directory
        .chunks_exact(4)
        .skip(1)
        .find(|e| e[0] == id)
        .map(|e| (e[1], e[2], e[3]))
}

#[test]
fn test_netcdf_writer_roundtrip_all_formats_and_layouts() {
    let dir = TempDir::new().unwrap();
    let w = 23usize;
    let h = 19usize;
    let area =
        AreaDefinition::from_proj4("geo", "EPSG:4326", w, h, [100.0, 10.0, 123.0, 29.0]).unwrap();
    let (f32_vals, f32_bytes) = make_f32_pattern(w, h);

    for (label, format, layout, deflate_level, shuffle, expected_chunk) in [
        (
            "f32_tiled_deflate",
            PixelFormat::Float32,
            TiffLayout::Tiled {
                tile_width: 8,
                tile_height: 7,
            },
            Some(DEFAULT_NETCDF_DEFLATE_LEVEL),
            true,
            vec![7u32, 8u32],
        ),
        (
            "f32_stripped_raw",
            PixelFormat::Float32,
            TiffLayout::Stripped { rows_per_strip: 5 },
            None,
            false,
            vec![5u32, w as u32],
        ),
        (
            "gray8_tiled_deflate",
            PixelFormat::Gray8 { nodata: 255 },
            TiffLayout::Tiled {
                tile_width: 8,
                tile_height: 7,
            },
            Some(4),
            true,
            vec![7u32, 8u32],
        ),
        (
            "rgb8_tiled_deflate",
            PixelFormat::Rgb8 { nodata: 7 },
            TiffLayout::Tiled {
                tile_width: 8,
                tile_height: 7,
            },
            Some(4),
            true,
            vec![1u32, 7u32, 8u32],
        ),
        (
            "rgba8_stripped_deflate",
            PixelFormat::Rgba8,
            TiffLayout::Stripped { rows_per_strip: 6 },
            Some(1),
            false,
            vec![1u32, 6u32, w as u32],
        ),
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
        let mut writer = NetcdfWriter::create(&path, &area, opts).unwrap();
        let bpp = format.bytes_per_pixel();
        let raw = if format == PixelFormat::Float32 {
            f32_bytes.clone()
        } else {
            make_u8_pattern(w, h, bpp)
        };
        write_blocks_out_of_order(&mut writer, w, h, bpp, layout, &raw);
        writer.finish_owned().unwrap();
        assert!(list_composat_tmp_files(dir.path()).is_empty());

        // Strict NetCDF-4 read-back.
        let nc = open_nc_strict(&path);
        assert_eq!(nc.format(), NcFormat::Nc4);
        assert_eq!(
            nc.global_attribute("Conventions").unwrap().value.as_string(),
            Some("CF-1.8".to_string())
        );
        assert_eq!(
            nc.global_attribute("creator").unwrap().value.as_string(),
            Some("composat".to_string())
        );
        assert_eq!(
            nc.global_attribute("platform").unwrap().value.as_string(),
            Some("TestSat".to_string())
        );
        assert_eq!(
            nc.global_attribute("sensor").unwrap().value.as_string(),
            Some("TEST".to_string())
        );
        assert_eq!(
            nc.global_attribute("observation_time")
                .unwrap()
                .value
                .as_string(),
            Some("2026-12-27T00:00:00Z".to_string())
        );
        assert_eq!(
            nc.global_attribute("composite").unwrap().value.as_string(),
            Some("test_var".to_string())
        );

        let lat = nc.read_variable::<f64>("lat").unwrap();
        let lon = nc.read_variable::<f64>("lon").unwrap();
        assert_eq!(lat.shape(), &[h]);
        assert_eq!(lon.shape(), &[w]);
        assert!((lat[0] - area.pixel_to_xy(0.0, 0.0).1).abs() < 1e-12);
        assert!((lon[0] - area.pixel_to_xy(0.0, 0.0).0).abs() < 1e-12);
        assert_eq!(
            nc.variable("lat")
                .unwrap()
                .attribute("units")
                .unwrap()
                .value
                .as_string(),
            Some("degrees_north".to_string())
        );
        assert_eq!(
            nc.variable("lon")
                .unwrap()
                .attribute("units")
                .unwrap()
                .value
                .as_string(),
            Some("degrees_east".to_string())
        );

        let var = nc.variable("test_var").unwrap();
        assert_eq!(
            var.attribute("grid_mapping").unwrap().value.as_string(),
            Some("crs".to_string())
        );
        assert_eq!(
            var.attribute("long_name").unwrap().value.as_string(),
            Some(format!("long {label}"))
        );

        match format {
            PixelFormat::Float32 => {
                assert_eq!(var.shape(), &[h as u64, w as u64]);
                assert_eq!(
                    var.attribute("units").unwrap().value.as_string(),
                    Some("K".to_string())
                );
                let fill = var.attribute("_FillValue").unwrap();
                assert!(matches!(&fill.value, NcAttrValue::Floats(v) if v.len() == 1 && v[0].is_nan()));
                let actual = nc.read_variable::<f32>("test_var").unwrap();
                assert_f32_slice_eq_with_nan(actual.as_slice().unwrap(), &f32_vals, label);
            }
            PixelFormat::Gray8 { nodata } => {
                assert_eq!(var.shape(), &[h as u64, w as u64]);
                let fill = var.attribute("_FillValue").unwrap();
                assert_eq!(fill.value, NcAttrValue::UBytes(vec![nodata]));
                let actual = nc.read_variable::<u8>("test_var").unwrap();
                assert_eq!(actual.as_slice().unwrap(), raw.as_slice(), "{label}");
            }
            PixelFormat::Rgb8 { nodata } => {
                assert_eq!(var.shape(), &[3, h as u64, w as u64]);
                let band = nc.read_variable::<u8>("band").unwrap();
                assert_eq!(band.as_slice().unwrap(), &[1, 2, 3]);
                let fill = var.attribute("_FillValue").unwrap();
                assert_eq!(fill.value, NcAttrValue::UBytes(vec![nodata]));
                let actual = nc.read_variable::<u8>("test_var").unwrap();
                let expected = interleaved_to_planar(&raw, w, h, 3);
                assert_eq!(actual.as_slice().unwrap(), expected.as_slice(), "{label}");
            }
            PixelFormat::Rgba8 => {
                assert_eq!(var.shape(), &[4, h as u64, w as u64]);
                let band = nc.read_variable::<u8>("band").unwrap();
                assert_eq!(band.as_slice().unwrap(), &[1, 2, 3, 4]);
                assert!(var.attribute("_FillValue").is_none());
                let actual = nc.read_variable::<u8>("test_var").unwrap();
                let expected = interleaved_to_planar(&raw, w, h, 4);
                assert_eq!(actual.as_slice().unwrap(), expected.as_slice(), "{label}");
            }
        }

        // Verify underlying HDF5 chunk layout.
        let h5 = Hdf5File::open(&path).unwrap();
        let ds = h5.dataset("test_var").unwrap();
        assert_eq!(ds.chunks(), Some(expected_chunk), "{label}");
    }
}

#[test]
fn test_netcdf_writer_crs_grid_mappings() {
    let dir = TempDir::new().unwrap();
    let w = 8usize;
    let h = 6usize;

    let cases: Vec<(&str, AreaDefinition, &str)> = vec![
        (
            "wgs84",
            AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 108.0, 16.0])
                .unwrap(),
            "latitude_longitude",
        ),
        (
            "webmerc",
            AreaDefinition::from_proj4("3857", "EPSG:3857", w, h, [0.0, 0.0, 8000.0, 6000.0])
                .unwrap(),
            "mercator",
        ),
        (
            "geos_x",
            AreaDefinition::from_geos_grid(
                "goes",
                GeosProjection::from_fixed_grid(
                    -75.2,
                    42_164.16,
                    6_378.137,
                    6_356.752_314_14,
                    -0.151_844,
                    0.151_844,
                    56.0e-6,
                    56.0e-6,
                    SweepAxis::X,
                )
                .unwrap(),
                w,
                h,
                0,
            )
            .unwrap(),
            "geostationary",
        ),
        (
            "geos_y",
            AreaDefinition::from_geos_grid(
                "ahi",
                GeosProjection::from_fixed_grid(
                    140.7,
                    42_164.0,
                    6_378.137,
                    6_356.7523,
                    -0.15,
                    0.15,
                    56.0e-6,
                    56.0e-6,
                    SweepAxis::Y,
                )
                .unwrap(),
                w,
                h,
                0,
            )
            .unwrap(),
            "geostationary",
        ),
        (
            "lcc",
            AreaDefinition::from_proj4(
                "lcc",
                "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +x_0=1000 +y_0=2000 +ellps=WGS84",
                w,
                h,
                [-10000.0, -8000.0, 10000.0, 8000.0],
            )
            .unwrap(),
            "lambert_conformal_conic",
        ),
    ];

    for (name, area, expected_mapping) in cases {
        let path = dir.path().join(format!("{name}.nc"));
        let mut writer = NetcdfWriter::create(
            &path,
            &area,
            NetcdfOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 8,
                    tile_height: 6,
                },
                format: PixelFormat::Gray8 { nodata: 0 },
                ..Default::default()
            },
        )
        .unwrap();
        writer.write_tile(0, 0, w, h, &vec![42u8; w * h]).unwrap();
        writer.finish_owned().unwrap();

        let nc = open_nc_strict(&path);
        let crs = nc.variable("crs").unwrap();
        assert_eq!(
            crs.attribute("grid_mapping_name")
                .unwrap()
                .value
                .as_string(),
            Some(expected_mapping.to_string()),
            "{name}"
        );
        assert!(crs.attribute("GeoTransform").is_some(), "{name}");
        assert!(crs.attribute("proj4").is_some(), "{name}");

        if name == "wgs84" {
            assert!(nc.variable("lat").is_ok());
            assert!(nc.variable("lon").is_ok());
            assert!(crs.attribute("crs_wkt").is_some());
            assert!(crs.attribute("spatial_ref").is_some());
        } else {
            assert!(nc.variable("y").is_ok());
            assert!(nc.variable("x").is_ok());
        }
        if name == "geos_x" {
            assert_eq!(
                crs.attribute("sweep_angle_axis")
                    .unwrap()
                    .value
                    .as_string(),
                Some("x".to_string())
            );
            assert!(crs.attribute("perspective_point_height").is_some());
            assert!(crs.attribute("crs_wkt").is_some());
        }
        if name == "geos_y" {
            assert_eq!(
                crs.attribute("sweep_angle_axis")
                    .unwrap()
                    .value
                    .as_string(),
                Some("y".to_string())
            );
        }
        if name == "lcc" {
            assert_eq!(
                crs.attribute("standard_parallel").unwrap().value,
                NcAttrValue::Doubles(vec![25.0, 47.0])
            );
            assert_eq!(
                crs.attribute("longitude_of_central_meridian")
                    .unwrap()
                    .value
                    .as_f64(),
                Some(105.0)
            );
            assert_eq!(
                crs.attribute("false_easting").unwrap().value.as_f64(),
                Some(1000.0)
            );
            assert_eq!(
                crs.attribute("false_northing").unwrap().value.as_f64(),
                Some(2000.0)
            );
        }
    }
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
    let mut writer = NetcdfWriter::create(
        &val_path,
        &area,
        NetcdfOptions { layout: TiffLayout::Tiled { tile_width: 4, tile_height: 4 }, format: PixelFormat::Gray8 { nodata: 0 }, ..Default::default() },
    ).unwrap();
    for (tx, ty, w, h, len) in [(2, 0, 4, 4, 16), (0, 2, 4, 2, 8), (0, 0, 3, 4, 12), (0, 0, 4, 3, 12), (0, 0, 4, 4, 15)] {
        assert!(writer.write_tile(tx, ty, w, h, &vec![0u8; len]).is_err());
    }
    writer.write_tile(0, 0, 4, 4, &vec![9u8; 16]).unwrap();
    assert!(writer.write_tile(0, 0, 4, 4, &vec![9u8; 16]).is_err());
    assert!(writer.finish_owned().is_err());
    assert!(!val_path.exists() && list_composat_tmp_files(dir.path()).is_empty());

    for (input, expected) in [("lat", "lat_data"), ("123-band", "var_123_band"), ("", "var_")] {
        let path = dir.path().join(format!("{expected}.nc"));
        let mut w = NetcdfWriter::create(
            &path,
            &area,
            NetcdfOptions {
                layout: TiffLayout::Tiled { tile_width: 8, tile_height: 6 },
                format: PixelFormat::Gray8 { nodata: 0 },
                metadata: NetcdfMetadata { variable_name: Some(input.to_string()), ..Default::default() },
                ..Default::default()
            },
        ).unwrap();
        w.write_tile(0, 0, 8, 6, &vec![1u8; 48]).unwrap();
        w.finish_owned().unwrap();
        assert!(open_nc_strict(&path).variable(expected).is_ok(), "{input} -> {expected}");
    }

    let existing = dir.path().join("existing.nc");
    let sentinel = b"keep-me-intact";
    std::fs::write(&existing, sentinel).unwrap();
    {
        let mut w = NetcdfWriter::create(
            &existing,
            &area,
            NetcdfOptions { layout: TiffLayout::Stripped { rows_per_strip: 3 }, format: PixelFormat::Gray8 { nodata: 0 }, ..Default::default() },
        ).unwrap();
        w.write_tile(0, 0, 8, 3, &vec![5u8; 24]).unwrap();
    }
    assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());
}

#[test]
fn test_scene_netcdf_render_parity_and_validation() {
    let dir = TempDir::new().unwrap();
    let w = 64u16;
    let h = 48u16;
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push(500 + ((x * 19 + y * 37) % 1800));
        }
    }
    pixels[0] = 65534; // Space Mask
    let hsd_name = "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2";
    write_synth_ir_centered_bz2(dir.path(), hsd_name, 13, 10.4, w, h, &pixels);

    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let scene = Scene::from_hsd_dir(dir.path()).unwrap();

    // 1. Multi-threaded tiled NetCDF matches GeoTIFF pixel-for-pixel across all 4 formats.
    for (label, format) in [
        ("float32", PixelFormat::Float32),
        ("gray8", PixelFormat::Gray8 { nodata: 0 }),
        ("rgb8", PixelFormat::Rgb8 { nodata: 0 }),
        ("rgba8", PixelFormat::Rgba8),
    ] {
        let opts = RenderOptions {
            layout: TiffLayout::Tiled {
                tile_width: 16,
                tile_height: 16,
            },
            format: format.into(),
            threads: 4,
            ..RenderOptions::default()
        };
        let tif_out = out_dir.join(format!("b13_{label}.tif"));
        let nc_out = out_dir.join(format!("b13_{label}.nc"));
        let r_tif = scene.render("B13", &tif_out, &opts).unwrap();
        let r_nc = scene.render("B13", &nc_out, &opts).unwrap();
        assert_eq!(r_tif.output_format, OutputFormat::GeoTiff);
        assert_eq!(r_nc.output_format, OutputFormat::NetCdf);
        assert!(!r_nc.is_bigtiff);
        assert_eq!(r_nc.overview_count, 0);
        assert_eq!((r_nc.width, r_nc.height), (w as usize, h as usize));

        let nc = open_nc_strict(&nc_out);
        assert_eq!(
            nc.global_attribute("platform").unwrap().value.as_string(),
            Some("Himawari-9".to_string())
        );
        assert_eq!(
            nc.global_attribute("sensor").unwrap().value.as_string(),
            Some("AHI".to_string())
        );
        assert_eq!(
            nc.global_attribute("composite").unwrap().value.as_string(),
            Some("B13".to_string())
        );
        assert!(nc.global_attribute("observation_time").is_ok());

        let mut dec = TiffDecoder::new(File::open(&tif_out).unwrap()).unwrap();
        match format {
            PixelFormat::Float32 => {
                assert_eq!(
                    nc.variable("B13")
                        .unwrap()
                        .attribute("units")
                        .unwrap()
                        .value
                        .as_string(),
                    Some("K".to_string())
                );
                let nc_vals = nc.read_variable::<f32>("B13").unwrap();
                let DecodingResult::F32(tif_vals) = dec.read_image().unwrap() else {
                    panic!("expected F32 TIFF");
                };
                assert!(nc_vals.as_slice().unwrap()[0].is_nan());
                assert_f32_slice_eq_with_nan(nc_vals.as_slice().unwrap(), &tif_vals, label);
            }
            PixelFormat::Gray8 { .. } => {
                let nc_vals = nc.read_variable::<u8>("B13").unwrap();
                assert_eq!(nc_vals.as_slice().unwrap(), decode_u8_tiff(&tif_out).as_slice());
            }
            PixelFormat::Rgb8 { .. } | PixelFormat::Rgba8 => {
                let bands = format.bytes_per_pixel();
                let nc_vals = nc.read_variable::<u8>("B13").unwrap();
                let expected = interleaved_to_planar(&decode_u8_tiff(&tif_out), w as usize, h as usize, bands);
                assert_eq!(nc_vals.as_slice().unwrap(), expected.as_slice());
            }
        }
    }

    // 2. Explicit output_format overrides non-.nc extension & Compression::None works.
    let custom_out = out_dir.join("b13.dat");
    let r_exp = scene
        .render(
            "B13",
            &custom_out,
            &RenderOptions {
                output_format: Some(OutputFormat::NetCdf),
                compression: Compression::None,
                format: PixelFormat::Float32.into(),
                target_area: Some(
                    AreaDefinition::from_lonlat_bbox(
                        "crop",
                        "EPSG:4326",
                        [139.0, -1.0, 142.0, 1.0],
                        20,
                        16,
                    )
                    .unwrap(),
                ),
                ..RenderOptions::default()
            },
        )
        .unwrap();
    assert_eq!(r_exp.output_format, OutputFormat::NetCdf);
    let nc_exp = open_nc_strict(&custom_out);
    assert_eq!(nc_exp.variable("B13").unwrap().shape(), &[16, 20]);

    // 3. Reject invalid combinations in both validate() and render().
    for bad_opts in [
        RenderOptions {
            output_format: Some(OutputFormat::NetCdf),
            cog: true,
            ..RenderOptions::default()
        },
        RenderOptions {
            output_format: Some(OutputFormat::NetCdf),
            compression: Compression::Lzw,
            ..RenderOptions::default()
        },
        RenderOptions {
            output_format: Some(OutputFormat::NetCdf),
            compression: Compression::Zstd,
            ..RenderOptions::default()
        },
    ] {
        assert!(scene.validate("B13", &bad_opts).is_err());
        let bad_path = out_dir.join("bad.nc");
        assert!(scene.render("B13", &bad_path, &bad_opts).is_err());
        assert!(!bad_path.exists());
    }
}

#[test]
fn test_netcdf_and_geokeys_proj4_ellipsoids_wkt_and_escaping() {
    let dir = TempDir::new().unwrap();
    let (w, h) = (8usize, 6usize);
    let ext = [-10_000.0, -8_000.0, 10_000.0, 8_000.0];

    let eqc = AreaDefinition::from_proj4("eqc", "+proj=eqc +lat_ts=0 +lon_0=120 +x_0=500 +y_0=1000 +R=6371000", w, h, ext).unwrap();
    let nc = try_write_single_tile_nc(dir.path(), "eqc", &eqc, w, h).unwrap();
    let crs = nc.variable("crs").unwrap();
    let wkt = crs.attribute("crs_wkt").unwrap().value.as_string().unwrap();
    assert!(crs.attribute("grid_mapping_name").is_none());
    assert_eq!(crs.attribute("spatial_ref").unwrap().value.as_string().as_deref(), Some(wkt.as_str()));
    assert!(wkt.contains("PROJECTION[\"Equirectangular\"]") && wkt.contains("SPHEROID[\"Custom_Sphere\",6371000,0]"));
    assert_eq!(crs.attribute("semi_major_axis").unwrap().value.as_f64(), Some(6_371_000.0));
    assert!(crs.attribute("inverse_flattening").is_none());
    assert_eq!(crs.attribute("false_easting").unwrap().value.as_f64(), Some(500.0));
    assert_eq!(crs.attribute("false_northing").unwrap().value.as_f64(), Some(1000.0));

    let f0 = AreaDefinition::from_proj4("f0", "+proj=eqc +a=6371000 +f=0", w, h, ext).unwrap();
    let nc_f0 = try_write_single_tile_nc(dir.path(), "f0", &f0, w, h).unwrap();
    let crs_f0 = nc_f0.variable("crs").unwrap();
    assert!(crs_f0.attribute("inverse_flattening").is_none());
    assert_eq!(crs_f0.attribute("semi_minor_axis").unwrap().value.as_f64(), Some(6_371_000.0));

    let lcc = AreaDefinition::from_proj4("lcc", "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=GRS80", w, h, ext).unwrap();
    let nc_lcc = try_write_single_tile_nc(dir.path(), "lcc_grs80", &lcc, w, h).unwrap();
    let crs_lcc = nc_lcc.variable("crs").unwrap();
    let lcc_wkt = crs_lcc.attribute("crs_wkt").unwrap().value.as_string().unwrap();
    assert!(lcc_wkt.contains("GRS 1980") && lcc_wkt.contains("Lambert_Conformal_Conic_2SP"));
    assert!((crs_lcc.attribute("inverse_flattening").unwrap().value.as_f64().unwrap() - 298.257_222_101).abs() < 1e-9);

    let tmerc = AreaDefinition::from_proj4("tmerc", "+proj=tmerc +lat_0=0 +lon_0=117 +k=0.9996 +x_0=500000 +a=6378137 +rf=298.257222101", w, h, [490_000.0, 0.0, 510_000.0, 10_000.0]).unwrap();
    let nc_tm = try_write_single_tile_nc(dir.path(), "tmerc", &tmerc, w, h).unwrap();
    let crs_tm = nc_tm.variable("crs").unwrap();
    assert_eq!(crs_tm.attribute("grid_mapping_name").unwrap().value.as_string().as_deref(), Some("transverse_mercator"));
    assert!((crs_tm.attribute("inverse_flattening").unwrap().value.as_f64().unwrap() - 298.257_222_101).abs() < 1e-9);
    assert_eq!(find_geokey(&build_geotiff_metadata(&tmerc), 3075), Some((0, 1, 1)));

    let geos = custom_area(
        "geos",
        r#"+proj=geos +lon_0=140.7 +note="quoted""#,
        CrsDescriptor::Geostationary { lon_0: 140.7, h: 35_786_000.0, a: 6_371_000.0, b: 6_371_000.0, sweep: 'y' },
        w,
        h,
        ext,
    );
    let nc_g = try_write_single_tile_nc(dir.path(), "geos", &geos, w, h).unwrap();
    let crs_g = nc_g.variable("crs").unwrap();
    let gwkt = crs_g.attribute("crs_wkt").unwrap().value.as_string().unwrap();
    assert!(gwkt.contains("SPHEROID[\"Custom_Spheroid\",6371000,0]") && gwkt.contains(r#"+note=\"quoted\""#));
    assert!(crs_g.attribute("inverse_flattening").is_none());
    let ascii = String::from_utf8(build_geotiff_metadata(&geos).geo_ascii_params.unwrap()).unwrap();
    assert!(ascii.contains("SPHEROID[\"Custom_Spheroid\",6371000,0]") && ascii.contains(r#"+note=\"quoted\""#));
}

#[test]
fn test_crs_normalization_case_insensitivity_unknown_ellipsoids_and_geokeys() {
    let dir = TempDir::new().unwrap();
    let (w, h) = (8usize, 6usize);
    let ext = [-10_000.0, -8_000.0, 10_000.0, 8_000.0];

    for (name, p4, ct, g2048, gmn, wkt_sub) in [
        ("upper_lcc", "+proj=LCC +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=GRS80", 8u16, 32767u16, "lambert_conformal_conic", Some("GRS 1980")),
        ("upper_merc", "+PROJ=MERC +lon_0=120 +ellps=WGS84", 7, 4326, "mercator", None),
    ] {
        let area = custom_area(name, p4, CrsDescriptor::Proj4 { proj4: p4.to_string(), epsg: None, is_geographic: false }, w, h, ext);
        let meta = build_geotiff_metadata(&area);
        assert_eq!(find_geokey(&meta, 3075), Some((0, 1, ct)), "{name}");
        assert_eq!(find_geokey(&meta, 2048), Some((0, 1, g2048)), "{name}");
        let nc = try_write_single_tile_nc(dir.path(), name, &area, w, h).unwrap();
        let crs = nc.variable("crs").unwrap();
        assert_eq!(crs.attribute("grid_mapping_name").unwrap().value.as_string().as_deref(), Some(gmn));
        let wkt = crs.attribute("crs_wkt").unwrap().value.as_string().unwrap();
        if let Some(sub) = wkt_sub { assert!(wkt.contains(sub), "{name}: {wkt}"); }
    }

    for (name, proj4, expected_name, expected_a) in [
        ("bessel", "+proj=tmerc +lat_0=0 +lon_0=135 +k=0.9999 +ellps=bessel", "Bessel 1841", 6_377_397.155),
        ("wgs72", "+proj=tmerc +lat_0=0 +lon_0=120 +k=0.9996 +ellps=WGS72", "WGS 72", 6_378_135.0),
    ] {
        let area = AreaDefinition::from_proj4(name, proj4, w, h, ext).unwrap();
        let meta = build_geotiff_metadata(&area);
        assert_eq!(find_geokey(&meta, 2048), Some((0, 1, 32767)), "{name}");
        let a_idx = find_geokey(&meta, 2057).unwrap().2 as usize;
        assert!((meta.geo_double_params[a_idx] - expected_a).abs() < 1e-3, "{name}");
        let wkt = try_write_single_tile_nc(dir.path(), name, &area, w, h).unwrap().variable("crs").unwrap().attribute("crs_wkt").unwrap().value.as_string().unwrap();
        assert!(wkt.contains(expected_name) && !wkt.contains("\"WGS 84\""), "{name}: {wkt}");
    }

    let unknown_proj4 = "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=custom_unknown";
    let unknown_area = custom_area("unknown_ellps", unknown_proj4, CrsDescriptor::Proj4 { proj4: unknown_proj4.to_string(), epsg: None, is_geographic: false }, w, h, ext);
    let meta_unk = build_geotiff_metadata(&unknown_area);
    assert_eq!(find_geokey(&meta_unk, 2048), Some((0, 1, 32767)));
    assert!(find_geokey(&meta_unk, 2057).is_none() && find_geokey(&meta_unk, 2058).is_none() && find_geokey(&meta_unk, 3073).is_some());
    let nc_unk = try_write_single_tile_nc(dir.path(), "unknown_ellps", &unknown_area, w, h).unwrap();
    let crs_unk = nc_unk.variable("crs").unwrap();
    assert!(crs_unk.attribute("crs_wkt").is_none() && crs_unk.attribute("semi_major_axis").is_none());
    assert_eq!(crs_unk.attribute("proj4").unwrap().value.as_string().as_deref(), Some(unknown_proj4));
    assert_eq!(crs_unk.attribute("grid_mapping_name").unwrap().value.as_string().as_deref(), Some("lambert_conformal_conic"));

    for (name, bad_proj4) in [("bad_rf", "+proj=eqc +a=6371000 +rf=0.5"), ("bad_f", "+proj=eqc +a=6371000 +f=1.5")] {
        let bad_area = custom_area(name, bad_proj4, CrsDescriptor::Proj4 { proj4: bad_proj4.to_string(), epsg: None, is_geographic: false }, w, h, ext);
        let meta = build_geotiff_metadata(&bad_area);
        assert_eq!(find_geokey(&meta, 2048), Some((0, 1, 32767)), "{name}");
        assert!(find_geokey(&meta, 2057).is_none(), "{name}");
        assert!(matches!(try_write_single_tile_nc(dir.path(), name, &bad_area, w, h), Err(ComposatError::Projection(_))), "{name}");
    }

    for (name, a, b, is_wgs84) in [
        ("geos_himawari", 6_378_137.0, 6_356_752.3, false),
        ("geos_sphere", 6_371_000.0, 6_371_000.0, false),
        ("geos_wgs84", 6_378_137.0, 6_356_752.314_245_179, true),
    ] {
        let area = custom_area(name, "+proj=geos +lon_0=140.7 +h=35786000", CrsDescriptor::Geostationary { lon_0: 140.7, h: 35_786_000.0, a, b, sweep: 'y' }, w, h, ext);
        let meta = build_geotiff_metadata(&area);
        assert_eq!(find_geokey(&meta, 2048), Some((0, 1, if is_wgs84 { 4326 } else { 32767 })), "{name}");
        assert_eq!(find_geokey(&meta, 2057).is_some(), !is_wgs84, "{name}");
        assert_eq!(find_geokey(&meta, 2058).is_some(), !is_wgs84, "{name}");
    }

    for (name, p4, epsg, g2048, has_ellps_keys) in [
        ("geo_grs80", "+proj=longlat +ellps=GRS80", None, 32767u16, true),
        ("geo_4269", "+proj=longlat +datum=NAD83", Some(4269), 4269, false),
    ] {
        let area = custom_area(name, p4, CrsDescriptor::Proj4 { proj4: p4.to_string(), epsg, is_geographic: true }, w, h, [-10.0, -10.0, 10.0, 10.0]);
        let meta = build_geotiff_metadata(&area);
        assert_eq!(find_geokey(&meta, 1024), Some((0, 1, 2)), "{name}");
        assert_eq!(find_geokey(&meta, 2048), Some((0, 1, g2048)), "{name}");
        assert!(find_geokey(&meta, 2049).is_some() && find_geokey(&meta, 3073).is_none(), "{name}");
        if has_ellps_keys {
            assert!(find_geokey(&meta, 2057).is_some() && find_geokey(&meta, 2058).is_some(), "{name}");
        }
    }
}

use std::fs::File;
use std::io::Write;
use std::path::Path;

use bzip2::write::BzEncoder;
use bzip2::Compression as BzCompression;
use composat::geo::{GeosProjection, SweepAxis};
use composat::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::writer::{
    ImageWriter, NetcdfMetadata, NetcdfOptions, NetcdfWriter, DEFAULT_NETCDF_DEFLATE_LEVEL,
};
use composat::{
    AreaDefinition, BandStoreMode, Compression, OutputFormat, PixelFormat, RenderOptions, Scene,
    TiffLayout,
};
use hdf5_reader::Hdf5File;
use netcdf_reader::{NcAttrValue, NcFile, NcFormat, NcMetadataMode, NcOpenOptions};
use tempfile::TempDir;
use tiff::decoder::{Decoder as TiffDecoder, DecodingResult};

fn push_ascii(buf: &mut Vec<u8>, s: &str, len: usize) {
    let bytes = s.as_bytes();
    let take = bytes.len().min(len);
    buf.extend_from_slice(&bytes[..take]);
    buf.resize(buf.len() + (len - take), b' ');
}

fn write_synth_ir_bz2(
    dir: &Path,
    name: &str,
    band_number: u16,
    wavelength_um: f64,
    width: u16,
    height: u16,
    pixels: &[u16],
) {
    let total_header_len =
        (BLOCK1_LEN + BLOCK2_LEN + BLOCK3_LEN + BLOCK4_LEN + BLOCK5_LEN + BLOCK6_LEN + BLOCK7_LEN)
            as u32;
    let total_data_len = (pixels.len() * 2) as u32;
    let mut raw = Vec::with_capacity(total_header_len as usize + total_data_len as usize);

    // Block #1
    raw.push(1);
    raw.extend_from_slice(&(BLOCK1_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&11u16.to_le_bytes());
    raw.push(0);
    push_ascii(&mut raw, "Himawari-9", 16);
    push_ascii(&mut raw, "MSC", 16);
    push_ascii(&mut raw, "FLDK", 4);
    push_ascii(&mut raw, "  ", 2);
    raw.extend_from_slice(&220u16.to_le_bytes());
    raw.extend_from_slice(&61399.097f64.to_le_bytes());
    raw.extend_from_slice(&61399.098f64.to_le_bytes());
    raw.extend_from_slice(&61399.099f64.to_le_bytes());
    raw.extend_from_slice(&total_header_len.to_le_bytes());
    raw.extend_from_slice(&total_data_len.to_le_bytes());
    raw.extend_from_slice(&[0u8; 4]);
    push_ascii(&mut raw, "1.3", 32);
    push_ascii(&mut raw, name, 128);
    raw.extend_from_slice(&[0u8; 40]);

    // Block #2
    raw.push(2);
    raw.extend_from_slice(&(BLOCK2_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&16u16.to_le_bytes());
    raw.extend_from_slice(&width.to_le_bytes());
    raw.extend_from_slice(&height.to_le_bytes());
    raw.push(0);
    raw.extend_from_slice(&[0u8; 40]);

    // Block #3
    raw.push(3);
    raw.extend_from_slice(&(BLOCK3_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&20_466_275u32.to_le_bytes());
    raw.extend_from_slice(&20_466_275u32.to_le_bytes());
    raw.extend_from_slice(&((width as f32) / 2.0 + 0.5).to_le_bytes());
    raw.extend_from_slice(&((height as f32) / 2.0 + 0.5).to_le_bytes());
    raw.extend_from_slice(&42164.0f64.to_le_bytes());
    raw.extend_from_slice(&6378.137f64.to_le_bytes());
    raw.extend_from_slice(&6356.7523f64.to_le_bytes());
    raw.extend_from_slice(&0.00669438444f64.to_le_bytes());
    raw.extend_from_slice(&0.993305616f64.to_le_bytes());
    raw.extend_from_slice(&1.006739501f64.to_le_bytes());
    raw.extend_from_slice(&1737122264.0f64.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    // Block #4
    raw.push(4);
    raw.extend_from_slice(&(BLOCK4_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&61399.0975f64.to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&42164.0f64.to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    for _ in 0..6 {
        raw.extend_from_slice(&0.0f64.to_le_bytes());
    }
    raw.extend_from_slice(&[0u8; 40]);

    // Block #5 (IR constants)
    let c = 299_792_458.0f64;
    let h = 6.626_070_15e-34f64;
    let k = 1.380_649e-23f64;
    raw.push(5);
    raw.extend_from_slice(&(BLOCK5_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&band_number.to_le_bytes());
    raw.extend_from_slice(&wavelength_um.to_le_bytes());
    raw.extend_from_slice(&12u16.to_le_bytes());
    raw.extend_from_slice(&65535u16.to_le_bytes());
    raw.extend_from_slice(&65534u16.to_le_bytes());
    raw.extend_from_slice(&0.01f64.to_le_bytes());
    raw.extend_from_slice(&2.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&1.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&c.to_le_bytes());
    raw.extend_from_slice(&h.to_le_bytes());
    raw.extend_from_slice(&k.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    // Block #6
    raw.push(6);
    raw.extend_from_slice(&(BLOCK6_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&[0u8; BLOCK6_LEN - 3]);

    // Block #7
    raw.push(7);
    raw.extend_from_slice(&(BLOCK7_LEN as u16).to_le_bytes());
    raw.push(1);
    raw.push(1);
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    for &p in pixels {
        raw.extend_from_slice(&p.to_le_bytes());
    }

    let file = File::create(dir.join(name)).unwrap();
    let mut enc = BzEncoder::new(file, BzCompression::fast());
    enc.write_all(&raw).unwrap();
    enc.finish().unwrap();
}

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
    let mut out = vec![0u8; w * h * bpp];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * bpp;
            for b in 0..bpp {
                out[off + b] = ((x * (7 + b * 3) + y * (5 + b * 2) + b * 17) % 256) as u8;
            }
        }
    }
    out
}

fn make_f32_pattern(w: usize, h: usize) -> (Vec<f32>, Vec<u8>) {
    let mut vals = Vec::with_capacity(w * h);
    let mut bytes = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let v = if idx % 11 == 0 {
                f32::NAN
            } else {
                200.0 + (idx as f32) * 0.25
            };
            vals.push(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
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
    match layout {
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => {
            let tiles_x = w.div_ceil(tile_width);
            let tiles_y = h.div_ceil(tile_height);
            for ty in (0..tiles_y).rev() {
                for tx in (0..tiles_x).rev() {
                    let x0 = tx * tile_width;
                    let y0 = ty * tile_height;
                    let tw = (w - x0).min(tile_width);
                    let th = (h - y0).min(tile_height);
                    let mut tile = vec![0u8; tw * th * bpp];
                    for r in 0..th {
                        let s0 = ((y0 + r) * w + x0) * bpp;
                        let d0 = r * tw * bpp;
                        tile[d0..d0 + tw * bpp].copy_from_slice(&data[s0..s0 + tw * bpp]);
                    }
                    writer.write_tile(tx, ty, tw, th, &tile).unwrap();
                }
            }
        }
        TiffLayout::Stripped { rows_per_strip } => {
            let strips = h.div_ceil(rows_per_strip);
            let mut order: Vec<usize> = (0..strips).collect();
            order.reverse();
            for ty in order {
                let y0 = ty * rows_per_strip;
                let sh = (h - y0).min(rows_per_strip);
                let s0 = y0 * w * bpp;
                let s1 = s0 + sh * w * bpp;
                writer.write_tile(0, ty, w, sh, &data[s0..s1]).unwrap();
            }
        }
    }
}

fn list_composat_tmp_files(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".composat_") && name.ends_with(".tmp"))
        .collect()
}

fn assert_f32_eq_with_nan(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "length mismatch for {label}");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
        } else {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{label}[{i}]: expected {e}, got {a}"
            );
        }
    }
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
                assert_f32_eq_with_nan(actual.as_slice().unwrap(), &f32_vals, label);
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
    let area =
        AreaDefinition::from_proj4("4326", "EPSG:4326", 8, 6, [100.0, 10.0, 108.0, 16.0]).unwrap();

    // Invalid deflate level / zero tile / zero strip.
    assert!(NetcdfWriter::create(
        dir.path().join("bad_deflate.nc"),
        &area,
        NetcdfOptions {
            deflate_level: Some(10),
            ..Default::default()
        },
    )
    .is_err());
    assert!(NetcdfWriter::create(
        dir.path().join("zero_tile.nc"),
        &area,
        NetcdfOptions {
            layout: TiffLayout::Tiled {
                tile_width: 0,
                tile_height: 4,
            },
            ..Default::default()
        },
    )
    .is_err());
    assert!(NetcdfWriter::create(
        dir.path().join("zero_strip.nc"),
        &area,
        NetcdfOptions {
            layout: TiffLayout::Stripped { rows_per_strip: 0 },
            ..Default::default()
        },
    )
    .is_err());

    // Block bounds / size / duplicate / incomplete finish().
    let val_path = dir.path().join("val.nc");
    let mut writer = NetcdfWriter::create(
        &val_path,
        &area,
        NetcdfOptions {
            layout: TiffLayout::Tiled {
                tile_width: 4,
                tile_height: 4,
            },
            format: PixelFormat::Gray8 { nodata: 0 },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(writer.write_tile(2, 0, 4, 4, &vec![0u8; 16]).is_err());
    assert!(writer.write_tile(0, 2, 4, 2, &vec![0u8; 8]).is_err());
    assert!(writer.write_tile(0, 0, 3, 4, &vec![0u8; 12]).is_err());
    assert!(writer.write_tile(0, 0, 4, 3, &vec![0u8; 12]).is_err());
    assert!(writer.write_tile(0, 0, 4, 4, &vec![0u8; 15]).is_err());
    writer.write_tile(0, 0, 4, 4, &vec![9u8; 16]).unwrap();
    assert!(writer.write_tile(0, 0, 4, 4, &vec![9u8; 16]).is_err());
    assert!(writer.finish_owned().is_err());
    assert!(!val_path.exists());
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    // Variable name sanitization and reserved name collision avoidance.
    for (input, expected) in [
        ("lat", "lat_data"),
        ("123-band", "var_123_band"),
        ("", "var_"),
    ] {
        let path = dir.path().join(format!("{expected}.nc"));
        let mut w = NetcdfWriter::create(
            &path,
            &area,
            NetcdfOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 8,
                    tile_height: 6,
                },
                format: PixelFormat::Gray8 { nodata: 0 },
                metadata: NetcdfMetadata {
                    variable_name: Some(input.to_string()),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        w.write_tile(0, 0, 8, 6, &vec![1u8; 48]).unwrap();
        w.finish_owned().unwrap();
        let nc = open_nc_strict(&path);
        assert!(nc.variable(expected).is_ok(), "{input} -> {expected}");
    }

    // Dropping an unfinished writer preserves an existing file and removes temp files.
    let existing = dir.path().join("existing.nc");
    let sentinel = b"keep-me-intact";
    std::fs::write(&existing, sentinel).unwrap();
    {
        let mut w = NetcdfWriter::create(
            &existing,
            &area,
            NetcdfOptions {
                layout: TiffLayout::Stripped { rows_per_strip: 3 },
                format: PixelFormat::Gray8 { nodata: 0 },
                ..Default::default()
            },
        )
        .unwrap();
        w.write_tile(0, 0, 8, 3, &vec![5u8; 24]).unwrap();
    }
    assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());
}

#[test]
fn test_scene_netcdf_render_parity_streaming_and_validation() {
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
    write_synth_ir_bz2(dir.path(), hsd_name, 13, 10.4, w, h, &pixels);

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
                assert_f32_eq_with_nan(nc_vals.as_slice().unwrap(), &tif_vals, label);
            }
            PixelFormat::Gray8 { .. } => {
                let nc_vals = nc.read_variable::<u8>("B13").unwrap();
                let DecodingResult::U8(tif_vals) = dec.read_image().unwrap() else {
                    panic!("expected U8 TIFF");
                };
                assert_eq!(nc_vals.as_slice().unwrap(), tif_vals.as_slice());
            }
            PixelFormat::Rgb8 { .. } | PixelFormat::Rgba8 => {
                let bands = format.bytes_per_pixel();
                let nc_vals = nc.read_variable::<u8>("B13").unwrap();
                let DecodingResult::U8(tif_vals) = dec.read_image().unwrap() else {
                    panic!("expected U8 TIFF");
                };
                let expected = interleaved_to_planar(&tif_vals, w as usize, h as usize, bands);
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

    // 3. Reject NativeStreaming + NetCDF in both validate() and render().
    let stream_scene = Scene::from_hsd_dir(dir.path())
        .unwrap()
        .with_band_store(BandStoreMode::NativeStreaming);
    let stream_out = out_dir.join("b13_stream.nc");
    let stream_val_opts = RenderOptions {
        output_format: Some(OutputFormat::NetCdf),
        layout: TiffLayout::Stripped { rows_per_strip: 16 },
        format: PixelFormat::Float32.into(),
        ..RenderOptions::default()
    };
    let stream_render_opts = RenderOptions {
        output_format: None,
        ..stream_val_opts.clone()
    };
    assert!(stream_scene.validate("B13", &stream_val_opts).is_err());
    assert!(stream_scene
        .render("B13", &stream_out, &stream_render_opts)
        .is_err());
    assert!(!stream_out.exists());

    // 4. Reject invalid combinations in both validate() and render().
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
    use std::sync::Arc;
    use composat::geo::{CrsDescriptor, Projection};
    use composat::writer::geokeys::build_geotiff_metadata;

    let dir = TempDir::new().unwrap();
    let (w, h) = (8usize, 6usize);
    let write_nc = |name: &str, area: &AreaDefinition| -> NcFile {
        let path = dir.path().join(format!("{name}.nc"));
        let opts = NetcdfOptions {
            layout: TiffLayout::Tiled { tile_width: 8, tile_height: 6 },
            format: PixelFormat::Gray8 { nodata: 0 },
            ..Default::default()
        };
        let mut writer = NetcdfWriter::create(&path, area, opts).unwrap();
        writer.write_tile(0, 0, w, h, &vec![7u8; w * h]).unwrap();
        writer.finish_owned().unwrap();
        open_nc_strict(&path)
    };
    let ext = [-10_000.0, -8_000.0, 10_000.0, 8_000.0];

    // eqc + spherical +R
    let eqc = AreaDefinition::from_proj4("eqc", "+proj=eqc +lat_ts=0 +lon_0=120 +x_0=500 +y_0=1000 +R=6371000", w, h, ext).unwrap();
    let nc = write_nc("eqc", &eqc);
    let crs = nc.variable("crs").unwrap();
    let wkt = crs.attribute("crs_wkt").unwrap().value.as_string().unwrap();
    assert!(crs.attribute("grid_mapping_name").is_none());
    assert_eq!(crs.attribute("spatial_ref").unwrap().value.as_string().as_deref(), Some(wkt.as_str()));
    assert!(wkt.contains("PROJECTION[\"Equirectangular\"]") && wkt.contains("SPHEROID[\"Custom_Sphere\",6371000,0]"));
    assert_eq!(crs.attribute("semi_major_axis").unwrap().value.as_f64(), Some(6_371_000.0));
    assert!(crs.attribute("inverse_flattening").is_none());
    assert_eq!(crs.attribute("false_easting").unwrap().value.as_f64(), Some(500.0));
    assert_eq!(crs.attribute("false_northing").unwrap().value.as_f64(), Some(1000.0));

    // eqc + spherical +f=0
    let f0 = AreaDefinition::from_proj4("f0", "+proj=eqc +a=6371000 +f=0", w, h, ext).unwrap();
    let nc_f0 = write_nc("f0", &f0);
    let crs_f0 = nc_f0.variable("crs").unwrap();
    assert!(crs_f0.attribute("inverse_flattening").is_none());
    assert_eq!(crs_f0.attribute("semi_minor_axis").unwrap().value.as_f64(), Some(6_371_000.0));

    // lcc + +ellps=GRS80
    let lcc = AreaDefinition::from_proj4("lcc", "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=GRS80", w, h, ext).unwrap();
    let nc_lcc = write_nc("lcc_grs80", &lcc);
    let crs_lcc = nc_lcc.variable("crs").unwrap();
    let lcc_wkt = crs_lcc.attribute("crs_wkt").unwrap().value.as_string().unwrap();
    assert!(lcc_wkt.contains("GRS 1980") && lcc_wkt.contains("Lambert_Conformal_Conic_2SP"));
    assert!((crs_lcc.attribute("inverse_flattening").unwrap().value.as_f64().unwrap() - 298.257_222_101).abs() < 1e-9);

    // tmerc + +a/+rf (NetCDF & GeoTIFF CT_TRANSVERSE_MERCATOR)
    let tmerc = AreaDefinition::from_proj4("tmerc", "+proj=tmerc +lat_0=0 +lon_0=117 +k=0.9996 +x_0=500000 +a=6378137 +rf=298.257222101", w, h, [490_000.0, 0.0, 510_000.0, 10_000.0]).unwrap();
    let nc_tm = write_nc("tmerc", &tmerc);
    let crs_tm = nc_tm.variable("crs").unwrap();
    assert_eq!(crs_tm.attribute("grid_mapping_name").unwrap().value.as_string().as_deref(), Some("transverse_mercator"));
    assert!((crs_tm.attribute("inverse_flattening").unwrap().value.as_f64().unwrap() - 298.257_222_101).abs() < 1e-9);
    let meta = build_geotiff_metadata(&tmerc);
    let ct = meta.geo_key_directory.chunks_exact(4).skip(1).find(|e| e[0] == 3075);
    assert_eq!(ct, Some([3075, 0, 1, 1].as_slice()));

    // Spherical Geostationary with quotes in proj4_string()
    struct SphericalQuotedGeos;
    impl Projection for SphericalQuotedGeos {
        fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> { Some((x, y)) }
        fn forward(&self, lon: f64, lat: f64) -> Option<(f64, f64)> { Some((lon, lat)) }
        fn crs_descriptor(&self) -> CrsDescriptor {
            CrsDescriptor::Geostationary { lon_0: 140.7, h: 35_786_000.0, a: 6_371_000.0, b: 6_371_000.0, sweep: 'y' }
        }
        fn proj4_string(&self) -> String { r#"+proj=geos +lon_0=140.7 +note="quoted""#.to_string() }
    }
    let geos = AreaDefinition::new("geos", Arc::new(SphericalQuotedGeos), w, h, ext).unwrap();
    let nc_g = write_nc("geos", &geos);
    let crs_g = nc_g.variable("crs").unwrap();
    let gwkt = crs_g.attribute("crs_wkt").unwrap().value.as_string().unwrap();
    assert!(gwkt.contains("SPHEROID[\"Custom_Spheroid\",6371000,0]") && gwkt.contains(r#"+note=\"quoted\""#));
    assert!(crs_g.attribute("inverse_flattening").is_none());
    let ascii = String::from_utf8(build_geotiff_metadata(&geos).geo_ascii_params.unwrap()).unwrap();
    assert!(ascii.contains("SPHEROID[\"Custom_Spheroid\",6371000,0]") && ascii.contains(r#"+note=\"quoted\""#));
}

#[test]
fn test_crs_normalization_case_insensitivity_unknown_ellipsoids_and_geokeys() {
    use std::sync::Arc;
    use composat::geo::{CrsDescriptor, Projection};
    use composat::writer::geokeys::build_geotiff_metadata;
    use composat::ComposatError;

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

    let find_key = |meta: &composat::writer::geokeys::GeoTiffMetadata, id: u16| -> Option<(u16, u16, u16)> {
        meta.geo_key_directory
            .chunks_exact(4)
            .skip(1)
            .find(|e| e[0] == id)
            .map(|e| (e[1], e[2], e[3]))
    };

    let dir = TempDir::new().unwrap();
    let (w, h) = (8usize, 6usize);
    let ext = [-10_000.0, -8_000.0, 10_000.0, 8_000.0];
    let try_write_nc = |name: &str, area: &AreaDefinition| -> composat::Result<NcFile> {
        let path = dir.path().join(format!("{name}.nc"));
        let opts = NetcdfOptions {
            layout: TiffLayout::Tiled { tile_width: 8, tile_height: 6 },
            format: PixelFormat::Gray8 { nodata: 0 },
            ..Default::default()
        };
        let mut writer = NetcdfWriter::create(&path, area, opts)?;
        writer.write_tile(0, 0, w, h, &vec![7u8; w * h])?;
        writer.finish_owned()?;
        Ok(open_nc_strict(&path))
    };

    // 1. Uppercase PROJ4 values (+proj=LCC, +PROJ=MERC)
    let upper_lcc = AreaDefinition::new(
        "upper_lcc",
        Arc::new(CustomProj {
            proj4: "+proj=LCC +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=GRS80".to_string(),
            desc: CrsDescriptor::Proj4 {
                proj4: "+proj=LCC +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=GRS80".to_string(),
                epsg: None,
                is_geographic: false,
            },
        }),
        w,
        h,
        ext,
    )
    .unwrap();
    let meta_lcc = build_geotiff_metadata(&upper_lcc);
    assert_eq!(find_key(&meta_lcc, 3075), Some((0, 1, 8))); // CT_LAMBERT_CONF_CONIC_2SP
    assert_eq!(find_key(&meta_lcc, 2048), Some((0, 1, 32767))); // GRS80 != WGS84
    let nc_lcc = try_write_nc("upper_lcc", &upper_lcc).unwrap();
    let crs_lcc = nc_lcc.variable("crs").unwrap();
    assert_eq!(
        crs_lcc.attribute("grid_mapping_name").unwrap().value.as_string().as_deref(),
        Some("lambert_conformal_conic")
    );
    assert!(crs_lcc.attribute("crs_wkt").unwrap().value.as_string().unwrap().contains("GRS 1980"));

    let upper_merc = AreaDefinition::new(
        "upper_merc",
        Arc::new(CustomProj {
            proj4: "+PROJ=MERC +lon_0=120 +ellps=WGS84".to_string(),
            desc: CrsDescriptor::Proj4 {
                proj4: "+PROJ=MERC +lon_0=120 +ellps=WGS84".to_string(),
                epsg: None,
                is_geographic: false,
            },
        }),
        w,
        h,
        ext,
    )
    .unwrap();
    let meta_merc = build_geotiff_metadata(&upper_merc);
    assert_eq!(find_key(&meta_merc, 3075), Some((0, 1, 7))); // CT_MERCATOR
    assert_eq!(find_key(&meta_merc, 2048), Some((0, 1, 4326)));
    let nc_merc = try_write_nc("upper_merc", &upper_merc).unwrap();
    let crs_merc = nc_merc.variable("crs").unwrap();
    assert_eq!(
        crs_merc.attribute("grid_mapping_name").unwrap().value.as_string().as_deref(),
        Some("mercator")
    );
    assert!(crs_merc.attribute("crs_wkt").is_some());

    // 2. Known non-WGS84 ellipsoids (+ellps=bessel, +ellps=WGS72)
    for (name, proj4, expected_name, expected_a) in [
        ("bessel", "+proj=tmerc +lat_0=0 +lon_0=135 +k=0.9999 +ellps=bessel", "Bessel 1841", 6_377_397.155),
        ("wgs72", "+proj=tmerc +lat_0=0 +lon_0=120 +k=0.9996 +ellps=WGS72", "WGS 72", 6_378_135.0),
    ] {
        let area = AreaDefinition::from_proj4(name, proj4, w, h, ext).unwrap();
        let meta = build_geotiff_metadata(&area);
        assert_eq!(find_key(&meta, 2048), Some((0, 1, 32767)), "{name}");
        let a_idx = find_key(&meta, 2057).unwrap().2 as usize;
        assert!((meta.geo_double_params[a_idx] - expected_a).abs() < 1e-3, "{name}");
        let nc = try_write_nc(name, &area).unwrap();
        let crs = nc.variable("crs").unwrap();
        let wkt = crs.attribute("crs_wkt").unwrap().value.as_string().unwrap();
        assert!(wkt.contains(expected_name) && !wkt.contains("\"WGS 84\""), "{name}: {wkt}");
    }

    // 3. Unknown ellipsoid/datum must NOT masquerade as WGS84.
    let unknown_proj4 = "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=custom_unknown";
    let unknown_area = AreaDefinition::new(
        "unknown_ellps",
        Arc::new(CustomProj {
            proj4: unknown_proj4.to_string(),
            desc: CrsDescriptor::Proj4 {
                proj4: unknown_proj4.to_string(),
                epsg: None,
                is_geographic: false,
            },
        }),
        w,
        h,
        ext,
    )
    .unwrap();
    let meta_unk = build_geotiff_metadata(&unknown_area);
    assert_eq!(find_key(&meta_unk, 2048), Some((0, 1, 32767)));
    assert!(find_key(&meta_unk, 2057).is_none());
    assert!(find_key(&meta_unk, 2058).is_none());
    assert!(find_key(&meta_unk, 3073).is_some()); // KEY_PCS_CITATION
    let nc_unk = try_write_nc("unknown_ellps", &unknown_area).unwrap();
    let crs_unk = nc_unk.variable("crs").unwrap();
    assert!(crs_unk.attribute("crs_wkt").is_none());
    assert!(crs_unk.attribute("semi_major_axis").is_none());
    assert_eq!(crs_unk.attribute("proj4").unwrap().value.as_string().as_deref(), Some(unknown_proj4));
    assert_eq!(
        crs_unk.attribute("grid_mapping_name").unwrap().value.as_string().as_deref(),
        Some("lambert_conformal_conic")
    );

    // 4. Invalid +rf / +f rejected by NetCDF writer and never marked WGS84 in GeoKeys.
    for (name, bad_proj4) in [
        ("bad_rf", "+proj=eqc +a=6371000 +rf=0.5"),
        ("bad_f", "+proj=eqc +a=6371000 +f=1.5"),
    ] {
        let bad_area = AreaDefinition::new(
            name,
            Arc::new(CustomProj {
                proj4: bad_proj4.to_string(),
                desc: CrsDescriptor::Proj4 {
                    proj4: bad_proj4.to_string(),
                    epsg: None,
                    is_geographic: false,
                },
            }),
            w,
            h,
            ext,
        )
        .unwrap();
        let meta = build_geotiff_metadata(&bad_area);
        assert_eq!(find_key(&meta, 2048), Some((0, 1, 32767)), "{name}");
        assert!(find_key(&meta, 2057).is_none(), "{name}");
        assert!(matches!(try_write_nc(name, &bad_area), Err(ComposatError::Projection(_))), "{name}");
    }

    // 5. Geostationary GeoKeys distinguish WGS84 from non-WGS84 ellipsoids.
    for (name, a, b) in [
        ("geos_himawari", 6_378_137.0, 6_356_752.3),
        ("geos_sphere", 6_371_000.0, 6_371_000.0),
    ] {
        let area = AreaDefinition::new(
            name,
            Arc::new(CustomProj {
                proj4: "+proj=geos +lon_0=140.7 +h=35786000".to_string(),
                desc: CrsDescriptor::Geostationary { lon_0: 140.7, h: 35_786_000.0, a, b, sweep: 'y' },
            }),
            w,
            h,
            ext,
        )
        .unwrap();
        let meta = build_geotiff_metadata(&area);
        assert_eq!(find_key(&meta, 2048), Some((0, 1, 32767)), "{name}");
        assert!(find_key(&meta, 2057).is_some(), "{name}");
        assert!(find_key(&meta, 2058).is_some(), "{name}");
    }
    let geos_wgs84 = AreaDefinition::new(
        "geos_wgs84",
        Arc::new(CustomProj {
            proj4: "+proj=geos +lon_0=140.7 +h=35786000".to_string(),
            desc: CrsDescriptor::Geostationary {
                lon_0: 140.7,
                h: 35_786_000.0,
                a: 6_378_137.0,
                b: 6_356_752.314_245_179,
                sweep: 'y',
            },
        }),
        w,
        h,
        ext,
    )
    .unwrap();
    let meta_gw = build_geotiff_metadata(&geos_wgs84);
    assert_eq!(find_key(&meta_gw, 2048), Some((0, 1, 4326)));
    assert!(find_key(&meta_gw, 2057).is_none());
    assert!(find_key(&meta_gw, 2058).is_none());

    // 6. Geographic Proj4 uses KEY_GEOG_CITATION (2049) and never KEY_PCS_CITATION (3073).
    let geo_grs80 = AreaDefinition::new(
        "geo_grs80",
        Arc::new(CustomProj {
            proj4: "+proj=longlat +ellps=GRS80".to_string(),
            desc: CrsDescriptor::Proj4 {
                proj4: "+proj=longlat +ellps=GRS80".to_string(),
                epsg: None,
                is_geographic: true,
            },
        }),
        w,
        h,
        [-10.0, -10.0, 10.0, 10.0],
    )
    .unwrap();
    let meta_gg = build_geotiff_metadata(&geo_grs80);
    assert_eq!(find_key(&meta_gg, 1024), Some((0, 1, 2))); // MODEL_TYPE_GEOGRAPHIC
    assert_eq!(find_key(&meta_gg, 2048), Some((0, 1, 32767)));
    assert!(find_key(&meta_gg, 2057).is_some());
    assert!(find_key(&meta_gg, 2058).is_some());
    assert!(find_key(&meta_gg, 2049).is_some()); // KEY_GEOG_CITATION
    assert!(find_key(&meta_gg, 3073).is_none()); // KEY_PCS_CITATION

    let geo_epsg = AreaDefinition::new(
        "geo_4269",
        Arc::new(CustomProj {
            proj4: "+proj=longlat +datum=NAD83".to_string(),
            desc: CrsDescriptor::Proj4 {
                proj4: "+proj=longlat +datum=NAD83".to_string(),
                epsg: Some(4269),
                is_geographic: true,
            },
        }),
        w,
        h,
        [-10.0, -10.0, 10.0, 10.0],
    )
    .unwrap();
    let meta_ge = build_geotiff_metadata(&geo_epsg);
    assert_eq!(find_key(&meta_ge, 2048), Some((0, 1, 4269)));
    assert!(find_key(&meta_ge, 2049).is_some());
    assert!(find_key(&meta_ge, 3073).is_none());
}

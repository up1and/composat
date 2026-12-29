mod common;

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use composat::geo::GeosProjection;
use composat::writer::{
    CogOptions, CogWriter, GeoTiffOptions, GeoTiffWriter,
    ImageWriter, TAG_GDAL_NODATA, TAG_GEO_ASCII_PARAMS, TAG_GEO_DOUBLE_PARAMS,
    TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};
use composat::{
    AreaDefinition, BigTiffMode, Compression, PixelFormat,
    TiffLayout,
};
use tempfile::TempDir;
use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

use common::geotiff::{make_pattern_bytes, write_pattern_geotiff};
use common::tiff::{decode_u8_tiff, undo_fp_predictor_f32, undo_horizontal_predictor};
use common::util::{assert_f32_slice_eq_with_nan, list_composat_tmp_files};

#[test]
fn test_geotiff_tiled_stripped_compressions_and_geokeys_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let proj_info = composat::reader::hsd::ProjectionInfo {
        sub_lon: 140.7,
        cfac: 20_466_275,
        lfac: 20_466_275,
        coff: 2750.5,
        loff: 2750.5,
        distance_from_earth_center: 42164.0,
        earth_equatorial_radius: 6378.137,
        earth_polar_radius: 6356.7523,
        req2_rpol2_by_req2: 0.00669438444,
        rpol2_by_req2: 0.993305616,
        req2_by_rpol2: 1.006739501,
        coefficient_for_sd: 1737122264.0,
        resampling_types: 1,
        resampling_size: 4,
    };
    let geos = GeosProjection::from_hsd_projection(&proj_info).unwrap();

    // Non-multiple-of-tile-size dimensions to exercise edge padding.
    let w = 73usize;
    let h = 59usize;
    let areas = [
        (
            "4326",
            AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0])
                .unwrap(),
            false,
        ),
        (
            "3857",
            AreaDefinition::from_proj4("3857", "EPSG:3857", w, h, [0.0, 0.0, 1e6, 1e6]).unwrap(),
            false,
        ),
        (
            "geos",
            AreaDefinition::new(
                "geos",
                Arc::new(geos.clone()),
                w,
                h,
                [-5_500_000.0, -5_500_000.0, 5_500_000.0, 5_500_000.0],
            )
            .unwrap(),
            true,
        ),
        (
            "lcc",
            AreaDefinition::from_proj4(
                "lcc",
                "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=WGS84",
                w,
                h,
                [-2_500_000.0, -2_000_000.0, 2_500_000.0, 2_000_000.0],
            )
            .unwrap(),
            true,
        ),
    ];

    for (name, area, expect_doubles) in &areas {
        for (codec, layout, format) in [
            (
                Compression::None,
                TiffLayout::Stripped { rows_per_strip: 16 },
                PixelFormat::Rgba8,
            ),
            (
                Compression::Deflate,
                TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                PixelFormat::Rgba8,
            ),
            (
                Compression::Lzw,
                TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                PixelFormat::Rgb8 { nodata: 0 },
            ),
        ] {
            let expected = make_pattern_bytes(w, h, format.samples_per_pixel());
            let path = tmp.path().join(format!("{name}_{codec:?}.tif"));
            let is_big = write_pattern_geotiff(
                &path,
                area,
                &expected,
                GeoTiffOptions {
                    layout,
                    compression: codec,
                    format,
                    bigtiff: BigTiffMode::Never,
                    bigtiff_threshold_bytes: u64::MAX,
                },
            );
            assert!(!is_big);

            let actual = decode_u8_tiff(&path);
            assert_eq!(actual, expected, "pixel mismatch for {name} / {codec:?}");

            // Verify GeoTIFF tags exist via `Tag::from_u16`.
            let mut dec = Decoder::new(File::open(&path).unwrap()).unwrap();
            let t_scale = Tag::from_u16(TAG_MODEL_PIXEL_SCALE).unwrap();
            let t_tie = Tag::from_u16(TAG_MODEL_TIEPOINT).unwrap();
            let t_gkd = Tag::from_u16(TAG_GEO_KEY_DIRECTORY).unwrap();
            let t_gdp = Tag::from_u16(TAG_GEO_DOUBLE_PARAMS).unwrap();
            let t_gap = Tag::from_u16(TAG_GEO_ASCII_PARAMS).unwrap();
            let t_nodata = Tag::from_u16(TAG_GDAL_NODATA).unwrap();
            assert!(dec.get_tag(t_scale).is_ok());
            assert!(dec.get_tag(t_tie).is_ok());
            assert!(dec.get_tag(t_gkd).is_ok());
            if *expect_doubles {
                assert!(dec.get_tag(t_gdp).is_ok());
            }
            if *name == "geos" {
                assert!(dec.get_tag(t_gap).is_ok());
            }
            if matches!(format, PixelFormat::Rgb8 { .. }) {
                let nodata = dec.get_tag_ascii_string(t_nodata).unwrap();
                assert_eq!(nodata, "0");
            }
        }
    }

    // Verify GeoTIFF tags for a sweep=x GEOS projection embed `+sweep=x`.
    let goes_geos = GeosProjection::from_fixed_grid(
        -75.2,
        42_164.16,
        6_378.137,
        6_356.752_314_14,
        -0.151_844,
        0.151_844,
        56.0e-6,
        56.0e-6,
        composat::geo::SweepAxis::X,
    )
    .unwrap();
    let goes_area = AreaDefinition::from_geos_grid("goes_test", goes_geos, 32, 32, 0).unwrap();
    let goes_path = tmp.path().join("goes_sweep_x.tif");
    let goes_data = make_pattern_bytes(32, 32, 4);
    write_pattern_geotiff(
        &goes_path,
        &goes_area,
        &goes_data,
        GeoTiffOptions {
            layout: TiffLayout::Stripped { rows_per_strip: 16 },
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
        },
    );
    let mut dec = Decoder::new(File::open(&goes_path).unwrap()).unwrap();
    let t_gap = Tag::from_u16(TAG_GEO_ASCII_PARAMS).unwrap();
    let ascii = dec.get_tag_ascii_string(t_gap).unwrap();
    assert!(
        ascii.contains("+sweep=x"),
        "expected +sweep=x in GeoAsciiParamsTag, got: {ascii}"
    );

    // Verify Zstd compression tag (50000) and byte-for-byte decode via mzstd.
    let zstd_path = tmp.path().join("zstd_stripped.tif");
    let zstd_area = &areas[0].1;
    let zstd_expected = make_pattern_bytes(w, h, 4);
    write_pattern_geotiff(
        &zstd_path,
        zstd_area,
        &zstd_expected,
        GeoTiffOptions {
            layout: TiffLayout::Stripped { rows_per_strip: h },
            compression: Compression::Zstd,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
        },
    );
    let mut dec = Decoder::new(File::open(&zstd_path).unwrap()).unwrap();
    assert_eq!(dec.get_tag_u32(Tag::Compression).unwrap(), 50_000);
    let strip_off = dec.get_tag_u32(Tag::StripOffsets).unwrap() as u64;
    let strip_len = dec.get_tag_u32(Tag::StripByteCounts).unwrap() as usize;
    let mut f = File::open(&zstd_path).unwrap();
    f.seek(SeekFrom::Start(strip_off)).unwrap();
    let mut comp = vec![0u8; strip_len];
    f.read_exact(&mut comp).unwrap();
    let mut restored = mzstd::Decompressor::default().decompress(&comp).unwrap();
    undo_horizontal_predictor(&mut restored, w, h, 4);
    assert_eq!(restored, zstd_expected);
}

#[test]
fn test_bigtiff_auto_switch_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("auto_bigtiff.tif");
    let w = 64usize;
    let h = 48usize;
    let area =
        AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();
    let expected = make_pattern_bytes(w, h, 4);

    let is_big = write_pattern_geotiff(
        &path,
        &area,
        &expected,
        GeoTiffOptions {
            layout: TiffLayout::Tiled {
                tile_width: 32,
                tile_height: 32,
            },
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Auto,
            bigtiff_threshold_bytes: 1024, // force auto-switch on 12 KB image
        },
    );
    assert!(is_big);

    let mut hdr = [0u8; 8];
    File::open(&path).unwrap().read_exact(&mut hdr).unwrap();
    assert_eq!(&hdr, b"II\x2b\x00\x08\x00\x00\x00");

    let actual = decode_u8_tiff(&path);
    assert_eq!(actual, expected);
}

#[test]
fn test_geotiff_single_band_gray8_and_float32_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let w = 73usize;
    let h = 59usize;
    let area =
        AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();

    // Gray8 pattern
    let gray_expected: Vec<u8> = (0..(w * h)).map(|i| ((i * 17 + 3) % 256) as u8).collect();
    // Float32 pattern with NaN values
    let f32_expected: Vec<f32> = (0..(w * h))
        .map(|i| {
            if i % 13 == 0 {
                f32::NAN
            } else {
                190.0 + ((i * 37) % 1400) as f32 * 0.1
            }
        })
        .collect();
    let mut f32_bytes = Vec::with_capacity(f32_expected.len() * 4);
    for &v in &f32_expected {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let t_nodata = Tag::from_u16(TAG_GDAL_NODATA).unwrap();

    for (codec, layout, bigtiff) in [
        (
            Compression::None,
            TiffLayout::Stripped { rows_per_strip: 16 },
            BigTiffMode::Never,
        ),
        (
            Compression::Deflate,
            TiffLayout::Tiled {
                tile_width: 32,
                tile_height: 32,
            },
            BigTiffMode::Never,
        ),
        (
            Compression::Lzw,
            TiffLayout::Tiled {
                tile_width: 32,
                tile_height: 32,
            },
            BigTiffMode::Never,
        ),
        (
            Compression::Deflate,
            TiffLayout::Tiled {
                tile_width: 32,
                tile_height: 32,
            },
            BigTiffMode::Always,
        ),
    ] {
        // Gray8
        let gray_path = tmp
            .path()
            .join(format!("gray_{codec:?}_{bigtiff:?}.tif"));
        write_pattern_geotiff(
            &gray_path,
            &area,
            &gray_expected,
            GeoTiffOptions {
                layout,
                compression: codec,
                format: PixelFormat::Gray8 { nodata: 0 },
                bigtiff,
                bigtiff_threshold_bytes: u64::MAX,
            },
        );
        let mut dec = Decoder::new(File::open(&gray_path).unwrap()).unwrap();
        assert_eq!(dec.get_tag_u32(Tag::PhotometricInterpretation).unwrap(), 1);
        assert_eq!(dec.get_tag_u32(Tag::SamplesPerPixel).unwrap(), 1);
        assert_eq!(dec.get_tag_u32(Tag::BitsPerSample).unwrap(), 8);
        assert_eq!(dec.get_tag_u32(Tag::SampleFormat).unwrap(), 1);
        let expected_pred = if codec == Compression::None { 1 } else { 2 };
        assert_eq!(dec.get_tag_u32(Tag::Predictor).unwrap(), expected_pred);
        assert_eq!(dec.get_tag_ascii_string(t_nodata).unwrap(), "0");
        assert_eq!(decode_u8_tiff(&gray_path), gray_expected);

        // Float32
        let f32_path = tmp
            .path()
            .join(format!("f32_{codec:?}_{bigtiff:?}.tif"));
        let is_big = write_pattern_geotiff(
            &f32_path,
            &area,
            &f32_bytes,
            GeoTiffOptions {
                layout,
                compression: codec,
                format: PixelFormat::Float32,
                bigtiff,
                bigtiff_threshold_bytes: u64::MAX,
            },
        );
        assert_eq!(is_big, matches!(bigtiff, BigTiffMode::Always));
        let mut dec = Decoder::new(File::open(&f32_path).unwrap()).unwrap();
        assert_eq!(dec.get_tag_u32(Tag::PhotometricInterpretation).unwrap(), 1);
        assert_eq!(dec.get_tag_u32(Tag::SamplesPerPixel).unwrap(), 1);
        assert_eq!(dec.get_tag_u32(Tag::BitsPerSample).unwrap(), 32);
        assert_eq!(dec.get_tag_u32(Tag::SampleFormat).unwrap(), 3);
        let expected_pred_f32 = if codec == Compression::None { 1 } else { 3 };
        assert_eq!(dec.get_tag_u32(Tag::Predictor).unwrap(), expected_pred_f32);
        assert_eq!(dec.get_tag_ascii_string(t_nodata).unwrap(), "nan");
        match dec.read_image().unwrap() {
            DecodingResult::F32(actual) => {
                assert_f32_slice_eq_with_nan(&actual, &f32_expected, &format!("{codec:?}/{bigtiff:?}"));
            }
            other => panic!("expected F32 image, got {other:?}"),
        }
    }

    // Zstd Float32 round-trip check
    let zstd_path = tmp.path().join("f32_zstd.tif");
    write_pattern_geotiff(
        &zstd_path,
        &area,
        &f32_bytes,
        GeoTiffOptions {
            layout: TiffLayout::Stripped { rows_per_strip: h },
            compression: Compression::Zstd,
            format: PixelFormat::Float32,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
        },
    );
    let mut dec = Decoder::new(File::open(&zstd_path).unwrap()).unwrap();
    assert_eq!(dec.get_tag_u32(Tag::Compression).unwrap(), 50_000);
    assert_eq!(dec.get_tag_u32(Tag::Predictor).unwrap(), 3);
    let strip_off = dec.get_tag_u32(Tag::StripOffsets).unwrap() as u64;
    let strip_len = dec.get_tag_u32(Tag::StripByteCounts).unwrap() as usize;
    let mut f = File::open(&zstd_path).unwrap();
    f.seek(SeekFrom::Start(strip_off)).unwrap();
    let mut comp = vec![0u8; strip_len];
    f.read_exact(&mut comp).unwrap();
    let mut restored = mzstd::Decompressor::default().decompress(&comp).unwrap();
    let restored_f32 = undo_fp_predictor_f32(&mut restored, w, h);
    assert_f32_slice_eq_with_nan(&restored_f32, &f32_expected, "zstd_f32");
}

#[test]
fn test_atomic_output_cleanup_and_overwrite() {
    let dir = TempDir::new().unwrap();
    let area = AreaDefinition::from_lonlat_bbox(
        "atomic_test",
        "EPSG:4326",
        [100.0, 20.0, 101.0, 21.0],
        16,
        16,
    )
    .unwrap();
    let opts = GeoTiffOptions {
        layout: TiffLayout::Tiled {
            tile_width: 16,
            tile_height: 16,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Gray8 { nodata: 0 },
        ..GeoTiffOptions::default()
    };

    // 1. Dropping an unfinished GeoTiffWriter leaves neither target nor temp file in nested dir.
    let nested_dir = dir.path().join("nested").join("out");
    let new_path = nested_dir.join("unfinished.tif");
    {
        let mut w = GeoTiffWriter::create(&new_path, &area, opts).unwrap();
        let tile = vec![7u8; 16 * 16];
        w.write_tile(0, 0, 16, 16, &tile).unwrap();
    }
    assert!(!new_path.exists());
    assert!(list_composat_tmp_files(&nested_dir).is_empty());

    // 2. Dropping an unfinished GeoTiffWriter preserves an existing target file.
    let existing_path = dir.path().join("existing.tif");
    let sentinel = b"original-contents";
    std::fs::write(&existing_path, sentinel).unwrap();
    {
        let _w = GeoTiffWriter::create(&existing_path, &area, opts).unwrap();
    }
    assert_eq!(std::fs::read(&existing_path).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    // 3. Failing CogWriter::finish_owned preserves existing target file and leaves no temp file.
    let cog_opts = CogOptions {
        tile_width: 16,
        tile_height: 16,
        compression: Compression::Deflate,
        format: PixelFormat::Gray8 { nodata: 0 },
        ..CogOptions::default()
    };
    let cog = CogWriter::create(&existing_path, &area, cog_opts).unwrap();
    assert!(cog.finish_owned().is_err());
    assert_eq!(std::fs::read(&existing_path).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    // 4. Finished GeoTiffWriter atomically replaces existing file with a valid TIFF.
    let mut w = GeoTiffWriter::create(&existing_path, &area, opts).unwrap();
    let tile = vec![123u8; 16 * 16];
    w.write_tile(0, 0, 16, 16, &tile).unwrap();
    w.finish_owned().unwrap();
    assert!(list_composat_tmp_files(dir.path()).is_empty());
    let mut decoder = Decoder::new(File::open(&existing_path).unwrap()).unwrap();
    assert_eq!(decoder.dimensions().unwrap(), (16, 16));
    match decoder.read_image().unwrap() {
        DecodingResult::U8(px) => assert_eq!(px, tile),
        other => panic!("unexpected decoded result: {other:?}"),
    }
}

#[test]
fn test_geotiff_rejects_duplicate_and_missing_blocks() {
    let dir = TempDir::new().unwrap();
    let area = AreaDefinition::from_lonlat_bbox(
        "block_validation",
        "EPSG:4326",
        [100.0, 20.0, 102.0, 22.0],
        32,
        32,
    )
    .unwrap();

    // 1. Tiled (16x16, 4 tiles)
    let tiled_opts = GeoTiffOptions {
        layout: TiffLayout::Tiled {
            tile_width: 16,
            tile_height: 16,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Gray8 { nodata: 0 },
        ..GeoTiffOptions::default()
    };
    let tile_data = vec![42u8; 16 * 16];
    let tiled_path = dir.path().join("tiled_invalid.tif");
    {
        let mut w = GeoTiffWriter::create(&tiled_path, &area, tiled_opts).unwrap();
        w.write_tile(0, 0, 16, 16, &tile_data).unwrap();
        let dup_err = w.write_tile(0, 0, 16, 16, &tile_data).unwrap_err();
        assert!(
            dup_err.to_string().contains("duplicate"),
            "unexpected duplicate tile error: {dup_err}"
        );
    }
    {
        let mut w = GeoTiffWriter::create(&tiled_path, &area, tiled_opts).unwrap();
        w.write_tile(0, 0, 16, 16, &tile_data).unwrap();
        let inc_err = w.finish_owned().unwrap_err().to_string();
        assert!(
            inc_err.contains("incomplete") && inc_err.contains("missing 3/4"),
            "unexpected incomplete tiled error: {inc_err}"
        );
    }
    assert!(!tiled_path.exists());
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    // 2. Stripped (rows_per_strip = 16, 2 strips)
    let stripped_opts = GeoTiffOptions {
        layout: TiffLayout::Stripped { rows_per_strip: 16 },
        compression: Compression::Deflate,
        format: PixelFormat::Gray8 { nodata: 0 },
        ..GeoTiffOptions::default()
    };
    let strip_data = vec![99u8; 32 * 16];
    let stripped_path = dir.path().join("stripped_invalid.tif");
    {
        let mut w = GeoTiffWriter::create(&stripped_path, &area, stripped_opts).unwrap();
        w.write_tile(0, 0, 32, 16, &strip_data).unwrap();
        let dup_err = w.write_tile(0, 0, 32, 16, &strip_data).unwrap_err();
        assert!(
            dup_err.to_string().contains("duplicate"),
            "unexpected duplicate strip error: {dup_err}"
        );
    }
    {
        let mut w = GeoTiffWriter::create(&stripped_path, &area, stripped_opts).unwrap();
        w.write_tile(0, 0, 32, 16, &strip_data).unwrap();
        let inc_err = w.finish_owned().unwrap_err().to_string();
        assert!(
            inc_err.contains("incomplete") && inc_err.contains("missing 1/2"),
            "unexpected incomplete stripped error: {inc_err}"
        );
    }
    assert!(!stripped_path.exists());
    assert!(list_composat_tmp_files(dir.path()).is_empty());
}

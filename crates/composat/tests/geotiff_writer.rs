mod common;

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use composat::geo::GeosProjection;
use composat::writer::{
    CogOptions, CogWriter, GeoTiffOptions, GeoTiffWriter, ImageWriter, TAG_GDAL_NODATA,
    TAG_GEO_ASCII_PARAMS, TAG_GEO_DOUBLE_PARAMS, TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE,
    TAG_MODEL_TIEPOINT,
};
use composat::{AreaDefinition, BigTiffMode, Compression, PixelFormat, TiffLayout};
use tempfile::TempDir;
use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

use common::geotiff::{make_pattern_bytes, write_pattern_geotiff};
use common::hsd::himawari_proj_info;
use common::tiff::{decode_u8_tiff, undo_fp_predictor_f32, undo_horizontal_predictor};
use common::util::{assert_f32_slice_eq_with_nan, f32_to_le_bytes, list_composat_tmp_files, make_f32_pattern};

fn decode_single_zstd_strip(path: &Path, expected_pred: Option<u32>) -> Vec<u8> {
    let mut dec = Decoder::new(File::open(path).unwrap()).unwrap();
    assert_eq!(dec.get_tag_u32(Tag::Compression).unwrap(), 50_000);
    if let Some(p) = expected_pred {
        assert_eq!(dec.get_tag_u32(Tag::Predictor).unwrap(), p);
    }
    let strip_off = dec.get_tag_u32(Tag::StripOffsets).unwrap() as u64;
    let strip_len = dec.get_tag_u32(Tag::StripByteCounts).unwrap() as usize;
    let mut f = File::open(path).unwrap();
    f.seek(SeekFrom::Start(strip_off)).unwrap();
    let mut comp = vec![0u8; strip_len];
    f.read_exact(&mut comp).unwrap();
    zrip::decompress(&comp).unwrap()
}

fn assert_single_band_tags(dec: &mut Decoder<File>, bps: u32, sample_fmt: u32, pred: u32, nodata: &str) {
    assert_eq!(dec.get_tag_u32(Tag::PhotometricInterpretation).unwrap(), 1);
    assert_eq!(dec.get_tag_u32(Tag::SamplesPerPixel).unwrap(), 1);
    assert_eq!(dec.get_tag_u32(Tag::BitsPerSample).unwrap(), bps);
    assert_eq!(dec.get_tag_u32(Tag::SampleFormat).unwrap(), sample_fmt);
    assert_eq!(dec.get_tag_u32(Tag::Predictor).unwrap_or(1), pred);
    assert_eq!(dec.get_tag_ascii_string(Tag::from_u16(TAG_GDAL_NODATA).unwrap()).unwrap(), nodata);
}

#[test]
fn test_geotiff_tiled_stripped_compressions_and_geokeys_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let geos = GeosProjection::from_hsd_projection(&himawari_proj_info(20_466_275, 20_466_275, 2750.5, 2750.5)).unwrap();
    let (w, h) = (73usize, 59usize);
    let areas = [
        ("4326", AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap(), false),
        ("3857", AreaDefinition::from_proj4("3857", "EPSG:3857", w, h, [0.0, 0.0, 1e6, 1e6]).unwrap(), false),
        ("geos", AreaDefinition::new("geos", Arc::new(geos), w, h, [-5_500_000.0, -5_500_000.0, 5_500_000.0, 5_500_000.0]).unwrap(), true),
        ("lcc", AreaDefinition::from_proj4("lcc", "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=WGS84", w, h, [-2_500_000.0, -2_000_000.0, 2_500_000.0, 2_000_000.0]).unwrap(), true),
    ];

    // 1. GeoKeys across all 4 CRS (decoupled from codec/layout matrix).
    for (name, area, expect_doubles) in &areas {
        let path = tmp.path().join(format!("crs_{name}.tif"));
        let expected = make_pattern_bytes(w, h, 4);
        assert!(!write_pattern_geotiff(&path, area, &expected, GeoTiffOptions {
            layout: TiffLayout::Stripped { rows_per_strip: 16 },
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
        }));
        let mut dec = Decoder::new(File::open(&path).unwrap()).unwrap();
        assert!(dec.get_tag(Tag::from_u16(TAG_MODEL_PIXEL_SCALE).unwrap()).is_ok());
        assert!(dec.get_tag(Tag::from_u16(TAG_MODEL_TIEPOINT).unwrap()).is_ok());
        assert!(dec.get_tag(Tag::from_u16(TAG_GEO_KEY_DIRECTORY).unwrap()).is_ok());
        if *expect_doubles { assert!(dec.get_tag(Tag::from_u16(TAG_GEO_DOUBLE_PARAMS).unwrap()).is_ok()); }
        if *name == "geos" { assert!(dec.get_tag(Tag::from_u16(TAG_GEO_ASCII_PARAMS).unwrap()).is_ok()); }
    }

    // 2. Codec/layout/format round-trip matrix + nodata check.
    for (codec, layout, format) in [
        (Compression::None, TiffLayout::Stripped { rows_per_strip: 16 }, PixelFormat::Rgba8),
        (Compression::Deflate, TiffLayout::Tiled { tile_width: 32, tile_height: 32 }, PixelFormat::Rgba8),
        (Compression::Lzw, TiffLayout::Tiled { tile_width: 32, tile_height: 32 }, PixelFormat::Rgb8 { nodata: 0 }),
    ] {
        let expected = make_pattern_bytes(w, h, format.samples_per_pixel());
        let path = tmp.path().join(format!("rt_{codec:?}.tif"));
        assert!(!write_pattern_geotiff(&path, &areas[0].1, &expected, GeoTiffOptions {
            layout, compression: codec, format, bigtiff: BigTiffMode::Never, bigtiff_threshold_bytes: u64::MAX,
        }));
        assert_eq!(decode_u8_tiff(&path), expected, "pixel mismatch for {codec:?}");
        if matches!(format, PixelFormat::Rgb8 { .. }) {
            let mut dec = Decoder::new(File::open(&path).unwrap()).unwrap();
            assert_eq!(dec.get_tag_ascii_string(Tag::from_u16(TAG_GDAL_NODATA).unwrap()).unwrap(), "0");
        }
    }

    // 3. Sweep=x GEOS projection embeds `+sweep=x`.
    let goes_geos = GeosProjection::from_fixed_grid(-75.2, 42_164.16, 6_378.137, 6_356.752_314_14, -0.151_844, 0.151_844, 56.0e-6, 56.0e-6, composat::geo::SweepAxis::X).unwrap();
    let goes_area = AreaDefinition::from_geos_grid("goes_test", goes_geos, 32, 32, 0).unwrap();
    let goes_path = tmp.path().join("goes_sweep_x.tif");
    write_pattern_geotiff(&goes_path, &goes_area, &make_pattern_bytes(32, 32, 4), GeoTiffOptions {
        layout: TiffLayout::Stripped { rows_per_strip: 16 }, compression: Compression::Deflate, format: PixelFormat::Rgba8, bigtiff: BigTiffMode::Never, bigtiff_threshold_bytes: u64::MAX,
    });
    let mut dec = Decoder::new(File::open(&goes_path).unwrap()).unwrap();
    assert!(dec.get_tag_ascii_string(Tag::from_u16(TAG_GEO_ASCII_PARAMS).unwrap()).unwrap().contains("+sweep=x"));

    // 4. Zstd RGBA8 (tag 50000) byte-for-byte decode via zrip.
    let zstd_path = tmp.path().join("zstd_stripped.tif");
    let zstd_expected = make_pattern_bytes(w, h, 4);
    write_pattern_geotiff(&zstd_path, &areas[0].1, &zstd_expected, GeoTiffOptions {
        layout: TiffLayout::Stripped { rows_per_strip: h }, compression: Compression::Zstd, format: PixelFormat::Rgba8, bigtiff: BigTiffMode::Never, bigtiff_threshold_bytes: u64::MAX,
    });
    let mut restored = decode_single_zstd_strip(&zstd_path, None);
    undo_horizontal_predictor(&mut restored, w, h, 4);
    assert_eq!(restored, zstd_expected);
}

#[test]
fn test_bigtiff_auto_switch_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("auto_bigtiff.tif");
    let (w, h) = (64usize, 48usize);
    let area = AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();
    let expected = make_pattern_bytes(w, h, 4);
    assert!(write_pattern_geotiff(&path, &area, &expected, GeoTiffOptions {
        layout: TiffLayout::Tiled { tile_width: 32, tile_height: 32 },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        bigtiff: BigTiffMode::Auto,
        bigtiff_threshold_bytes: 1024,
    }));
    let mut hdr = [0u8; 8];
    File::open(&path).unwrap().read_exact(&mut hdr).unwrap();
    assert_eq!(&hdr, b"II\x2b\x00\x08\x00\x00\x00");
    assert_eq!(decode_u8_tiff(&path), expected);
}

#[test]
fn test_geotiff_single_band_gray8_and_float32_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let (w, h) = (73usize, 59usize);
    let area = AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();
    let gray_expected = make_pattern_bytes(w, h, 1);
    let f32_expected = make_f32_pattern(w, h);
    let f32_bytes = f32_to_le_bytes(&f32_expected);

    for (codec, layout, bigtiff) in [
        (Compression::None, TiffLayout::Stripped { rows_per_strip: 16 }, BigTiffMode::Never),
        (Compression::Deflate, TiffLayout::Tiled { tile_width: 32, tile_height: 32 }, BigTiffMode::Never),
        (Compression::Lzw, TiffLayout::Tiled { tile_width: 32, tile_height: 32 }, BigTiffMode::Never),
        (Compression::Deflate, TiffLayout::Tiled { tile_width: 32, tile_height: 32 }, BigTiffMode::Always),
    ] {
        let gray_path = tmp.path().join(format!("gray_{codec:?}_{bigtiff:?}.tif"));
        write_pattern_geotiff(&gray_path, &area, &gray_expected, GeoTiffOptions { layout, compression: codec, format: PixelFormat::Gray8 { nodata: 0 }, bigtiff, bigtiff_threshold_bytes: u64::MAX });
        let mut gdec = Decoder::new(File::open(&gray_path).unwrap()).unwrap();
        assert_single_band_tags(&mut gdec, 8, 1, if codec == Compression::None { 1 } else { 2 }, "0");
        assert_eq!(decode_u8_tiff(&gray_path), gray_expected);

        let f32_path = tmp.path().join(format!("f32_{codec:?}_{bigtiff:?}.tif"));
        let is_big = write_pattern_geotiff(&f32_path, &area, &f32_bytes, GeoTiffOptions { layout, compression: codec, format: PixelFormat::Float32, bigtiff, bigtiff_threshold_bytes: u64::MAX });
        assert_eq!(is_big, matches!(bigtiff, BigTiffMode::Always));
        let mut fdec = Decoder::new(File::open(&f32_path).unwrap()).unwrap();
        assert_single_band_tags(&mut fdec, 32, 3, if codec == Compression::None { 1 } else { 3 }, "nan");
        let DecodingResult::F32(actual) = fdec.read_image().unwrap() else { panic!("expected F32 image"); };
        assert_f32_slice_eq_with_nan(&actual, &f32_expected, &format!("{codec:?}/{bigtiff:?}"));
    }

    let zstd_path = tmp.path().join("f32_zstd.tif");
    write_pattern_geotiff(&zstd_path, &area, &f32_bytes, GeoTiffOptions {
        layout: TiffLayout::Stripped { rows_per_strip: h }, compression: Compression::Zstd, format: PixelFormat::Float32, bigtiff: BigTiffMode::Never, bigtiff_threshold_bytes: u64::MAX,
    });
    let mut restored = decode_single_zstd_strip(&zstd_path, Some(3));
    assert_f32_slice_eq_with_nan(&undo_fp_predictor_f32(&mut restored, w, h), &f32_expected, "zstd_f32");
}

#[test]
fn test_atomic_output_cleanup_and_overwrite() {
    let dir = TempDir::new().unwrap();
    let area = AreaDefinition::from_lonlat_bbox("atomic_test", "EPSG:4326", [100.0, 20.0, 101.0, 21.0], 16, 16).unwrap();
    let opts = GeoTiffOptions { layout: TiffLayout::Tiled { tile_width: 16, tile_height: 16 }, compression: Compression::Deflate, format: PixelFormat::Gray8 { nodata: 0 }, ..GeoTiffOptions::default() };

    let nested_dir = dir.path().join("nested").join("out");
    let new_path = nested_dir.join("unfinished.tif");
    {
        let mut w = GeoTiffWriter::create(&new_path, &area, opts).unwrap();
        w.write_tile(0, 0, 16, 16, &vec![7u8; 256]).unwrap();
    }
    assert!(!new_path.exists() && list_composat_tmp_files(&nested_dir).is_empty());

    let existing_path = dir.path().join("existing.tif");
    let sentinel = b"original-contents";
    std::fs::write(&existing_path, sentinel).unwrap();
    { let _w = GeoTiffWriter::create(&existing_path, &area, opts).unwrap(); }
    assert_eq!(std::fs::read(&existing_path).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    let cog = CogWriter::create(&existing_path, &area, CogOptions { tile_width: 16, tile_height: 16, compression: Compression::Deflate, format: PixelFormat::Gray8 { nodata: 0 }, ..CogOptions::default() }).unwrap();
    assert!(cog.finish_owned().is_err());
    assert_eq!(std::fs::read(&existing_path).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    let mut w = GeoTiffWriter::create(&existing_path, &area, opts).unwrap();
    let tile = vec![123u8; 256];
    w.write_tile(0, 0, 16, 16, &tile).unwrap();
    w.finish_owned().unwrap();
    assert!(list_composat_tmp_files(dir.path()).is_empty());
    assert_eq!(decode_u8_tiff(&existing_path), tile);
}

#[test]
fn test_geotiff_sparse_zero_tiles_and_non_zero_nodata_preservation() {
    let tmp = TempDir::new().unwrap();
    let (w, h, ts) = (64usize, 64usize, 32usize);
    let area = AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 110.0, 20.0]).unwrap();
    let layout = TiffLayout::Tiled { tile_width: ts, tile_height: ts };

    // 1. Rgba8: left column tiles (indices 0, 2) are all-zero -> sparse (0, 0).
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in ts..w {
            let off = (y * w + x) * 4;
            rgba[off..off + 4].copy_from_slice(&[((x * 3) % 256) as u8, ((y * 5) % 256) as u8, 99, 255]);
        }
    }
    let rgba_path = tmp.path().join("sparse_rgba.tif");
    write_pattern_geotiff(&rgba_path, &area, &rgba, GeoTiffOptions {
        layout, compression: Compression::Deflate, format: PixelFormat::Rgba8,
        bigtiff: BigTiffMode::Never, bigtiff_threshold_bytes: u64::MAX,
    });
    let mut dec = Decoder::new(File::open(&rgba_path).unwrap()).unwrap();
    let offs = dec.get_tag_u64_vec(Tag::TileOffsets).unwrap();
    let cnts = dec.get_tag_u64_vec(Tag::TileByteCounts).unwrap();
    assert_eq!((offs[0], cnts[0]), (0, 0));
    assert_eq!((offs[2], cnts[2]), (0, 0));
    assert!(offs[1] > 0 && cnts[1] > 0);
    assert!(offs[3] > 0 && cnts[3] > 0);
    assert_eq!(decode_u8_tiff(&rgba_path), rgba);

    // 2. Rgb8 { nodata: 7 }: all-zero tile must NOT be emitted sparsely.
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in ts..w {
            let off = (y * w + x) * 3;
            rgb[off..off + 3].copy_from_slice(&[10, 20, 30]);
        }
    }
    let rgb_path = tmp.path().join("nosparse_rgb_nd7.tif");
    write_pattern_geotiff(&rgb_path, &area, &rgb, GeoTiffOptions {
        layout, compression: Compression::Deflate, format: PixelFormat::Rgb8 { nodata: 7 },
        bigtiff: BigTiffMode::Never, bigtiff_threshold_bytes: u64::MAX,
    });
    let mut rgb_dec = Decoder::new(File::open(&rgb_path).unwrap()).unwrap();
    let rgb_cnts = rgb_dec.get_tag_u64_vec(Tag::TileByteCounts).unwrap();
    assert!(rgb_cnts.iter().all(|&c| c > 0));
    assert_eq!(decode_u8_tiff(&rgb_path), rgb);

    // 3. Float32: all-0.0 tile must NOT be emitted sparsely (GDAL_NODATA is "nan").
    let mut f32_vals = vec![0.0f32; w * h];
    for y in 0..h {
        for x in ts..w {
            f32_vals[y * w + x] = (x + y) as f32 * 0.25;
        }
    }
    let f32_path = tmp.path().join("nosparse_f32.tif");
    write_pattern_geotiff(&f32_path, &area, &f32_to_le_bytes(&f32_vals), GeoTiffOptions {
        layout, compression: Compression::Deflate, format: PixelFormat::Float32,
        bigtiff: BigTiffMode::Never, bigtiff_threshold_bytes: u64::MAX,
    });
    let mut fdec = Decoder::new(File::open(&f32_path).unwrap()).unwrap();
    let f32_cnts = fdec.get_tag_u64_vec(Tag::TileByteCounts).unwrap();
    assert!(f32_cnts.iter().all(|&c| c > 0));
    let DecodingResult::F32(actual) = fdec.read_image().unwrap() else { panic!("expected F32"); };
    assert_f32_slice_eq_with_nan(&actual, &f32_vals, "nosparse_f32");
}

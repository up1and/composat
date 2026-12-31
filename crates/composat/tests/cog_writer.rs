mod common;

use std::path::Path;

use composat::writer::{compute_overview_dimensions, CogOptions};
use composat::{AreaDefinition, BigTiffMode, Compression, PixelFormat};
use tempfile::TempDir;
use tiff::decoder::DecodingResult;

use common::cog::{assert_valid_cog_structure, ref_downsample_2x2, write_pattern_cog};
use common::geotiff::make_pattern_bytes;
use common::tiff::{
    decode_all_ifds, decode_u8_tiff, parse_tiff_ifds, read_ifd_offsets_vec, read_ifd_u32,
    undo_horizontal_predictor,
};
use common::util::{assert_f32_slice_eq_with_nan, f32_to_le_bytes, make_f32_pattern};

fn assert_cog_pyramid_matches(
    path: &Path,
    expected_dims: &[(usize, usize)],
    full_bytes: &[u8],
    format: PixelFormat,
    expect_bigtiff: bool,
    expect_ghost: bool,
    label: &str,
) -> Vec<((u32, u32), DecodingResult)> {
    assert_valid_cog_structure(path, expected_dims, expect_bigtiff, expect_ghost);
    let decoded = decode_all_ifds(path);
    assert_eq!(decoded.len(), expected_dims.len(), "{label}: IFD count");
    let (mut cur_w, mut cur_h) = expected_dims[0];
    let mut cur_data = full_bytes.to_vec();
    for (lvl, ((dw, dh), img)) in decoded.iter().enumerate() {
        assert_eq!((*dw as usize, *dh as usize), (cur_w, cur_h), "{label}: lvl {lvl} dims");
        match (format, img) {
            (PixelFormat::Float32, DecodingResult::F32(actual)) => {
                let expected: Vec<f32> = cur_data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                assert_f32_slice_eq_with_nan(actual, &expected, &format!("{label}_lvl_{lvl}"));
            }
            (_, DecodingResult::U8(v)) => assert_eq!(v, &cur_data, "{label}: mismatch at lvl {lvl}"),
            (_, other) => panic!("{label}: unexpected result {other:?}"),
        }
        if lvl + 1 < expected_dims.len() {
            (cur_w, cur_h, cur_data) = ref_downsample_2x2(&cur_data, cur_w, cur_h, format);
        }
    }
    decoded
}

#[test]
fn test_cog_writer_overviews_layout_formats_and_compressions() {
    let tmp = TempDir::new().unwrap();
    let (w, h, tw, th) = (131usize, 97usize, 32usize, 32usize);
    let expected_ovs = compute_overview_dimensions(w, h, tw, th);
    assert_eq!(expected_ovs, vec![(66, 49), (33, 25), (17, 13)]);
    let mut expected_dims = vec![(w, h)];
    expected_dims.extend_from_slice(&expected_ovs);
    let area = AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();
    let opts = |compression, format, bigtiff, threshold, ghost| CogOptions {
        tile_width: tw, tile_height: th, compression, format, bigtiff,
        bigtiff_threshold_bytes: threshold, write_gdal_ghost_header: ghost,
    };

    // 1. RGBA8 + Deflate + alpha-weighted limb check + reversed tile order invariance.
    let mut rgba = make_pattern_bytes(w, h, 4);
    rgba[0..4].copy_from_slice(&[0, 0, 0, 0]);
    rgba[4..8].copy_from_slice(&[200, 100, 50, 255]);
    rgba[w * 4..w * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
    rgba[w * 4 + 4..w * 4 + 8].copy_from_slice(&[0, 0, 0, 0]);

    let rgba_path = tmp.path().join("rgba_deflate.tif");
    let (is_big, ovs) = write_pattern_cog(&rgba_path, &area, &rgba, opts(Compression::Deflate, PixelFormat::Rgba8, BigTiffMode::Never, u64::MAX, true), false);
    assert!(!is_big && ovs == expected_ovs);
    let orig_decoded = assert_cog_pyramid_matches(&rgba_path, &expected_dims, &rgba, PixelFormat::Rgba8, false, true, "rgba");
    if let DecodingResult::U8(v) = &orig_decoded[1].1 {
        assert_eq!(&v[0..4], &[200, 100, 50, 64]);
    }

    let rev_path = tmp.path().join("rgba_reversed.tif");
    write_pattern_cog(&rev_path, &area, &rgba, opts(Compression::Deflate, PixelFormat::Rgba8, BigTiffMode::Never, u64::MAX, true), true);
    assert_valid_cog_structure(&rev_path, &expected_dims, false, true);
    for (a, b) in decode_all_ifds(&rev_path).into_iter().zip(orig_decoded) {
        if let (DecodingResult::U8(va), DecodingResult::U8(vb)) = (a.1, b.1) { assert_eq!(va, vb); } else { panic!("unexpected format"); }
    }

    // 2. RGB8 (LZW, ghost on), Gray8 (None, ghost off), Float32 (Deflate, BigTIFF Auto).
    let mut rgb = make_pattern_bytes(w, h, 3);
    rgb[0..3].copy_from_slice(&[0, 0, 0]);
    let rgb_path = tmp.path().join("rgb_lzw.tif");
    write_pattern_cog(&rgb_path, &area, &rgb, opts(Compression::Lzw, PixelFormat::Rgb8 { nodata: 0 }, BigTiffMode::Never, u64::MAX, true), false);
    assert_cog_pyramid_matches(&rgb_path, &expected_dims, &rgb, PixelFormat::Rgb8 { nodata: 0 }, false, true, "rgb");

    let gray: Vec<u8> = (0..(w * h)).map(|i| if i % 11 == 0 { 0 } else { ((i * 19 + 5) % 255 + 1) as u8 }).collect();
    let gray_path = tmp.path().join("gray_none.tif");
    write_pattern_cog(&gray_path, &area, &gray, opts(Compression::None, PixelFormat::Gray8 { nodata: 0 }, BigTiffMode::Never, u64::MAX, false), false);
    assert_cog_pyramid_matches(&gray_path, &expected_dims, &gray, PixelFormat::Gray8 { nodata: 0 }, false, false, "gray");

    let f32_bytes = f32_to_le_bytes(&make_f32_pattern(w, h));
    let f32_path = tmp.path().join("f32_bigtiff.tif");
    let (is_big, _) = write_pattern_cog(&f32_path, &area, &f32_bytes, opts(Compression::Deflate, PixelFormat::Float32, BigTiffMode::Auto, 1024, true), false);
    assert!(is_big);
    assert_cog_pyramid_matches(&f32_path, &expected_dims, &f32_bytes, PixelFormat::Float32, true, true, "f32");

    // 3. Zstd compression (BigTIFF Always) + first-tile zrip decompression check.
    let zstd_path = tmp.path().join("rgba_zstd.tif");
    write_pattern_cog(&zstd_path, &area, &rgba, opts(Compression::Zstd, PixelFormat::Rgba8, BigTiffMode::Always, u64::MAX, true), false);
    assert_valid_cog_structure(&zstd_path, &expected_dims, true, true);
    let raw_zstd = std::fs::read(&zstd_path).unwrap();
    let zstd_ifds = parse_tiff_ifds(&raw_zstd, true, true);
    assert_eq!(read_ifd_u32(&zstd_ifds[0], 259), 50_000);
    let (offs, cnts) = (read_ifd_offsets_vec(&zstd_ifds[0], 324, true), read_ifd_offsets_vec(&zstd_ifds[0], 325, true));
    let mut tile0 = zrip::decompress(&raw_zstd[offs[0] as usize..(offs[0] + cnts[0]) as usize]).unwrap();
    undo_horizontal_predictor(&mut tile0, tw, th, 4);
    for r in 0..th {
        assert_eq!(&tile0[r * tw * 4..(r + 1) * tw * 4], &rgba[r * w * 4..r * w * 4 + tw * 4]);
    }

    // 4. Single-tile image (0 overviews).
    let small_area = AreaDefinition::from_proj4("4326", "EPSG:4326", 24, 20, [100.0, 10.0, 110.0, 20.0]).unwrap();
    let small_rgba = make_pattern_bytes(24, 20, 4);
    let small_path = tmp.path().join("single_tile_cog.tif");
    let (_, small_ovs) = write_pattern_cog(&small_path, &small_area, &small_rgba, opts(Compression::Deflate, PixelFormat::Rgba8, BigTiffMode::Never, u64::MAX, true), false);
    assert!(small_ovs.is_empty());
    assert_valid_cog_structure(&small_path, &[(24, 20)], false, true);
    assert_eq!(decode_u8_tiff(&small_path), small_rgba);
}

#[test]
fn test_cog_sparse_tiles_cascade_through_overviews() {
    let tmp = TempDir::new().unwrap();
    let (w, h, tw, th) = (128usize, 128usize, 32usize, 32usize);
    let expected_ovs = compute_overview_dimensions(w, h, tw, th);
    assert_eq!(expected_ovs, vec![(64, 64), (32, 32)]);
    let mut expected_dims = vec![(w, h)];
    expected_dims.extend_from_slice(&expected_ovs);
    let area = AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();

    // Left half all-zero, right half patterned -> L0 left 8 tiles and L1 left 2 tiles are sparse.
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in (w / 2)..w {
            let off = (y * w + x) * 4;
            rgba[off..off + 4].copy_from_slice(&[((x * 7) % 256) as u8, ((y * 3) % 256) as u8, 120, 255]);
        }
    }

    let path = tmp.path().join("sparse_cog.tif");
    let opts = CogOptions {
        tile_width: tw,
        tile_height: th,
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        bigtiff: BigTiffMode::Never,
        bigtiff_threshold_bytes: u64::MAX,
        write_gdal_ghost_header: true,
    };
    write_pattern_cog(&path, &area, &rgba, opts, false);
    assert_cog_pyramid_matches(&path, &expected_dims, &rgba, PixelFormat::Rgba8, false, true, "sparse_cog");

    let raw = std::fs::read(&path).unwrap();
    let ifds = parse_tiff_ifds(&raw, false, true);

    // L0: 4x4 grid, columns 0..2 are sparse.
    let l0_offs = read_ifd_offsets_vec(&ifds[0], 324, false);
    let l0_cnts = read_ifd_offsets_vec(&ifds[0], 325, false);
    for ty in 0..4 {
        for tx in 0..4 {
            let idx = ty * 4 + tx;
            if tx < 2 {
                assert_eq!((l0_offs[idx], l0_cnts[idx]), (0, 0), "L0 ({tx},{ty}) should be sparse");
            } else {
                assert!(l0_offs[idx] > 0 && l0_cnts[idx] > 0, "L0 ({tx},{ty}) should be non-sparse");
            }
        }
    }

    // L1: 2x2 grid, column 0 cascaded to sparse.
    let l1_offs = read_ifd_offsets_vec(&ifds[1], 324, false);
    let l1_cnts = read_ifd_offsets_vec(&ifds[1], 325, false);
    assert_eq!((l1_offs[0], l1_cnts[0]), (0, 0));
    assert_eq!((l1_offs[2], l1_cnts[2]), (0, 0));
    assert!(l1_offs[1] > 0 && l1_cnts[1] > 0);
    assert!(l1_offs[3] > 0 && l1_cnts[3] > 0);
}

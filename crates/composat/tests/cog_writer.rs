mod common;


use composat::writer::{
    compute_overview_dimensions, CogOptions,
};
use composat::{
    AreaDefinition, BigTiffMode, Compression, PixelFormat,
};
use tempfile::TempDir;
use tiff::decoder::DecodingResult;

use common::cog::{assert_valid_cog_structure, ref_downsample_2x2, write_pattern_cog};
use common::geotiff::{make_pattern_bytes};
use common::tiff::{decode_all_ifds, decode_u8_tiff, parse_tiff_ifds, read_ifd_offsets_vec, read_ifd_u32, undo_horizontal_predictor};
use common::util::{assert_f32_slice_eq_with_nan};

#[test]
fn test_cog_writer_overviews_layout_formats_and_compressions() {
    let tmp = TempDir::new().unwrap();
    let w = 131usize;
    let h = 97usize;
    let tw = 32usize;
    let th = 32usize;
    let expected_ovs = compute_overview_dimensions(w, h, tw, th);
    assert_eq!(expected_ovs, vec![(66, 49), (33, 25), (17, 13)]);
    let mut expected_dims = vec![(w, h)];
    expected_dims.extend_from_slice(&expected_ovs);

    let area =
        AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();

    // 1. RGBA8 with transparent limb adjacent to opaque colored pixel (alpha-weighted check).
    let mut rgba = make_pattern_bytes(w, h, 4);
    rgba[0..4].copy_from_slice(&[0, 0, 0, 0]);
    rgba[4..8].copy_from_slice(&[200, 100, 50, 255]);
    rgba[w * 4..w * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
    rgba[w * 4 + 4..w * 4 + 8].copy_from_slice(&[0, 0, 0, 0]);

    let rgba_path = tmp.path().join("rgba_deflate.tif");
    let (is_big, ovs) = write_pattern_cog(
        &rgba_path,
        &area,
        &rgba,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert!(!is_big);
    assert_eq!(ovs, expected_ovs);
    assert_valid_cog_structure(&rgba_path, &expected_dims, false, true);

    let decoded = decode_all_ifds(&rgba_path);
    assert_eq!(decoded.len(), expected_dims.len());
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur_data = rgba.clone();
    for (lvl, ((dw, dh), img)) in decoded.into_iter().enumerate() {
        assert_eq!((dw as usize, dh as usize), (cur_w, cur_h));
        match img {
            DecodingResult::U8(v) => {
                assert_eq!(v, cur_data, "RGBA8 mismatch at level {lvl}");
                if lvl == 1 {
                    // Single opaque [200,100,50,255] + 3 transparent pixels -> color preserved, alpha=64.
                    assert_eq!(&v[0..4], &[200, 100, 50, 64]);
                }
            }
            other => panic!("expected U8, got {other:?}"),
        }
        if lvl + 1 < expected_dims.len() {
            let (nw, nh, nd) = ref_downsample_2x2(&cur_data, cur_w, cur_h, PixelFormat::Rgba8);
            cur_w = nw;
            cur_h = nh;
            cur_data = nd;
        }
    }

    // Out-of-order tile writes produce identical valid COG pixels.
    let rev_path = tmp.path().join("rgba_reversed.tif");
    write_pattern_cog(
        &rev_path,
        &area,
        &rgba,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        true,
    );
    assert_valid_cog_structure(&rev_path, &expected_dims, false, true);
    let rev_decoded = decode_all_ifds(&rev_path);
    for (lvl, ((_, _), img)) in rev_decoded.into_iter().enumerate() {
        let orig = decode_all_ifds(&rgba_path).into_iter().nth(lvl).unwrap().1;
        match (img, orig) {
            (DecodingResult::U8(a), DecodingResult::U8(b)) => assert_eq!(a, b),
            _ => panic!("unexpected format"),
        }
    }

    // 2. RGB8 (nodata=0) with LZW, Gray8 (nodata=0) with None, Float32 (NaN-skipping) with Deflate & BigTIFF.
    let mut rgb = make_pattern_bytes(w, h, 3);
    rgb[0..3].copy_from_slice(&[0, 0, 0]);
    let rgb_path = tmp.path().join("rgb_lzw.tif");
    write_pattern_cog(
        &rgb_path,
        &area,
        &rgb,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Lzw,
            format: PixelFormat::Rgb8 { nodata: 0 },
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert_valid_cog_structure(&rgb_path, &expected_dims, false, true);
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur_rgb = rgb;
    for (lvl, (_, img)) in decode_all_ifds(&rgb_path).into_iter().enumerate() {
        match img {
            DecodingResult::U8(v) => assert_eq!(v, cur_rgb, "RGB8 mismatch at level {lvl}"),
            other => panic!("expected U8, got {other:?}"),
        }
        if lvl + 1 < expected_dims.len() {
            let (nw, nh, nd) =
                ref_downsample_2x2(&cur_rgb, cur_w, cur_h, PixelFormat::Rgb8 { nodata: 0 });
            cur_w = nw;
            cur_h = nh;
            cur_rgb = nd;
        }
    }

    let gray: Vec<u8> = (0..(w * h))
        .map(|i| if i % 11 == 0 { 0 } else { ((i * 19 + 5) % 255 + 1) as u8 })
        .collect();
    let gray_path = tmp.path().join("gray_none.tif");
    write_pattern_cog(
        &gray_path,
        &area,
        &gray,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::None,
            format: PixelFormat::Gray8 { nodata: 0 },
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: false,
        },
        false,
    );
    assert_valid_cog_structure(&gray_path, &expected_dims, false, false);
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur_gray = gray;
    for (lvl, (_, img)) in decode_all_ifds(&gray_path).into_iter().enumerate() {
        match img {
            DecodingResult::U8(v) => assert_eq!(v, cur_gray, "Gray8 mismatch at level {lvl}"),
            other => panic!("expected U8, got {other:?}"),
        }
        if lvl + 1 < expected_dims.len() {
            let (nw, nh, nd) =
                ref_downsample_2x2(&cur_gray, cur_w, cur_h, PixelFormat::Gray8 { nodata: 0 });
            cur_w = nw;
            cur_h = nh;
            cur_gray = nd;
        }
    }

    // Float32 with BigTIFF Auto switch.
    let f32_vals: Vec<f32> = (0..(w * h))
        .map(|i| {
            if i % 7 == 0 {
                f32::NAN
            } else {
                200.0 + ((i * 29) % 1000) as f32 * 0.1
            }
        })
        .collect();
    let mut f32_bytes = Vec::with_capacity(f32_vals.len() * 4);
    for &v in &f32_vals {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let f32_path = tmp.path().join("f32_bigtiff.tif");
    let (is_big, _) = write_pattern_cog(
        &f32_path,
        &area,
        &f32_bytes,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Deflate,
            format: PixelFormat::Float32,
            bigtiff: BigTiffMode::Auto,
            bigtiff_threshold_bytes: 1024,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert!(is_big);
    assert_valid_cog_structure(&f32_path, &expected_dims, true, true);
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur_f32_bytes = f32_bytes;
    for (lvl, (_, img)) in decode_all_ifds(&f32_path).into_iter().enumerate() {
        let expected_f32: Vec<f32> = cur_f32_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        match img {
            DecodingResult::F32(actual) => {
                assert_f32_slice_eq_with_nan(&actual, &expected_f32, &format!("cog_f32_lvl_{lvl}"));
            }
            other => panic!("expected F32, got {other:?}"),
        }
        if lvl + 1 < expected_dims.len() {
            let (nw, nh, nd) =
                ref_downsample_2x2(&cur_f32_bytes, cur_w, cur_h, PixelFormat::Float32);
            cur_w = nw;
            cur_h = nh;
            cur_f32_bytes = nd;
        }
    }

    // 3. Zstd compression structure + first-tile decompression check.
    let zstd_path = tmp.path().join("rgba_zstd.tif");
    write_pattern_cog(
        &zstd_path,
        &area,
        &rgba,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Zstd,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Always,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert_valid_cog_structure(&zstd_path, &expected_dims, true, true);
    let raw_zstd = std::fs::read(&zstd_path).unwrap();
    let zstd_ifds = parse_tiff_ifds(&raw_zstd, true, true);
    assert_eq!(read_ifd_u32(&zstd_ifds[0], 259), 50_000);
    let zstd_offs = read_ifd_offsets_vec(&zstd_ifds[0], 324, true);
    let zstd_cnts = read_ifd_offsets_vec(&zstd_ifds[0], 325, true);
    let comp_tile0 = &raw_zstd[zstd_offs[0] as usize..(zstd_offs[0] + zstd_cnts[0]) as usize];
    let mut tile0 = mzstd::Decompressor::default().decompress(comp_tile0).unwrap();
    undo_horizontal_predictor(&mut tile0, tw, th, 4);
    for r in 0..th {
        let s0 = r * w * 4;
        let d0 = r * tw * 4;
        assert_eq!(&tile0[d0..d0 + tw * 4], &rgba[s0..s0 + tw * 4]);
    }

    // 4. Single-tile image (0 overviews).
    let small_area =
        AreaDefinition::from_proj4("4326", "EPSG:4326", 24, 20, [100.0, 10.0, 110.0, 20.0])
            .unwrap();
    let small_rgba = make_pattern_bytes(24, 20, 4);
    let small_path = tmp.path().join("single_tile_cog.tif");
    let (_, small_ovs) = write_pattern_cog(
        &small_path,
        &small_area,
        &small_rgba,
        CogOptions {
            tile_width: 32,
            tile_height: 32,
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert!(small_ovs.is_empty());
    assert_valid_cog_structure(&small_path, &[(24, 20)], false, true);
    assert_eq!(decode_u8_tiff(&small_path), small_rgba);
}

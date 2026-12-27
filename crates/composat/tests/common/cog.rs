//! Cloud Optimized GeoTIFF (COG) structural assertions and reference downsampling helpers.

use std::path::Path;

use composat::writer::{
    CogOptions, CogWriter, ImageWriter, TAG_GEO_KEY_DIRECTORY, TAG_GDAL_NODATA, TAG_MODEL_PIXEL_SCALE,
    TAG_MODEL_TIEPOINT,
};
use composat::{AreaDefinition, PixelFormat};

use super::tiff::{parse_tiff_ifds, read_ifd_offsets_vec, read_ifd_u32};

pub fn assert_valid_cog_structure(
    path: &Path,
    expected_dims: &[(usize, usize)],
    expect_bigtiff: bool,
    expect_ghost: bool,
) {
    let bytes = std::fs::read(path).unwrap();
    let ifds = parse_tiff_ifds(&bytes, expect_bigtiff, expect_ghost);
    assert_eq!(ifds.len(), expected_dims.len(), "IFD count mismatch");

    let mut max_meta_end = 0u64;
    let mut min_tile_start = u64::MAX;
    let mut prev_ifd_start = 0u64;
    let mut level_ranges: Vec<(u64, u64)> = Vec::new();

    for (i, (ifd, &(ew, eh))) in ifds.iter().zip(expected_dims.iter()).enumerate() {
        assert!(ifd.ifd_start > prev_ifd_start, "IFD offsets must increase");
        prev_ifd_start = ifd.ifd_start;
        max_meta_end = max_meta_end.max(ifd.ifd_end);
        for &(_, end) in &ifd.out_of_line_ranges {
            max_meta_end = max_meta_end.max(end);
        }

        assert_eq!(read_ifd_u32(ifd, 256) as usize, ew);
        assert_eq!(read_ifd_u32(ifd, 257) as usize, eh);
        assert!(ifd.entries.contains_key(&322));
        assert!(ifd.entries.contains_key(&323));
        assert!(!ifd.entries.contains_key(&273));
        assert!(!ifd.entries.contains_key(&279));

        if i == 0 {
            assert!(!ifd.entries.contains_key(&254));
            assert!(ifd.entries.contains_key(&TAG_MODEL_PIXEL_SCALE));
            assert!(ifd.entries.contains_key(&TAG_MODEL_TIEPOINT));
            assert!(ifd.entries.contains_key(&TAG_GEO_KEY_DIRECTORY));
        } else {
            assert_eq!(read_ifd_u32(ifd, 254), 1, "overview IFD must set NewSubfileType=1");
            assert!(!ifd.entries.contains_key(&TAG_MODEL_PIXEL_SCALE));
            assert!(!ifd.entries.contains_key(&TAG_MODEL_TIEPOINT));
            assert!(!ifd.entries.contains_key(&TAG_GEO_KEY_DIRECTORY));
            assert!(!ifd.entries.contains_key(&TAG_GDAL_NODATA));
        }

        let offsets = read_ifd_offsets_vec(ifd, 324, expect_bigtiff);
        let counts = read_ifd_offsets_vec(ifd, 325, expect_bigtiff);
        assert_eq!(offsets.len(), counts.len());
        assert!(!offsets.is_empty());

        let mut prev_end = 0u64;
        for (&off, &cnt) in offsets.iter().zip(counts.iter()) {
            assert!(off >= prev_end, "tiles in IFD {i} overlap or out of order");
            assert!(off + cnt <= bytes.len() as u64);
            prev_end = off + cnt;
            min_tile_start = min_tile_start.min(off);
        }
        level_ranges.push((offsets[0], prev_end));
    }

    assert!(
        max_meta_end <= min_tile_start,
        "metadata end ({max_meta_end}) must precede smallest tile offset ({min_tile_start})"
    );

    // Coarsest overview (last IFD) -> ... -> IFD 1 -> main image (IFD 0).
    let mut prev_lvl_end = 0u64;
    for i in (0..level_ranges.len()).rev() {
        let (start, end) = level_ranges[i];
        assert!(
            start >= prev_lvl_end,
            "IFD {i} tile start {start} must be >= previous coarser level end {prev_lvl_end}"
        );
        prev_lvl_end = end;
    }
}

pub fn ref_downsample_2x2(src: &[u8], w: usize, h: usize, format: PixelFormat) -> (usize, usize, Vec<u8>) {
    let dw = w.div_ceil(2);
    let dh = h.div_ceil(2);
    let bpp = format.bytes_per_pixel();
    let mut dst = vec![0u8; dw * dh * bpp];
    for dy in 0..dh {
        let y0 = dy * 2;
        let y1 = (y0 + 1).min(h - 1);
        for dx in 0..dw {
            let x0 = dx * 2;
            let x1 = (x0 + 1).min(w - 1);
            match format {
                PixelFormat::Rgba8 => {
                    let (mut sr, mut sg, mut sb, mut sa, mut n) = (0u32, 0u32, 0u32, 0u32, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let off = (sy * w + sx) * 4;
                            let a = src[off + 3] as u32;
                            sr += src[off] as u32 * a;
                            sg += src[off + 1] as u32 * a;
                            sb += src[off + 2] as u32 * a;
                            sa += a;
                            n += 1;
                        }
                    }
                    let d = (dy * dw + dx) * 4;
                    if sa > 0 {
                        dst[d] = ((sr + sa / 2) / sa) as u8;
                        dst[d + 1] = ((sg + sa / 2) / sa) as u8;
                        dst[d + 2] = ((sb + sa / 2) / sa) as u8;
                        dst[d + 3] = ((sa + n / 2) / n) as u8;
                    }
                }
                PixelFormat::Rgb8 { nodata } => {
                    let (mut sr, mut sg, mut sb, mut v) = (0u32, 0u32, 0u32, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let off = (sy * w + sx) * 3;
                            let (r, g, b) = (src[off], src[off + 1], src[off + 2]);
                            if r == nodata && g == nodata && b == nodata {
                                continue;
                            }
                            sr += r as u32;
                            sg += g as u32;
                            sb += b as u32;
                            v += 1;
                        }
                    }
                    let d = (dy * dw + dx) * 3;
                    if v == 0 {
                        dst[d..d + 3].copy_from_slice(&[nodata, nodata, nodata]);
                    } else {
                        dst[d] = ((sr + v / 2) / v) as u8;
                        dst[d + 1] = ((sg + v / 2) / v) as u8;
                        dst[d + 2] = ((sb + v / 2) / v) as u8;
                    }
                }
                PixelFormat::Gray8 { nodata } => {
                    let (mut s, mut v) = (0u32, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let px = src[sy * w + sx];
                            if px == nodata {
                                continue;
                            }
                            s += px as u32;
                            v += 1;
                        }
                    }
                    dst[dy * dw + dx] = if v == 0 { nodata } else { ((s + v / 2) / v) as u8 };
                }
                PixelFormat::Float32 => {
                    let (mut s, mut v) = (0.0f64, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let off = (sy * w + sx) * 4;
                            let val = f32::from_le_bytes([
                                src[off],
                                src[off + 1],
                                src[off + 2],
                                src[off + 3],
                            ]);
                            if val.is_finite() {
                                s += val as f64;
                                v += 1;
                            }
                        }
                    }
                    let out_v = if v == 0 { f32::NAN } else { (s / v as f64) as f32 };
                    let d = (dy * dw + dx) * 4;
                    dst[d..d + 4].copy_from_slice(&out_v.to_le_bytes());
                }
            }
        }
    }
    (dw, dh, dst)
}

pub fn write_pattern_cog(
    path: &Path,
    area: &AreaDefinition,
    data: &[u8],
    options: CogOptions,
    reverse_order: bool,
) -> (bool, Vec<(usize, usize)>) {
    let mut writer = CogWriter::create(path, area, options).unwrap();
    let is_big = writer.is_bigtiff();
    let ovs = writer.overview_dimensions().to_vec();
    let bpp = options.format.bytes_per_pixel();
    let w = area.width();
    let h = area.height();
    let tw = options.tile_width;
    let th = options.tile_height;

    let mut tiles = Vec::new();
    let mut ty = 0;
    let mut y = 0;
    while y < h {
        let bh = (h - y).min(th);
        let mut tx = 0;
        let mut x = 0;
        while x < w {
            let bw = (w - x).min(tw);
            tiles.push((tx, ty, x, y, bw, bh));
            x += bw;
            tx += 1;
        }
        y += bh;
        ty += 1;
    }
    if reverse_order {
        tiles.reverse();
    }
    for (tx, ty, x, y, bw, bh) in tiles {
        let mut tile = vec![0u8; bw * bh * bpp];
        for r in 0..bh {
            let s0 = ((y + r) * w + x) * bpp;
            let d0 = r * bw * bpp;
            tile[d0..d0 + bw * bpp].copy_from_slice(&data[s0..s0 + bw * bpp]);
        }
        writer.write_tile(tx, ty, bw, bh, &tile).unwrap();
    }
    writer.finish_owned().unwrap();
    (is_big, ovs)
}

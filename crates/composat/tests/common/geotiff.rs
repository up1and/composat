//! Synthetic GeoTIFF pattern builders shared across writer/COG tests.

use std::path::Path;

use composat::writer::{GeoTiffOptions, GeoTiffWriter, ImageWriter};
use composat::{AreaDefinition, TiffLayout};

pub fn make_pattern_bytes(w: usize, h: usize, spp: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * spp];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * spp;
            out[off] = ((x * 7 + y * 3) % 256) as u8;
            out[off + 1] = ((x * 5 + y * 11) % 256) as u8;
            out[off + 2] = ((x * 13 + y * 2) % 256) as u8;
            if spp == 4 {
                out[off + 3] = if (x + y) % 9 == 0 { 0 } else { 255 };
            }
        }
    }
    out
}

pub fn write_pattern_geotiff(
    path: &Path,
    area: &AreaDefinition,
    data: &[u8],
    options: GeoTiffOptions,
) -> bool {
    let mut writer = GeoTiffWriter::create(path, area, options).unwrap();
    let is_big = writer.is_bigtiff();
    let bpp = options.format.bytes_per_pixel();
    let w = area.width();
    let h = area.height();

    match options.layout {
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => {
            let mut ty = 0;
            let mut y = 0;
            while y < h {
                let bh = (h - y).min(tile_height);
                let mut tx = 0;
                let mut x = 0;
                while x < w {
                    let bw = (w - x).min(tile_width);
                    let mut tile = vec![0u8; bw * bh * bpp];
                    for r in 0..bh {
                        let s0 = ((y + r) * w + x) * bpp;
                        let d0 = r * bw * bpp;
                        tile[d0..d0 + bw * bpp].copy_from_slice(&data[s0..s0 + bw * bpp]);
                    }
                    writer.write_tile(tx, ty, bw, bh, &tile).unwrap();
                    x += bw;
                    tx += 1;
                }
                y += bh;
                ty += 1;
            }
        }
        TiffLayout::Stripped { rows_per_strip } => {
            let mut ty = 0;
            let mut y = 0;
            while y < h {
                let bh = (h - y).min(rows_per_strip);
                let s0 = y * w * bpp;
                let len = bh * w * bpp;
                writer.write_tile(0, ty, w, bh, &data[s0..s0 + len]).unwrap();
                y += bh;
                ty += 1;
            }
        }
    }
    writer.finish_owned().unwrap();
    is_big
}

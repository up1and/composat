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
            if spp >= 3 {
                out[off + 1] = ((x * 5 + y * 11) % 256) as u8;
                out[off + 2] = ((x * 13 + y * 2) % 256) as u8;
            }
            if spp >= 4 {
                out[off + 3] = if (x + y) % 9 == 0 { 0 } else { 255 };
            }
        }
    }
    out
}

pub fn write_blocks<W: ImageWriter>(
    writer: &mut W,
    w: usize,
    h: usize,
    bpp: usize,
    layout: TiffLayout,
    data: &[u8],
    reverse: bool,
) {
    let (tw, th) = match layout {
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => (tile_width, tile_height),
        TiffLayout::Stripped { rows_per_strip } => (w, rows_per_strip),
    };
    let mut blocks = Vec::new();
    let (mut ty, mut y) = (0, 0);
    while y < h {
        let bh = (h - y).min(th);
        let (mut tx, mut x) = (0, 0);
        while x < w {
            let bw = (w - x).min(tw);
            blocks.push((tx, ty, x, y, bw, bh));
            x += bw;
            tx += 1;
        }
        y += bh;
        ty += 1;
    }
    if reverse {
        blocks.reverse();
    }
    for (tx, ty, x, y, bw, bh) in blocks {
        let mut tile = vec![0u8; bw * bh * bpp];
        for r in 0..bh {
            let s0 = ((y + r) * w + x) * bpp;
            let d0 = r * bw * bpp;
            tile[d0..d0 + bw * bpp].copy_from_slice(&data[s0..s0 + bw * bpp]);
        }
        writer.write_tile(tx, ty, bw, bh, &tile).unwrap();
    }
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
    write_blocks(&mut writer, area.width(), area.height(), bpp, options.layout, data, false);
    writer.finish_owned().unwrap();
    is_big
}

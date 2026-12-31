//! TIFF/GeoTIFF/COG pattern builders, sparse-aware decode helpers, and IFD assertions.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use composat::writer::{
    CogOptions, CogWriter, GeoTiffOptions, GeoTiffWriter, ImageWriter, TAG_GDAL_NODATA,
    TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};
use composat::{AreaDefinition, PixelFormat, TiffLayout};
use tiff::decoder::{ChunkType, Decoder, DecodingResult};
use tiff::tags::Tag;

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
        TiffLayout::Tiled { tile_width, tile_height } => (tile_width, tile_height),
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
    write_blocks(
        &mut writer,
        area.width(),
        area.height(),
        options.format.bytes_per_pixel(),
        options.layout,
        data,
        false,
    );
    writer.finish_owned().unwrap();
    is_big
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
    let layout = TiffLayout::Tiled { tile_width: options.tile_width, tile_height: options.tile_height };
    write_blocks(&mut writer, area.width(), area.height(), options.format.bytes_per_pixel(), layout, data, reverse_order);
    writer.finish_owned().unwrap();
    (is_big, ovs)
}

fn expand_sparse_tiles<T: Copy + Default>(
    dec: &mut Decoder<File>,
    offsets: &[u64],
    counts: &[u64],
    unpack: impl Fn(DecodingResult) -> Vec<T>,
) -> Vec<T> {
    let (w, h) = dec.dimensions().unwrap();
    let (w, h) = (w as usize, h as usize);
    let (tw, th) = dec.chunk_dimensions();
    let (tw, th) = (tw as usize, th as usize);
    let tiles_x = w.div_ceil(tw);
    let spp = dec.get_tag_u32(Tag::SamplesPerPixel).unwrap() as usize;
    let mut out = vec![T::default(); w * h * spp];
    for (idx, (&off, &cnt)) in offsets.iter().zip(counts).enumerate() {
        if off == 0 && cnt == 0 {
            continue;
        }
        let (cw, ch) = dec.chunk_data_dimensions(idx as u32);
        let tile = unpack(dec.read_chunk(idx as u32).unwrap());
        let (x0, y0, row_elems) = ((idx % tiles_x) * tw, (idx / tiles_x) * th, cw as usize * spp);
        for r in 0..ch as usize {
            let s0 = r * row_elems;
            let d0 = ((y0 + r) * w + x0) * spp;
            out[d0..d0 + row_elems].copy_from_slice(&tile[s0..s0 + row_elems]);
        }
    }
    out
}

/// Decode the current IFD, expanding GDAL `SPARSE_OK` `(offset=0, byte_count=0)` tiles to zeros.
pub fn read_image_sparse_aware(dec: &mut Decoder<File>) -> DecodingResult {
    if dec.get_chunk_type() == ChunkType::Tile {
        let offsets = dec.get_tag_u64_vec(Tag::TileOffsets).unwrap();
        let counts = dec.get_tag_u64_vec(Tag::TileByteCounts).unwrap();
        if offsets.iter().zip(&counts).any(|(&o, &c)| o == 0 && c == 0) {
            let is_f32 = dec
                .find_tag_unsigned_vec::<u32>(Tag::SampleFormat)
                .unwrap()
                .is_some_and(|v| v.first() == Some(&3));
            return if is_f32 {
                DecodingResult::F32(expand_sparse_tiles(dec, &offsets, &counts, |r| match r {
                    DecodingResult::F32(v) => v,
                    other => panic!("expected F32 sparse tile chunk, got {other:?}"),
                }))
            } else {
                DecodingResult::U8(expand_sparse_tiles(dec, &offsets, &counts, |r| match r {
                    DecodingResult::U8(v) => v,
                    other => panic!("expected U8 sparse tile chunk, got {other:?}"),
                }))
            };
        }
    }
    dec.read_image().unwrap()
}

pub fn decode_u8_tiff(path: &Path) -> Vec<u8> {
    let mut dec = Decoder::new(File::open(path).unwrap()).unwrap();
    match read_image_sparse_aware(&mut dec) {
        DecodingResult::U8(v) => v,
        other => panic!("expected U8 image, got {other:?}"),
    }
}

pub fn decode_all_ifds(path: &Path) -> Vec<((u32, u32), DecodingResult)> {
    let mut dec = Decoder::new(File::open(path).unwrap()).unwrap();
    let mut out = Vec::new();
    loop {
        out.push((dec.dimensions().unwrap(), read_image_sparse_aware(&mut dec)));
        if !dec.more_images() {
            break;
        }
        dec.next_image().unwrap();
    }
    out
}

pub fn undo_horizontal_predictor(buf: &mut [u8], width: usize, height: usize, spp: usize) {
    let stride = width * spp;
    for row in 0..height {
        let off = row * stride;
        for i in spp..stride {
            buf[off + i] = buf[off + i].wrapping_add(buf[off + i - spp]);
        }
    }
}

pub fn undo_fp_predictor_f32(buf: &mut [u8], width: usize, height: usize) -> Vec<f32> {
    let row_stride = width * 4;
    let mut out = Vec::with_capacity(width * height);
    for row in 0..height {
        let r = &mut buf[row * row_stride..(row + 1) * row_stride];
        for i in 1..row_stride {
            r[i] = r[i].wrapping_add(r[i - 1]);
        }
        for x in 0..width {
            out.push(f32::from_bits(u32::from_be_bytes([r[x], r[width + x], r[2 * width + x], r[3 * width + x]])));
        }
    }
    out
}

pub fn read_u16_le(bytes: &[u8], off: usize) -> u16 { u16::from_le_bytes([bytes[off], bytes[off + 1]]) }
pub fn read_u32_le(bytes: &[u8], off: usize) -> u32 { u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) }
pub fn read_u64_le(bytes: &[u8], off: usize) -> u64 { u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) }

fn tiff_type_size(field_type: u16) -> u64 {
    match field_type {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => panic!("unexpected TIFF field type {field_type}"),
    }
}

pub struct ParsedIfd {
    pub ifd_start: u64,
    pub ifd_end: u64,
    pub entries: BTreeMap<u16, (u16, u64, Vec<u8>)>,
    pub out_of_line_ranges: Vec<(u64, u64)>,
}

pub fn parse_tiff_ifds(bytes: &[u8], expect_bigtiff: bool, expect_ghost: bool) -> Vec<ParsedIfd> {
    assert_eq!(&bytes[0..2], b"II");
    let magic = read_u16_le(bytes, 2);
    let (header_len, first_ifd) = if expect_bigtiff {
        assert_eq!((magic, read_u16_le(bytes, 4), read_u16_le(bytes, 6)), (43, 8, 0));
        (16u64, read_u64_le(bytes, 8))
    } else {
        assert_eq!(magic, 42);
        (8u64, read_u32_le(bytes, 4) as u64)
    };
    let ghost_len = if expect_ghost {
        let p = header_len as usize;
        let prefix = std::str::from_utf8(&bytes[p..p + 43]).expect("ghost header prefix utf8");
        assert!(prefix.starts_with("GDAL_STRUCTURAL_METADATA_SIZE=") && prefix.ends_with(" bytes\n"));
        let body_len: usize = prefix[30..36].parse().expect("ghost body len");
        let body = std::str::from_utf8(&bytes[p + 43..p + 43 + body_len]).expect("ghost header body utf8");
        for needle in ["LAYOUT=IFDS_BEFORE_DATA\n", "BLOCK_ORDER=ROW_MAJOR\n", "KNOWN_INCOMPATIBLE_EDITION=NO\n"] {
            assert!(body.contains(needle), "missing {needle}");
        }
        assert!(!body.contains("BLOCK_LEADER") && !body.contains("BLOCK_TRAILER"));
        (43 + body_len) as u64
    } else {
        0
    };
    assert_eq!(first_ifd, header_len + ghost_len, "first IFD should immediately follow header (+ ghost)");

    let inline_limit = if expect_bigtiff { 8u64 } else { 4u64 };
    let (mut out, mut cur) = (Vec::new(), first_ifd);
    while cur != 0 {
        let mut off = cur as usize;
        let entry_count = if expect_bigtiff {
            let n = read_u64_le(bytes, off); off += 8; n
        } else {
            let n = read_u16_le(bytes, off) as u64; off += 2; n
        };
        let (mut entries, mut out_of_line_ranges, mut prev_tag) = (BTreeMap::new(), Vec::new(), None);
        for _ in 0..entry_count {
            let (tag, field_type) = (read_u16_le(bytes, off), read_u16_le(bytes, off + 2));
            if let Some(pt) = prev_tag { assert!(tag > pt, "IFD tags not strictly ascending: {pt} then {tag}"); }
            prev_tag = Some(tag);
            let (count, val_off) = if expect_bigtiff { (read_u64_le(bytes, off + 4), off + 12) } else { (read_u32_le(bytes, off + 4) as u64, off + 8) };
            let byte_len = count * tiff_type_size(field_type);
            let data = if byte_len <= inline_limit {
                bytes[val_off..val_off + byte_len as usize].to_vec()
            } else {
                let d_off = if expect_bigtiff { read_u64_le(bytes, val_off) } else { read_u32_le(bytes, val_off) as u64 };
                out_of_line_ranges.push((d_off, d_off + byte_len));
                bytes[d_off as usize..(d_off + byte_len) as usize].to_vec()
            };
            entries.insert(tag, (field_type, count, data));
            off += if expect_bigtiff { 20 } else { 12 };
        }
        let next_ifd = if expect_bigtiff {
            let n = read_u64_le(bytes, off); off += 8; n
        } else {
            let n = read_u32_le(bytes, off) as u64; off += 4; n
        };
        out.push(ParsedIfd { ifd_start: cur, ifd_end: off as u64, entries, out_of_line_ranges });
        cur = next_ifd;
    }
    out
}

pub fn read_ifd_u32(ifd: &ParsedIfd, tag: u16) -> u32 {
    let (ft, count, data) = ifd.entries.get(&tag).expect("missing tag");
    assert_eq!(*count, 1);
    match *ft {
        3 => read_u16_le(data, 0) as u32,
        4 => read_u32_le(data, 0),
        _ => panic!("unexpected field type {ft} for tag {tag}"),
    }
}

pub fn read_ifd_offsets_vec(ifd: &ParsedIfd, tag: u16, bigtiff: bool) -> Vec<u64> {
    let (ft, count, data) = ifd.entries.get(&tag).expect("missing tag");
    if bigtiff {
        assert_eq!(*ft, 16);
        (0..*count as usize).map(|i| read_u64_le(data, i * 8)).collect()
    } else {
        assert_eq!(*ft, 4);
        (0..*count as usize).map(|i| read_u32_le(data, i * 4) as u64).collect()
    }
}

pub fn assert_valid_cog_structure(path: &Path, expected_dims: &[(usize, usize)], expect_bigtiff: bool, expect_ghost: bool) {
    let bytes = std::fs::read(path).unwrap();
    let ifds = parse_tiff_ifds(&bytes, expect_bigtiff, expect_ghost);
    assert_eq!(ifds.len(), expected_dims.len(), "IFD count mismatch");
    let (mut max_meta_end, mut min_tile_start, mut prev_ifd_start) = (0u64, u64::MAX, 0u64);
    let mut level_ranges: Vec<Option<(u64, u64)>> = Vec::new();
    for (i, (ifd, &(ew, eh))) in ifds.iter().zip(expected_dims.iter()).enumerate() {
        assert!(ifd.ifd_start > prev_ifd_start, "IFD offsets must increase");
        prev_ifd_start = ifd.ifd_start;
        max_meta_end = max_meta_end.max(ifd.ifd_end);
        for &(_, end) in &ifd.out_of_line_ranges { max_meta_end = max_meta_end.max(end); }
        assert_eq!((read_ifd_u32(ifd, 256) as usize, read_ifd_u32(ifd, 257) as usize), (ew, eh));
        assert!(ifd.entries.contains_key(&322) && ifd.entries.contains_key(&323));
        assert!(!ifd.entries.contains_key(&273) && !ifd.entries.contains_key(&279));
        if i == 0 {
            assert!(!ifd.entries.contains_key(&254));
            for tag in [TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT, TAG_GEO_KEY_DIRECTORY] {
                assert!(ifd.entries.contains_key(&tag));
            }
        } else {
            assert_eq!(read_ifd_u32(ifd, 254), 1, "overview IFD must set NewSubfileType=1");
            for tag in [TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT, TAG_GEO_KEY_DIRECTORY, TAG_GDAL_NODATA] {
                assert!(!ifd.entries.contains_key(&tag));
            }
        }
        let offsets = read_ifd_offsets_vec(ifd, 324, expect_bigtiff);
        let counts = read_ifd_offsets_vec(ifd, 325, expect_bigtiff);
        assert_eq!(offsets.len(), counts.len());
        assert!(!offsets.is_empty());
        let (mut prev_end, mut first_non_sparse) = (0u64, None);
        for (&off, &cnt) in offsets.iter().zip(counts.iter()) {
            if off == 0 && cnt == 0 { continue; }
            assert!(cnt > 0 && off >= prev_end && off + cnt <= bytes.len() as u64);
            first_non_sparse.get_or_insert(off);
            prev_end = off + cnt;
            min_tile_start = min_tile_start.min(off);
        }
        level_ranges.push(first_non_sparse.map(|s| (s, prev_end)));
    }
    if min_tile_start != u64::MAX {
        assert!(max_meta_end <= min_tile_start, "metadata end ({max_meta_end}) must precede tile start ({min_tile_start})");
    }
    let mut prev_lvl_end = 0u64;
    for (i, range) in level_ranges.into_iter().enumerate().rev() {
        let Some((start, end)) = range else { continue };
        assert!(start >= prev_lvl_end, "IFD {i} tile start {start} < coarser level end {prev_lvl_end}");
        prev_lvl_end = end;
    }
}

pub fn ref_downsample_2x2(src: &[u8], w: usize, h: usize, format: PixelFormat) -> (usize, usize, Vec<u8>) {
    let (dw, dh, bpp) = (w.div_ceil(2), h.div_ceil(2), format.bytes_per_pixel());
    let mut dst = vec![0u8; dw * dh * bpp];
    for dy in 0..dh {
        let (y0, y1) = (dy * 2, (dy * 2 + 1).min(h - 1));
        for dx in 0..dw {
            let (x0, x1) = (dx * 2, (dx * 2 + 1).min(w - 1));
            let d = (dy * dw + dx) * bpp;
            match format {
                PixelFormat::Rgba8 => {
                    let (mut sr, mut sg, mut sb, mut sa, mut n) = (0u32, 0u32, 0u32, 0u32, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let o = (sy * w + sx) * 4;
                            let a = src[o + 3] as u32;
                            sr += src[o] as u32 * a; sg += src[o + 1] as u32 * a; sb += src[o + 2] as u32 * a;
                            sa += a; n += 1;
                        }
                    }
                    if sa > 0 {
                        dst[d..d + 4].copy_from_slice(&[((sr + sa / 2) / sa) as u8, ((sg + sa / 2) / sa) as u8, ((sb + sa / 2) / sa) as u8, ((sa + n / 2) / n) as u8]);
                    }
                }
                PixelFormat::Rgb8 { nodata } => {
                    let (mut sr, mut sg, mut sb, mut v) = (0u32, 0u32, 0u32, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let o = (sy * w + sx) * 3;
                            if src[o] == nodata && src[o + 1] == nodata && src[o + 2] == nodata { continue; }
                            sr += src[o] as u32; sg += src[o + 1] as u32; sb += src[o + 2] as u32; v += 1;
                        }
                    }
                    let px = if v == 0 { [nodata; 3] } else { [((sr + v / 2) / v) as u8, ((sg + v / 2) / v) as u8, ((sb + v / 2) / v) as u8] };
                    dst[d..d + 3].copy_from_slice(&px);
                }
                PixelFormat::Gray8 { nodata } => {
                    let (mut s, mut v) = (0u32, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let px = src[sy * w + sx];
                            if px != nodata { s += px as u32; v += 1; }
                        }
                    }
                    dst[d] = if v == 0 { nodata } else { ((s + v / 2) / v) as u8 };
                }
                PixelFormat::Float32 => {
                    let (mut s, mut v) = (0.0f64, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let o = (sy * w + sx) * 4;
                            let val = f32::from_le_bytes(src[o..o + 4].try_into().unwrap());
                            if val.is_finite() { s += val as f64; v += 1; }
                        }
                    }
                    dst[d..d + 4].copy_from_slice(&(if v == 0 { f32::NAN } else { (s / v as f64) as f32 }).to_le_bytes());
                }
            }
        }
    }
    (dw, dh, dst)
}

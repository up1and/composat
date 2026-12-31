//! TIFF/GeoTIFF decode helpers and raw IFD parsing/assertion utilities.

use std::fs::File;
use std::path::Path;

use tiff::decoder::{ChunkType, Decoder, DecodingResult};
use tiff::tags::Tag;

/// Decode the current IFD, expanding GDAL `SPARSE_OK` `(offset=0, byte_count=0)`
/// tiles to zeros because `tiff 0.9.1` does not handle sparse tiles natively.
pub fn read_image_sparse_aware(dec: &mut Decoder<File>) -> DecodingResult {
    if dec.get_chunk_type() == ChunkType::Tile {
        let offsets = dec.get_tag_u64_vec(Tag::TileOffsets).unwrap();
        let counts = dec.get_tag_u64_vec(Tag::TileByteCounts).unwrap();
        if offsets.iter().zip(&counts).any(|(&o, &c)| o == 0 && c == 0) {
            let (w, h) = dec.dimensions().unwrap();
            let (w, h) = (w as usize, h as usize);
            let (tw, th) = dec.chunk_dimensions();
            let (tw, th) = (tw as usize, th as usize);
            let tiles_x = w.div_ceil(tw);
            let spp = dec.get_tag_u32(Tag::SamplesPerPixel).unwrap() as usize;
            let is_f32 = dec
                .find_tag_unsigned_vec::<u32>(Tag::SampleFormat)
                .unwrap()
                .is_some_and(|v| v.first() == Some(&3));
            if is_f32 {
                let mut out = vec![0.0f32; w * h * spp];
                for (idx, (&off, &cnt)) in offsets.iter().zip(&counts).enumerate() {
                    if off == 0 && cnt == 0 {
                        continue;
                    }
                    let (cw, ch) = dec.chunk_data_dimensions(idx as u32);
                    let (cw, ch) = (cw as usize, ch as usize);
                    let DecodingResult::F32(tile) = dec.read_chunk(idx as u32).unwrap() else {
                        panic!("expected F32 sparse tile chunk");
                    };
                    let x0 = (idx % tiles_x) * tw;
                    let y0 = (idx / tiles_x) * th;
                    let row_elems = cw * spp;
                    for r in 0..ch {
                        let s0 = r * row_elems;
                        let d0 = ((y0 + r) * w + x0) * spp;
                        out[d0..d0 + row_elems].copy_from_slice(&tile[s0..s0 + row_elems]);
                    }
                }
                return DecodingResult::F32(out);
            } else {
                let mut out = vec![0u8; w * h * spp];
                for (idx, (&off, &cnt)) in offsets.iter().zip(&counts).enumerate() {
                    if off == 0 && cnt == 0 {
                        continue;
                    }
                    let (cw, ch) = dec.chunk_data_dimensions(idx as u32);
                    let (cw, ch) = (cw as usize, ch as usize);
                    let DecodingResult::U8(tile) = dec.read_chunk(idx as u32).unwrap() else {
                        panic!("expected U8 sparse tile chunk");
                    };
                    let x0 = (idx % tiles_x) * tw;
                    let y0 = (idx / tiles_x) * th;
                    let row_bytes = cw * spp;
                    for r in 0..ch {
                        let s0 = r * row_bytes;
                        let d0 = ((y0 + r) * w + x0) * spp;
                        out[d0..d0 + row_bytes].copy_from_slice(&tile[s0..s0 + row_bytes]);
                    }
                }
                return DecodingResult::U8(out);
            }
        }
    }
    dec.read_image().unwrap()
}

pub fn decode_u8_tiff(path: &Path) -> Vec<u8> {
    let f = File::open(path).unwrap();
    let mut dec = Decoder::new(f).unwrap();
    match read_image_sparse_aware(&mut dec) {
        DecodingResult::U8(v) => v,
        other => panic!("expected U8 image, got {other:?}"),
    }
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
        let off = row * row_stride;
        let r = &mut buf[off..off + row_stride];
        for i in 1..row_stride {
            r[i] = r[i].wrapping_add(r[i - 1]);
        }
        for x in 0..width {
            let bits = u32::from_be_bytes([r[x], r[width + x], r[2 * width + x], r[3 * width + x]]);
            out.push(f32::from_bits(bits));
        }
    }
    out
}

pub fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

pub fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

pub fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

pub fn tiff_type_size(field_type: u16) -> u64 {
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
    pub entries: std::collections::BTreeMap<u16, (u16, u64, Vec<u8>)>,
    pub out_of_line_ranges: Vec<(u64, u64)>,
}

pub fn parse_tiff_ifds(bytes: &[u8], expect_bigtiff: bool, expect_ghost: bool) -> Vec<ParsedIfd> {
    assert_eq!(&bytes[0..2], b"II");
    let magic = read_u16_le(bytes, 2);
    let (header_len, first_ifd) = if expect_bigtiff {
        assert_eq!(magic, 43);
        assert_eq!(read_u16_le(bytes, 4), 8);
        assert_eq!(read_u16_le(bytes, 6), 0);
        (16u64, read_u64_le(bytes, 8))
    } else {
        assert_eq!(magic, 42);
        (8u64, read_u32_le(bytes, 4) as u64)
    };

    let ghost_len = if expect_ghost {
        let prefix_len = 43usize;
        let prefix = std::str::from_utf8(&bytes[header_len as usize..header_len as usize + prefix_len])
            .expect("ghost header prefix utf8");
        assert!(prefix.starts_with("GDAL_STRUCTURAL_METADATA_SIZE="));
        assert!(prefix.ends_with(" bytes\n"));
        let body_len: usize = prefix[30..36].parse().expect("ghost body len");
        let body = std::str::from_utf8(
            &bytes[header_len as usize + prefix_len..header_len as usize + prefix_len + body_len],
        )
        .expect("ghost header body utf8");
        assert!(body.contains("LAYOUT=IFDS_BEFORE_DATA\n"));
        assert!(body.contains("BLOCK_ORDER=ROW_MAJOR\n"));
        assert!(body.contains("KNOWN_INCOMPATIBLE_EDITION=NO\n"));
        assert!(!body.contains("BLOCK_LEADER"));
        assert!(!body.contains("BLOCK_TRAILER"));
        (prefix_len + body_len) as u64
    } else {
        0u64
    };
    assert_eq!(
        first_ifd,
        header_len + ghost_len,
        "first IFD should immediately follow header (+ ghost)"
    );

    let inline_limit = if expect_bigtiff { 8u64 } else { 4u64 };
    let mut out = Vec::new();
    let mut cur = first_ifd;
    while cur != 0 {
        let mut off = cur as usize;
        let entry_count = if expect_bigtiff {
            let n = read_u64_le(bytes, off);
            off += 8;
            n
        } else {
            let n = read_u16_le(bytes, off) as u64;
            off += 2;
            n
        };
        let mut entries = std::collections::BTreeMap::new();
        let mut out_of_line_ranges = Vec::new();
        let mut prev_tag = None;
        for _ in 0..entry_count {
            let tag = read_u16_le(bytes, off);
            let field_type = read_u16_le(bytes, off + 2);
            if let Some(pt) = prev_tag {
                assert!(tag > pt, "IFD tags not strictly ascending: {pt} then {tag}");
            }
            prev_tag = Some(tag);
            let (count, val_field_off) = if expect_bigtiff {
                (read_u64_le(bytes, off + 4), off + 12)
            } else {
                (read_u32_le(bytes, off + 4) as u64, off + 8)
            };
            let byte_len = count * tiff_type_size(field_type);
            let data = if byte_len <= inline_limit {
                bytes[val_field_off..val_field_off + byte_len as usize].to_vec()
            } else {
                let data_off = if expect_bigtiff {
                    read_u64_le(bytes, val_field_off)
                } else {
                    read_u32_le(bytes, val_field_off) as u64
                };
                out_of_line_ranges.push((data_off, data_off + byte_len));
                bytes[data_off as usize..(data_off + byte_len) as usize].to_vec()
            };
            entries.insert(tag, (field_type, count, data));
            off += if expect_bigtiff { 20 } else { 12 };
        }
        let next_ifd = if expect_bigtiff {
            let n = read_u64_le(bytes, off);
            off += 8;
            n
        } else {
            let n = read_u32_le(bytes, off) as u64;
            off += 4;
            n
        };
        out.push(ParsedIfd {
            ifd_start: cur,
            ifd_end: off as u64,
            entries,
            out_of_line_ranges,
        });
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
        (0..*count as usize)
            .map(|i| read_u64_le(data, i * 8))
            .collect()
    } else {
        assert_eq!(*ft, 4);
        (0..*count as usize)
            .map(|i| read_u32_le(data, i * 4) as u64)
            .collect()
    }
}

pub fn decode_all_ifds(path: &Path) -> Vec<((u32, u32), DecodingResult)> {
    let f = File::open(path).unwrap();
    let mut dec = Decoder::new(f).unwrap();
    let mut out = Vec::new();
    loop {
        let dims = dec.dimensions().unwrap();
        let img = read_image_sparse_aware(&mut dec);
        out.push((dims, img));
        if !dec.more_images() {
            break;
        }
        dec.next_image().unwrap();
    }
    out
}

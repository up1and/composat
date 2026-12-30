use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use bzip2::write::BzEncoder;
use bzip2::Compression;
use composat::band::ByteOrder;
use composat::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::reader::hsd::{read_hsd_header_from_path, Calibrator, HsdDataset};
use composat::reader::mjd_to_utc_string;
use composat::store::BandStore;
use composat::{
    segments_for_bbox, BandKey, BandStoreMode, CalibMode, ComposatError, SatelliteDataset,
    SensorKind,
};
use tempfile::TempDir;

struct SyntheticSegment {
    band_number: u16,
    byte_order: ByteOrder,
    num_cols: u16,
    num_lines: u16,
    total_segments: u8,
    segment_seq_no: u8,
    first_line_no: u16,
    extra_header_bytes: usize,
    pixels: Vec<u16>,
    // VNIR or IR calibration parameters
    central_wavelength_um: f64,
    gain: f64,
    offset: f64,
    rad_to_albedo: f64,
    cali_gain: f64,
    cali_offset: f64,
    coeff_update_time_mjd: f64,
    c0: f64,
    c1: f64,
    c2: f64,
}

fn push_u16(buf: &mut Vec<u8>, bo: ByteOrder, v: u16) {
    match bo {
        ByteOrder::LittleEndian => buf.extend_from_slice(&v.to_le_bytes()),
        ByteOrder::BigEndian => buf.extend_from_slice(&v.to_be_bytes()),
    }
}

fn push_u32(buf: &mut Vec<u8>, bo: ByteOrder, v: u32) {
    match bo {
        ByteOrder::LittleEndian => buf.extend_from_slice(&v.to_le_bytes()),
        ByteOrder::BigEndian => buf.extend_from_slice(&v.to_be_bytes()),
    }
}

fn push_f32(buf: &mut Vec<u8>, bo: ByteOrder, v: f32) {
    match bo {
        ByteOrder::LittleEndian => buf.extend_from_slice(&v.to_le_bytes()),
        ByteOrder::BigEndian => buf.extend_from_slice(&v.to_be_bytes()),
    }
}

fn push_f64(buf: &mut Vec<u8>, bo: ByteOrder, v: f64) {
    match bo {
        ByteOrder::LittleEndian => buf.extend_from_slice(&v.to_le_bytes()),
        ByteOrder::BigEndian => buf.extend_from_slice(&v.to_be_bytes()),
    }
}

fn push_ascii_fixed(buf: &mut Vec<u8>, s: &str, len: usize) {
    let mut fixed = vec![b' '; len];
    let bytes = s.as_bytes();
    let n = bytes.len().min(len);
    fixed[..n].copy_from_slice(&bytes[..n]);
    buf.extend_from_slice(&fixed);
}

fn build_synthetic_hsd(spec: &SyntheticSegment) -> Vec<u8> {
    assert_eq!(
        spec.pixels.len(),
        (spec.num_cols as usize) * (spec.num_lines as usize)
    );
    let bo = spec.byte_order;
    let base_header_len =
        BLOCK1_LEN + BLOCK2_LEN + BLOCK3_LEN + BLOCK4_LEN + BLOCK5_LEN + BLOCK6_LEN + BLOCK7_LEN;
    let total_header_len = (base_header_len + spec.extra_header_bytes) as u32;
    let total_data_len = (spec.pixels.len() * 2) as u32;

    let mut out = Vec::with_capacity(total_header_len as usize + total_data_len as usize);

    // Block #1 (282 bytes)
    let b1_start = out.len();
    out.push(1);
    push_u16(&mut out, bo, BLOCK1_LEN as u16);
    push_u16(&mut out, bo, 11);
    out.push(match bo {
        ByteOrder::LittleEndian => 0,
        ByteOrder::BigEndian => 1,
    });
    push_ascii_fixed(&mut out, "Himawari-9", 16);
    push_ascii_fixed(&mut out, "MSC", 16);
    push_ascii_fixed(&mut out, "FLDK", 4);
    push_ascii_fixed(&mut out, "  ", 2);
    push_u16(&mut out, bo, 220);
    push_f64(&mut out, bo, 61399.0972222222); // ~2026-12-25T02:20:00Z
    push_f64(&mut out, bo, 61399.1041666667);
    push_f64(&mut out, bo, 61399.105);
    push_u32(&mut out, bo, total_header_len);
    push_u32(&mut out, bo, total_data_len);
    out.extend_from_slice(&[0, 0, 0, 0]);
    push_ascii_fixed(&mut out, "1.3", 32);
    push_ascii_fixed(&mut out, "SYNTHETIC.DAT", 128);
    out.extend_from_slice(&[0u8; 40]);
    assert_eq!(out.len() - b1_start, BLOCK1_LEN);

    // Block #2 (50 bytes)
    let b2_start = out.len();
    out.push(2);
    push_u16(&mut out, bo, BLOCK2_LEN as u16);
    push_u16(&mut out, bo, 16);
    push_u16(&mut out, bo, spec.num_cols);
    push_u16(&mut out, bo, spec.num_lines);
    out.push(0);
    out.extend_from_slice(&[0u8; 40]);
    assert_eq!(out.len() - b2_start, BLOCK2_LEN);

    // Block #3 (127 bytes)
    let b3_start = out.len();
    out.push(3);
    push_u16(&mut out, bo, BLOCK3_LEN as u16);
    push_f64(&mut out, bo, 140.7);
    push_u32(&mut out, bo, 20_466_275);
    push_u32(&mut out, bo, 20_466_275);
    push_f32(&mut out, bo, 2750.5);
    push_f32(&mut out, bo, 2750.5);
    push_f64(&mut out, bo, 42164.0);
    push_f64(&mut out, bo, 6378.137);
    push_f64(&mut out, bo, 6356.7523);
    push_f64(&mut out, bo, 0.00669438444);
    push_f64(&mut out, bo, 0.993305616);
    push_f64(&mut out, bo, 1.006739501);
    push_f64(&mut out, bo, 1737122264.0);
    push_u16(&mut out, bo, 1);
    push_u16(&mut out, bo, 4);
    out.extend_from_slice(&[0u8; 40]);
    assert_eq!(out.len() - b3_start, BLOCK3_LEN);

    // Block #4 (139 bytes)
    let b4_start = out.len();
    out.push(4);
    push_u16(&mut out, bo, BLOCK4_LEN as u16);
    push_f64(&mut out, bo, 61399.100);
    push_f64(&mut out, bo, 140.7);
    push_f64(&mut out, bo, 0.01);
    push_f64(&mut out, bo, 42164.0);
    push_f64(&mut out, bo, 140.7);
    push_f64(&mut out, bo, 0.0);
    for _ in 0..6 {
        push_f64(&mut out, bo, 0.0);
    }
    out.extend_from_slice(&[0u8; 40]);
    assert_eq!(out.len() - b4_start, BLOCK4_LEN);

    // Block #5 (147 bytes)
    let b5_start = out.len();
    out.push(5);
    push_u16(&mut out, bo, BLOCK5_LEN as u16);
    push_u16(&mut out, bo, spec.band_number);
    push_f64(&mut out, bo, spec.central_wavelength_um);
    push_u16(&mut out, bo, 11);
    push_u16(&mut out, bo, 65535);
    push_u16(&mut out, bo, 65534);
    push_f64(&mut out, bo, spec.gain);
    push_f64(&mut out, bo, spec.offset);
    if spec.band_number <= 6 {
        push_f64(&mut out, bo, spec.rad_to_albedo);
        push_f64(&mut out, bo, spec.coeff_update_time_mjd);
        push_f64(&mut out, bo, spec.cali_gain);
        push_f64(&mut out, bo, spec.cali_offset);
        out.extend_from_slice(&[0u8; 80]);
    } else {
        push_f64(&mut out, bo, spec.c0);
        push_f64(&mut out, bo, spec.c1);
        push_f64(&mut out, bo, spec.c2);
        push_f64(&mut out, bo, 0.0);
        push_f64(&mut out, bo, 1.0);
        push_f64(&mut out, bo, 0.0);
        push_f64(&mut out, bo, 299_792_458.0);
        push_f64(&mut out, bo, 6.626_069_57e-34);
        push_f64(&mut out, bo, 1.380_648_8e-23);
        out.extend_from_slice(&[0u8; 40]);
    }
    assert_eq!(out.len() - b5_start, BLOCK5_LEN);

    // Block #6 (259 bytes)
    let b6_start = out.len();
    out.push(6);
    push_u16(&mut out, bo, BLOCK6_LEN as u16);
    out.extend_from_slice(&vec![0u8; BLOCK6_LEN - 3]);
    assert_eq!(out.len() - b6_start, BLOCK6_LEN);

    // Block #7 (47 bytes)
    let b7_start = out.len();
    out.push(7);
    push_u16(&mut out, bo, BLOCK7_LEN as u16);
    out.push(spec.total_segments);
    out.push(spec.segment_seq_no);
    push_u16(&mut out, bo, spec.first_line_no);
    out.extend_from_slice(&[0u8; 40]);
    assert_eq!(out.len() - b7_start, BLOCK7_LEN);

    // Variable-length Blocks #8..#11 filler
    out.extend_from_slice(&vec![0xAAu8; spec.extra_header_bytes]);
    assert_eq!(out.len(), total_header_len as usize);

    // Block #12: image counts
    for &px in &spec.pixels {
        push_u16(&mut out, bo, px);
    }
    assert_eq!(
        out.len(),
        (total_header_len + total_data_len) as usize
    );
    out
}

fn write_hsd(path: &Path, raw: &[u8], compress_bz2: bool) {
    let file = File::create(path).unwrap();
    if compress_bz2 {
        let mut enc = BzEncoder::new(file, Compression::fast());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap();
    } else {
        let mut f = file;
        f.write_all(raw).unwrap();
    }
}

#[test]
fn test_mjd_to_utc_string() {
    assert_eq!(mjd_to_utc_string(40587.0), "1970-01-01T00:00:00Z");
    assert_eq!(mjd_to_utc_string(61399.0 + 8400.0 / 86400.0), "2026-12-25T02:20:00Z");
}

#[test]
fn test_header_roundtrip_le_and_be_with_extra_blocks() {
    let dir = TempDir::new().unwrap();
    for (idx, bo) in [ByteOrder::LittleEndian, ByteOrder::BigEndian]
        .into_iter()
        .enumerate()
    {
        let pixels = vec![100u16, 200, 65534, 65535, 300, 400];
        let raw = build_synthetic_hsd(&SyntheticSegment {
            band_number: 1,
            byte_order: bo,
            num_cols: 3,
            num_lines: 2,
            total_segments: 1,
            segment_seq_no: 1,
            first_line_no: 1,
            extra_header_bytes: 517, // odd variable-length blocks #8..#11
            pixels,
            central_wavelength_um: 0.47,
            gain: 0.1,
            offset: -1.0,
            rad_to_albedo: 0.002,
            cali_gain: 0.105,
            cali_offset: -1.2,
            coeff_update_time_mjd: 61000.0,
            c0: 0.0,
            c1: 1.0,
            c2: 0.0,
        });
        let path = dir.path().join(format!("B01_{idx}.DAT.bz2"));
        write_hsd(&path, &raw, true);

        let hdr = read_hsd_header_from_path(&path).unwrap();
        assert_eq!(hdr.basic.byte_order, bo);
        assert_eq!(hdr.basic.satellite_name, "Himawari-9");
        assert_eq!(hdr.basic.observation_area, "FLDK");
        assert_eq!(hdr.data.num_cols, 3);
        assert_eq!(hdr.data.num_lines, 2);
        assert_eq!(hdr.band_key(), Some(BandKey::new("B01")));
        assert!((hdr.proj.sub_lon - 140.7).abs() < 1e-9);
        assert_eq!(hdr.data_offset(), 282 + 50 + 127 + 139 + 147 + 259 + 47 + 517);
    }
}

#[test]
fn test_calibration_lut_exact_parity_vnir_and_ir() {
    let dir = TempDir::new().unwrap();

    // VNIR B01
    let vnir_raw = build_synthetic_hsd(&SyntheticSegment {
        band_number: 1,
        byte_order: ByteOrder::LittleEndian,
        num_cols: 4,
        num_lines: 1,
        total_segments: 1,
        segment_seq_no: 1,
        first_line_no: 1,
        extra_header_bytes: 0,
        pixels: vec![0, 500, 65534, 65535],
        central_wavelength_um: 0.47,
        gain: 0.15,
        offset: -3.0,
        rad_to_albedo: 0.0016,
        cali_gain: 0.16,
        cali_offset: -3.2,
        coeff_update_time_mjd: 61000.0,
        c0: 0.0,
        c1: 1.0,
        c2: 0.0,
    });
    let vnir_path = dir.path().join("B01.DAT");
    write_hsd(&vnir_path, &vnir_raw, false);
    let vnir_hdr = read_hsd_header_from_path(&vnir_path).unwrap();
    let vnir_cal = Calibrator::from_header(&vnir_hdr, CalibMode::Nominal).unwrap();
    let vnir_lut = vnir_cal.build_lut();

    for c in 0u32..=65535 {
        let a = vnir_cal.calibrate_pixel_exact(c as u16);
        let b = vnir_lut.calibrate_pixel(c as u16);
        assert_eq!(a.to_bits(), b.to_bits(), "VNIR mismatch at count {c}");
    }
    assert!(vnir_lut.calibrate_pixel(65534).is_nan());
    assert!(vnir_lut.calibrate_pixel(65535).is_nan());
    let expected_500 = ((0.15 * 500.0 - 3.0) * 0.0016 * 100.0) as f32;
    assert!((vnir_lut.calibrate_pixel(500) - expected_500).abs() < 1e-5);

    // Update mode uses cali_gain / cali_offset
    let vnir_upd = Calibrator::from_header(&vnir_hdr, CalibMode::Update).unwrap();
    let expected_upd = ((0.16 * 500.0 - 3.2) * 0.0016 * 100.0) as f32;
    assert!((vnir_upd.calibrate_pixel_exact(500) - expected_upd).abs() < 1e-5);

    // IR B13 (10.4 um)
    let ir_raw = build_synthetic_hsd(&SyntheticSegment {
        band_number: 13,
        byte_order: ByteOrder::LittleEndian,
        num_cols: 4,
        num_lines: 1,
        total_segments: 1,
        segment_seq_no: 1,
        first_line_no: 1,
        extra_header_bytes: 0,
        pixels: vec![0, 2000, 65534, 65535],
        central_wavelength_um: 10.41,
        gain: -0.005,
        offset: 18.0,
        rad_to_albedo: 0.0,
        cali_gain: 0.0,
        cali_offset: 0.0,
        coeff_update_time_mjd: 0.0,
        c0: -0.1,
        c1: 1.0005,
        c2: 0.0,
    });
    let ir_path = dir.path().join("B13.DAT");
    write_hsd(&ir_path, &ir_raw, false);
    let ir_hdr = read_hsd_header_from_path(&ir_path).unwrap();
    let ir_cal = Calibrator::from_header(&ir_hdr, CalibMode::Nominal).unwrap();
    let ir_lut = ir_cal.build_lut();

    for c in 0u32..=65535 {
        let a = ir_cal.calibrate_pixel_exact(c as u16);
        let b = ir_lut.calibrate_pixel(c as u16);
        assert_eq!(a.to_bits(), b.to_bits(), "IR mismatch at count {c}");
    }
    let tb_2000 = ir_lut.calibrate_pixel(2000);
    assert!(tb_2000 > 240.0 && tb_2000 < 320.0, "unexpected TB: {tb_2000}");
    assert!(ir_lut.calibrate_pixel(65534).is_nan());
    assert!(ir_lut.calibrate_pixel(65535).is_nan());
    // Count 5000 gives rad = -7.0 <= 0 -> NaN
    assert!(ir_lut.calibrate_pixel(5000).is_nan());
}

#[test]
fn test_multisegment_modes_parity_and_single_decompression() {
    let dir = TempDir::new().unwrap();
    let width = 16usize;
    let lines_per_seg = 5usize;
    let total_segs = 3u8;
    let total_height = lines_per_seg * (total_segs as usize);

    let mut expected = Vec::with_capacity(width * total_height);
    for seg in 1..=total_segs {
        let first_line = ((seg as usize - 1) * lines_per_seg + 1) as u16;
        let mut seg_pixels = Vec::with_capacity(width * lines_per_seg);
        for ly in 0..lines_per_seg {
            let gy = (first_line as usize - 1) + ly;
            for x in 0..width {
                let val = ((gy * 100 + x) % 65000) as u16;
                seg_pixels.push(val);
                expected.push(val);
            }
        }
        let raw = build_synthetic_hsd(&SyntheticSegment {
            band_number: 13,
            byte_order: if seg % 2 == 0 {
                ByteOrder::BigEndian
            } else {
                ByteOrder::LittleEndian
            },
            num_cols: width as u16,
            num_lines: lines_per_seg as u16,
            total_segments: total_segs,
            segment_seq_no: seg,
            first_line_no: first_line,
            extra_header_bytes: 128,
            pixels: seg_pixels,
            central_wavelength_um: 10.4,
            gain: -0.005,
            offset: 18.0,
            rad_to_albedo: 0.0,
            cali_gain: 0.0,
            cali_offset: 0.0,
            coeff_update_time_mjd: 0.0,
            c0: 0.0,
            c1: 1.0,
            c2: 0.0,
        });
        let p = dir.path().join(format!("B13_S{:02}03.DAT.bz2", seg));
        write_hsd(&p, &raw, true);
    }

    // Ignore non-HSD files like manifest.json
    std::fs::write(dir.path().join("manifest.json"), "{}").unwrap();

    let ds = Arc::new(HsdDataset::from_dir(dir.path()).unwrap());
    let b13 = BandKey::new("B13");
    let segs = ds.band(&b13).unwrap();
    assert!(segs.is_complete());
    assert_eq!(segs.width(), width);
    assert_eq!(segs.height(), total_height);

    let ds_dyn: Arc<dyn SatelliteDataset> = Arc::clone(&ds) as Arc<dyn SatelliteDataset>;

    // 1. NativeStreaming strip_rows across segment boundaries (strip=4 doesn't divide 5)
    let stream_store = BandStore::new(Arc::clone(&ds_dyn), BandStoreMode::NativeStreaming);
    let mut streamed = Vec::with_capacity(expected.len());
    let mut stream = stream_store.stream_rows(&b13, 4).unwrap();
    while let Some(strip) = stream.next_strip().unwrap() {
        streamed.extend_from_slice(strip.counts);
    }
    assert_eq!(streamed, expected);

    // Random read must fail in NativeStreaming mode
    let mut dummy = vec![0u16; width * 2];
    assert!(matches!(
        stream_store.read_row_range(&b13, 0, 2, &mut dummy),
        Err(ComposatError::Store(_))
    ));

    // 2. SpillBacked: repeated reads must decompress each segment strictly once
    let spill_store = BandStore::new(
        Arc::clone(&ds_dyn),
        BandStoreMode::SpillBacked {
            cache_dir: None,
            lru_budget_bytes: 1024,
        },
    );
    let mut full = vec![0u16; expected.len()];
    spill_store
        .read_row_range(&b13, 0, total_height, &mut full)
        .unwrap();
    assert_eq!(full, expected);
    assert_eq!(spill_store.stats().segments_decompressed, 3);

    // Read arbitrary cross-segment rectangle twice
    let mut rect = vec![0u16; 7 * 8];
    spill_store.read_rect(&b13, 5, 3, 7, 8, &mut rect).unwrap();
    spill_store.read_rect(&b13, 5, 3, 7, 8, &mut rect).unwrap();
    assert_eq!(spill_store.stats().segments_decompressed, 3);
    for ry in 0..8 {
        for rx in 0..7 {
            assert_eq!(rect[ry * 7 + rx], expected[(3 + ry) * width + (5 + rx)]);
        }
    }

    // 3. MemoryBounded with tight limit forces overflow spill for later segments
    let mem_store = BandStore::new(
        ds,
        BandStoreMode::MemoryBounded {
            max_memory_bytes: width * lines_per_seg * 2 * 2, // fits exactly 2 of 3 segments
            spill_dir: None,
        },
    );
    let mut mem_full = vec![0u16; expected.len()];
    mem_store
        .read_row_range(&b13, 0, total_height, &mut mem_full)
        .unwrap();
    assert_eq!(mem_full, expected);
    let st = mem_store.stats();
    assert_eq!(st.segments_decompressed, 3);
    assert!(st.bytes_in_memory > 0 && st.bytes_spilled > 0);
}

#[test]
fn test_incomplete_segments_detected() {
    let dir = TempDir::new().unwrap();
    let raw = build_synthetic_hsd(&SyntheticSegment {
        band_number: 3,
        byte_order: ByteOrder::LittleEndian,
        num_cols: 4,
        num_lines: 2,
        total_segments: 2,
        segment_seq_no: 1,
        first_line_no: 1,
        extra_header_bytes: 0,
        pixels: vec![0; 8],
        central_wavelength_um: 0.64,
        gain: 0.1,
        offset: 0.0,
        rad_to_albedo: 0.002,
        cali_gain: 0.1,
        cali_offset: 0.0,
        coeff_update_time_mjd: 0.0,
        c0: 0.0,
        c1: 1.0,
        c2: 0.0,
    });
    write_hsd(&dir.path().join("B03_S0102.DAT"), &raw, false);

    let ds = HsdDataset::from_paths(&[dir.path().join("B03_S0102.DAT")]).unwrap();
    let segs = ds.band(&BandKey::new("B03")).unwrap();
    assert!(!segs.is_complete());
    assert_eq!(segs.missing_segments(), &[2]);
}

#[test]
fn test_multimember_bzip2_stream() {
    let dir = TempDir::new().unwrap();
    let pixels: Vec<u16> = (0..60).collect();
    let raw = build_synthetic_hsd(&SyntheticSegment {
        band_number: 13,
        byte_order: ByteOrder::LittleEndian,
        num_cols: 10,
        num_lines: 6,
        total_segments: 1,
        segment_seq_no: 1,
        first_line_no: 1,
        extra_header_bytes: 0,
        pixels: pixels.clone(),
        central_wavelength_um: 10.4,
        gain: -0.005,
        offset: 18.0,
        rad_to_albedo: 0.0,
        cali_gain: 0.0,
        cali_offset: 0.0,
        coeff_update_time_mjd: 0.0,
        c0: 0.0,
        c1: 1.0,
        c2: 0.0,
    });

    // Compress in two concatenated bzip2 members (matching parallel pbzip2/lbzip2 HSD files).
    let split = raw.len() / 2;
    let mut part1 = Vec::new();
    {
        let mut enc = BzEncoder::new(&mut part1, Compression::fast());
        enc.write_all(&raw[..split]).unwrap();
        enc.finish().unwrap();
    }
    let mut part2 = Vec::new();
    {
        let mut enc = BzEncoder::new(&mut part2, Compression::fast());
        enc.write_all(&raw[split..]).unwrap();
        enc.finish().unwrap();
    }
    let path = dir.path().join("B13_MULTI.DAT.bz2");
    let mut f = File::create(&path).unwrap();
    f.write_all(&part1).unwrap();
    f.write_all(&part2).unwrap();
    drop(f);

    let ds: Arc<dyn SatelliteDataset> = Arc::new(HsdDataset::from_dir(dir.path()).unwrap());
    let b13 = BandKey::new("B13");
    let stream_store = BandStore::new(Arc::clone(&ds), BandStoreMode::NativeStreaming);
    let mut out = Vec::new();
    let mut stream = stream_store.stream_rows(&b13, 4).unwrap();
    while let Some(strip) = stream.next_strip().unwrap() {
        out.extend_from_slice(strip.counts);
    }
    assert_eq!(out, pixels);

    let spill_store = BandStore::new(
        ds,
        BandStoreMode::SpillBacked {
            cache_dir: None,
            lru_budget_bytes: 1024,
        },
    );
    let mut full = vec![0u16; pixels.len()];
    spill_store.read_row_range(&b13, 0, 6, &mut full).unwrap();
    assert_eq!(full, pixels);
}

#[test]
fn test_partial_segments_contiguous_and_noncontiguous_reads() {
    let dir = TempDir::new().unwrap();
    let width = 12usize;
    let lines_per_seg = 4usize;
    let total_segs = 4u8;
    let mut paths = Vec::new();
    let mut full_pixels = vec![0u16; width * lines_per_seg * (total_segs as usize)];

    for seg in 1..=total_segs {
        let first_line = ((seg as usize - 1) * lines_per_seg + 1) as u16;
        let mut seg_pixels = Vec::with_capacity(width * lines_per_seg);
        for ly in 0..lines_per_seg {
            let gy = (first_line as usize - 1) + ly;
            for x in 0..width {
                let val = (1000 + gy * 30 + x) as u16;
                seg_pixels.push(val);
                full_pixels[gy * width + x] = val;
            }
        }
        let raw = build_synthetic_hsd(&SyntheticSegment {
            band_number: 13,
            byte_order: ByteOrder::LittleEndian,
            num_cols: width as u16,
            num_lines: lines_per_seg as u16,
            total_segments: total_segs,
            segment_seq_no: seg,
            first_line_no: first_line,
            extra_header_bytes: 0,
            pixels: seg_pixels,
            central_wavelength_um: 10.4,
            gain: -0.005,
            offset: 18.0,
            rad_to_albedo: 0.0,
            cali_gain: 0.0,
            cali_offset: 0.0,
            coeff_update_time_mjd: 0.0,
            c0: 0.0,
            c1: 1.0,
            c2: 0.0,
        });
        let p = dir.path().join(format!("B13_S{:02}04.DAT", seg));
        write_hsd(&p, &raw, false);
        paths.push(p);
    }

    let full_ds = HsdDataset::from_paths(&paths).unwrap();
    let b13 = BandKey::new("B13");
    let full_area = full_ds.band(&b13).unwrap().area_definition().unwrap();

    // 1. Contiguous subset S02..S03 (rows 4..12)
    let contig_ds = HsdDataset::from_paths(&[paths[1].clone(), paths[2].clone()]).unwrap();
    let segs = contig_ds.band(&b13).unwrap();
    assert!(!segs.is_complete());
    assert!(segs.is_contiguous());
    assert_eq!(segs.first_line_0(), 4);
    assert_eq!(segs.height(), 8);
    assert_eq!(segs.missing_segments(), &[1, 4]);

    let sub_area = segs.area_definition().unwrap();
    let full_y_top = full_area.extent()[3] - 4.0 * full_area.pixel_size_y();
    let full_y_bot = full_area.extent()[3] - 12.0 * full_area.pixel_size_y();
    assert!((sub_area.extent()[3] - full_y_top).abs() < 1e-6);
    assert!((sub_area.extent()[1] - full_y_bot).abs() < 1e-6);

    // Partial contiguous subsets are supported by default for both SpillBacked and NativeStreaming.
    let contig_partial: Arc<dyn SatelliteDataset> = Arc::new(contig_ds);
    assert!(contig_partial.band_meta(&b13).is_ok());
    assert!(contig_partial.band_supports_streaming(&b13));

    let expected_s02_s03 = &full_pixels[4 * width..12 * width];
    let spill_store = BandStore::new(
        Arc::clone(&contig_partial),
        BandStoreMode::SpillBacked {
            cache_dir: None,
            lru_budget_bytes: 4096,
        },
    );
    let mut got_spill = vec![0u16; expected_s02_s03.len()];
    spill_store
        .read_row_range(&b13, 0, 8, &mut got_spill)
        .unwrap();
    assert_eq!(got_spill, expected_s02_s03);

    let stream_store = BandStore::new(contig_partial, BandStoreMode::NativeStreaming);
    let mut got_stream = Vec::new();
    let mut stream = stream_store.stream_rows(&b13, 3).unwrap();
    while let Some(strip) = stream.next_strip().unwrap() {
        got_stream.extend_from_slice(strip.counts);
    }
    assert_eq!(got_stream, expected_s02_s03);

    // 2. Non-contiguous subset S02 + S04 (rows 4..16 with gap at 8..12)
    let gap_ds = HsdDataset::from_paths(&[paths[1].clone(), paths[3].clone()]).unwrap();
    let gap_segs = gap_ds.band(&b13).unwrap();
    assert!(!gap_segs.is_complete());
    assert!(!gap_segs.is_contiguous());
    assert_eq!(gap_segs.first_line_0(), 4);
    assert_eq!(gap_segs.height(), 12);
    assert!(!gap_ds.band_supports_streaming(&b13));
    let fill = gap_segs.invalid_fill_count();

    let gap_dyn: Arc<dyn SatelliteDataset> = Arc::new(gap_ds);
    let gap_stream = BandStore::new(Arc::clone(&gap_dyn), BandStoreMode::NativeStreaming);
    assert!(matches!(
        gap_stream.stream_rows(&b13, 4),
        Err(ComposatError::Store(_))
    ));

    let gap_spill = BandStore::new(
        gap_dyn,
        BandStoreMode::SpillBacked {
            cache_dir: None,
            lru_budget_bytes: 4096,
        },
    );
    let mut full_gap = vec![0u16; width * 12];
    gap_spill.read_row_range(&b13, 0, 12, &mut full_gap).unwrap();
    assert_eq!(&full_gap[0..4 * width], &full_pixels[4 * width..8 * width]);
    assert!(full_gap[4 * width..8 * width].iter().all(|&v| v == fill));
    assert_eq!(
        &full_gap[8 * width..12 * width],
        &full_pixels[12 * width..16 * width]
    );

    // Cross-gap rectangle read must also preserve gap fill values at exact rows.
    let mut rect = vec![0u16; 5 * 8];
    gap_spill.read_rect(&b13, 2, 2, 5, 8, &mut rect).unwrap();
    for ry in 0..8 {
        let global_y = 4 + 2 + ry;
        for rx in 0..5 {
            let expected = if (8..12).contains(&global_y) {
                fill
            } else {
                full_pixels[global_y * width + (2 + rx)]
            };
            assert_eq!(rect[ry * 5 + rx], expected, "mismatch at ry={ry}, rx={rx}");
        }
    }
}

#[test]
fn test_segments_for_bbox() {
    assert_eq!(
        segments_for_bbox(SensorKind::Ahi, [75.0, 0.0, 160.0, 55.0]).unwrap(),
        vec![1, 2, 3, 4, 5]
    );
    assert_eq!(
        segments_for_bbox(SensorKind::Ahi, [75.0, -55.0, 160.0, 0.0]).unwrap(),
        vec![6, 7, 8, 9, 10]
    );
    assert_eq!(
        segments_for_bbox(SensorKind::Ahi, [139.0, 35.0, 140.5, 36.5]).unwrap(),
        vec![2]
    );
    assert_eq!(
        segments_for_bbox(SensorKind::Ahi, [120.0, -1.0, 140.0, 1.0]).unwrap(),
        vec![5, 6]
    );
    assert_eq!(
        segments_for_bbox(SensorKind::Ahi, [50.0, 0.0, 140.0, 85.0]).unwrap(),
        vec![1, 2, 3, 4, 5]
    );

    let antimeridian = segments_for_bbox(SensorKind::Ahi, [160.0, -10.0, 200.0, 10.0]).unwrap();
    assert!(!antimeridian.is_empty());
    assert!(antimeridian.contains(&5) && antimeridian.contains(&6));
    assert_eq!(
        segments_for_bbox(SensorKind::Ahi, [160.0, -10.0, -160.0, 10.0]).unwrap(),
        antimeridian
    );
    assert_eq!(
        segments_for_bbox(SensorKind::Ahi, [160.0, 0.0, 150.0, 55.0]).unwrap(),
        vec![1, 2, 3, 4, 5]
    );

    assert!(segments_for_bbox(SensorKind::Ahi, [0.0, 35.0, 30.0, 60.0])
        .unwrap()
        .is_empty());

    assert!(matches!(
        segments_for_bbox(SensorKind::Ahi, [f64::NAN, 0.0, 10.0, 10.0]),
        Err(ComposatError::InvalidArea(_))
    ));
    assert!(matches!(
        segments_for_bbox(SensorKind::Ahi, [10.0, 0.0, 10.0, 10.0]),
        Err(ComposatError::InvalidArea(_))
    ));
    assert!(matches!(
        segments_for_bbox(SensorKind::Ahi, [180.0, 0.0, -180.0, 10.0]),
        Err(ComposatError::InvalidArea(_))
    ));
    assert!(matches!(
        segments_for_bbox(SensorKind::Ahi, [200.0, 0.0, 170.0, 10.0]),
        Err(ComposatError::InvalidArea(_))
    ));
    assert!(matches!(
        segments_for_bbox(SensorKind::Ahi, [0.0, 20.0, 10.0, 10.0]),
        Err(ComposatError::InvalidArea(_))
    ));
    assert!(matches!(
        segments_for_bbox(SensorKind::Ahi, [0.0, -95.0, 10.0, 10.0]),
        Err(ComposatError::InvalidArea(_))
    ));
    assert!(matches!(
        segments_for_bbox(SensorKind::Ahi, [-190.0, 0.0, 10.0, 10.0]),
        Err(ComposatError::InvalidArea(_))
    ));
    assert!(matches!(
        segments_for_bbox(SensorKind::Ahi, [-100.0, 0.0, 300.0, 10.0]),
        Err(ComposatError::InvalidArea(_))
    ));

    assert!(matches!(
        segments_for_bbox(SensorKind::Abi, [75.0, 0.0, 160.0, 55.0]),
        Err(ComposatError::InvalidArea(_))
    ));
    assert!(matches!(
        segments_for_bbox(SensorKind::Fci, [-20.0, -20.0, 20.0, 20.0]),
        Err(ComposatError::InvalidArea(_))
    ));
    assert!(matches!(
        segments_for_bbox(SensorKind::Agri, [75.0, 0.0, 160.0, 55.0]),
        Err(ComposatError::InvalidArea(_))
    ));
}

#[test]
fn test_memory_bounded_failed_decompression_releases_budget() {
    let dir = TempDir::new().unwrap();
    let width = 16usize;
    let lines_per_seg = 4usize;
    let total_segs = 2u8;
    let seg_bytes = width * lines_per_seg * 2;

    let mut seg2_expected = Vec::with_capacity(width * lines_per_seg);
    for seg in 1..=total_segs {
        let first_line = ((seg as usize - 1) * lines_per_seg + 1) as u16;
        let seg_pixels: Vec<u16> = (0..width * lines_per_seg)
            .map(|i| (seg as u16) * 1000 + i as u16)
            .collect();
        if seg == 2 {
            seg2_expected.extend_from_slice(&seg_pixels);
        }
        let raw = build_synthetic_hsd(&SyntheticSegment {
            band_number: 13,
            byte_order: ByteOrder::LittleEndian,
            num_cols: width as u16,
            num_lines: lines_per_seg as u16,
            total_segments: total_segs,
            segment_seq_no: seg,
            first_line_no: first_line,
            extra_header_bytes: 0,
            pixels: seg_pixels,
            central_wavelength_um: 10.4,
            gain: -0.005,
            offset: 18.0,
            rad_to_albedo: 0.0,
            cali_gain: 0.0,
            cali_offset: 0.0,
            coeff_update_time_mjd: 0.0,
            c0: 0.0,
            c1: 1.0,
            c2: 0.0,
        });
        let p = dir.path().join(format!("B13_S{:02}02.DAT.bz2", seg));
        write_hsd(&p, &raw, true);
    }

    let ds = Arc::new(HsdDataset::from_dir(dir.path()).unwrap());
    let b13 = BandKey::new("B13");

    // Corrupt segment 1 after discovery so decompression fails at read time.
    std::fs::write(dir.path().join("B13_S0102.DAT.bz2"), b"corrupt bz2 payload").unwrap();

    // Budget fits strictly one segment in the 75% in-memory share (25% reserved for LRU).
    let store = BandStore::new(
        ds,
        BandStoreMode::MemoryBounded {
            max_memory_bytes: (seg_bytes * 4).div_ceil(3),
            spill_dir: None,
        },
    );

    let mut buf = vec![0u16; width * lines_per_seg];
    assert!(store.read_row_range(&b13, 0, lines_per_seg, &mut buf).is_err());
    assert!(store.read_row_range(&b13, 0, lines_per_seg, &mut buf).is_err());

    let st_after_failures = store.stats();
    assert_eq!(st_after_failures.bytes_in_memory, 0);
    assert_eq!(st_after_failures.bytes_spilled, 0);
    assert_eq!(st_after_failures.segments_decompressed, 0);

    store
        .read_row_range(&b13, lines_per_seg, lines_per_seg, &mut buf)
        .unwrap();
    assert_eq!(buf, seg2_expected);

    let st_after_ok = store.stats();
    assert_eq!(st_after_ok.bytes_in_memory, seg_bytes as u64);
    assert_eq!(st_after_ok.bytes_spilled, 0);
    assert_eq!(st_after_ok.segments_decompressed, 1);
}

#[test]
fn test_hsd_rejects_unsupported_bpp_and_compression_flag() {
    use std::io::Cursor;
    use composat::reader::hsd::header::parse_hsd_header;

    let base = build_synthetic_hsd(&SyntheticSegment {
        band_number: 13,
        byte_order: ByteOrder::LittleEndian,
        num_cols: 2,
        num_lines: 2,
        total_segments: 1,
        segment_seq_no: 1,
        first_line_no: 1,
        extra_header_bytes: 0,
        pixels: vec![10, 20, 30, 40],
        central_wavelength_um: 10.4,
        gain: -0.005,
        offset: 18.0,
        rad_to_albedo: 0.0,
        cali_gain: 0.0,
        cali_offset: 0.0,
        coeff_update_time_mjd: 0.0,
        c0: 0.0,
        c1: 1.0,
        c2: 0.0,
    });

    // Mutate Block #2 bits_per_pixel to 8.
    let mut bad_bpp = base.clone();
    bad_bpp[BLOCK1_LEN + 3..BLOCK1_LEN + 5].copy_from_slice(&8u16.to_le_bytes());
    let err = parse_hsd_header(&mut Cursor::new(&bad_bpp), Path::new("bad_bpp.DAT")).unwrap_err();
    match err {
        ComposatError::InvalidHsdHeader { message, .. } => {
            assert!(message.contains("bits_per_pixel"), "unexpected message: {message}");
        }
        other => panic!("expected InvalidHsdHeader, got {other:?}"),
    }

    // Mutate Block #2 compression_flag to 1 (gzip) and 2 (bzip2).
    for flag in [1u8, 2u8] {
        let mut bad_comp = base.clone();
        bad_comp[BLOCK1_LEN + 9] = flag;
        let err =
            parse_hsd_header(&mut Cursor::new(&bad_comp), Path::new("bad_comp.DAT")).unwrap_err();
        match err {
            ComposatError::InvalidHsdHeader { message, .. } => {
                assert!(
                    message.contains("compression_flag"),
                    "unexpected message for flag {flag}: {message}"
                );
            }
            other => panic!("expected InvalidHsdHeader for flag {flag}, got {other:?}"),
        }
    }
}

#[test]
fn test_hsd_calibration_validates_constants_and_guards_outputs() {
    use composat::band::CalibrationTarget;
    use composat::reader::hsd::header::{
        BandCalibrationHeader, CalibrationInfo, IrCalibration, VnirCalibration,
    };

    let vnir_info = |gain: f64, offset: f64, rad_to_albedo: f64| CalibrationInfo {
        band_number: 1,
        central_wavelength_um: 0.47,
        valid_bits_per_pixel: 11,
        error_pixel_count: 65535,
        outside_scan_count: 65534,
        gain,
        offset,
        band_specific: BandCalibrationHeader::Vnir(VnirCalibration {
            rad_to_albedo,
            coeff_update_time_mjd: 0.0,
            cali_gain: gain,
            cali_offset: offset,
        }),
    };

    // VNIR rejects non-finite gain/offset for both Physical and Radiance.
    for (g, o) in [(f64::NAN, 0.0), (f64::INFINITY, 0.0), (0.1, f64::NAN)] {
        assert!(matches!(
            Calibrator::from_calib_info_with_target(
                BandKey::new("B01"),
                &vnir_info(g, o, 0.002),
                CalibMode::Nominal,
                CalibrationTarget::Physical
            ),
            Err(ComposatError::Calibration { .. })
        ));
        assert!(matches!(
            Calibrator::from_calib_info_with_target(
                BandKey::new("B01"),
                &vnir_info(g, o, 0.002),
                CalibMode::Nominal,
                CalibrationTarget::Radiance
            ),
            Err(ComposatError::Calibration { .. })
        ));
    }

    // VNIR rejects invalid rad_to_albedo for Physical, allows Radiance.
    for rta in [f64::NAN, 0.0, -0.1] {
        assert!(matches!(
            Calibrator::from_calib_info_with_target(
                BandKey::new("B01"),
                &vnir_info(0.1, 0.0, rta),
                CalibMode::Nominal,
                CalibrationTarget::Physical
            ),
            Err(ComposatError::Calibration { .. })
        ));
        assert!(Calibrator::from_calib_info_with_target(
            BandKey::new("B01"),
            &vnir_info(0.1, 0.0, rta),
            CalibMode::Nominal,
            CalibrationTarget::Radiance
        )
        .is_ok());
    }

    // VNIR and Radiance f64 -> f32 overflow returns NaN rather than Inf.
    let overflow_vnir = Calibrator::from_calib_info_with_target(
        BandKey::new("B01"),
        &vnir_info(1e36, 0.0, 1.0),
        CalibMode::Nominal,
        CalibrationTarget::Physical,
    )
    .unwrap();
    assert!(overflow_vnir.calibrate_pixel_exact(1000).is_nan());
    let overflow_rad = Calibrator::from_calib_info_with_target(
        BandKey::new("B01"),
        &vnir_info(1e36, 0.0, 1.0),
        CalibMode::Nominal,
        CalibrationTarget::Radiance,
    )
    .unwrap();
    assert!(overflow_rad.calibrate_pixel_exact(1000).is_nan());

    let ir_info = |gain: f64,
                   offset: f64,
                   c0: f64,
                   c1: f64,
                   c2: f64,
                   c_light: f64,
                   h_planck: f64,
                   k_boltzmann: f64| CalibrationInfo {
        band_number: 13,
        central_wavelength_um: 10.41,
        valid_bits_per_pixel: 12,
        error_pixel_count: 65535,
        outside_scan_count: 65534,
        gain,
        offset,
        band_specific: BandCalibrationHeader::Ir(IrCalibration {
            c0_rad2tb: c0,
            c1_rad2tb: c1,
            c2_rad2tb: c2,
            c0_tb2rad: 0.0,
            c1_tb2rad: 1.0,
            c2_tb2rad: 0.0,
            speed_of_light: c_light,
            planck_constant: h_planck,
            boltzmann_constant: k_boltzmann,
        }),
    };
    let c0_phys = 299_792_458.0;
    let h0_phys = 6.626_069_57e-34;
    let k0_phys = 1.380_648_8e-23;

    // IR rejects non-finite gain/offset for both targets.
    assert!(matches!(
        Calibrator::from_calib_info_with_target(
            BandKey::new("B13"),
            &ir_info(f64::NAN, 0.0, 0.0, 1.0, 0.0, c0_phys, h0_phys, k0_phys),
            CalibMode::Nominal,
            CalibrationTarget::Physical
        ),
        Err(ComposatError::Calibration { .. })
    ));
    assert!(matches!(
        Calibrator::from_calib_info_with_target(
            BandKey::new("B13"),
            &ir_info(0.0, f64::INFINITY, 0.0, 1.0, 0.0, c0_phys, h0_phys, k0_phys),
            CalibMode::Nominal,
            CalibrationTarget::Radiance
        ),
        Err(ComposatError::Calibration { .. })
    ));

    // IR rejects non-finite c0/c1/c2 and invalid Planck constants for Physical, allows Radiance.
    for bad in [
        ir_info(0.0, 10.0, f64::NAN, 1.0, 0.0, c0_phys, h0_phys, k0_phys),
        ir_info(0.0, 10.0, 0.0, f64::INFINITY, 0.0, c0_phys, h0_phys, k0_phys),
        ir_info(0.0, 10.0, 0.0, 1.0, f64::NEG_INFINITY, c0_phys, h0_phys, k0_phys),
        ir_info(0.0, 10.0, 0.0, 1.0, 0.0, 0.0, h0_phys, k0_phys),
        ir_info(0.0, 10.0, 0.0, 1.0, 0.0, -c0_phys, h0_phys, k0_phys),
        ir_info(0.0, 10.0, 0.0, 1.0, 0.0, f64::NAN, h0_phys, k0_phys),
        ir_info(0.0, 10.0, 0.0, 1.0, 0.0, c0_phys, 0.0, k0_phys),
        ir_info(0.0, 10.0, 0.0, 1.0, 0.0, c0_phys, -h0_phys, k0_phys),
        ir_info(0.0, 10.0, 0.0, 1.0, 0.0, c0_phys, f64::NAN, k0_phys),
        ir_info(0.0, 10.0, 0.0, 1.0, 0.0, c0_phys, h0_phys, 0.0),
        ir_info(0.0, 10.0, 0.0, 1.0, 0.0, c0_phys, h0_phys, -k0_phys),
        ir_info(0.0, 10.0, 0.0, 1.0, 0.0, c0_phys, h0_phys, f64::NAN),
    ] {
        assert!(matches!(
            Calibrator::from_calib_info_with_target(
                BandKey::new("B13"),
                &bad,
                CalibMode::Nominal,
                CalibrationTarget::Physical
            ),
            Err(ComposatError::Calibration { .. })
        ));
        assert!(Calibrator::from_calib_info_with_target(
            BandKey::new("B13"),
            &bad,
            CalibMode::Nominal,
            CalibrationTarget::Radiance
        )
        .is_ok());
    }

    // Extreme radiance causing ratio == 1.0 (ln == 0.0) returns NaN.
    let extreme_rad_cal = Calibrator::from_calib_info_with_target(
        BandKey::new("B13"),
        &ir_info(0.0, 1e300, 0.0, 1.0, 0.0, c0_phys, h0_phys, k0_phys),
        CalibMode::Nominal,
        CalibrationTarget::Physical,
    )
    .unwrap();
    assert!(extreme_rad_cal.calibrate_pixel_exact(1).is_nan());

    // Negative BT returns NaN.
    let neg_bt_cal = Calibrator::from_calib_info_with_target(
        BandKey::new("B13"),
        &ir_info(-0.005, 18.0, -1000.0, 1.0, 0.0, c0_phys, h0_phys, k0_phys),
        CalibMode::Nominal,
        CalibrationTarget::Physical,
    )
    .unwrap();
    assert!(neg_bt_cal.calibrate_pixel_exact(2000).is_nan());

    // Normal IR count matches direct Planck inversion within 1e-4 K.
    let normal_cal = Calibrator::from_calib_info_with_target(
        BandKey::new("B13"),
        &ir_info(-0.005, 18.0, -0.1, 1.0005, 0.0, c0_phys, h0_phys, k0_phys),
        CalibMode::Nominal,
        CalibrationTarget::Physical,
    )
    .unwrap();
    let rad = -0.005_f64 * 2000.0 + 18.0;
    let rad_si = rad * 1e6;
    let wl_m = 10.41e-6_f64;
    let c1_p = 2.0 * h0_phys * c0_phys * c0_phys;
    let c2_p = h0_phys * c0_phys / k0_phys;
    let te = c2_p / (wl_m * (1.0 + c1_p / (wl_m.powi(5) * rad_si)).ln());
    let expected_bt = -0.1 + 1.0005 * te;
    let actual_bt = normal_cal.calibrate_pixel_exact(2000) as f64;
    assert!(
        (actual_bt - expected_bt).abs() < 1e-4,
        "expected BT {expected_bt}, got {actual_bt}"
    );
}

mod common;

use std::fs::File;
use std::io::Write;
use std::sync::Arc;

use bzip2::write::BzEncoder;
use bzip2::Compression;
use common::hsd::{build_hsd_bytes, write_hsd_file, HsdCalibKind, HsdSegment};
use composat::band::ByteOrder;
use composat::reader::hsd::{read_hsd_header_from_path, Calibrator, HsdDataset};
use composat::reader::mjd_to_utc_string;
use composat::store::BandStore;
use composat::{
    segments_for_bbox, BandKey, BandStoreMode, CalibMode, ComposatError, SatelliteDataset,
    SensorKind,
};
use tempfile::TempDir;

const C0_PHYS: f64 = 299_792_458.0;
const H0_PHYS: f64 = 6.626_069_57e-34;
const K0_PHYS: f64 = 1.380_648_8e-23;

fn ir_seg(width: u16, lines: u16, pixels: Vec<u16>) -> HsdSegment {
    HsdSegment {
        band_number: 13,
        wavelength_um: 10.4,
        valid_bits_per_pixel: 11,
        width,
        lines,
        gain: -0.005,
        offset: 18.0,
        calib: HsdCalibKind::Ir { c0: 0.0, c1: 1.0, c2: 0.0, h_planck: H0_PHYS, k_boltzmann: K0_PHYS },
        pixels,
        ..Default::default()
    }
}

fn vnir_seg(width: u16, lines: u16, pixels: Vec<u16>, gain: f64, offset: f64, rad_to_albedo: f64, cali_gain: f64, cali_offset: f64) -> HsdSegment {
    HsdSegment {
        band_number: 1,
        wavelength_um: 0.47,
        valid_bits_per_pixel: 11,
        width,
        lines,
        gain,
        offset,
        calib: HsdCalibKind::Vnir { rad_to_albedo, coeff_update_time_mjd: 61000.0, cali_gain, cali_offset },
        pixels,
        ..Default::default()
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
    for (idx, bo) in [ByteOrder::LittleEndian, ByteOrder::BigEndian].into_iter().enumerate() {
        let seg = HsdSegment { byte_order: bo, extra_header_bytes: 517, ..vnir_seg(3, 2, vec![100, 200, 65534, 65535, 300, 400], 0.1, -1.0, 0.002, 0.105, -1.2) };
        let path = write_hsd_file(dir.path(), &format!("B01_{idx}.DAT.bz2"), &seg, true);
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
    let vnir_path = write_hsd_file(dir.path(), "B01.DAT", &vnir_seg(4, 1, vec![0, 500, 65534, 65535], 0.15, -3.0, 0.0016, 0.16, -3.2), false);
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
    let ir_path = write_hsd_file(
        dir.path(),
        "B13.DAT",
        &HsdSegment {
            wavelength_um: 10.41,
            calib: HsdCalibKind::Ir { c0: -0.1, c1: 1.0005, c2: 0.0, h_planck: H0_PHYS, k_boltzmann: K0_PHYS },
            ..ir_seg(4, 1, vec![0, 2000, 65534, 65535])
        },
        false,
    );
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
        let seg_spec = HsdSegment {
            byte_order: if seg % 2 == 0 { ByteOrder::BigEndian } else { ByteOrder::LittleEndian },
            total_segments: total_segs,
            segment_seq_no: seg,
            first_line_no: first_line,
            extra_header_bytes: 128,
            ..ir_seg(width as u16, lines_per_seg as u16, seg_pixels)
        };
        write_hsd_file(dir.path(), &format!("B13_S{:02}03.DAT.bz2", seg), &seg_spec, true);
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

    // 1. SpillBacked: repeated reads must decompress each segment strictly once
    let spill_store = BandStore::new(
        Arc::clone(&ds_dyn),
        BandStoreMode::SpillBacked {
            spill_dir: None,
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
fn test_multimember_bzip2_stream() {
    let dir = TempDir::new().unwrap();
    let pixels: Vec<u16> = (0..60).collect();
    let raw = build_hsd_bytes(&ir_seg(10, 6, pixels.clone()));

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
    let spill_store = BandStore::new(
        ds,
        BandStoreMode::SpillBacked {
            spill_dir: None,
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
        let seg_spec = HsdSegment {
            total_segments: total_segs,
            segment_seq_no: seg,
            first_line_no: first_line,
            ..ir_seg(width as u16, lines_per_seg as u16, seg_pixels)
        };
        paths.push(write_hsd_file(dir.path(), &format!("B13_S{:02}04.DAT", seg), &seg_spec, false));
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

    // Partial contiguous subsets are supported by default for SpillBacked.
    let contig_partial: Arc<dyn SatelliteDataset> = Arc::new(contig_ds);
    assert!(contig_partial.band_meta(&b13).is_ok());

    let expected_s02_s03 = &full_pixels[4 * width..12 * width];
    let spill_store = BandStore::new(
        contig_partial,
        BandStoreMode::SpillBacked {
            spill_dir: None,
            lru_budget_bytes: 4096,
        },
    );
    let mut got_spill = vec![0u16; expected_s02_s03.len()];
    spill_store
        .read_row_range(&b13, 0, 8, &mut got_spill)
        .unwrap();
    assert_eq!(got_spill, expected_s02_s03);

    // 2. Non-contiguous subset S02 + S04 (rows 4..16 with gap at 8..12)
    let gap_ds = HsdDataset::from_paths(&[paths[1].clone(), paths[3].clone()]).unwrap();
    let gap_segs = gap_ds.band(&b13).unwrap();
    assert!(!gap_segs.is_complete());
    assert!(!gap_segs.is_contiguous());
    assert_eq!(gap_segs.first_line_0(), 4);
    assert_eq!(gap_segs.height(), 12);
    let fill = gap_segs.invalid_fill_count();

    let gap_dyn: Arc<dyn SatelliteDataset> = Arc::new(gap_ds);
    let gap_spill = BandStore::new(
        gap_dyn,
        BandStoreMode::SpillBacked {
            spill_dir: None,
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
    // Also confirm single-missing VNIR B03 segment reports exact missing list.
    let v_p = write_hsd_file(dir.path(), "B03_S0102.DAT", &HsdSegment { band_number: 3, wavelength_um: 0.64, total_segments: 2, segment_seq_no: 1, ..vnir_seg(4, 2, vec![0; 8], 0.1, 0.0, 0.002, 0.1, 0.0) }, false);
    let v_ds = HsdDataset::from_paths(&[v_p]).unwrap();
    let v_segs = v_ds.band(&BandKey::new("B03")).unwrap();
    assert!(!v_segs.is_complete());
    assert_eq!(v_segs.missing_segments(), &[2]);
}

#[test]
fn test_segments_for_bbox() {
    for (bbox, expected) in [
        ([75.0, 0.0, 160.0, 55.0], vec![1, 2, 3, 4, 5]),
        ([75.0, -55.0, 160.0, 0.0], vec![6, 7, 8, 9, 10]),
        ([139.0, 35.0, 140.5, 36.5], vec![2]),
        ([120.0, -1.0, 140.0, 1.0], vec![5, 6]),
        ([50.0, 0.0, 140.0, 85.0], vec![1, 2, 3, 4, 5]),
        ([160.0, 0.0, 150.0, 55.0], vec![1, 2, 3, 4, 5]),
        ([0.0, 35.0, 30.0, 60.0], vec![]),
    ] {
        assert_eq!(segments_for_bbox(SensorKind::Ahi, bbox).unwrap(), expected, "bbox={bbox:?}");
    }
    let antimeridian = segments_for_bbox(SensorKind::Ahi, [160.0, -10.0, 200.0, 10.0]).unwrap();
    assert!(antimeridian.contains(&5) && antimeridian.contains(&6));
    assert_eq!(segments_for_bbox(SensorKind::Ahi, [160.0, -10.0, -160.0, 10.0]).unwrap(), antimeridian);

    for bad in [
        [f64::NAN, 0.0, 10.0, 10.0],
        [10.0, 0.0, 10.0, 10.0],
        [180.0, 0.0, -180.0, 10.0],
        [200.0, 0.0, 170.0, 10.0],
        [0.0, 20.0, 10.0, 10.0],
        [0.0, -95.0, 10.0, 10.0],
        [-190.0, 0.0, 10.0, 10.0],
        [-100.0, 0.0, 300.0, 10.0],
    ] {
        assert!(matches!(segments_for_bbox(SensorKind::Ahi, bad), Err(ComposatError::InvalidArea(_))), "bad={bad:?}");
    }
    for (sensor, bbox) in [
        (SensorKind::Abi, [75.0, 0.0, 160.0, 55.0]),
        (SensorKind::Fci, [-20.0, -20.0, 20.0, 20.0]),
        (SensorKind::Agri, [75.0, 0.0, 160.0, 55.0]),
    ] {
        assert!(matches!(segments_for_bbox(sensor, bbox), Err(ComposatError::InvalidArea(_))), "sensor={sensor:?}");
    }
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
        let seg_pixels: Vec<u16> = (0..width * lines_per_seg).map(|i| (seg as u16) * 1000 + i as u16).collect();
        if seg == 2 {
            seg2_expected.extend_from_slice(&seg_pixels);
        }
        let seg_spec = HsdSegment { total_segments: total_segs, segment_seq_no: seg, first_line_no: first_line, ..ir_seg(width as u16, lines_per_seg as u16, seg_pixels) };
        write_hsd_file(dir.path(), &format!("B13_S{:02}02.DAT.bz2", seg), &seg_spec, true);
    }

    let ds = Arc::new(HsdDataset::from_dir(dir.path()).unwrap());
    let b13 = BandKey::new("B13");
    std::fs::write(dir.path().join("B13_S0102.DAT.bz2"), b"corrupt bz2 payload").unwrap();

    let store = BandStore::new(ds, BandStoreMode::MemoryBounded { max_memory_bytes: (seg_bytes * 4).div_ceil(3), spill_dir: None });
    let mut buf = vec![0u16; width * lines_per_seg];
    assert!(store.read_row_range(&b13, 0, lines_per_seg, &mut buf).is_err());
    assert!(store.read_row_range(&b13, 0, lines_per_seg, &mut buf).is_err());

    let st_after_failures = store.stats();
    assert_eq!((st_after_failures.bytes_in_memory, st_after_failures.bytes_spilled, st_after_failures.segments_decompressed), (0, 0, 0));

    store.read_row_range(&b13, lines_per_seg, lines_per_seg, &mut buf).unwrap();
    assert_eq!(buf, seg2_expected);
    let st_after_ok = store.stats();
    assert_eq!((st_after_ok.bytes_in_memory, st_after_ok.bytes_spilled, st_after_ok.segments_decompressed), (seg_bytes as u64, 0, 1));
}

#[test]
fn test_hsd_calibration_validates_constants_and_guards_outputs() {
    use composat::band::CalibrationTarget;
    use composat::reader::hsd::header::{BandCalibrationHeader, CalibrationInfo, IrCalibration, VnirCalibration};

    let vnir_info = |gain: f64, offset: f64, rta: f64| CalibrationInfo {
        band_number: 1,
        central_wavelength_um: 0.47,
        valid_bits_per_pixel: 11,
        error_pixel_count: 65535,
        outside_scan_count: 65534,
        gain,
        offset,
        band_specific: BandCalibrationHeader::Vnir(VnirCalibration { rad_to_albedo: rta, coeff_update_time_mjd: 0.0, cali_gain: gain, cali_offset: offset }),
    };
    let ir_info = |gain: f64, offset: f64, c0: f64, c1: f64, c2: f64, c_l: f64, h_p: f64, k_b: f64| CalibrationInfo {
        band_number: 13,
        central_wavelength_um: 10.41,
        valid_bits_per_pixel: 12,
        error_pixel_count: 65535,
        outside_scan_count: 65534,
        gain,
        offset,
        band_specific: BandCalibrationHeader::Ir(IrCalibration { c0_rad2tb: c0, c1_rad2tb: c1, c2_rad2tb: c2, c0_tb2rad: 0.0, c1_tb2rad: 1.0, c2_tb2rad: 0.0, speed_of_light: c_l, planck_constant: h_p, boltzmann_constant: k_b }),
    };

    for (band, info, allow_rad) in [
        ("B01", vnir_info(f64::NAN, 0.0, 0.002), false),
        ("B01", vnir_info(f64::INFINITY, 0.0, 0.002), false),
        ("B01", vnir_info(0.1, f64::NAN, 0.002), false),
        ("B01", vnir_info(0.1, 0.0, f64::NAN), true),
        ("B01", vnir_info(0.1, 0.0, 0.0), true),
        ("B01", vnir_info(0.1, 0.0, -0.1), true),
        ("B13", ir_info(f64::NAN, 0.0, 0.0, 1.0, 0.0, C0_PHYS, H0_PHYS, K0_PHYS), false),
        ("B13", ir_info(0.0, f64::INFINITY, 0.0, 1.0, 0.0, C0_PHYS, H0_PHYS, K0_PHYS), false),
        ("B13", ir_info(0.0, 10.0, f64::NAN, 1.0, 0.0, C0_PHYS, H0_PHYS, K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, f64::INFINITY, 0.0, C0_PHYS, H0_PHYS, K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, f64::NEG_INFINITY, C0_PHYS, H0_PHYS, K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, 0.0, 0.0, H0_PHYS, K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, 0.0, -C0_PHYS, H0_PHYS, K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, 0.0, f64::NAN, H0_PHYS, K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, 0.0, C0_PHYS, 0.0, K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, 0.0, C0_PHYS, -H0_PHYS, K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, 0.0, C0_PHYS, f64::NAN, K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, 0.0, C0_PHYS, H0_PHYS, 0.0), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, 0.0, C0_PHYS, H0_PHYS, -K0_PHYS), true),
        ("B13", ir_info(0.0, 10.0, 0.0, 1.0, 0.0, C0_PHYS, H0_PHYS, f64::NAN), true),
    ] {
        let key = BandKey::new(band);
        assert!(matches!(Calibrator::from_calib_info_with_target(key.clone(), &info, CalibMode::Nominal, CalibrationTarget::Physical), Err(ComposatError::Calibration { .. })));
        let rad_res = Calibrator::from_calib_info_with_target(key, &info, CalibMode::Nominal, CalibrationTarget::Radiance);
        assert_eq!(rad_res.is_ok(), allow_rad);
    }

    // Overflow, ln==0 extreme radiance, and negative BT -> NaN.
    for (band, info, count) in [
        ("B01", vnir_info(1e36, 0.0, 1.0), 1000u16),
        ("B13", ir_info(0.0, 1e300, 0.0, 1.0, 0.0, C0_PHYS, H0_PHYS, K0_PHYS), 1),
        ("B13", ir_info(-0.005, 18.0, -1000.0, 1.0, 0.0, C0_PHYS, H0_PHYS, K0_PHYS), 2000),
    ] {
        let cal = Calibrator::from_calib_info_with_target(BandKey::new(band), &info, CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
        assert!(cal.calibrate_pixel_exact(count).is_nan());
    }
    let ov_rad = Calibrator::from_calib_info_with_target(BandKey::new("B01"), &vnir_info(1e36, 0.0, 1.0), CalibMode::Nominal, CalibrationTarget::Radiance).unwrap();
    assert!(ov_rad.calibrate_pixel_exact(1000).is_nan());

    // Normal IR count matches direct Planck inversion within 1e-4 K.
    let normal_cal = Calibrator::from_calib_info_with_target(
        BandKey::new("B13"),
        &ir_info(-0.005, 18.0, -0.1, 1.0005, 0.0, C0_PHYS, H0_PHYS, K0_PHYS),
        CalibMode::Nominal,
        CalibrationTarget::Physical,
    )
    .unwrap();
    let rad_si = (-0.005_f64 * 2000.0 + 18.0) * 1e6;
    let wl_m = 10.41e-6_f64;
    let te = (H0_PHYS * C0_PHYS / K0_PHYS) / (wl_m * (1.0 + (2.0 * H0_PHYS * C0_PHYS * C0_PHYS) / (wl_m.powi(5) * rad_si)).ln());
    let expected_bt = -0.1 + 1.0005 * te;
    let actual_bt = normal_cal.calibrate_pixel_exact(2000) as f64;
    assert!((actual_bt - expected_bt).abs() < 1e-4, "expected BT {expected_bt}, got {actual_bt}");
}

#[test]
fn test_hsd_eager_parallel_discovery_and_duplicate_paths() {
    let b01 = BandKey::new("B01");
    let b13 = BandKey::new("B13");
    let v_seg = vnir_seg(4, 2, vec![100; 8], 0.1, 0.0, 0.002, 0.1, 0.0);
    let i_seg = ir_seg(4, 2, vec![2000; 8]);

    // 1. Eager validation: corrupt B13 fails immediately at from_dir.
    let bad_dir = TempDir::new().unwrap();
    let b01_path = write_hsd_file(bad_dir.path(), "B01_S0101.DAT.bz2", &v_seg, true);
    std::fs::write(bad_dir.path().join("B13_S0101.DAT.bz2"), b"not valid bz2").unwrap();
    assert!(HsdDataset::from_dir(bad_dir.path()).is_err());

    // 2. Non-standard filenames without Bxx token work identically via parallel header scan.
    let nonstd_dir = TempDir::new().unwrap();
    write_hsd_file(nonstd_dir.path(), "alpha.DAT", &v_seg, false);
    write_hsd_file(nonstd_dir.path(), "beta.DAT.bz2", &i_seg, true);
    let ds = HsdDataset::from_dir(nonstd_dir.path()).unwrap();
    assert_eq!(ds.available_bands(), vec![b01.clone(), b13.clone()]);
    assert_eq!(ds.bands().len(), 2);

    // 3. Duplicate identical paths are rejected eagerly at from_paths.
    let err = HsdDataset::from_paths(&[b01_path.clone(), b01_path]).unwrap_err();
    assert!(
        matches!(err, ComposatError::InvalidHsdHeader { ref message, .. } if message.contains("duplicate")),
        "expected duplicate segment error, got: {err:?}"
    );
}

#[test]
fn test_hsd_ring_eviction_and_concurrent_prefetch_parity() {
    let dir = TempDir::new().unwrap();
    let (width, lines_per_seg, total_segs) = (16usize, 4usize, 6u8);
    let total_height = lines_per_seg * (total_segs as usize);
    let mut expected = Vec::with_capacity(width * total_height);

    for seg in 1..=total_segs {
        let first_line = ((seg as usize - 1) * lines_per_seg + 1) as u16;
        let mut seg_pixels = Vec::with_capacity(width * lines_per_seg);
        for ly in 0..lines_per_seg {
            let gy = (first_line as usize - 1) + ly;
            for x in 0..width {
                let val = (1000 + gy * 41 + x * 3) as u16;
                seg_pixels.push(val);
                expected.push(val);
            }
        }
        let seg_spec = HsdSegment {
            total_segments: total_segs,
            segment_seq_no: seg,
            first_line_no: first_line,
            ..ir_seg(width as u16, lines_per_seg as u16, seg_pixels)
        };
        write_hsd_file(dir.path(), &format!("B13_S{:02}06.DAT.bz2", seg), &seg_spec, true);
    }

    let ds = Arc::new(HsdDataset::from_dir(dir.path()).unwrap());
    let b13 = BandKey::new("B13");
    // lru_budget_bytes = 400 -> ring_budget = 300 (fits 2 of 6 segments at 128 bytes/seg).
    let store = BandStore::new(
        ds,
        BandStoreMode::SpillBacked { spill_dir: None, lru_budget_bytes: 400 },
    );

    let read_all_strips = |strip_rows: usize| {
        let mut out = vec![0u16; width * total_height];
        let mut y = 0usize;
        while y < total_height {
            let rows = (total_height - y).min(strip_rows);
            store.read_row_range(&b13, y, rows, &mut out[y * width..(y + rows) * width]).unwrap();
            y += rows;
        }
        out
    };

    let pass1 = read_all_strips(2);
    assert_eq!(pass1, expected);
    let st1 = store.stats();
    assert_eq!(st1.segments_decompressed, 6);
    assert!(st1.bytes_in_memory <= 300, "bytes_in_memory={} exceeded 300", st1.bytes_in_memory);
    assert!(st1.bytes_spilled > 0, "expected ring eviction to spill oldest segments");

    let pass2 = read_all_strips(2);
    assert_eq!(pass2, expected);
    let st2 = store.stats();
    assert_eq!(st2.segments_decompressed, 6);
    assert!(st2.lru_hits > 0, "expected RAM hits on second pass");
}

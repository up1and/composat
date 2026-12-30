//! Synthetic Himawari-9 HSD (`.DAT` / `.DAT.bz2`) builders and Himawari GEOS helpers.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use bzip2::write::BzEncoder;
use bzip2::Compression as BzCompression;
use composat::band::ByteOrder;
use composat::geo::GeosProjection;
use composat::modifier::RayleighLut;
use composat::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::reader::hsd::ProjectionInfo;
use composat::AreaDefinition;

pub const CODATA2019_H: f64 = 6.626_070_15e-34;
pub const CODATA2019_K: f64 = 1.380_649e-23;

#[derive(Clone, Debug)]
pub enum HsdCalibKind {
    Vnir {
        rad_to_albedo: f64,
        coeff_update_time_mjd: f64,
        cali_gain: f64,
        cali_offset: f64,
    },
    Ir {
        c0: f64,
        c1: f64,
        c2: f64,
        h_planck: f64,
        k_boltzmann: f64,
    },
}

#[derive(Clone, Debug)]
pub struct HsdSegment {
    pub byte_order: ByteOrder,
    pub filename: String,
    pub band_number: u16,
    pub wavelength_um: f64,
    pub bits_per_pixel: u16,
    pub compression_flag: u8,
    pub width: u16,
    pub lines: u16,
    pub cfac: u32,
    pub lfac: u32,
    pub coff: f32,
    pub loff: f32,
    pub total_segments: u8,
    pub segment_seq_no: u8,
    pub first_line_no: u16,
    pub valid_bits_per_pixel: u16,
    pub gain: f64,
    pub offset: f64,
    pub calib: HsdCalibKind,
    pub extra_header_bytes: usize,
    pub pixels: Vec<u16>,
}

impl Default for HsdSegment {
    fn default() -> Self {
        Self {
            byte_order: ByteOrder::LittleEndian,
            filename: "SYNTHETIC.DAT".to_string(),
            band_number: 13,
            wavelength_um: 10.4,
            bits_per_pixel: 16,
            compression_flag: 0,
            width: 4,
            lines: 4,
            cfac: 20_466_275,
            lfac: 20_466_275,
            coff: 2750.5,
            loff: 2750.5,
            total_segments: 1,
            segment_seq_no: 1,
            first_line_no: 1,
            valid_bits_per_pixel: 12,
            gain: 0.0,
            offset: 7.0,
            calib: HsdCalibKind::Ir {
                c0: 0.0,
                c1: 1.0,
                c2: 0.0,
                h_planck: CODATA2019_H,
                k_boltzmann: CODATA2019_K,
            },
            extra_header_bytes: 0,
            pixels: Vec::new(),
        }
    }
}

pub fn push_ascii(buf: &mut Vec<u8>, s: &str, len: usize) {
    let mut fixed = vec![b' '; len];
    let b = s.as_bytes();
    fixed[..b.len().min(len)].copy_from_slice(&b[..b.len().min(len)]);
    buf.extend_from_slice(&fixed);
}

macro_rules! push_bo {
    ($buf:expr, $bo:expr, $v:expr) => {
        match $bo {
            ByteOrder::LittleEndian => $buf.extend_from_slice(&$v.to_le_bytes()),
            ByteOrder::BigEndian => $buf.extend_from_slice(&$v.to_be_bytes()),
        }
    };
}

pub fn build_hsd_bytes(seg: &HsdSegment) -> Vec<u8> {
    assert_eq!(seg.pixels.len(), (seg.width as usize) * (seg.lines as usize));
    let bo = seg.byte_order;
    let base_hdr =
        BLOCK1_LEN + BLOCK2_LEN + BLOCK3_LEN + BLOCK4_LEN + BLOCK5_LEN + BLOCK6_LEN + BLOCK7_LEN;
    let total_hdr = (base_hdr + seg.extra_header_bytes) as u32;
    let total_data = (seg.pixels.len() * 2) as u32;
    let mut out = Vec::with_capacity(total_hdr as usize + total_data as usize);

    // Block #1 (282 bytes)
    out.push(1);
    push_bo!(out, bo, BLOCK1_LEN as u16);
    push_bo!(out, bo, 11u16);
    out.push(matches!(bo, ByteOrder::BigEndian) as u8);
    push_ascii(&mut out, "Himawari-9", 16);
    push_ascii(&mut out, "MSC", 16);
    push_ascii(&mut out, "FLDK", 4);
    push_ascii(&mut out, "  ", 2);
    push_bo!(out, bo, 220u16);
    push_bo!(out, bo, 61399.097_222_222_2_f64);
    push_bo!(out, bo, 61399.104_166_666_7_f64);
    push_bo!(out, bo, 61399.105_f64);
    push_bo!(out, bo, total_hdr);
    push_bo!(out, bo, total_data);
    out.extend_from_slice(&[0u8; 4]);
    push_ascii(&mut out, "1.3", 32);
    push_ascii(&mut out, &seg.filename, 128);
    out.extend_from_slice(&[0u8; 40]);

    // Block #2 (50 bytes)
    out.push(2);
    push_bo!(out, bo, BLOCK2_LEN as u16);
    push_bo!(out, bo, seg.bits_per_pixel);
    push_bo!(out, bo, seg.width);
    push_bo!(out, bo, seg.lines);
    out.push(seg.compression_flag);
    out.extend_from_slice(&[0u8; 40]);

    // Block #3 (127 bytes)
    out.push(3);
    push_bo!(out, bo, BLOCK3_LEN as u16);
    push_bo!(out, bo, 140.7_f64);
    push_bo!(out, bo, seg.cfac);
    push_bo!(out, bo, seg.lfac);
    push_bo!(out, bo, seg.coff);
    push_bo!(out, bo, seg.loff);
    push_bo!(out, bo, 42164.0_f64);
    push_bo!(out, bo, 6378.137_f64);
    push_bo!(out, bo, 6356.7523_f64);
    push_bo!(out, bo, 0.00669438444_f64);
    push_bo!(out, bo, 0.993305616_f64);
    push_bo!(out, bo, 1.006739501_f64);
    push_bo!(out, bo, 1737122264.0_f64);
    push_bo!(out, bo, 1u16);
    push_bo!(out, bo, 4u16);
    out.extend_from_slice(&[0u8; 40]);

    // Block #4 (139 bytes)
    out.push(4);
    push_bo!(out, bo, BLOCK4_LEN as u16);
    push_bo!(out, bo, 61399.0975_f64);
    push_bo!(out, bo, 140.7_f64);
    push_bo!(out, bo, 0.0_f64);
    push_bo!(out, bo, 42164.0_f64);
    push_bo!(out, bo, 140.7_f64);
    push_bo!(out, bo, 0.0_f64);
    for _ in 0..6 {
        push_bo!(out, bo, 0.0_f64);
    }
    out.extend_from_slice(&[0u8; 40]);

    // Block #5 (147 bytes)
    out.push(5);
    push_bo!(out, bo, BLOCK5_LEN as u16);
    push_bo!(out, bo, seg.band_number);
    push_bo!(out, bo, seg.wavelength_um);
    push_bo!(out, bo, seg.valid_bits_per_pixel);
    push_bo!(out, bo, 65535u16);
    push_bo!(out, bo, 65534u16);
    push_bo!(out, bo, seg.gain);
    push_bo!(out, bo, seg.offset);
    match seg.calib {
        HsdCalibKind::Vnir {
            rad_to_albedo,
            coeff_update_time_mjd,
            cali_gain,
            cali_offset,
        } => {
            push_bo!(out, bo, rad_to_albedo);
            push_bo!(out, bo, coeff_update_time_mjd);
            push_bo!(out, bo, cali_gain);
            push_bo!(out, bo, cali_offset);
            out.extend_from_slice(&[0u8; 80]);
        }
        HsdCalibKind::Ir {
            c0,
            c1,
            c2,
            h_planck,
            k_boltzmann,
        } => {
            push_bo!(out, bo, c0);
            push_bo!(out, bo, c1);
            push_bo!(out, bo, c2);
            push_bo!(out, bo, 0.0_f64);
            push_bo!(out, bo, 1.0_f64);
            push_bo!(out, bo, 0.0_f64);
            push_bo!(out, bo, 299_792_458.0_f64);
            push_bo!(out, bo, h_planck);
            push_bo!(out, bo, k_boltzmann);
            out.extend_from_slice(&[0u8; 40]);
        }
    }

    // Block #6 (259 bytes)
    out.push(6);
    push_bo!(out, bo, BLOCK6_LEN as u16);
    out.resize(out.len() + BLOCK6_LEN - 3, 0);

    // Block #7 (47 bytes)
    out.push(7);
    push_bo!(out, bo, BLOCK7_LEN as u16);
    out.push(seg.total_segments);
    out.push(seg.segment_seq_no);
    push_bo!(out, bo, seg.first_line_no);
    out.extend_from_slice(&[0u8; 40]);

    out.resize(out.len() + seg.extra_header_bytes, 0xAA);
    debug_assert_eq!(out.len(), total_hdr as usize);

    for &p in &seg.pixels {
        push_bo!(out, bo, p);
    }
    out
}

pub fn write_hsd_file(dir: &Path, name: &str, seg: &HsdSegment, compress_bz2: bool) -> PathBuf {
    let raw = build_hsd_bytes(seg);
    let path = dir.join(name);
    let mut file = File::create(&path).unwrap();
    if compress_bz2 {
        let mut enc = BzEncoder::new(file, BzCompression::fast());
        enc.write_all(&raw).unwrap();
        enc.finish().unwrap();
    } else {
        file.write_all(&raw).unwrap();
    }
    path
}

fn vnir_seg(
    name: &str,
    band_number: u16,
    wavelength_um: f64,
    width: u16,
    height: u16,
    cfac: u32,
    coff: f32,
    gain: f64,
    pixels: &[u16],
) -> HsdSegment {
    HsdSegment {
        filename: name.to_string(),
        band_number,
        wavelength_um,
        width,
        lines: height,
        cfac,
        lfac: cfac,
        coff,
        loff: coff,
        valid_bits_per_pixel: 11,
        gain,
        offset: 0.0,
        calib: HsdCalibKind::Vnir {
            rad_to_albedo: 1.0,
            coeff_update_time_mjd: 0.0,
            cali_gain: 0.0,
            cali_offset: 0.0,
        },
        pixels: pixels.to_vec(),
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn write_synth_geos_band(
    dir: &Path,
    name: &str,
    band_number: u16,
    width: u16,
    height: u16,
    cfac: u32,
    coff: f32,
    pixels: &[u16],
) {
    let seg = vnir_seg(name, band_number, 0.47, width, height, cfac, coff, 0.001, pixels);
    write_hsd_file(dir, name, &seg, false);
}

#[allow(clippy::too_many_arguments)]
pub fn write_synth_vnir_bz2(
    dir: &Path,
    name: &str,
    band_number: u16,
    wavelength_um: f64,
    width: u16,
    height: u16,
    cfac_lfac: u32,
    coff_loff: f32,
    pixels: &[u16],
) {
    let seg = vnir_seg(
        name,
        band_number,
        wavelength_um,
        width,
        height,
        cfac_lfac,
        coff_loff,
        0.01,
        pixels,
    );
    write_hsd_file(dir, name, &seg, true);
}

pub fn write_synth_ir_bz2(
    dir: &Path,
    name: &str,
    band_number: u16,
    wavelength_um: f64,
    width: u16,
    height: u16,
    pixels: &[u16],
) {
    let seg = HsdSegment {
        filename: name.to_string(),
        band_number,
        wavelength_um,
        width,
        lines: height,
        pixels: pixels.to_vec(),
        ..Default::default()
    };
    write_hsd_file(dir, name, &seg, true);
}

pub fn write_synth_ir_centered_bz2(
    dir: &Path,
    name: &str,
    band_number: u16,
    wavelength_um: f64,
    width: u16,
    height: u16,
    pixels: &[u16],
) {
    let seg = HsdSegment {
        filename: name.to_string(),
        band_number,
        wavelength_um,
        width,
        lines: height,
        coff: width as f32 / 2.0 + 0.5,
        loff: height as f32 / 2.0 + 0.5,
        gain: 0.01,
        offset: 2.0,
        pixels: pixels.to_vec(),
        ..Default::default()
    };
    write_hsd_file(dir, name, &seg, true);
}

#[allow(clippy::too_many_arguments)]
pub fn write_synth_ir_seg_bz2(
    dir: &Path,
    name: &str,
    band_number: u16,
    wavelength_um: f64,
    width: u16,
    lines: u16,
    total_segments: u8,
    segment_seq_no: u8,
    first_line_no: u16,
    cfac_lfac: u32,
    coff_loff: f32,
    gain: f64,
    offset: f64,
    pixels: &[u16],
) -> PathBuf {
    let seg = HsdSegment {
        filename: name.to_string(),
        band_number,
        wavelength_um,
        width,
        lines,
        cfac: cfac_lfac,
        lfac: cfac_lfac,
        coff: coff_loff,
        loff: coff_loff,
        total_segments,
        segment_seq_no,
        first_line_no,
        gain,
        offset,
        pixels: pixels.to_vec(),
        ..Default::default()
    };
    write_hsd_file(dir, name, &seg, true)
}

pub fn write_synth_ir4_dir(dir: &Path, width: u16, height: u16, pixels: &[u16]) {
    for (name, num, wl) in [
        ("B07.DAT.bz2", 7, 3.9),
        ("B11.DAT.bz2", 11, 8.6),
        ("B13.DAT.bz2", 13, 10.4),
        ("B15.DAT.bz2", 15, 12.4),
    ] {
        write_synth_ir_bz2(dir, name, num, wl, width, height, pixels);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn write_synth_vnir4_and_rluts(
    hsd_dir: &Path,
    lut_dir: &Path,
    width_1k: u16,
    b01: &[u16],
    b02: &[u16],
    b03_hi: &[u16],
    b04: &[u16],
) {
    let width_hi = width_1k * 2;
    let off_lo = width_1k as f32 / 2.0 + 0.5;
    let off_hi = width_hi as f32 / 2.0 + 0.5;
    write_synth_vnir_bz2(hsd_dir, "B01.DAT.bz2", 1, 0.4706, width_1k, width_1k, 40_932_550, off_lo, b01);
    write_synth_vnir_bz2(hsd_dir, "B02.DAT.bz2", 2, 0.5100, width_1k, width_1k, 40_932_550, off_lo, b02);
    write_synth_vnir_bz2(hsd_dir, "B03.DAT.bz2", 3, 0.6391, width_hi, width_hi, 81_865_100, off_hi, b03_hi);
    write_synth_vnir_bz2(hsd_dir, "B04.DAT.bz2", 4, 0.8639, width_1k, width_1k, 40_932_550, off_lo, b04);

    for (band, val) in [("B01", 4.0f32), ("B02", 3.0f32), ("B03", 2.0f32)] {
        let lut = RayleighLut::new(
            "us-standard",
            "ahi",
            band,
            0,
            vec![1.0, 5.0],
            vec![1.0, 5.0],
            vec![0.0, 180.0],
            vec![val; 8],
        )
        .unwrap();
        lut.write_to_file(lut_dir.join(format!("ahi_{band}_us-standard.rlut")))
            .unwrap();
    }
}

pub fn himawari_proj_info(cfac: u32, lfac: u32, coff: f32, loff: f32) -> ProjectionInfo {
    ProjectionInfo {
        sub_lon: 140.7,
        cfac,
        lfac,
        coff,
        loff,
        distance_from_earth_center: 42164.0,
        earth_equatorial_radius: 6378.137,
        earth_polar_radius: 6356.7523,
        req2_rpol2_by_req2: 0.00669438444,
        rpol2_by_req2: 0.993305616,
        req2_by_rpol2: 1.006739501,
        coefficient_for_sd: 1737122264.0,
        resampling_types: 1,
        resampling_size: 4,
    }
}

pub fn himawari_geos_area(
    name: &str,
    width: usize,
    height: usize,
    cfac: u32,
    coff: f32,
) -> AreaDefinition {
    let geos = GeosProjection::from_hsd_projection(&himawari_proj_info(cfac, cfac, coff, coff))
        .expect("valid Himawari GEOS projection");
    AreaDefinition::from_geos_grid(name, geos, width, height, 0).unwrap()
}

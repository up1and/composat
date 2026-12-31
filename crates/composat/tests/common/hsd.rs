//! Synthetic Himawari-9 HSD (`.DAT` / `.DAT.bz2`) builder and Himawari GEOS helpers.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use bzip2::write::BzEncoder;
use bzip2::Compression as BzCompression;
use composat::band::ByteOrder;
use composat::geo::GeosProjection;
use composat::modifier::RayleighLut;
use composat::reader::hsd::header::{BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN};
use composat::reader::hsd::ProjectionInfo;
use composat::AreaDefinition;

pub const CODATA2019_H: f64 = 6.626_070_15e-34;
pub const CODATA2019_K: f64 = 1.380_649e-23;

#[derive(Clone, Debug)]
pub enum HsdCalibKind {
    Vnir { rad_to_albedo: f64, coeff_update_time_mjd: f64, cali_gain: f64, cali_offset: f64 },
    Ir { c0: f64, c1: f64, c2: f64, h_planck: f64, k_boltzmann: f64 },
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
            calib: HsdCalibKind::Ir { c0: 0.0, c1: 1.0, c2: 0.0, h_planck: CODATA2019_H, k_boltzmann: CODATA2019_K },
            extra_header_bytes: 0,
            pixels: Vec::new(),
        }
    }
}

impl HsdSegment {
    pub fn vnir(band_number: u16, wavelength_um: f64, width: u16, lines: u16, gain: f64, pixels: &[u16]) -> Self {
        Self {
            band_number,
            wavelength_um,
            width,
            lines,
            valid_bits_per_pixel: 11,
            gain,
            offset: 0.0,
            calib: HsdCalibKind::Vnir { rad_to_albedo: 1.0, coeff_update_time_mjd: 0.0, cali_gain: 0.0, cali_offset: 0.0 },
            pixels: pixels.to_vec(),
            ..Default::default()
        }
    }

    pub fn ir(band_number: u16, wavelength_um: f64, width: u16, lines: u16, pixels: &[u16]) -> Self {
        Self { band_number, wavelength_um, width, lines, pixels: pixels.to_vec(), ..Default::default() }
    }

    pub fn with_grid(mut self, fac: u32, off: f32) -> Self {
        (self.cfac, self.lfac, self.coff, self.loff) = (fac, fac, off, off);
        self
    }

    pub fn with_segment(mut self, total: u8, seq: u8, first_line_no: u16) -> Self {
        (self.total_segments, self.segment_seq_no, self.first_line_no) = (total, seq, first_line_no);
        self
    }

    pub fn with_calib(mut self, gain: f64, offset: f64) -> Self {
        (self.gain, self.offset) = (gain, offset);
        self
    }

    pub fn write_to(mut self, dir: &Path, name: &str, compress_bz2: bool) -> PathBuf {
        self.filename = name.to_string();
        write_hsd_file(dir, name, &self, compress_bz2)
    }
}

pub fn push_ascii(buf: &mut Vec<u8>, s: &str, len: usize) {
    let mut fixed = vec![b' '; len];
    let b = s.as_bytes();
    fixed[..b.len().min(len)].copy_from_slice(&b[..b.len().min(len)]);
    buf.extend_from_slice(&fixed);
}

macro_rules! push_bo {
    ($buf:expr, $bo:expr, $($v:expr),+ $(,)?) => {
        $(match $bo {
            ByteOrder::LittleEndian => $buf.extend_from_slice(&$v.to_le_bytes()),
            ByteOrder::BigEndian => $buf.extend_from_slice(&$v.to_be_bytes()),
        })+
    };
}

pub fn build_hsd_bytes(seg: &HsdSegment) -> Vec<u8> {
    assert_eq!(seg.pixels.len(), (seg.width as usize) * (seg.lines as usize));
    let bo = seg.byte_order;
    let base_hdr = BLOCK1_LEN + BLOCK2_LEN + BLOCK3_LEN + BLOCK4_LEN + BLOCK5_LEN + BLOCK6_LEN + BLOCK7_LEN;
    let (total_hdr, total_data) = ((base_hdr + seg.extra_header_bytes) as u32, (seg.pixels.len() * 2) as u32);
    let mut out = Vec::with_capacity(total_hdr as usize + total_data as usize);

    // Block #1 (282 bytes)
    out.push(1);
    push_bo!(out, bo, BLOCK1_LEN as u16, 11u16);
    out.push(matches!(bo, ByteOrder::BigEndian) as u8);
    push_ascii(&mut out, "Himawari-9", 16);
    push_ascii(&mut out, "MSC", 16);
    push_ascii(&mut out, "FLDK", 4);
    push_ascii(&mut out, "  ", 2);
    push_bo!(out, bo, 220u16, 61399.097_222_222_2_f64, 61399.104_166_666_7_f64, 61399.105_f64, total_hdr, total_data);
    out.extend_from_slice(&[0u8; 4]);
    push_ascii(&mut out, "1.3", 32);
    push_ascii(&mut out, &seg.filename, 128);
    out.extend_from_slice(&[0u8; 40]);

    // Block #2 (50 bytes)
    out.push(2);
    push_bo!(out, bo, BLOCK2_LEN as u16, seg.bits_per_pixel, seg.width, seg.lines);
    out.push(seg.compression_flag);
    out.extend_from_slice(&[0u8; 40]);

    // Block #3 (127 bytes)
    out.push(3);
    push_bo!(
        out, bo, BLOCK3_LEN as u16, 140.7_f64, seg.cfac, seg.lfac, seg.coff, seg.loff,
        42164.0_f64, 6378.137_f64, 6356.7523_f64, 0.00669438444_f64, 0.993305616_f64,
        1.006739501_f64, 1737122264.0_f64, 1u16, 4u16
    );
    out.extend_from_slice(&[0u8; 40]);

    // Block #4 (139 bytes)
    out.push(4);
    push_bo!(out, bo, BLOCK4_LEN as u16, 61399.0975_f64, 140.7_f64, 0.0_f64, 42164.0_f64, 140.7_f64, 0.0_f64);
    out.resize(out.len() + 6 * 8 + 40, 0);

    // Block #5 (147 bytes)
    out.push(5);
    push_bo!(out, bo, BLOCK5_LEN as u16, seg.band_number, seg.wavelength_um, seg.valid_bits_per_pixel, 65535u16, 65534u16, seg.gain, seg.offset);
    match seg.calib {
        HsdCalibKind::Vnir { rad_to_albedo, coeff_update_time_mjd, cali_gain, cali_offset } => {
            push_bo!(out, bo, rad_to_albedo, coeff_update_time_mjd, cali_gain, cali_offset);
            out.extend_from_slice(&[0u8; 80]);
        }
        HsdCalibKind::Ir { c0, c1, c2, h_planck, k_boltzmann } => {
            push_bo!(out, bo, c0, c1, c2, 0.0_f64, 1.0_f64, 0.0_f64, 299_792_458.0_f64, h_planck, k_boltzmann);
            out.extend_from_slice(&[0u8; 40]);
        }
    }

    // Block #6 (259 bytes) & Block #7 (47 bytes)
    out.push(6);
    push_bo!(out, bo, BLOCK6_LEN as u16);
    out.resize(out.len() + BLOCK6_LEN - 3, 0);
    out.push(7);
    push_bo!(out, bo, BLOCK7_LEN as u16);
    out.push(seg.total_segments);
    out.push(seg.segment_seq_no);
    push_bo!(out, bo, seg.first_line_no);
    out.extend_from_slice(&[0u8; 40]);

    out.resize(out.len() + seg.extra_header_bytes, 0xAA);
    debug_assert_eq!(out.len(), total_hdr as usize);
    for &p in &seg.pixels { push_bo!(out, bo, p); }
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

#[allow(clippy::too_many_arguments)]
pub fn write_synth_geos_band(dir: &Path, name: &str, band: u16, w: u16, h: u16, cfac: u32, coff: f32, px: &[u16]) {
    HsdSegment::vnir(band, 0.47, w, h, 0.001, px).with_grid(cfac, coff).write_to(dir, name, false);
}

#[allow(clippy::too_many_arguments)]
pub fn write_synth_vnir_bz2(dir: &Path, name: &str, band: u16, wl: f64, w: u16, h: u16, fac: u32, off: f32, px: &[u16]) {
    HsdSegment::vnir(band, wl, w, h, 0.01, px).with_grid(fac, off).write_to(dir, name, true);
}

pub fn write_synth_ir_bz2(dir: &Path, name: &str, band: u16, wl: f64, w: u16, h: u16, px: &[u16]) {
    HsdSegment::ir(band, wl, w, h, px).write_to(dir, name, true);
}

pub fn write_synth_ir_centered_bz2(dir: &Path, name: &str, band: u16, wl: f64, w: u16, h: u16, px: &[u16]) {
    let mut seg = HsdSegment::ir(band, wl, w, h, px).with_calib(0.01, 2.0);
    (seg.coff, seg.loff) = (w as f32 / 2.0 + 0.5, h as f32 / 2.0 + 0.5);
    seg.write_to(dir, name, true);
}

#[allow(clippy::too_many_arguments)]
pub fn write_synth_ir_seg_bz2(
    dir: &Path, name: &str, band: u16, wl: f64, w: u16, lines: u16,
    total: u8, seq: u8, first_line: u16, fac: u32, off: f32, gain: f64, offset: f64, px: &[u16],
) -> PathBuf {
    HsdSegment::ir(band, wl, w, lines, px).with_grid(fac, off).with_segment(total, seq, first_line).with_calib(gain, offset).write_to(dir, name, true)
}

pub fn write_synth_ir4_dir(dir: &Path, width: u16, height: u16, pixels: &[u16]) {
    for (name, num, wl) in [("B07.DAT.bz2", 7, 3.9), ("B11.DAT.bz2", 11, 8.6), ("B13.DAT.bz2", 13, 10.4), ("B15.DAT.bz2", 15, 12.4)] {
        write_synth_ir_bz2(dir, name, num, wl, width, height, pixels);
    }
}

pub fn write_synth_vnir4_and_rluts(hsd_dir: &Path, lut_dir: &Path, w_1k: u16, b01: &[u16], b02: &[u16], b03_hi: &[u16], b04: &[u16]) {
    let (w_hi, off_lo, off_hi) = (w_1k * 2, w_1k as f32 / 2.0 + 0.5, (w_1k * 2) as f32 / 2.0 + 0.5);
    for (name, num, wl, w, fac, off, px) in [
        ("B01.DAT.bz2", 1, 0.4706, w_1k, 40_932_550, off_lo, b01),
        ("B02.DAT.bz2", 2, 0.5100, w_1k, 40_932_550, off_lo, b02),
        ("B03.DAT.bz2", 3, 0.6391, w_hi, 81_865_100, off_hi, b03_hi),
        ("B04.DAT.bz2", 4, 0.8639, w_1k, 40_932_550, off_lo, b04),
    ] {
        write_synth_vnir_bz2(hsd_dir, name, num, wl, w, w, fac, off, px);
    }
    for (band, val) in [("B01", 4.0f32), ("B02", 3.0f32), ("B03", 2.0f32)] {
        RayleighLut::new("us-standard", "ahi", band, 0, vec![1.0, 5.0], vec![1.0, 5.0], vec![0.0, 180.0], vec![val; 8])
            .unwrap()
            .write_to_file(lut_dir.join(format!("ahi_{band}_us-standard.rlut")))
            .unwrap();
    }
}

pub fn himawari_proj_info(cfac: u32, lfac: u32, coff: f32, loff: f32) -> ProjectionInfo {
    ProjectionInfo {
        sub_lon: 140.7, cfac, lfac, coff, loff,
        distance_from_earth_center: 42164.0, earth_equatorial_radius: 6378.137, earth_polar_radius: 6356.7523,
        req2_rpol2_by_req2: 0.00669438444, rpol2_by_req2: 0.993305616, req2_by_rpol2: 1.006739501,
        coefficient_for_sd: 1737122264.0, resampling_types: 1, resampling_size: 4,
    }
}

pub fn himawari_geos_area(name: &str, width: usize, height: usize, cfac: u32, coff: f32) -> AreaDefinition {
    let geos = GeosProjection::from_hsd_projection(&himawari_proj_info(cfac, cfac, coff, coff)).expect("valid Himawari GEOS projection");
    AreaDefinition::from_geos_grid(name, geos, width, height, 0).unwrap()
}

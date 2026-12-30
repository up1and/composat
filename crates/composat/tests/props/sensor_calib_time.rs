//! Group 4: Sensor header/calibration validation, signed fill values, dual-gain guards, and time bounds.
//! Covers historical fixes: `06d7b7d`, `a43b8db`, `b865808`, `6e4391c`, `44adbb3`, `84d5ce6`.

use proptest::prelude::*;

use composat::band::{BandKey, CalibMode, CalibrationTarget};
use composat::reader::abi::AbiCalibParams;
use composat::reader::fci::FciCalibParams;
use composat::reader::hsd::header::{
    parse_hsd_header, BandCalibrationHeader, CalibrationInfo, IrCalibration, VnirCalibration,
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::reader::hsd::Calibrator;
use composat::reader::mjd_to_utc_string;

use super::any_f64_special;

fn synth_hsd_header_bytes(bits_per_pixel: u16, compression_flag: u8) -> Vec<u8> {
    let total_hdr = (BLOCK1_LEN + BLOCK2_LEN + BLOCK3_LEN + BLOCK4_LEN + BLOCK5_LEN + BLOCK6_LEN + BLOCK7_LEN) as u32;
    let total_data = 16u32 * 2;
    let mut out = Vec::with_capacity(total_hdr as usize);
    let push_ascii = |buf: &mut Vec<u8>, s: &str, len: usize| {
        let mut fixed = vec![b' '; len];
        let b = s.as_bytes();
        fixed[..b.len().min(len)].copy_from_slice(&b[..b.len().min(len)]);
        buf.extend_from_slice(&fixed);
    };

    // Block #1
    out.push(1);
    out.extend_from_slice(&(BLOCK1_LEN as u16).to_le_bytes());
    out.extend_from_slice(&11u16.to_le_bytes());
    out.push(0);
    push_ascii(&mut out, "Himawari-9", 16);
    push_ascii(&mut out, "MSC", 16);
    push_ascii(&mut out, "FLDK", 4);
    push_ascii(&mut out, "  ", 2);
    out.extend_from_slice(&220u16.to_le_bytes());
    out.extend_from_slice(&61399.0f64.to_le_bytes());
    out.extend_from_slice(&61399.1f64.to_le_bytes());
    out.extend_from_slice(&61399.2f64.to_le_bytes());
    out.extend_from_slice(&total_hdr.to_le_bytes());
    out.extend_from_slice(&total_data.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    push_ascii(&mut out, "1.3", 32);
    push_ascii(&mut out, "test.DAT", 128);
    out.extend_from_slice(&[0u8; 40]);

    // Block #2
    out.push(2);
    out.extend_from_slice(&(BLOCK2_LEN as u16).to_le_bytes());
    out.extend_from_slice(&bits_per_pixel.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.push(compression_flag);
    out.extend_from_slice(&[0u8; 40]);

    // Remaining blocks padded to exact declared lengths.
    for (id, len) in [(3u8, BLOCK3_LEN), (4, BLOCK4_LEN), (5, BLOCK5_LEN), (6, BLOCK6_LEN), (7, BLOCK7_LEN)] {
        let mut blk = vec![0u8; len];
        blk[0] = id;
        blk[1..3].copy_from_slice(&(len as u16).to_le_bytes());
        out.extend_from_slice(&blk);
    }
    out
}

proptest! {
    #[test]
    fn hsd_header_rejects_bad_bpp_or_compression(
        bpp in any::<u16>().prop_filter("not 16", |&b| b != 16),
        comp in 1u8..=10,
    ) {
        let hdr_bad_bpp = synth_hsd_header_bytes(bpp, 0);
        let mut cur_bpp = std::io::Cursor::new(&hdr_bad_bpp);
        prop_assert!(parse_hsd_header(&mut cur_bpp, std::path::Path::new("bad_bpp.DAT")).is_err());

        let hdr_bad_comp = synth_hsd_header_bytes(16, comp);
        let mut cur_comp = std::io::Cursor::new(&hdr_bad_comp);
        prop_assert!(parse_hsd_header(&mut cur_comp, std::path::Path::new("bad_comp.DAT")).is_err());
    }

    #[test]
    fn hsd_calibrator_never_panics_or_emits_inf(
        gain in any_f64_special(),
        offset in any_f64_special(),
        rad_to_albedo in any_f64_special(),
        wl_um in any_f64_special(),
        is_vnir in any::<bool>(),
    ) {
        let calib = CalibrationInfo {
            band_number: if is_vnir { 1 } else { 13 },
            central_wavelength_um: wl_um,
            valid_bits_per_pixel: 16,
            error_pixel_count: 65535,
            outside_scan_count: 65534,
            gain,
            offset,
            band_specific: if is_vnir {
                BandCalibrationHeader::Vnir(VnirCalibration {
                    rad_to_albedo,
                    coeff_update_time_mjd: 0.0,
                    cali_gain: gain,
                    cali_offset: offset,
                })
            } else {
                BandCalibrationHeader::Ir(IrCalibration {
                    c0_rad2tb: 0.0,
                    c1_rad2tb: 1.0,
                    c2_rad2tb: 0.0,
                    c0_tb2rad: 0.0,
                    c1_tb2rad: 1.0,
                    c2_tb2rad: 0.0,
                    speed_of_light: 2.997_924_58e8,
                    planck_constant: 6.626_070_15e-34,
                    boltzmann_constant: 1.380_649e-23,
                })
            },
        };
        if let Ok(cal) = Calibrator::from_calib_info_with_target(
            BandKey::new(if is_vnir { "B01" } else { "B13" }),
            &calib,
            CalibMode::Nominal,
            CalibrationTarget::Physical,
        ) {
            let lut = cal.build_lut();
            for dn in (0u16..=65535).step_by(257) {
                prop_assert!(!lut.calibrate_pixel(dn).is_infinite());
            }
        }
    }

    #[test]
    fn abi_calib_never_panics_or_emits_inf(
        scale in any_f64_special(),
        offset in any_f64_special(),
        fk1 in any_f64_special(),
        fk2 in any_f64_special(),
        bc1 in any_f64_special(),
        bc2 in any_f64_special(),
    ) {
        let p = AbiCalibParams {
            band: BandKey::new("C13"),
            is_vnir: false,
            central_wavelength_um: 10.35,
            scale_factor: scale,
            add_offset: offset,
            fill_value: Some(65535),
            valid_range: Some((0, 4095)),
            signed_raw: false,
            rad_is_wavenumber: true,
            kappa0: None,
            planck_fk1: Some(fk1),
            planck_fk2: Some(fk2),
            planck_bc1: Some(bc1),
            planck_bc2: Some(bc2),
        };
        if let Ok(lut) = p.build_lut(CalibMode::Nominal, CalibrationTarget::Physical) {
            for dn in (0u16..=65535).step_by(257) {
                prop_assert!(!lut.calibrate_pixel(dn).is_infinite());
            }
        }
    }

    #[test]
    fn fci_signed_fill_and_dual_gain_guards(
        neg_fill in -32768_i16..=-1_i16,
        warm_dn in 4096_u16..=8191_u16,
        bad_warm_kind in 0u8..4,
    ) {
        let (ws, wo) = match bad_warm_kind {
            0 => (None, Some(-94.0)),
            1 => (Some(0.0), Some(-94.0)),
            2 => (Some(f64::NAN), Some(-94.0)),
            _ => (Some(0.024), None),
        };
        let params = FciCalibParams {
            band: BandKey::new("ir_38"),
            is_vnir: false,
            central_wavelength_um: 3.8,
            scale_factor: 0.0012,
            add_offset: -0.25,
            warm_scale_factor: ws,
            warm_add_offset: wo,
            fill_value: Some(neg_fill as i64),
            valid_range: Some((-32768, 8191)),
            valid_cold_range: Some((0, 4095)),
            signed_raw: true,
            radiance_unit_conversion: Some(0.6972),
            solar_irradiance: Some(15.37),
            earth_sun_distance_au: 1.0,
            vc: Some(2644.33),
            a: Some(0.9967),
            b: Some(2.2584),
            c1: Some(1.191_042_97e-5),
            c2: Some(1.438_774_94),
        };
        let lut = params.build_lut(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
        let fill_u16 = neg_fill as u16;
        prop_assert!(lut.calibrate_pixel(fill_u16).is_nan(), "signed fill {neg_fill} must be NaN");
        prop_assert!(lut.calibrate_pixel(warm_dn).is_nan(), "warm dn {warm_dn} without valid warm coeffs must be NaN");
        prop_assert!(lut.calibrate_pixel(2000).is_finite());
    }

    #[test]
    fn mjd_to_utc_string_is_total_and_iso_shaped(mjd in any_f64_special()) {
        let s = mjd_to_utc_string(mjd);
        prop_assert!(!s.is_empty());
        if (40_587.0..80_000.0).contains(&mjd) && mjd.is_finite() {
            prop_assert_eq!(s.len(), 20, "bad ISO string: {}", s);
            prop_assert!(s.ends_with('Z'));
        }
    }
}

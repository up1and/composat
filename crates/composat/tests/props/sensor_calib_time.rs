//! Group 4: Sensor header/calibration validation, signed fill values, dual-gain guards, and time bounds.
//! Covers historical fixes: `06d7b7d`, `a43b8db`, `b865808`, `6e4391c`, `44adbb3`, `84d5ce6`.

use proptest::prelude::*;

use composat::band::{BandKey, CalibMode, CalibrationTarget};
use composat::reader::abi::AbiCalibParams;
use composat::reader::fci::FciCalibParams;
use composat::reader::hsd::header::{
    parse_hsd_header, BandCalibrationHeader, CalibrationInfo, IrCalibration, VnirCalibration,
};
use composat::reader::hsd::Calibrator;
use composat::reader::mjd_to_utc_string;
use composat::ComposatError;

use crate::common::hsd::{build_hsd_bytes, HsdSegment};
use super::any_f64_special;

fn synth_hsd_header_bytes(bits_per_pixel: u16, compression_flag: u8) -> Vec<u8> {
    build_hsd_bytes(&HsdSegment {
        filename: "test.DAT".to_string(),
        width: 4,
        lines: 4,
        bits_per_pixel,
        compression_flag,
        pixels: vec![0u16; 16],
        ..Default::default()
    })
}

proptest! {
    #[test]
    fn hsd_header_rejects_bad_bpp_or_compression(
        bpp in any::<u16>().prop_filter("not 16", |&b| b != 16),
        comp in 1u8..=10,
    ) {
        let hdr_bad_bpp = synth_hsd_header_bytes(bpp, 0);
        let mut cur_bpp = std::io::Cursor::new(&hdr_bad_bpp);
        let err_bpp = parse_hsd_header(&mut cur_bpp, std::path::Path::new("bad_bpp.DAT")).unwrap_err();
        let ok_bpp = matches!(err_bpp, ComposatError::InvalidHsdHeader { ref message, .. } if message.contains("bits_per_pixel"));
        prop_assert!(ok_bpp, "unexpected err: {err_bpp}");

        let hdr_bad_comp = synth_hsd_header_bytes(16, comp);
        let mut cur_comp = std::io::Cursor::new(&hdr_bad_comp);
        let err_comp = parse_hsd_header(&mut cur_comp, std::path::Path::new("bad_comp.DAT")).unwrap_err();
        let ok_comp = matches!(err_comp, ComposatError::InvalidHsdHeader { ref message, .. } if message.contains("compression_flag"));
        prop_assert!(ok_comp, "unexpected err: {err_comp}");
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
        signed_raw in any::<bool>(),
    ) {
        let (ws, wo) = match bad_warm_kind {
            0 => (None, Some(-94.0)),
            1 => (Some(0.0), Some(-94.0)),
            2 => (Some(f64::NAN), Some(-94.0)),
            _ => (Some(0.024), None),
        };
        let fill_value = if signed_raw { neg_fill as i64 } else { 65_535 };
        let valid_range = if signed_raw { (-32768, 8191) } else { (0, 8191) };
        let params = FciCalibParams {
            band: BandKey::new("ir_38"),
            is_vnir: false,
            central_wavelength_um: 3.8,
            scale_factor: 0.0012,
            add_offset: -0.25,
            warm_scale_factor: ws,
            warm_add_offset: wo,
            fill_value: Some(fill_value),
            valid_range: Some(valid_range),
            valid_cold_range: Some((0, 4095)),
            signed_raw,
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
        let fill_u16 = fill_value as u16;
        prop_assert!(lut.calibrate_pixel(fill_u16).is_nan(), "fill {fill_value} must be NaN");
        prop_assert!(lut.calibrate_pixel(warm_dn).is_nan(), "warm dn {warm_dn} without valid warm coeffs must be NaN");
        prop_assert!(lut.calibrate_pixel(2000).is_finite());
        prop_assert!(lut.calibrate_pixel(4095).is_finite());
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

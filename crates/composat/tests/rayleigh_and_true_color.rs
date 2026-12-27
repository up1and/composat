use std::fs::File;
use std::io::Write;
use std::path::Path;

use bzip2::write::BzEncoder;
use bzip2::Compression as BzCompression;
use composat::enhancer::{cira_stretch_pixel, PiecewiseLinearStretch};
use composat::modifier::{
    analytic_rayleigh_optical_depth, cloud_attenuation_weight, high_zenith_reduction,
    sunz_correct_pixel, RayleighBandSet, RayleighConfig, RayleighLut, SunZenithConfig,
};
use composat::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::recipe::CompositeKind;
use composat::{
    BandKey, ComposatError, Compression, PixelFormat, RayleighMode, RecipeRegistry, RenderOptions,
    Scene, SensorKind, TiffLayout,
};
use tempfile::TempDir;
use tiff::decoder::{Decoder, DecodingResult};

fn push_ascii(buf: &mut Vec<u8>, s: &str, len: usize) {
    let mut fixed = vec![b' '; len];
    let b = s.as_bytes();
    let n = b.len().min(len);
    fixed[..n].copy_from_slice(&b[..n]);
    buf.extend_from_slice(&fixed);
}

fn write_synth_vnir_bz2(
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
    let total_header_len =
        (BLOCK1_LEN + BLOCK2_LEN + BLOCK3_LEN + BLOCK4_LEN + BLOCK5_LEN + BLOCK6_LEN + BLOCK7_LEN)
            as u32;
    let total_data_len = (pixels.len() * 2) as u32;
    let mut raw = Vec::with_capacity(total_header_len as usize + total_data_len as usize);

    // Block #1: 2026-12-25T02:20 UTC -> MJD 61399.097 (Sun overhead near ~145E, ~-23.4S -> daytime).
    raw.push(1);
    raw.extend_from_slice(&(BLOCK1_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&11u16.to_le_bytes());
    raw.push(0);
    push_ascii(&mut raw, "Himawari-9", 16);
    push_ascii(&mut raw, "MSC", 16);
    push_ascii(&mut raw, "FLDK", 4);
    push_ascii(&mut raw, "  ", 2);
    raw.extend_from_slice(&220u16.to_le_bytes());
    raw.extend_from_slice(&61399.097f64.to_le_bytes());
    raw.extend_from_slice(&61399.098f64.to_le_bytes());
    raw.extend_from_slice(&61399.099f64.to_le_bytes());
    raw.extend_from_slice(&total_header_len.to_le_bytes());
    raw.extend_from_slice(&total_data_len.to_le_bytes());
    raw.extend_from_slice(&[0u8; 4]);
    push_ascii(&mut raw, "1.3", 32);
    push_ascii(&mut raw, name, 128);
    raw.extend_from_slice(&[0u8; 40]);

    // Block #2
    raw.push(2);
    raw.extend_from_slice(&(BLOCK2_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&16u16.to_le_bytes());
    raw.extend_from_slice(&width.to_le_bytes());
    raw.extend_from_slice(&height.to_le_bytes());
    raw.push(0);
    raw.extend_from_slice(&[0u8; 40]);

    // Block #3
    raw.push(3);
    raw.extend_from_slice(&(BLOCK3_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&cfac_lfac.to_le_bytes());
    raw.extend_from_slice(&cfac_lfac.to_le_bytes());
    raw.extend_from_slice(&coff_loff.to_le_bytes());
    raw.extend_from_slice(&coff_loff.to_le_bytes());
    raw.extend_from_slice(&42164.0f64.to_le_bytes());
    raw.extend_from_slice(&6378.137f64.to_le_bytes());
    raw.extend_from_slice(&6356.7523f64.to_le_bytes());
    raw.extend_from_slice(&0.00669438444f64.to_le_bytes());
    raw.extend_from_slice(&0.993305616f64.to_le_bytes());
    raw.extend_from_slice(&1.006739501f64.to_le_bytes());
    raw.extend_from_slice(&1737122264.0f64.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    // Block #4
    raw.push(4);
    raw.extend_from_slice(&(BLOCK4_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&61399.0975f64.to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&42164.0f64.to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    for _ in 0..6 {
        raw.extend_from_slice(&0.0f64.to_le_bytes());
    }
    raw.extend_from_slice(&[0u8; 40]);

    // Block #5 (VNIR: count * 0.01 -> radiance, rad_to_albedo = 1.0 -> refl % = count)
    let b5_start = raw.len();
    raw.push(5);
    raw.extend_from_slice(&(BLOCK5_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&band_number.to_le_bytes());
    raw.extend_from_slice(&wavelength_um.to_le_bytes());
    raw.extend_from_slice(&11u16.to_le_bytes());
    raw.extend_from_slice(&65535u16.to_le_bytes());
    raw.extend_from_slice(&65534u16.to_le_bytes());
    raw.extend_from_slice(&0.01f64.to_le_bytes()); // gain
    raw.extend_from_slice(&0.0f64.to_le_bytes()); // offset
    raw.extend_from_slice(&1.0f64.to_le_bytes()); // rad_to_albedo (c')
    let b5_written = raw.len() - b5_start;
    raw.resize(raw.len() + (BLOCK5_LEN - b5_written), 0);

    // Block #6
    raw.push(6);
    raw.extend_from_slice(&(BLOCK6_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&[0u8; BLOCK6_LEN - 3]);

    // Block #7
    raw.push(7);
    raw.extend_from_slice(&(BLOCK7_LEN as u16).to_le_bytes());
    raw.push(1);
    raw.push(1);
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    for &p in pixels {
        raw.extend_from_slice(&p.to_le_bytes());
    }

    let file = File::create(dir.join(name)).unwrap();
    let mut enc = BzEncoder::new(file, BzCompression::fast());
    enc.write_all(&raw).unwrap();
    enc.finish().unwrap();
}

fn decode_u8_tiff(path: &Path) -> Vec<u8> {
    let f = File::open(path).unwrap();
    let mut dec = Decoder::new(f).unwrap();
    match dec.read_image().unwrap() {
        DecodingResult::U8(v) => v,
        other => panic!("expected U8 image, got {other:?}"),
    }
}

#[test]
fn test_rlut_binary_roundtrip_crc_and_trilinear_interpolation() {
    // Linear 3D function f(sec_s, sec_v, azi) = 2*sec_s + 3*sec_v + 0.05*azi.
    let s_axis = vec![1.0f32, 1.5, 2.5];
    let v_axis = vec![1.0f32, 2.0, 3.0];
    let a_axis = vec![0.0f32, 90.0, 180.0];
    let mut refl = Vec::with_capacity(s_axis.len() * v_axis.len() * a_axis.len());
    for &s in &s_axis {
        for &v in &v_axis {
            for &a in &a_axis {
                refl.push(2.0 * s + 3.0 * v + 0.05 * a);
            }
        }
    }

    let lut = RayleighLut::new(
        "us-standard",
        "ahi",
        "B01",
        0,
        s_axis.clone(),
        v_axis.clone(),
        a_axis.clone(),
        refl,
    )
    .unwrap();

    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("ahi_B01_us-standard.rlut");
    lut.write_to_file(&path).unwrap();
    let loaded = RayleighLut::from_file(&path).unwrap();
    assert_eq!(loaded.atmosphere, "us-standard");
    assert_eq!(loaded.sensor, "ahi");
    assert_eq!(loaded.band, "B01");

    // Exact trilinear recovery at interior point.
    let sunz = 41.409_622f32; // sec ~ 1.3333
    let satz = 53.130_104f32; // sec ~ 1.6667
    let azi = 60.0f32;
    let sec_s = 1.0 / sunz.to_radians().cos();
    let sec_v = 1.0 / satz.to_radians().cos();
    let expected = 2.0 * sec_s + 3.0 * sec_v + 0.05 * azi;
    let got = loaded.interpolate(sunz, satz, azi);
    assert!((got - expected).abs() < 1e-4, "got={got}, expected={expected}");

    // Boundary clamping, smooth high-zenith clamping across 90 deg, and NaN propagation.
    let clamped = loaded.interpolate(85.0, 85.0, 200.0);
    let expected_max = 2.0 * 2.5 + 3.0 * 3.0 + 0.05 * 180.0;
    assert!((clamped - expected_max).abs() < 1e-4);
    let expected_smax = 2.0 * 2.5 + 3.0 * (1.0 / 20.0f32.to_radians().cos()) + 0.05 * 45.0;
    assert!((loaded.interpolate(90.0, 20.0, 45.0) - expected_smax).abs() < 1e-4);
    assert!((loaded.interpolate(95.0, 20.0, 45.0) - expected_smax).abs() < 1e-4);
    assert!(
        (loaded.interpolate(89.9, 20.0, 45.0) - loaded.interpolate(90.1, 20.0, 45.0)).abs() < 1e-4
    );
    assert!(loaded.interpolate(f32::NAN, 20.0, 45.0).is_nan());

    // CRC-32 corruption rejection.
    let mut bad = lut.to_bytes();
    let last = bad.len() - 1;
    bad[last] ^= 0xFF;
    let err = RayleighLut::from_bytes(&bad).expect_err("must reject corrupted CRC");
    assert!(err.to_string().contains("CRC-32 mismatch"), "err={err}");

    // Bad magic and version rejection.
    let mut bad_magic = lut.to_bytes();
    bad_magic[0] = b'X';
    assert!(RayleighLut::from_bytes(&bad_magic).is_err());

    let mut bad_ver = lut.to_bytes();
    bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
    assert!(RayleighLut::from_bytes(&bad_ver).is_err());
}

#[test]
fn test_sunz_rayleigh_cloud_attenuation_and_analytic_fallback() {
    let cfg = SunZenithConfig::default();
    assert!((sunz_correct_pixel(25.0, 0.0, cfg) - 25.0).abs() < 1e-5);
    assert!((sunz_correct_pixel(25.0, 60.0, cfg) - 50.0).abs() < 1e-4);
    let at_lim = sunz_correct_pixel(10.0, 88.0, cfg);
    let mid_taper = sunz_correct_pixel(10.0, 91.5, cfg);
    let expected_mid = (1.0 - 1.5_f32.log2()) * at_lim;
    assert!((mid_taper - expected_mid).abs() < 1e-3);
    assert_eq!(sunz_correct_pixel(10.0, 95.0, cfg), 0.0);
    assert_eq!(sunz_correct_pixel(10.0, 100.0, cfg), 0.0);
    assert!(sunz_correct_pixel(f32::NAN, 45.0, cfg).is_nan());

    let no_max = SunZenithConfig {
        correction_limit_deg: 88.0,
        max_sza_deg: None,
    };
    assert!((sunz_correct_pixel(10.0, 94.0, no_max) - at_lim).abs() < 1e-4);

    // Red-band cloud attenuation and high-zenith damping (default: disabled).
    assert_eq!(cloud_attenuation_weight(10.0, 20.0), 1.0);
    assert_eq!(cloud_attenuation_weight(20.0, 20.0), 1.0);
    assert!((cloud_attenuation_weight(60.0, 20.0) - 0.5).abs() < 1e-6);
    assert_eq!(cloud_attenuation_weight(100.0, 20.0), 0.0);

    let rcfg = RayleighConfig::default();
    assert_eq!(rcfg.reduce_strength, 0.0);
    assert_eq!(high_zenith_reduction(50.0, rcfg), 1.0);
    assert_eq!(high_zenith_reduction(90.0, rcfg), 1.0);

    let custom_rcfg = RayleighConfig {
        redband_threshold_pct: 20.0,
        reduce_lim_low_deg: 70.0,
        reduce_lim_high_deg: 95.0,
        reduce_strength: 0.6,
    };
    assert_eq!(high_zenith_reduction(50.0, custom_rcfg), 1.0);
    assert!((high_zenith_reduction(82.5, custom_rcfg) - 0.7).abs() < 1e-5);
    assert!((high_zenith_reduction(90.0, custom_rcfg) - 0.52).abs() < 1e-5);
    assert!((high_zenith_reduction(95.0, custom_rcfg) - 0.4).abs() < 1e-5);

    // Optical depth ordering: blue > green > red.
    let tau_b = analytic_rayleigh_optical_depth(0.4706);
    let tau_g = analytic_rayleigh_optical_depth(0.5100);
    let tau_r = analytic_rayleigh_optical_depth(0.6391);
    assert!(tau_b > tau_g && tau_g > tau_r && tau_r > 0.0);

    let b01 = BandKey::new("B01");
    let b02 = BandKey::new("B02");
    let b03 = BandKey::new("B03");

    // Missing LUT must fail cleanly in LutRequired mode with actionable instructions.
    let empty_dir = TempDir::new().unwrap();
    let err = RayleighBandSet::load_for_bands(
        SensorKind::Ahi,
        &[b01.clone(), b02.clone(), b03.clone()],
        "nonexistent-atm-test",
        RayleighMode::LutRequired,
        Some(empty_dir.path()),
        &[(b01.clone(), 0.4706), (b02.clone(), 0.5100), (b03.clone(), 0.6391)],
    )
    .expect_err("must fail when LUT missing");
    let msg = err.to_string();
    assert!(msg.contains("pyspectral_h5_to_rlut.py"), "msg={msg}");
    assert!(msg.contains("--sensor ahi"), "msg={msg}");
    assert!(msg.contains("RayleighMode::LutOrAnalytic"), "msg={msg}");
    assert!(!msg.contains("--rayleigh-fallback"), "msg={msg}");

    // Analytic fallback succeeds.
    let fallback = RayleighBandSet::load_for_bands(
        SensorKind::Ahi,
        &[b01.clone(), b02.clone(), b03.clone()],
        "nonexistent-atm-test",
        RayleighMode::LutOrAnalytic,
        Some(empty_dir.path()),
        &[(b01.clone(), 0.4706), (b02.clone(), 0.5100), (b03.clone(), 0.6391)],
    )
    .unwrap();
    assert!(fallback.used_analytic_fallback());
    let rb = fallback.get(&b01).unwrap().reflectance_pct(30.0, 20.0, 90.0);
    let rr = fallback.get(&b03).unwrap().reflectance_pct(30.0, 20.0, 90.0);
    assert!(rb > rr && rr > 0.0 && rb < 30.0);

    // Analytic fallback must also stay continuous across 90 deg.
    let a_pre = fallback.get(&b01).unwrap().reflectance_pct(89.9, 20.0, 90.0);
    let a_post = fallback.get(&b01).unwrap().reflectance_pct(90.1, 20.0, 90.0);
    assert!((a_pre - a_post).abs() < 1e-4);

    // Standalone rayleigh_corrected (without sunz_corrected) must still use SunZ-normalized
    // red reflectance for cloud attenuation at high solar zenith angle.
    let mut reg = RecipeRegistry::builtin().unwrap();
    reg.load_toml_str(
        r#"
[composites.rayleigh_only_tc]
type = "true_color"
modifiers = ["rayleigh_corrected"]
red   = { band = "B03" }
green = { band = "B02" }
blue  = { band = "B01" }
sharpen = { enabled = false }
"#,
    )
    .unwrap();
    let recipe = reg.get("rayleigh_only_tc").unwrap();
    let angles = composat::geo::TileAngles {
        width: 1,
        height: 1,
        sun_zenith: vec![75.0],
        sat_zenith: vec![20.0],
        relative_azimuth: vec![90.0],
        latitude: vec![0.0],
    };
    let raw_r = [20.7f32]; // 20.7 / cos(75 deg) ~= 80% SunZ-normalized cloud reflectance
    let raw_g = [40.0f32];
    let raw_b = [40.0f32];
    let mut bands = composat::compositor::BandTileMap::new();
    bands.insert(b03.clone(), &raw_r);
    bands.insert(b02.clone(), &raw_g);
    bands.insert(b01.clone(), &raw_b);
    let ctx = composat::compositor::CompositeContext {
        tile_width: 1,
        tile_height: 1,
        angles: Some(&angles),
        rayleigh: Some(&fallback),
        ..Default::default()
    };
    let mut scratch = composat::compositor::CompositeScratch::new();
    let mut out = [0u8; 4];
    composat::compositor::evaluate_composite_tile_with_context(
        recipe,
        &bands,
        ctx,
        PixelFormat::Rgba8,
        &mut scratch,
        &mut out,
    )
    .unwrap();
    let r_sunz = sunz_correct_pixel(raw_r[0], 75.0, SunZenithConfig::default());
    let ray_b = fallback.get(&b01).unwrap().reflectance_pct(75.0, 20.0, 90.0);
    let expected_b = raw_b[0] - ray_b * cloud_attenuation_weight(r_sunz, 20.0);
    let unnorm_b = raw_b[0] - ray_b * cloud_attenuation_weight(raw_r[0], 20.0);
    assert!(
        (scratch.b[0] - expected_b).abs() < 1e-4,
        "got {}, expected {expected_b}",
        scratch.b[0]
    );
    assert!(
        (scratch.b[0] - unnorm_b).abs() > 1.0,
        "standalone rayleigh_corrected should differ markedly from un-normalized cloud attenuation"
    );
}

#[test]
fn test_cira_and_piecewise_linear_stretches() {
    assert_eq!(cira_stretch_pixel(-5.0), 0.0);
    assert_eq!(cira_stretch_pixel(0.0), 0.0);
    assert_eq!(cira_stretch_pixel(2.23), 0.0);
    assert!(cira_stretch_pixel(f32::NAN).is_nan());

    let c10 = cira_stretch_pixel(10.0);
    let c50 = cira_stretch_pixel(50.0);
    let c100 = cira_stretch_pixel(100.0);
    assert!(0.0 < c10 && c10 < c50 && c50 < c100 && c100 <= 1.0);
    // Exact check for 10%: (log10(0.1) - log10(0.0223)) / ((1 - log10(0.0223)) * 0.75)
    let log_root = 0.0223f32.log10();
    let expected_10 = ((-1.0 - log_root) / ((1.0 - log_root) * 0.75)).clamp(0.0, 1.0);
    assert!((c10 - expected_10).abs() < 1e-6);

    let pw = PiecewiseLinearStretch::crefl_true_color();
    assert!((pw.apply_pixel(0.0) - 0.0).abs() < 1e-6);
    assert!((pw.apply_pixel(100.0) - 1.0).abs() < 1e-6);
    let knot25 = 25.0 / 255.0 * 100.0;
    assert!((pw.apply_pixel(knot25) - 90.0 / 255.0).abs() < 1e-5);
    assert!(pw.apply_pixel(f32::NAN).is_nan());

    // Validate TOML recipe loading of built-in `true_color` and custom `piecewise_linear`.
    let mut reg = RecipeRegistry::builtin().unwrap();
    let tc = reg.get("true_color").unwrap();
    assert_eq!(
        tc.required_bands(),
        vec!["B01", "B02", "B03", "B04"]
            .into_iter()
            .map(BandKey::from)
            .collect::<Vec<_>>()
    );
    assert!(tc.requires_angles());
    assert!(tc.sharpen_enabled());
    assert_eq!(
        tc.rayleigh_bands(),
        vec!["B01", "B02", "B03"]
            .into_iter()
            .map(BandKey::from)
            .collect::<Vec<_>>()
    );
    assert!(matches!(tc.kind, CompositeKind::TrueColor(_)));

    reg.load_toml_str(
        r#"
[composites.true_color_crefl]
type = "true_color"
description = "True color with Polar2Grid piecewise linear stretch"
red   = { band = "B03", modifiers = ["sunz_corrected", "rayleigh_corrected"] }
green = { kind = "hybrid_green", base = "B02", nir = "B04", fraction = 0.15, modifiers = ["sunz_corrected", "rayleigh_corrected"] }
blue  = { band = "B01", modifiers = ["sunz_corrected", "rayleigh_corrected"] }
sharpen = { enabled = true, high_res_band = "B03" }
enhancement = { kind = "piecewise_linear" }
"#,
    )
    .unwrap();
    assert!(reg.get("true_color_crefl").is_ok());

    // Invalid fraction rejected.
    let err = reg.load_toml_str(
        r#"
[composites.bad_tc]
type = "true_color"
red   = { band = "B03" }
green = { kind = "hybrid_green", base = "B02", nir = "B04", fraction = 1.5 }
blue  = { band = "B01" }
"#,
    );
    assert!(matches!(err, Err(ComposatError::Recipe(_))));
}

#[test]
fn test_true_color_hybrid_green_and_ratio_sharpening_end_to_end() {
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    let lut_dir = tmp.path().join("luts");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&lut_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    // Multi-res synthetic disk centered at sub-satellite point (daytime at 2026-12-25T02:20Z):
    // B03 (0.5 km): 64x64, B01/B02/B04 (1 km): 32x32 covering exact same extent.
    // 20466275 * 2 = 40932550 (1 km) and 81865100 (0.5 km).
    let w_hi = 64u16;
    let h_hi = 64u16;
    let w_lo = 32u16;
    let h_lo = 32u16;

    // Make B03 high-res bright at top-left pixel of each 2x2 cell to test ratio sharpening.
    let mut b03 = vec![20u16; (w_hi as usize) * (h_hi as usize)];
    for y in (0..h_hi as usize).step_by(2) {
        for x in (0..w_hi as usize).step_by(2) {
            b03[y * (w_hi as usize) + x] = 50; // 2x2 mean = 27.5, ratio = 50/27.5 = 1.818 -> clamped to 1.5!
        }
    }
    let b01 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    let b02 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    let mut b04 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    // Right half has strong NIR vegetation signal -> HybridGreen must lift G above B!
    for y in 0..h_lo as usize {
        for x in (w_lo as usize / 2)..(w_lo as usize) {
            b04[y * (w_lo as usize) + x] = 75;
        }
    }

    write_synth_vnir_bz2(&hsd_dir, "B01.DAT.bz2", 1, 0.4706, w_lo, h_lo, 40_932_550, 16.5, &b01);
    write_synth_vnir_bz2(&hsd_dir, "B02.DAT.bz2", 2, 0.5100, w_lo, h_lo, 40_932_550, 16.5, &b02);
    write_synth_vnir_bz2(&hsd_dir, "B03.DAT.bz2", 3, 0.6391, w_hi, h_hi, 81_865_100, 32.5, &b03);
    write_synth_vnir_bz2(&hsd_dir, "B04.DAT.bz2", 4, 0.8639, w_lo, h_lo, 40_932_550, 16.5, &b04);

    // Create constant-reflectance .rlut files so Rayleigh subtraction is deterministic.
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

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap().with_lut_dir(&lut_dir);

    // 1. 500 m true_color -> uses .rlut and enables RatioSharpenedRGB.
    let out_500 = out_dir.join("tc_500.tif");
    let rep_500 = scene
        .render(
            "true_color",
            &out_500,
            &RenderOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!((rep_500.width, rep_500.height), (64, 64));
    assert!(!rep_500.used_analytic_rayleigh);
    assert!(rep_500.sharpened);

    let img_500 = decode_u8_tiff(&out_500);
    let px = |x: usize, y: usize| -> &[u8] {
        let off = (y * 64 + x) * 4;
        &img_500[off..off + 4]
    };
    // Ratio sharpening makes (0,0) brighter than (1,0) on B channel and keeps alpha=255.
    assert_eq!(px(0, 0)[3], 255);
    assert!(px(0, 0)[2] > px(1, 0)[2], "expected sharpened blue px(0,0) > px(1,0): {:?} vs {:?}", px(0, 0), px(1, 0));
    // HybridGreen lifts green on the NIR-bright right half (x=48) vs left half (x=16).
    assert!(px(48, 32)[1] > px(16, 32)[1], "expected HybridGreen lift: {:?} vs {:?}", px(48, 32), px(16, 32));

    // 2. 1 km true_color -> automatically skips ratio sharpening.
    let out_1000 = out_dir.join("tc_1000.tif");
    let rep_1000 = scene
        .render(
            "true_color",
            &out_1000,
            &RenderOptions {
                native_resolution_m: Some(1000),
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!((rep_1000.width, rep_1000.height), (32, 32));
    assert!(!rep_1000.sharpened);

    // 3. Custom true_color_raw (SunZ only) works without .rlut files.
    let raw_recipe_path = tmp.path().join("tc_raw.toml");
    std::fs::write(
        &raw_recipe_path,
        r#"
[composites.true_color_raw]
type = "true_color"
native_resolution_m = 1000
red   = { band = "B03", modifiers = ["sunz_corrected"] }
green = { band = "B02", modifiers = ["sunz_corrected"] }
blue  = { band = "B01", modifiers = ["sunz_corrected"] }
sharpen = { enabled = false, high_res_band = "B03" }
enhancement = { kind = "linear", min = 0.0, max = 100.0, gamma = 1.0 }
"#,
    )
    .unwrap();
    let scene_no_lut = Scene::from_hsd_dir(&hsd_dir)
        .unwrap()
        .with_recipes_from_file(&raw_recipe_path)
        .unwrap();
    let out_raw = out_dir.join("tc_raw.tif");
    let rep_raw = scene_no_lut
        .render(
            "true_color_raw",
            &out_raw,
            &RenderOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!((rep_raw.width, rep_raw.height), (32, 32));
    assert!(!rep_raw.used_analytic_rayleigh);
    assert!(!rep_raw.sharpened);
}

#[test]
fn test_sunz_reducer_and_natural_color_blue_sharpening() {
    use composat::modifier::{sunz_reduce_pixel, SunZenithReducerConfig};

    let rcfg = SunZenithReducerConfig::default();
    assert_eq!(sunz_reduce_pixel(42.0, 50.0, rcfg), 42.0);
    assert_eq!(sunz_reduce_pixel(42.0, 79.9, rcfg), 42.0);
    let mid = sunz_reduce_pixel(42.0, 85.0, rcfg);
    assert!(mid > 0.0 && mid < 42.0, "mid={mid}");
    assert_eq!(sunz_reduce_pixel(42.0, 90.0, rcfg), 0.0);
    assert_eq!(sunz_reduce_pixel(42.0, 95.0, rcfg), 0.0);
    assert!(sunz_reduce_pixel(f32::NAN, 85.0, rcfg).is_nan());
    assert!(sunz_reduce_pixel(10.0, f32::NAN, rcfg).is_nan());

    // Natural color: R=B05, G=B04, B=B03 (high-res guide). Verify R and G are sharpened by B03.
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    let mut b03 = vec![20u16; 64 * 64];
    for y in (0..64).step_by(2) {
        for x in (0..64).step_by(2) {
            b03[y * 64 + x] = 50; // ratio clamped to 1.5
        }
    }
    let b04 = vec![25u16; 32 * 32];
    let b05 = vec![30u16; 32 * 32];
    write_synth_vnir_bz2(&hsd_dir, "B03.DAT.bz2", 3, 0.6391, 64, 64, 81_865_100, 32.5, &b03);
    write_synth_vnir_bz2(&hsd_dir, "B04.DAT.bz2", 4, 0.8639, 32, 32, 40_932_550, 16.5, &b04);
    write_synth_vnir_bz2(&hsd_dir, "B05.DAT.bz2", 5, 1.6100, 32, 32, 40_932_550, 16.5, &b05);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    let out_nat = out_dir.join("natural_color.tif");
    let rep = scene
        .render(
            "natural_color",
            &out_nat,
            &RenderOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!((rep.width, rep.height), (64, 64));
    assert!(rep.sharpened);

    let img = decode_u8_tiff(&out_nat);
    let px = |x: usize, y: usize| -> &[u8] {
        let off = (y * 64 + x) * 4;
        &img[off..off + 4]
    };
    assert_eq!(px(0, 0)[3], 255);
    assert!(
        px(0, 0)[0] > px(1, 0)[0] && px(0, 0)[1] > px(1, 0)[1],
        "expected B03 ratio sharpening on R & G: {:?} vs {:?}",
        px(0, 0),
        px(1, 0)
    );
}

#[test]
fn test_day_night_true_color_ir_and_geo_color_evaluation() {
    use composat::compositor::{
        evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
        NightBackground,
    };
    use composat::geo::TileAngles;
    use composat::AreaDefinition;

    let reg = RecipeRegistry::builtin().unwrap();
    let tcn = reg.get("true_color_with_night_ir").unwrap();
    let gc = reg.get("geo_color").unwrap();

    // 4 pixels:
    // 0: Daytime (SZA=30, lat=20)
    // 1: Nighttime warm clear with low cloud (B13=285, B07=280 -> BTD=5, SZA=110, lat=20)
    // 2: Nighttime cold high cloud (B13=200, B07=200 -> noisy B13<230, SZA=110, lat=20)
    // 3: Space mask (NaN angles)
    let b01 = [20.0f32, 0.0, 0.0, f32::NAN];
    let b02 = [25.0f32, 0.0, 0.0, f32::NAN];
    let b03 = [30.0f32, 0.0, 0.0, f32::NAN];
    let b04 = [40.0f32, 0.0, 0.0, f32::NAN]; // also tests NDVIHybridGreen zero-denom at night
    let b07 = [285.0f32, 280.0, 200.0, f32::NAN];
    let b13 = [285.0f32, 285.0, 200.0, f32::NAN];
    let b15 = [283.0f32, 283.0, 200.0, f32::NAN];

    let mut map = BandTileMap::new();
    map.insert(BandKey::new("B01"), &b01);
    map.insert(BandKey::new("B02"), &b02);
    map.insert(BandKey::new("B03"), &b03);
    map.insert(BandKey::new("B04"), &b04);
    map.insert(BandKey::new("B07"), &b07);
    map.insert(BandKey::new("B13"), &b13);
    map.insert(BandKey::new("B15"), &b15);

    let angles = TileAngles {
        width: 4,
        height: 1,
        sun_zenith: vec![30.0, 110.0, 110.0, f32::NAN],
        sat_zenith: vec![15.0, 15.0, 15.0, f32::NAN],
        relative_azimuth: vec![90.0, 90.0, 90.0, f32::NAN],
        latitude: vec![20.0, 20.0, 20.0, f32::NAN],
    };

    let b01_k = BandKey::new("B01");
    let b02_k = BandKey::new("B02");
    let b03_k = BandKey::new("B03");
    let ray = RayleighBandSet::load_for_bands(
        SensorKind::Ahi,
        &[b01_k.clone(), b02_k.clone(), b03_k.clone()],
        "us-standard",
        RayleighMode::LutOrAnalytic,
        None,
        &[
            (b01_k, 0.4706),
            (b02_k, 0.5100),
            (b03_k, 0.6391),
        ],
    )
    .unwrap();

    // Provide a bright amber night background image so night clear pixels reflect it.
    let area = AreaDefinition::from_proj4("bg_test", "EPSG:4326", 4, 1, [100.0, 19.0, 104.0, 21.0])
        .unwrap();
    let bg = NightBackground::from_rgb(
        2,
        2,
        [-180.0, -90.0, 180.0, 90.0],
        vec![200, 100, 20, 200, 100, 20, 200, 100, 20, 200, 100, 20],
    )
    .unwrap();

    let ctx = CompositeContext {
        tile_width: 4,
        tile_height: 1,
        angles: Some(&angles),
        rayleigh: Some(&ray),
        enable_sharpen: false,
        target_area: Some(&area),
        tile_origin: (0, 0),
        night_background: Some(&bg),
        nir_wavelength_um: 3.885,
    };

    let mut scratch = CompositeScratch::new();
    let mut out_tcn = vec![0u8; 4 * 4];
    evaluate_composite_tile_with_context(tcn, &map, ctx, PixelFormat::Rgba8, &mut scratch, &mut out_tcn)
        .unwrap();
    // Day pixel opaque & non-zero.
    assert_eq!(out_tcn[3], 255);
    assert!(out_tcn[0] > 50 && out_tcn[1] > 50 && out_tcn[2] > 50);
    // Night warm clear pixel shows amber night background tint (R > B).
    assert_eq!(out_tcn[4 + 3], 255);
    assert!(out_tcn[4] > out_tcn[6], "expected amber bg tint: {:?}", &out_tcn[4..8]);
    // Night cold cloud pixel is bright white.
    assert_eq!(out_tcn[8 + 3], 255);
    assert!(out_tcn[8] > 230 && out_tcn[9] > 230 && out_tcn[10] > 230);
    // Space mask pixel transparent.
    assert_eq!(&out_tcn[12..16], &[0, 0, 0, 0]);

    let mut out_gc = vec![0u8; 4 * 4];
    evaluate_composite_tile_with_context(gc, &map, ctx, PixelFormat::Rgba8, &mut scratch, &mut out_gc)
        .unwrap();
    assert_eq!(out_gc[3], 255);
    // Night low cloud (BTD=5, B13=285) should be pale blue (B > R) over amber bg.
    assert_eq!(out_gc[4 + 3], 255);
    assert!(
        out_gc[6] > out_gc[4],
        "expected pale-blue low cloud in geo_color: {:?}",
        &out_gc[4..8]
    );
    // Night cold cloud (B13=200 < 230) must suppress blue low-cloud layer and appear opaque white/gray.
    assert_eq!(out_gc[8 + 3], 255);
    assert!(
        out_gc[8] > 200 && out_gc[8] == out_gc[9] && out_gc[9] == out_gc[10],
        "expected neutral cold high cloud: {:?}",
        &out_gc[8..12]
    );
    // Space mask transparent.
    assert_eq!(&out_gc[12..16], &[0, 0, 0, 0]);
}

#[test]
fn test_nir_reflectance_39um_and_radiance_calibration_target() {
    use composat::band::{CalibrationTarget, PhysicalQuantity};
    use composat::modifier::{nir_reflectance_pixel, NirReflectanceConfig};
    use composat::reader::hsd::{Calibrator, HsdDataset};
    use composat::CalibMode;

    let cfg = NirReflectanceConfig::default();
    let warm_refl = nir_reflectance_pixel(290.0, 270.0, Some(255.0), 45.0, 3.8289, cfg);
    assert!(
        warm_refl.is_finite() && warm_refl > 5.0 && warm_refl < 30.0,
        "warm_refl={warm_refl}"
    );
    let cold_ice = nir_reflectance_pixel(230.0, 225.0, Some(220.0), 45.0, 3.8289, cfg);
    assert!(cold_ice.is_finite() && cold_ice < 1.0, "cold_ice={cold_ice}");
    assert!(nir_reflectance_pixel(290.0, 270.0, Some(255.0), 95.0, 3.8289, cfg).is_nan());
    assert!(nir_reflectance_pixel(f32::NAN, 270.0, None, 45.0, 3.8289, cfg).is_nan());

    // Verify CalibrationTarget::Radiance returns raw gain*count+offset instead of albedo/BT.
    let tmp = TempDir::new().unwrap();
    let b06 = [250u16; 16];
    write_synth_vnir_bz2(tmp.path(), "B06.DAT.bz2", 6, 2.257, 4, 4, 20_466_275, 2.5, &b06);
    let ds = HsdDataset::from_dir(tmp.path()).unwrap();
    let hdr = ds
        .band(&BandKey::new("B06"))
        .unwrap()
        .first_header();
    let cal_phys = Calibrator::from_header(hdr, CalibMode::Nominal).unwrap();
    let cal_rad =
        Calibrator::from_header_with_target(hdr, CalibMode::Nominal, CalibrationTarget::Radiance)
            .unwrap();
    assert_eq!(cal_phys.quantity(), PhysicalQuantity::ReflectancePercent);
    assert_eq!(cal_rad.quantity(), PhysicalQuantity::Radiance);
    // Synth VNIR header has gain=0.01, offset=0.0, rad_to_albedo=1.0 -> count 250:
    // rad = 2.5, physical albedo % = 250.0.
    assert!((cal_rad.calibrate_pixel_exact(250) - 2.5).abs() < 1e-5);
    assert!((cal_phys.calibrate_pixel_exact(250) - 250.0).abs() < 1e-4);
}

#[test]
fn test_synthetic_green_recipe_and_compositor() {
    use composat::compositor::{
        evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
    };
    use composat::enhancer::quantize_unit_to_u8;
    use composat::geo::TileAngles;

    let mut reg = RecipeRegistry::builtin_for(SensorKind::Abi).unwrap();
    reg.load_toml_str(
        r#"
[composites.true_color]
type = "true_color"
description = "GOES ABI synthetic green true color"
atmosphere = "us-standard"
red   = { band = "C02", modifiers = ["sunz_corrected", "rayleigh_corrected"] }
green = { kind = "synthetic_green", red = "C02", nir = "C03", blue = "C01", weights = [0.45, 0.10, 0.45], modifiers = ["sunz_corrected", "rayleigh_corrected"] }
blue  = { band = "C01", modifiers = ["sunz_corrected", "rayleigh_corrected"] }
sharpen = { enabled = false, high_res_band = "C02" }
enhancement = { kind = "linear", min = 0.0, max = 100.0, gamma = 1.0 }
"#,
    )
    .unwrap();

    let tc = reg.get("true_color").unwrap();
    let c01 = BandKey::new("C01");
    let c02 = BandKey::new("C02");
    let c03 = BandKey::new("C03");
    assert_eq!(tc.required_bands(), vec![c01.clone(), c02.clone(), c03.clone()]);
    // NIR band C03 must NOT require Rayleigh LUT.
    assert_eq!(tc.rayleigh_bands(), vec![c01.clone(), c02.clone()]);

    // Write ABI-prefixed .rlut files and verify RayleighBandSet::load_for_bands(SensorKind::Abi, ...).
    let tmp = TempDir::new().unwrap();
    for (band, val) in [("C01", 4.0f32), ("C02", 2.0f32)] {
        let lut = RayleighLut::new(
            "us-standard",
            "abi",
            band,
            0,
            vec![1.0, 5.0],
            vec![1.0, 5.0],
            vec![0.0, 180.0],
            vec![val; 8],
        )
        .unwrap();
        lut.write_to_file(tmp.path().join(format!("abi_{band}_us-standard.rlut")))
            .unwrap();
    }
    let ray = RayleighBandSet::load_for_bands(
        SensorKind::Abi,
        &[c01.clone(), c02.clone()],
        "us-standard",
        RayleighMode::LutRequired,
        Some(tmp.path()),
        &[(c01.clone(), 0.470), (c02.clone(), 0.640)],
    )
    .unwrap();
    assert!(!ray.used_analytic_fallback());

    // SunZ = 0 deg -> cos(sunz) = 1.0; R=20 (ray=2 -> 18), B=16 (ray=4 -> 12), NIR=50 (no ray -> 50).
    // Synthetic green = 0.45 * 18 + 0.10 * 50 + 0.45 * 12 = 8.1 + 5.0 + 5.4 = 18.5.
    let c01_px = [16.0f32];
    let c02_px = [20.0f32];
    let c03_px = [50.0f32];
    let mut map = BandTileMap::new();
    map.insert(c01, &c01_px);
    map.insert(c02, &c02_px);
    map.insert(c03, &c03_px);

    let angles = TileAngles {
        width: 1,
        height: 1,
        sun_zenith: vec![0.0],
        sat_zenith: vec![0.0],
        relative_azimuth: vec![0.0],
        latitude: vec![0.0],
    };
    let ctx = CompositeContext {
        tile_width: 1,
        tile_height: 1,
        angles: Some(&angles),
        rayleigh: Some(&ray),
        enable_sharpen: false,
        target_area: None,
        tile_origin: (0, 0),
        night_background: None,
        nir_wavelength_um: 3.9,
    };
    let mut scratch = CompositeScratch::new();
    let mut out = [0u8; 4];
    evaluate_composite_tile_with_context(tc, &map, ctx, PixelFormat::Rgba8, &mut scratch, &mut out)
        .unwrap();

    assert_eq!(out[0], quantize_unit_to_u8(18.0 / 100.0));
    assert_eq!(out[1], quantize_unit_to_u8(18.5 / 100.0));
    assert_eq!(out[2], quantize_unit_to_u8(12.0 / 100.0));
    assert_eq!(out[3], 255);
}

#[test]
fn test_scene_caches_rayleigh_luts_and_reuses_across_calls() {
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    let lut_dir = tmp.path().join("luts");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&lut_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    let w_hi = 64u16;
    let h_hi = 64u16;
    let w_lo = 32u16;
    let h_lo = 32u16;
    let b01 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    let b02 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    let b03 = vec![20u16; (w_hi as usize) * (h_hi as usize)];
    let b04 = vec![25u16; (w_lo as usize) * (h_lo as usize)];

    write_synth_vnir_bz2(&hsd_dir, "B01.DAT.bz2", 1, 0.4706, w_lo, h_lo, 40_932_550, 16.5, &b01);
    write_synth_vnir_bz2(&hsd_dir, "B02.DAT.bz2", 2, 0.5100, w_lo, h_lo, 40_932_550, 16.5, &b02);
    write_synth_vnir_bz2(&hsd_dir, "B03.DAT.bz2", 3, 0.6391, w_hi, h_hi, 81_865_100, 32.5, &b03);
    write_synth_vnir_bz2(&hsd_dir, "B04.DAT.bz2", 4, 0.8639, w_lo, h_lo, 40_932_550, 16.5, &b04);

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

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap().with_lut_dir(&lut_dir);
    let base_opts = RenderOptions {
        layout: TiffLayout::Tiled {
            tile_width: 32,
            tile_height: 32,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        rayleigh_mode: RayleighMode::LutRequired,
        threads: 2,
        ..Default::default()
    };

    let out1 = out_dir.join("out1.tif");
    let rep1 = scene.render("true_color", &out1, &base_opts).unwrap();
    assert!(!rep1.used_analytic_rayleigh);
    let expected_img = decode_u8_tiff(&out1);

    // Overwrite all .rlut files with corrupt bytes; any subsequent disk read fails immediately.
    for band in ["B01", "B02", "B03"] {
        std::fs::write(lut_dir.join(format!("ahi_{band}_us-standard.rlut")), b"CORRUPT").unwrap();
    }

    // Consecutive render() calls with cached LUTs and same pool size.
    let out2 = out_dir.join("out2.tif");
    let out3 = out_dir.join("out3.tif");
    let batch_reports = [
        scene.render("true_color", &out2, &base_opts).unwrap(),
        scene.render("true_color", &out3, &base_opts).unwrap(),
    ];
    for rep in &batch_reports {
        assert!(!rep.used_analytic_rayleigh);
        assert_eq!(decode_u8_tiff(&rep.output_path), expected_img);
    }

    // render() with a different thread count still reuses cached LUTs.
    let out4 = out_dir.join("out4.tif");
    let rep4 = scene
        .render(
            "true_color",
            &out4,
            &RenderOptions {
                threads: 3,
                ..base_opts.clone()
            },
        )
        .unwrap();
    assert!(!rep4.used_analytic_rayleigh);
    assert_eq!(decode_u8_tiff(&out4), expected_img);

    // Switching RayleighMode bypasses LutRequired cache entries.
    let out_analytic = out_dir.join("out_analytic.tif");
    let rep_analytic = scene
        .render(
            "true_color",
            &out_analytic,
            &RenderOptions {
                rayleigh_mode: RayleighMode::AnalyticOnly,
                ..base_opts.clone()
            },
        )
        .unwrap();
    assert!(rep_analytic.used_analytic_rayleigh);

    // clear_cache() invalidates the Rayleigh LUT cache so the corrupt files on disk are hit.
    scene.clear_cache();
    let out_after_clear = out_dir.join("out_after_clear.tif");
    let err = scene.render("true_color", &out_after_clear, &base_opts);
    assert!(err.is_err(), "expected error reading corrupted .rlut after clear_cache()");
}

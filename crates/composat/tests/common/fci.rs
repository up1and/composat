//! Synthetic MTG FCI L1c HDF5 chunk builders for FCI integration tests.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use hdf5_writer::{
    AttributeBuilder, DatasetBuilder, FilterDescription, Hdf5Builder, WriteOptions, FILTER_DEFLATE,
};

pub const NC_FILL_F32: f64 = 9.969_209_97e36;

pub struct FciChannelSpec<'a> {
    pub name: &'a str,
    pub dn_u16: Option<&'a [u16]>,
    pub scale_factor: f64,
    pub add_offset: f64,
    pub warm_scale: f64,
    pub warm_offset: f64,
    pub valid_max: i64,
    pub cold_max: i64,
    pub irrad: f64,
    pub bt_coeffs: Option<[f64; 5]>, // [vc, a, b, c1, c2]
    pub uconv: f64,
    pub include_extra_calib: bool,
}

pub struct FciChunkSpec<'a> {
    pub platform: &'a str,
    pub product_id: &'a str,
    pub width: usize,
    pub full_height: usize,
    pub start_row_1: usize,
    pub end_row_1: usize,
    pub step_rad: f64,
    pub y_scale_sign: f64,
    pub chunked_deflate: bool,
    pub signed_i16: bool,
    pub scale_factor: f64,
    pub add_offset: f64,
    pub warm_scale: f64,
    pub fill_value: i64,
    pub valid_range: [i64; 2],
    pub x_valid_range: Option<[i64; 2]>,
    pub y_valid_range: Option<[i64; 2]>,
    pub pos_row_override: Option<(f64, Option<f64>)>,
    pub time_vals: Vec<f64>,
    pub time_fill: Option<f64>,
    pub esd: Option<(Vec<f64>, &'a str, Option<f64>)>,
}

impl Default for FciChunkSpec<'_> {
    fn default() -> Self {
        Self {
            platform: "MTI1",
            product_id: "FCI-1C-RRAD-FDHSI-FD",
            width: 16,
            full_height: 12,
            start_row_1: 1,
            end_row_1: 4,
            step_rad: 2.794_357_632_339_99e-5,
            y_scale_sign: 1.0,
            chunked_deflate: false,
            signed_i16: false,
            scale_factor: 0.007,
            add_offset: -1.4,
            warm_scale: 0.0,
            fill_value: 65_535,
            valid_range: [0, 4095],
            x_valid_range: None,
            y_valid_range: None,
            pos_row_override: None,
            time_vals: vec![819_104_640.0],
            time_fill: None,
            esd: None,
        }
    }
}

fn add_fci_channel(
    mut fb: Hdf5Builder,
    spec: &FciChunkSpec<'_>,
    ch: &FciChannelSpec<'_>,
) -> Hdf5Builder {
    let chunk_h = spec.end_row_1 - spec.start_row_1 + 1;
    let x_raw: Vec<i16> = (1..=spec.width).map(|i| i as i16).collect();
    let y_raw: Vec<i16> = (spec.start_row_1..=spec.end_row_1).map(|i| i as i16).collect();
    let half_w = 0.5 * ((spec.width + 1) as f64) * spec.step_rad;
    let half_h = 0.5 * ((spec.full_height + 1) as f64) * spec.step_rad;
    let y_scale = spec.y_scale_sign * spec.step_rad;
    let y_off = if y_scale > 0.0 { -half_h } else { half_h };
    let x_vr = spec.x_valid_range.unwrap_or([1, spec.width as i64]);
    let y_vr = spec.y_valid_range.unwrap_or([1, spec.full_height as i64]);
    let p = format!("data/{}/measured", ch.name);

    let mut rad_ds = if spec.signed_i16 {
        let dn = vec![100_i16; chunk_h * spec.width];
        DatasetBuilder::typed_data(
            format!("{p}/effective_radiance"),
            vec![chunk_h as u64, spec.width as u64],
            &dn,
        )
        .unwrap()
    } else {
        let owned;
        let dn = match ch.dn_u16 {
            Some(slice) => slice,
            None => {
                owned = vec![100_u16; chunk_h * spec.width];
                &owned
            }
        };
        DatasetBuilder::typed_data(
            format!("{p}/effective_radiance"),
            vec![chunk_h as u64, spec.width as u64],
            dn,
        )
        .unwrap()
    };
    if spec.chunked_deflate {
        rad_ds = rad_ds
            .chunked(vec![chunk_h.min(4) as u64, spec.width.min(8) as u64])
            .filter(FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![1],
            });
    }
    rad_ds = rad_ds
        .attribute(AttributeBuilder::scalar("scale_factor", ch.scale_factor).unwrap())
        .attribute(AttributeBuilder::scalar("add_offset", ch.add_offset).unwrap())
        .attribute(AttributeBuilder::scalar("_FillValue", spec.fill_value).unwrap())
        .attribute(AttributeBuilder::vector("valid_range", &[spec.valid_range[0], ch.valid_max]).unwrap());
    if ch.include_extra_calib {
        rad_ds = rad_ds
            .attribute(AttributeBuilder::scalar("warm_scale_factor", ch.warm_scale).unwrap())
            .attribute(AttributeBuilder::scalar("warm_add_offset", ch.warm_offset).unwrap())
            .attribute(AttributeBuilder::vector("valid_cold_range", &[0_i64, ch.cold_max]).unwrap());
    }

    let mut end_row_ds = match spec.pos_row_override {
        Some((val, _)) => DatasetBuilder::typed_data(format!("{p}/end_position_row"), vec![1], &[val]).unwrap(),
        None => DatasetBuilder::typed_data(
            format!("{p}/end_position_row"),
            vec![1],
            &[spec.end_row_1 as u16],
        )
        .unwrap(),
    };
    if let Some((_, Some(fill))) = spec.pos_row_override {
        end_row_ds = end_row_ds.attribute(AttributeBuilder::scalar("_FillValue", fill).unwrap());
    }

    fb = fb
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/start_position_row"),
                vec![1],
                &[spec.start_row_1 as u16],
            )
            .unwrap(),
        )
        .dataset(end_row_ds)
        .dataset(
            DatasetBuilder::typed_data(format!("{p}/x"), vec![spec.width as u64], &x_raw)
                .unwrap()
                .attribute(AttributeBuilder::scalar("scale_factor", -spec.step_rad).unwrap())
                .attribute(AttributeBuilder::scalar("add_offset", half_w).unwrap())
                .attribute(AttributeBuilder::vector("valid_range", &x_vr).unwrap()),
        )
        .dataset(
            DatasetBuilder::typed_data(format!("{p}/y"), vec![chunk_h as u64], &y_raw)
                .unwrap()
                .attribute(AttributeBuilder::scalar("scale_factor", y_scale).unwrap())
                .attribute(AttributeBuilder::scalar("add_offset", y_off).unwrap())
                .attribute(AttributeBuilder::vector("valid_range", &y_vr).unwrap()),
        )
        .dataset(rad_ds)
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/channel_effective_solar_irradiance"),
                vec![1],
                &[ch.irrad],
            )
            .unwrap()
            .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
        )
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/radiance_unit_conversion_coefficient"),
                vec![1],
                &[ch.uconv],
            )
            .unwrap()
            .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
        );

    if let Some([vc, a, b, c1, c2]) = ch.bt_coeffs {
        for (k, v) in [
            ("radiance_to_bt_conversion_coefficient_wavenumber", vc),
            ("radiance_to_bt_conversion_coefficient_a", a),
            ("radiance_to_bt_conversion_coefficient_b", b),
            ("radiance_to_bt_conversion_constant_c1", c1),
            ("radiance_to_bt_conversion_constant_c2", c2),
        ] {
            fb = fb.dataset(
                DatasetBuilder::typed_data(format!("{p}/{k}"), vec![1], &[v])
                    .unwrap()
                    .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
            );
        }
    }
    fb
}

fn write_fci_channels(path: &Path, spec: &FciChunkSpec<'_>, channels: &[FciChannelSpec<'_>]) {
    let mut time_ds = DatasetBuilder::typed_data(
        "time",
        vec![spec.time_vals.len() as u64],
        &spec.time_vals,
    )
    .unwrap();
    if let Some(fill) = spec.time_fill {
        time_ds = time_ds.attribute(AttributeBuilder::scalar("_FillValue", fill).unwrap());
    }

    let mut fb = Hdf5Builder::new()
        .attribute(AttributeBuilder::fixed_string("platform", spec.platform))
        .attribute(AttributeBuilder::fixed_string("product_id", spec.product_id))
        .attribute(AttributeBuilder::fixed_string("time_coverage_start", "20251215090400"))
        .attribute(AttributeBuilder::fixed_string("time_coverage_end", "20251215090400"))
        .dataset(time_ds)
        .dataset(
            DatasetBuilder::typed_data("data/mtg_geos_projection", vec![1], &[0_i32])
                .unwrap()
                .attribute(AttributeBuilder::scalar("longitude_of_projection_origin", 0.0_f64).unwrap())
                .attribute(AttributeBuilder::scalar("perspective_point_height", 35_786_400.0_f64).unwrap())
                .attribute(AttributeBuilder::scalar("semi_major_axis", 6_378_137.0_f64).unwrap())
                .attribute(AttributeBuilder::scalar("semi_minor_axis", 6_356_752.31424518_f64).unwrap())
                .attribute(AttributeBuilder::fixed_string("sweep_angle_axis", "y")),
        );

    if let Some((ref vals, units, fill_opt)) = spec.esd {
        let mut esd_ds = DatasetBuilder::typed_data(
            "state/celestial/earth_sun_distance",
            vec![vals.len() as u64],
            vals,
        )
        .unwrap()
        .attribute(AttributeBuilder::fixed_string("units", units));
        if let Some(fill) = fill_opt {
            esd_ds = esd_ds.attribute(AttributeBuilder::scalar("_FillValue", fill).unwrap());
        }
        fb = fb.dataset(esd_ds);
    }

    for ch in channels {
        fb = add_fci_channel(fb, spec, ch);
    }

    let bytes = fb
        .into_plan()
        .expect("plan synthetic FCI HDF5 chunk")
        .encode(WriteOptions::default())
        .expect("encode synthetic FCI HDF5 chunk");
    std::fs::write(path, bytes).expect("write synthetic FCI HDF5 chunk");
}

pub fn write_vis06_chunk(dir: &Path, name: &str, spec: &FciChunkSpec<'_>) -> PathBuf {
    let path = dir.join(name);
    let ch = FciChannelSpec {
        name: "vis_06",
        dn_u16: None,
        scale_factor: spec.scale_factor,
        add_offset: spec.add_offset,
        warm_scale: spec.warm_scale,
        warm_offset: 0.0,
        valid_max: spec.valid_range[1],
        cold_max: 4095,
        irrad: 65.7,
        bt_coeffs: None,
        uconv: 24.666,
        include_extra_calib: true,
    };
    write_fci_channels(&path, spec, &[ch]);
    path
}

#[allow(clippy::too_many_arguments)]
pub fn write_synth_fci_3band_chunk(
    path: &Path,
    width: usize,
    full_height: usize,
    start_row_1: usize,
    end_row_1: usize,
    step_rad: f64,
    time_sec: f64,
    esd_km: f64,
    vis06_dn: &[u16],
    ir38_dn: &[u16],
    ir105_dn: &[u16],
) {
    let chunk_h = end_row_1 - start_row_1 + 1;
    assert_eq!(vis06_dn.len(), chunk_h * width);
    assert_eq!(ir38_dn.len(), chunk_h * width);
    assert_eq!(ir105_dn.len(), chunk_h * width);

    let spec = FciChunkSpec {
        width,
        full_height,
        start_row_1,
        end_row_1,
        step_rad,
        chunked_deflate: true,
        time_vals: vec![time_sec],
        esd: Some((vec![esd_km], "km", None)),
        ..Default::default()
    };
    let channels = [
        FciChannelSpec {
            name: "vis_06",
            dn_u16: Some(vis06_dn),
            scale_factor: 0.007,
            add_offset: -1.4,
            warm_scale: 0.0,
            warm_offset: 0.0,
            valid_max: 4095,
            cold_max: 4095,
            irrad: 65.7,
            bt_coeffs: Some([NC_FILL_F32; 5]),
            uconv: 24.666,
            include_extra_calib: true,
        },
        FciChannelSpec {
            name: "ir_38",
            dn_u16: Some(ir38_dn),
            scale_factor: 0.0012,
            add_offset: -0.25,
            warm_scale: 0.024,
            warm_offset: -94.0,
            valid_max: 8191,
            cold_max: 4095,
            irrad: 15.37,
            bt_coeffs: Some([2644.33, 0.9967, 2.2584, 1.191_042_97e-5, 1.438_774_94]),
            uconv: 0.6972,
            include_extra_calib: true,
        },
        FciChannelSpec {
            name: "ir_105",
            dn_u16: Some(ir105_dn),
            scale_factor: 0.0528,
            add_offset: -10.77,
            warm_scale: 1.0,
            warm_offset: 0.0,
            valid_max: 4095,
            cold_max: 4095,
            irrad: NC_FILL_F32,
            bt_coeffs: Some([949.97, 0.9990, 0.3644, 1.191_042_97e-5, 1.438_774_94]),
            uconv: 0.08997,
            include_extra_calib: true,
        },
    ];
    write_fci_channels(path, &spec, &channels);
}

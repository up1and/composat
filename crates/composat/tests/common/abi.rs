//! Synthetic GOES-19 ABI L1b HDF5 builder for ABI integration tests.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use hdf5_writer::{
    AttributeBuilder, DatasetBuilder, FilterDescription, Hdf5Builder, WriteOptions, FILTER_DEFLATE,
};

pub const NC_FILL_FLOAT: f32 = 9.969_21e36;

pub struct AbiBaseSpec<'a> {
    pub band_id: i32,
    pub wavelength_um: f64,
    pub width: usize,
    pub height: usize,
    pub chunk_hw: Option<(usize, usize)>,
    pub rad_data: &'a [i16],
    pub scale_factor: f64,
    pub add_offset: f64,
    pub fill_value: i64,
    pub valid_range: [i64; 2],
    pub units: &'a str,
    pub step_rad: f64,
}

impl<'a> AbiBaseSpec<'a> {
    pub fn unchunked(band_id: i32, wavelength_um: f64, rad_data: &'a [i16], scale_factor: f64, add_offset: f64, units: &'a str) -> Self {
        Self {
            band_id,
            wavelength_um,
            width: 8,
            height: 8,
            chunk_hw: None,
            rad_data,
            scale_factor,
            add_offset,
            fill_value: -1,
            valid_range: [0, 4095],
            units,
            step_rad: 0.000_056,
        }
    }
}

pub fn base_abi_builder(spec: &AbiBaseSpec<'_>) -> Hdf5Builder {
    let x_raw: Vec<i16> = (0..spec.width).map(|i| i as i16).collect();
    let y_raw: Vec<i16> = (0..spec.height).map(|i| i as i16).collect();
    let x_offset = -0.5 * ((spec.width - 1) as f64) * spec.step_rad;
    let y_offset = 0.5 * ((spec.height - 1) as f64) * spec.step_rad;

    let mut rad_ds = DatasetBuilder::typed_data(
        "Rad",
        vec![spec.height as u64, spec.width as u64],
        spec.rad_data,
    )
    .unwrap();
    if let Some((ch, cw)) = spec.chunk_hw {
        rad_ds = rad_ds
            .chunked(vec![ch as u64, cw as u64])
            .filter(FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![1],
            });
    }
    rad_ds = rad_ds
        .attribute(AttributeBuilder::scalar("scale_factor", spec.scale_factor).unwrap())
        .attribute(AttributeBuilder::scalar("add_offset", spec.add_offset).unwrap())
        .attribute(AttributeBuilder::scalar("_FillValue", spec.fill_value).unwrap())
        .attribute(AttributeBuilder::vector("valid_range", &spec.valid_range).unwrap())
        .attribute(AttributeBuilder::fixed_string("_Unsigned", "true"))
        .attribute(AttributeBuilder::fixed_string("units", spec.units));

    Hdf5Builder::new()
        .attribute(AttributeBuilder::fixed_string("platform_ID", "G19"))
        .attribute(AttributeBuilder::fixed_string("scene_id", "Full Disk"))
        .dataset(DatasetBuilder::typed_data("band_id", vec![1], &[spec.band_id]).unwrap())
        .dataset(
            DatasetBuilder::typed_data("band_wavelength", vec![1], &[spec.wavelength_um]).unwrap(),
        )
        // 2026-04-10T04:05:00Z = 829065900 seconds since 2000-01-01T12:00:00Z (J2000 noon)
        .dataset(DatasetBuilder::typed_data("t", vec![1], &[829_065_900.0_f64]).unwrap())
        .dataset(
            DatasetBuilder::typed_data("x", vec![spec.width as u64], &x_raw)
                .unwrap()
                .attribute(AttributeBuilder::scalar("scale_factor", spec.step_rad).unwrap())
                .attribute(AttributeBuilder::scalar("add_offset", x_offset).unwrap())
                .attribute(AttributeBuilder::fixed_string("units", "rad")),
        )
        .dataset(
            DatasetBuilder::typed_data("y", vec![spec.height as u64], &y_raw)
                .unwrap()
                .attribute(AttributeBuilder::scalar("scale_factor", -spec.step_rad).unwrap())
                .attribute(AttributeBuilder::scalar("add_offset", y_offset).unwrap())
                .attribute(AttributeBuilder::fixed_string("units", "rad")),
        )
        .dataset(
            DatasetBuilder::typed_data("goes_imager_projection", vec![1], &[0_i32])
                .unwrap()
                .attribute(
                    AttributeBuilder::scalar("longitude_of_projection_origin", -75.0_f64).unwrap(),
                )
                .attribute(
                    AttributeBuilder::scalar("perspective_point_height", 35_786_023.0_f64).unwrap(),
                )
                .attribute(AttributeBuilder::scalar("semi_major_axis", 6_378_137.0_f64).unwrap())
                .attribute(
                    AttributeBuilder::scalar("semi_minor_axis", 6_356_752.31414_f64).unwrap(),
                )
                .attribute(AttributeBuilder::fixed_string("sweep_angle_axis", "x")),
        )
        .dataset(rad_ds)
}

pub fn with_scalar_f64(fb: Hdf5Builder, name: &str, value: f64, fill: Option<f64>) -> Hdf5Builder {
    let mut ds = DatasetBuilder::typed_data(name, vec![1], &[value]).unwrap();
    if let Some(fv) = fill {
        ds = ds.attribute(AttributeBuilder::scalar("_FillValue", fv).unwrap());
    }
    fb.dataset(ds)
}

pub fn with_planck(fb: Hdf5Builder, fk1: f64, fk2: f64, bc1: Option<f64>, bc2: f64) -> Hdf5Builder {
    let fb = with_scalar_f64(with_scalar_f64(fb, "planck_fk1", fk1, None), "planck_fk2", fk2, None);
    let fb = if let Some(v) = bc1 {
        with_scalar_f64(fb, "planck_bc1", v, None)
    } else {
        fb
    };
    with_scalar_f64(fb, "planck_bc2", bc2, None)
}

pub fn write_abi_file(
    dir: &Path,
    name: &str,
    spec: &AbiBaseSpec<'_>,
    extra: impl FnOnce(Hdf5Builder) -> Hdf5Builder,
) -> PathBuf {
    let path = dir.join(name);
    let fb = extra(base_abi_builder(spec));
    let bytes = fb
        .into_plan()
        .expect("plan synthetic ABI HDF5 file")
        .encode(WriteOptions::default())
        .expect("encode synthetic ABI HDF5 file");
    std::fs::write(&path, bytes).expect("write synthetic ABI HDF5 file");
    path
}

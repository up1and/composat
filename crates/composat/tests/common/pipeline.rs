//! Minimal tile evaluation fixture unifying `BandTileMap`, `TileAngles`,
//! `CompositeContext`, and `CompositeScratch` for pipeline integration tests.

use composat::compositor::{
    evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
};
use composat::geo::TileAngles;
use composat::modifier::RayleighBandSet;
use composat::recipe::CompositeRecipe;
use composat::{BandKey, PixelFormat, Result};

pub struct TestTileEnv<'a> {
    pub width: usize,
    pub height: usize,
    pub angles: TileAngles,
    pub rayleigh: Option<&'a RayleighBandSet>,
    pub enable_sharpen: bool,
    pub nir_wavelength_um: f64,
    pub sun_earth_distance_au: f64,
    pub guide_wavelength_um: Option<f64>,
}

impl<'a> TestTileEnv<'a> {
    pub fn uniform(width: usize, height: usize, sunz: f32) -> Self {
        let n = width * height;
        Self {
            width,
            height,
            angles: TileAngles {
                width,
                height,
                sun_zenith: vec![sunz; n],
                sat_zenith: vec![0.0; n],
                relative_azimuth: vec![0.0; n],
                latitude: vec![0.0; n],
            },
            rayleigh: None,
            enable_sharpen: false,
            nir_wavelength_um: 3.9,
            sun_earth_distance_au: 1.0,
            guide_wavelength_um: None,
        }
    }

    pub fn with_angles(mut self, angles: TileAngles) -> Self {
        self.width = angles.width;
        self.height = angles.height;
        self.angles = angles;
        self
    }

    pub fn with_rayleigh(mut self, rayleigh: &'a RayleighBandSet) -> Self {
        self.rayleigh = Some(rayleigh);
        self
    }

    pub fn with_sharpen(mut self, enable: bool) -> Self {
        self.enable_sharpen = enable;
        self
    }

    pub fn eval_recipe(
        &self,
        recipe: &CompositeRecipe,
        bands: &[(&str, &[f32])],
        format: PixelFormat,
    ) -> Result<Vec<u8>> {
        let mut map = BandTileMap::new();
        for &(k, v) in bands {
            map.insert(BandKey::new(k), v);
        }
        let ctx = CompositeContext {
            tile_width: self.width,
            tile_height: self.height,
            angles: Some(&self.angles),
            rayleigh: self.rayleigh,
            enable_sharpen: self.enable_sharpen,
            sharpen_ratio: 2,
            target_area: None,
            tile_origin: (0, 0),
            night_background: None,
            nir_wavelength_um: self.nir_wavelength_um,
            sun_earth_distance_au: self.sun_earth_distance_au,
            guide_wavelength_um: self.guide_wavelength_um,
        };
        let mut out = vec![0u8; self.width * self.height * format.bytes_per_pixel()];
        evaluate_composite_tile_with_context(
            recipe,
            &map,
            ctx,
            format,
            &mut CompositeScratch::new(),
            &mut out,
        )?;
        Ok(out)
    }
}

pub mod inspect;
pub mod list;
pub mod render;
pub mod verify;

use clap::Args;
use composat::geo::{Proj4Projection, Projection};
use composat::{AreaDefinition, CrsDescriptor};

pub type CliResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Args)]
pub struct AreaArgs {
    /// Optional target PROJ4 string or EPSG code (e.g. EPSG:4326, EPSG:3857, or +proj=lcc ...).
    #[arg(long, allow_hyphen_values = true)]
    pub proj: Option<String>,
    /// Optional target extent as `min_x,min_y,max_x,max_y`.
    #[arg(long, allow_hyphen_values = true)]
    pub extent: Option<String>,
    /// Optional geographic bounding box as `lon_min,lat_min,lon_max,lat_max` (WGS84 degrees).
    #[arg(long, allow_hyphen_values = true)]
    pub bbox: Option<String>,
    /// Optional target raster size as `WxH`.
    #[arg(long)]
    pub size: Option<String>,
}

impl AreaArgs {
    pub fn resolve(
        &self,
        resolution: Option<u32>,
        default_resolution_m: u32,
    ) -> Result<Option<AreaDefinition>, Box<dyn std::error::Error>> {
        if self.bbox.is_some() && self.extent.is_some() {
            return Err("cannot specify both --bbox and --extent".into());
        }
        let res_m = resolution.unwrap_or(default_resolution_m) as f64;
        if let Some(bbox_str) = self.bbox.as_deref() {
            let proj_spec = self.proj.as_deref().unwrap_or("EPSG:4326");
            let bbox_deg = parse_extent(bbox_str).map_err(|_| {
                format!("invalid --bbox '{bbox_str}': expected lon_min,lat_min,lon_max,lat_max")
            })?;
            let area = match self.size.as_deref() {
                Some(sz) => {
                    let (dw, dh) = parse_size(sz)?;
                    AreaDefinition::from_lonlat_bbox("cli_target", proj_spec, bbox_deg, dw, dh)?
                }
                None => AreaDefinition::from_lonlat_bbox_resolution(
                    "cli_target",
                    proj_spec,
                    bbox_deg,
                    res_m,
                )?,
            };
            return Ok(Some(area));
        }

        if let Some(spec) = self.proj.as_deref() {
            let ext = match self.extent.as_deref() {
                Some(e) => parse_extent(e)?,
                None => [100.0, 10.0, 145.0, 45.0],
            };
            let (dw, dh) = if let Some(sz) = self.size.as_deref() {
                parse_size(sz)?
            } else if resolution.is_some() || self.extent.is_some() {
                let is_geo = matches!(
                    Proj4Projection::from_proj4(spec)?.crs_descriptor(),
                    CrsDescriptor::GeographicWgs84
                        | CrsDescriptor::Proj4 { is_geographic: true, .. }
                );
                let step = if is_geo { res_m / 111_320.0 } else { res_m };
                (
                    ((ext[2] - ext[0]) / step).round().max(1.0) as usize,
                    ((ext[3] - ext[1]) / step).round().max(1.0) as usize,
                )
            } else {
                (1000, 1000)
            };
            return Ok(Some(AreaDefinition::from_proj4("cli_target", spec, dw, dh, ext)?));
        }

        if self.extent.is_some() {
            return Err("--extent requires --proj (or use --bbox for geographic bounding boxes)".into());
        }
        if self.size.is_some() {
            return Err("--size requires --proj or --bbox".into());
        }
        Ok(None)
    }
}

fn parse_extent(s: &str) -> Result<[f64; 4], Box<dyn std::error::Error>> {
    let parts: Vec<f64> = s
        .split(',')
        .map(|p| p.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()?;
    if parts.len() != 4 {
        return Err(format!("invalid --extent '{s}': expected min_x,min_y,max_x,max_y").into());
    }
    Ok([parts[0], parts[1], parts[2], parts[3]])
}

fn parse_size(s: &str) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let lower = s.trim().to_ascii_lowercase();
    let (w, h) = lower
        .split_once('x')
        .ok_or_else(|| format!("invalid --size '{s}': expected WxH"))?;
    Ok((w.trim().parse()?, h.trim().parse()?))
}

#[cfg(test)]
pub(super) mod test_support {
    use std::sync::Arc;

    use composat::band::PhysicalQuantity;
    use composat::geo::SatellitePosition;
    use composat::reader::BandSource;
    use composat::store::BandStoreContext;
    use composat::{AreaDefinition, BandKey, BandMeta, ComposatError, Result, SatelliteDataset, SensorKind};

    pub struct MockDataset {
        pub sensor: SensorKind,
        pub bands: Vec<BandMeta>,
    }

    impl SatelliteDataset for MockDataset {
        fn sensor(&self) -> SensorKind { self.sensor }
        fn platform(&self) -> &str { "mock" }
        fn obs_time_midpoint_mjd(&self) -> f64 { 60_000.0 }

        fn satellite_position(&self) -> SatellitePosition {
            SatellitePosition {
                lon_deg: 140.7,
                lat_deg: 0.0,
                r_s_km: 42_164.0,
                r_eq_km: 6_378.137,
                r_pol_km: 6_356.752_3,
            }
        }

        fn available_bands(&self) -> Vec<BandKey> {
            self.bands.iter().map(|m| m.key.clone()).collect()
        }

        fn band_meta(&self, band: &BandKey) -> Result<&BandMeta> {
            self.bands
                .iter()
                .find(|m| &m.key == band)
                .ok_or_else(|| ComposatError::BandNotFound(band.clone()))
        }

        fn open_band(&self, band: &BandKey, _store_ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
            Err(ComposatError::BandNotFound(band.clone()))
        }
    }

    pub fn mock_band_meta(name: &str, size: usize, wl: f64, res_m: u32) -> BandMeta {
        BandMeta {
            key: BandKey::new(name),
            area: AreaDefinition::from_lonlat_bbox(name, "EPSG:4326", [0.0, 0.0, 10.0, 10.0], size, size)
                .unwrap(),
            central_wavelength_um: wl,
            nominal_resolution_m: res_m,
            quantity: PhysicalQuantity::BrightnessTemperatureK,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area_args(
        proj: Option<&str>,
        extent: Option<&str>,
        bbox: Option<&str>,
        size: Option<&str>,
    ) -> AreaArgs {
        AreaArgs {
            proj: proj.map(str::to_string),
            extent: extent.map(str::to_string),
            bbox: bbox.map(str::to_string),
            size: size.map(str::to_string),
        }
    }

    #[test]
    fn rejects_orphan_extent_and_size() {
        let err_ext = area_args(None, Some("0,0,10,10"), None, None)
            .resolve(None, 2000)
            .unwrap_err()
            .to_string();
        assert!(err_ext.contains("--extent") && err_ext.contains("--proj"), "{err_ext}");

        let err_size = area_args(None, None, None, Some("100x100"))
            .resolve(None, 2000)
            .unwrap_err()
            .to_string();
        assert!(err_size.contains("--size"), "{err_size}");

        let err_both = area_args(None, Some("0,0,10,10"), Some("100,10,120,30"), None)
            .resolve(None, 2000)
            .unwrap_err()
            .to_string();
        assert!(err_both.contains("--bbox") && err_both.contains("--extent"), "{err_both}");
    }

    #[test]
    fn rejects_bbox_with_extent_and_accepts_valid_combinations() {
        assert!(area_args(None, None, None, None).resolve(None, 2000).unwrap().is_none());

        let bbox_area = area_args(None, None, Some("100,10,120,30"), Some("64x32"))
            .resolve(None, 2000)
            .unwrap()
            .expect("expected AreaDefinition from --bbox");
        assert_eq!((bbox_area.width(), bbox_area.height()), (64, 32));

        let proj_area = area_args(Some("EPSG:4326"), Some("100,10,120,30"), None, Some("80x40"))
            .resolve(None, 2000)
            .unwrap()
            .expect("expected AreaDefinition from --proj/--extent");
        assert_eq!((proj_area.width(), proj_area.height()), (80, 40));
    }
}

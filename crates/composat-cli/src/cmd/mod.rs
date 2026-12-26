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
        if let Some(bbox_str) = self.bbox.as_deref() {
            let proj_spec = self.proj.as_deref().unwrap_or("EPSG:4326");
            let bbox_deg = parse_extent(bbox_str).map_err(|_| {
                format!("invalid --bbox '{bbox_str}': expected lon_min,lat_min,lon_max,lat_max")
            })?;
            let area = if let Some(sz) = self.size.as_deref() {
                let (dw, dh) = parse_size(sz)?;
                AreaDefinition::from_lonlat_bbox("cli_target", proj_spec, bbox_deg, dw, dh)?
            } else {
                let res_m = resolution.unwrap_or(default_resolution_m) as f64;
                AreaDefinition::from_lonlat_bbox_resolution(
                    "cli_target",
                    proj_spec,
                    bbox_deg,
                    res_m,
                )?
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
                let res_m = resolution.unwrap_or(default_resolution_m) as f64;
                let p = Proj4Projection::from_proj4(spec)?;
                let step = match p.crs_descriptor() {
                    CrsDescriptor::GeographicWgs84
                    | CrsDescriptor::Proj4 {
                        is_geographic: true,
                        ..
                    } => res_m / 111_320.0,
                    _ => res_m,
                };
                let w = ((ext[2] - ext[0]) / step).round().max(1.0) as usize;
                let h = ((ext[3] - ext[1]) / step).round().max(1.0) as usize;
                (w, h)
            } else {
                (1000, 1000)
            };
            return Ok(Some(AreaDefinition::from_proj4(
                "cli_target",
                spec,
                dw,
                dh,
                ext,
            )?));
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

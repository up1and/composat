use std::fs::File;
use std::path::Path;

use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

use crate::error::{Result, ComposatError};
use crate::geo::wrap_lon_180;
use crate::writer::{TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT};

const DEFAULT_GLOBAL_EXTENT_DEG: [f64; 4] = [-180.0, -90.0, 180.0, 90.0];

/// Static geographic RGB8 background image (e.g., NASA Black Marble city lights)
/// used by nighttime blended composites.
#[derive(Clone, Debug)]
pub struct NightBackground {
    width: usize,
    height: usize,
    extent_deg: [f64; 4],
    rgb: Vec<u8>,
}

impl NightBackground {
    /// Construct a `NightBackground` from packed RGB8 bytes and WGS84 degree extent
    /// `[min_lon, min_lat, max_lon, max_lat]`.
    pub fn from_rgb(
        width: usize,
        height: usize,
        extent_deg: [f64; 4],
        rgb: Vec<u8>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ComposatError::InvalidArea(format!(
                "night background dimensions must be > 0, got {width}x{height}"
            )));
        }
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| ComposatError::InvalidArea("night background size overflow".to_string()))?;
        if rgb.len() != expected {
            return Err(ComposatError::InvalidArea(format!(
                "night background byte length {} != expected {expected} ({width}x{height}x3)",
                rgb.len()
            )));
        }
        let [min_lon, min_lat, max_lon, max_lat] = extent_deg;
        if !extent_deg.iter().all(|v| v.is_finite()) || max_lon <= min_lon || max_lat <= min_lat {
            return Err(ComposatError::InvalidArea(format!(
                "invalid night background extent_deg {extent_deg:?}"
            )));
        }
        Ok(Self {
            width,
            height,
            extent_deg,
            rgb,
        })
    }

    /// Load an 8-bit RGB or RGBA geographic TIFF/GeoTIFF background using pure-Rust `tiff`.
    /// Falls back to global `[-180, -90, 180, 90]` extent if GeoTIFF scale/tiepoint tags are absent.
    pub fn from_tiff(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let mut decoder = Decoder::new(file).map_err(|e| {
            ComposatError::InvalidArea(format!(
                "failed to open night background TIFF '{}': {e}",
                path.display()
            ))
        })?;
        // Raise default limits so 3 km global Black Marble TIFFs decode cleanly.
        let (w_u32, h_u32) = decoder.dimensions().map_err(|e| {
            ComposatError::InvalidArea(format!(
                "failed to read night background dimensions from '{}': {e}",
                path.display()
            ))
        })?;
        let width = w_u32 as usize;
        let height = h_u32 as usize;
        let extent_deg = read_geotiff_extent_deg(&mut decoder, width, height)
            .unwrap_or(DEFAULT_GLOBAL_EXTENT_DEG);

        let decoded = decoder.read_image().map_err(|e| {
            ComposatError::InvalidArea(format!(
                "failed to decode night background TIFF '{}': {e}",
                path.display()
            ))
        })?;
        let pixels = match decoded {
            DecodingResult::U8(buf) => buf,
            other => {
                return Err(ComposatError::InvalidArea(format!(
                    "night background TIFF '{}' must be 8-bit unsigned (got {other:?})",
                    path.display()
                )));
            }
        };

        let px_count = width
            .checked_mul(height)
            .ok_or_else(|| ComposatError::InvalidArea("night background size overflow".to_string()))?;
        let rgb = if pixels.len() == px_count * 3 {
            pixels
        } else if pixels.len() == px_count * 4 {
            let mut stripped = Vec::with_capacity(px_count * 3);
            for rgba in pixels.chunks_exact(4) {
                stripped.extend_from_slice(&rgba[..3]);
            }
            stripped
        } else {
            return Err(ComposatError::InvalidArea(format!(
                "night background TIFF '{}' must have 3 (RGB) or 4 (RGBA) channels per pixel (got {} bytes for {width}x{height})",
                path.display(),
                pixels.len()
            )));
        };

        Self::from_rgb(width, height, extent_deg, rgb)
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn extent_deg(&self) -> [f64; 4] {
        self.extent_deg
    }

    /// Bilinearly sample normalized `[0.0, 1.0]` RGB at WGS84 `(lon_deg, lat_deg)`.
    /// Returns `[0.0, 0.0, 0.0]` when outside a non-global cropped background extent.
    #[inline]
    pub fn sample_lonlat(&self, lon_deg: f64, lat_deg: f64) -> [f32; 3] {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return [0.0, 0.0, 0.0];
        }
        let lon = wrap_lon_180(lon_deg);
        let [min_lon, min_lat, max_lon, max_lat] = self.extent_deg;
        if lon < min_lon || lon > max_lon || lat_deg < min_lat || lat_deg > max_lat {
            return [0.0, 0.0, 0.0];
        }

        let fx = ((lon - min_lon) / (max_lon - min_lon)) * (self.width as f64) - 0.5;
        let fy = ((max_lat - lat_deg) / (max_lat - min_lat)) * (self.height as f64) - 0.5;

        let max_x = (self.width - 1) as f64;
        let max_y = (self.height - 1) as f64;
        let cx = fx.clamp(0.0, max_x);
        let cy = fy.clamp(0.0, max_y);

        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = (cx - (x0 as f64)) as f32;
        let ty = (cy - (y0 as f64)) as f32;

        let inv_255 = 1.0f32 / 255.0f32;
        let px = |x: usize, y: usize| -> [f32; 3] {
            let off = (y * self.width + x) * 3;
            [
                (self.rgb[off] as f32) * inv_255,
                (self.rgb[off + 1] as f32) * inv_255,
                (self.rgb[off + 2] as f32) * inv_255,
            ]
        };

        let c00 = px(x0, y0);
        let c10 = px(x1, y0);
        let c01 = px(x0, y1);
        let c11 = px(x1, y1);

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        [
            w00 * c00[0] + w10 * c10[0] + w01 * c01[0] + w11 * c11[0],
            w00 * c00[1] + w10 * c10[1] + w01 * c01[1] + w11 * c11[1],
            w00 * c00[2] + w10 * c10[2] + w01 * c01[2] + w11 * c11[2],
        ]
    }
}

fn read_geotiff_extent_deg<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
    width: usize,
    height: usize,
) -> Option<[f64; 4]> {
    let t_scale = Tag::from_u16(TAG_MODEL_PIXEL_SCALE)?;
    let t_tie = Tag::from_u16(TAG_MODEL_TIEPOINT)?;
    let scale = decoder.get_tag_f64_vec(t_scale).ok()?;
    let tie = decoder.get_tag_f64_vec(t_tie).ok()?;
    if scale.len() < 2 || tie.len() < 6 {
        return None;
    }
    let sx = scale[0];
    let sy = scale[1];
    if !sx.is_finite() || !sy.is_finite() || sx <= 0.0 || sy <= 0.0 {
        return None;
    }
    let min_lon = tie[3] - tie[0] * sx;
    let max_lat = tie[4] + tie[1] * sy;
    let max_lon = min_lon + (width as f64) * sx;
    let min_lat = max_lat - (height as f64) * sy;
    if !min_lon.is_finite()
        || !min_lat.is_finite()
        || !max_lon.is_finite()
        || !max_lat.is_finite()
        || max_lon <= min_lon
        || max_lat <= min_lat
    {
        return None;
    }
    Some([min_lon, min_lat, max_lon, max_lat])
}

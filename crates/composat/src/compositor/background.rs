use std::fs::File;
use std::path::Path;

use tiff::decoder::{Decoder, DecodingResult, Limits};
use tiff::tags::Tag;

use crate::error::{Result, ComposatError};
use crate::writer::{TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT};

const DEFAULT_GLOBAL_EXTENT_DEG: [f64; 4] = [-180.0, -90.0, 180.0, 90.0];

/// Explicit TIFF decoder limits covering up to 1 km global Black Marble RGB8/RGBA8
/// (~2.6–3.5 GiB decoded) while still guarding against unbounded corrupted-header allocations.
const NIGHT_BG_DECODING_BUFFER_LIMIT: usize = 4usize.saturating_mul(1024 * 1024 * 1024);
const NIGHT_BG_INTERMEDIATE_BUFFER_LIMIT: usize = 512 * 1024 * 1024;
const NIGHT_BG_IFD_VALUE_LIMIT: usize = 16 * 1024 * 1024;

fn night_background_tiff_limits() -> Limits {
    let mut limits = Limits::default();
    limits.decoding_buffer_size = NIGHT_BG_DECODING_BUFFER_LIMIT;
    limits.intermediate_buffer_size = NIGHT_BG_INTERMEDIATE_BUFFER_LIMIT;
    limits.ifd_value_size = NIGHT_BG_IFD_VALUE_LIMIT;
    limits
}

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
        // Raise default limits so 3 km / 1 km global Black Marble TIFFs decode cleanly.
        decoder = decoder.with_limits(night_background_tiff_limits());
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
        let [min_lon, min_lat, max_lon, max_lat] = self.extent_deg;
        if lat_deg < min_lat || lat_deg > max_lat {
            return [0.0, 0.0, 0.0];
        }
        let lon = if lon_deg >= min_lon && lon_deg <= max_lon {
            lon_deg
        } else {
            min_lon + (lon_deg - min_lon).rem_euclid(360.0)
        };
        if lon < min_lon || lon > max_lon {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enhancer::PixelFormat;
    use crate::geo::AreaDefinition;
    use crate::writer::{Compression, GeoTiffOptions, GeoTiffWriter, ImageWriter, TiffLayout};

    #[test]
    fn night_background_tiff_limits_cover_global_black_marble() {
        let default = Limits::default();
        let limits = night_background_tiff_limits();
        assert!(limits.decoding_buffer_size > default.decoding_buffer_size);
        assert!(limits.intermediate_buffer_size > default.intermediate_buffer_size);
        assert!(limits.ifd_value_size > default.ifd_value_size);

        #[cfg(target_pointer_width = "64")]
        {
            // 3 km global Black Marble RGBA8 (~348 MiB)
            assert!(limits.decoding_buffer_size >= 13_500 * 6_750 * 4);
            // 1 km global Black Marble RGB8 (~2.61 GiB)
            assert!(limits.decoding_buffer_size >= 43_200 * 21_600 * 3);
        }
    }

    #[test]
    fn from_tiff_decodes_geotiff_and_extent() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("night_bg.tif");
        let extent = [100.0, 10.0, 140.0, 30.0];
        let area = AreaDefinition::from_proj4("night_bg", "EPSG:4326", 4, 2, extent).unwrap();
        let opts = GeoTiffOptions {
            layout: TiffLayout::Stripped { rows_per_strip: 2 },
            compression: Compression::None,
            format: PixelFormat::Rgb8 { nodata: 0 },
            ..GeoTiffOptions::default()
        };
        let mut writer = GeoTiffWriter::create(&path, &area, opts).unwrap();
        let rgb: Vec<u8> = vec![
            // row 0 (north: lat in [20, 30])
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
            // row 1 (south: lat in [10, 20])
            130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240,
        ];
        writer.write_tile(0, 0, 4, 2, &rgb).unwrap();
        writer.finish_owned().unwrap();

        let bg = NightBackground::from_tiff(&path).unwrap();
        assert_eq!(bg.width(), 4);
        assert_eq!(bg.height(), 2);
        for (a, b) in bg.extent_deg().iter().zip(extent.iter()) {
            assert!((a - b).abs() < 1e-6, "extent mismatch: {a} vs {b}");
        }

        // Center of pixel (0, 0): lon = 105.0, lat = 25.0 -> (10, 20, 30) / 255
        let c00 = bg.sample_lonlat(105.0, 25.0);
        assert!((c00[0] - 10.0 / 255.0).abs() < 1e-5);
        assert!((c00[1] - 20.0 / 255.0).abs() < 1e-5);
        assert!((c00[2] - 30.0 / 255.0).abs() < 1e-5);

        // Center of pixel (3, 1): lon = 135.0, lat = 15.0 -> (220, 230, 240) / 255
        let c31 = bg.sample_lonlat(135.0, 15.0);
        assert!((c31[0] - 220.0 / 255.0).abs() < 1e-5);
        assert!((c31[1] - 230.0 / 255.0).abs() < 1e-5);
        assert!((c31[2] - 240.0 / 255.0).abs() < 1e-5);
    }

    #[test]
    fn sample_lonlat_wraps_relative_to_background_extent() {
        let assert_rgb_u8 = |got: [f32; 3], expected: [u8; 3], ctx: &str| {
            for c in 0..3 {
                let exp = expected[c] as f32 / 255.0;
                assert!(
                    (got[c] - exp).abs() < 1e-4,
                    "{ctx} ch {c}: got {} vs expected {exp}",
                    got[c]
                );
            }
        };

        // 1. [0, 360] background sampled at both western (negative) and eastern longitudes.
        // 4 pixels wide: centers at 45, 135, 225 (-135), 315 (-45).
        let bg_0_360 = NightBackground::from_rgb(
            4,
            1,
            [0.0, -90.0, 360.0, 90.0],
            vec![10, 0, 0, 20, 0, 0, 30, 0, 0, 40, 0, 0],
        )
        .unwrap();
        assert_rgb_u8(bg_0_360.sample_lonlat(45.0, 0.0), [10, 0, 0], "[0,360] lon=45");
        assert_rgb_u8(bg_0_360.sample_lonlat(135.0, 0.0), [20, 0, 0], "[0,360] lon=135");
        assert_rgb_u8(bg_0_360.sample_lonlat(-135.0, 0.0), [30, 0, 0], "[0,360] lon=-135");
        assert_rgb_u8(bg_0_360.sample_lonlat(-45.0, 0.0), [40, 0, 0], "[0,360] lon=-45");
        assert_rgb_u8(bg_0_360.sample_lonlat(0.0, 0.0), [10, 0, 0], "[0,360] lon=0 edge");
        assert_rgb_u8(bg_0_360.sample_lonlat(360.0, 0.0), [40, 0, 0], "[0,360] lon=360 edge");
        assert!(bg_0_360.sample_lonlat(-0.5, 0.0)[0] > 35.0 / 255.0);
        assert_eq!(bg_0_360.sample_lonlat(120.0, 95.0), [0.0, 0.0, 0.0]);

        // 2. Cropped antimeridian-crossing [100, 260] background.
        // 2 pixels wide: centers at 140 and 220 (-140).
        let bg_cross = NightBackground::from_rgb(
            2,
            1,
            [100.0, -60.0, 260.0, 60.0],
            vec![100, 10, 20, 200, 30, 40],
        )
        .unwrap();
        assert_rgb_u8(bg_cross.sample_lonlat(140.0, 0.0), [100, 10, 20], "[100,260] lon=140");
        assert_rgb_u8(bg_cross.sample_lonlat(-140.0, 0.0), [200, 30, 40], "[100,260] lon=-140->220");
        let mid_cross = bg_cross.sample_lonlat(-155.0, 0.0); // wraps to 205 -> tx = 65/80 = 0.8125
        assert!((mid_cross[0] - 181.25 / 255.0).abs() < 1e-4, "mid_cross[0]={}", mid_cross[0]);
        assert!((mid_cross[1] - 26.25 / 255.0).abs() < 1e-4, "mid_cross[1]={}", mid_cross[1]);
        assert!((mid_cross[2] - 36.25 / 255.0).abs() < 1e-4, "mid_cross[2]={}", mid_cross[2]);
        assert_rgb_u8(bg_cross.sample_lonlat(-100.0, 0.0), [200, 30, 40], "[100,260] lon=-100->260");
        assert_eq!(bg_cross.sample_lonlat(0.0, 0.0), [0.0, 0.0, 0.0]);

        // 3. Standard [-180, 180] background wraps out-of-range longitudes cleanly.
        // 4 pixels wide: centers at -135, -45, 45, 135.
        let bg_180 = NightBackground::from_rgb(
            4,
            1,
            [-180.0, -90.0, 180.0, 90.0],
            vec![10, 0, 0, 20, 0, 0, 30, 0, 0, 40, 0, 0],
        )
        .unwrap();
        assert_rgb_u8(bg_180.sample_lonlat(200.0, 0.0), [10, 0, 0], "[-180,180] lon=200->-160");
        assert_rgb_u8(bg_180.sample_lonlat(-200.0, 0.0), [40, 0, 0], "[-180,180] lon=-200->160");
        assert_rgb_u8(bg_180.sample_lonlat(-180.0, 0.0), [10, 0, 0], "[-180,180] lon=-180");
        assert_rgb_u8(bg_180.sample_lonlat(180.0, 0.0), [40, 0, 0], "[-180,180] lon=180");
    }
}

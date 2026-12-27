use std::path::Path;

use image_webp::{ColorType, WebPEncoder};

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::writer::atomic::AtomicFile;
use crate::writer::{ImageWriter, TiffLayout};

/// Maximum image width/height allowed by the WebP specification (14-bit VP8/VP8L limit).
pub const MAX_WEBP_DIMENSION: usize = 16_383;

/// Options controlling `WebpWriter` buffering layout and pixel format.
#[derive(Copy, Clone, Debug)]
pub struct WebpOptions {
    pub layout: TiffLayout,
    pub format: PixelFormat,
}

impl Default for WebpOptions {
    fn default() -> Self {
        Self {
            layout: TiffLayout::default(),
            format: PixelFormat::Rgba8,
        }
    }
}

/// Pure-Rust lossless WebP writer backed by `image-webp` and `AtomicFile`.
///
/// WebP encoding is not streaming, so tiles/strips are copied into an in-memory frame buffer
/// (supporting both `Tiled` and `Stripped` layouts and out-of-order parallel workers) and encoded
/// once during `finish()`. At the WebP limit of 16,383x16,383, an RGBA8 frame occupies ~1.0 GiB.
pub struct WebpWriter {
    atomic: AtomicFile,
    width: usize,
    height: usize,
    layout: TiffLayout,
    color_type: ColorType,
    bytes_per_pixel: usize,
    pixels: Vec<u8>,
    written_blocks: Vec<bool>,
    blocks_written: usize,
}

impl WebpWriter {
    pub fn create(
        path: impl AsRef<Path>,
        width: usize,
        height: usize,
        options: WebpOptions,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ComposatError::Writer(format!(
                "WebP dimensions must be > 0, got {width}x{height}"
            )));
        }
        if width > MAX_WEBP_DIMENSION || height > MAX_WEBP_DIMENSION {
            return Err(ComposatError::Writer(format!(
                "WebP dimensions {width}x{height} exceed WebP maximum size {MAX_WEBP_DIMENSION}x{MAX_WEBP_DIMENSION}; use --resolution or --bbox/--size (target_area) to downscale"
            )));
        }

        let total_blocks = match options.layout {
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => {
                if tile_width == 0 || tile_height == 0 {
                    return Err(ComposatError::Writer(
                        "WebP tile dimensions must be > 0".to_string(),
                    ));
                }
                width
                    .div_ceil(tile_width)
                    .checked_mul(height.div_ceil(tile_height))
                    .ok_or_else(|| {
                        ComposatError::Writer("WebP tile count overflow".to_string())
                    })?
            }
            TiffLayout::Stripped { rows_per_strip } => {
                if rows_per_strip == 0 {
                    return Err(ComposatError::Writer(
                        "WebP rows_per_strip must be > 0".to_string(),
                    ));
                }
                height.div_ceil(rows_per_strip)
            }
        };

        let color_type = match options.format {
            PixelFormat::Rgba8 => ColorType::Rgba8,
            PixelFormat::Rgb8 { .. } => ColorType::Rgb8,
            PixelFormat::Gray8 { .. } | PixelFormat::Float32 => {
                return Err(ComposatError::Writer(
                    "WebP output only supports rgba8 and rgb8 pixel formats (gray8 and float32 are not supported)"
                        .to_string(),
                ));
            }
        };

        let bytes_per_pixel = options.format.bytes_per_pixel();
        let total_bytes = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(bytes_per_pixel))
            .ok_or_else(|| ComposatError::Writer("WebP frame buffer size overflow".to_string()))?;

        let atomic = AtomicFile::create(path)?;
        Ok(Self {
            atomic,
            width,
            height,
            layout: options.layout,
            color_type,
            bytes_per_pixel,
            pixels: vec![0u8; total_bytes],
            written_blocks: vec![false; total_blocks],
            blocks_written: 0,
        })
    }

    pub fn finish_owned(self) -> Result<()> {
        let Self {
            mut atomic,
            width,
            height,
            color_type,
            pixels,
            written_blocks,
            blocks_written,
            ..
        } = self;

        if blocks_written != written_blocks.len() {
            return Err(ComposatError::Writer(format!(
                "incomplete WebP output: wrote {blocks_written}/{} blocks",
                written_blocks.len()
            )));
        }

        WebPEncoder::new(&mut atomic)
            .encode(&pixels, width as u32, height as u32, color_type)
            .map_err(|e| ComposatError::Writer(format!("WebP encode error: {e}")))?;
        atomic.persist()
    }
}

impl ImageWriter for WebpWriter {
    fn write_tile(&mut self, tx: usize, ty: usize, w: usize, h: usize, data: &[u8]) -> Result<()> {
        let (x0, y0, expected_w, expected_h, block_idx) = match self.layout {
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => {
                let tiles_x = self.width.div_ceil(tile_width);
                let tiles_y = self.height.div_ceil(tile_height);
                if tx >= tiles_x || ty >= tiles_y {
                    return Err(ComposatError::Writer(format!(
                        "WebP tile index ({tx},{ty}) out of bounds ({tiles_x}x{tiles_y})"
                    )));
                }
                let x0 = tx * tile_width;
                let y0 = ty * tile_height;
                let expected_w = (self.width - x0).min(tile_width);
                let expected_h = (self.height - y0).min(tile_height);
                (x0, y0, expected_w, expected_h, ty * tiles_x + tx)
            }
            TiffLayout::Stripped { rows_per_strip } => {
                let strips = self.height.div_ceil(rows_per_strip);
                if tx != 0 || ty >= strips {
                    return Err(ComposatError::Writer(format!(
                        "WebP strip index ({tx},{ty}) invalid for {strips} strips"
                    )));
                }
                let y0 = ty * rows_per_strip;
                let expected_h = (self.height - y0).min(rows_per_strip);
                (0, y0, self.width, expected_h, ty)
            }
        };

        if w != expected_w || h != expected_h {
            return Err(ComposatError::Writer(format!(
                "WebP block ({tx},{ty}) dimensions {w}x{h} != expected {expected_w}x{expected_h}"
            )));
        }

        let expected_len = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(self.bytes_per_pixel))
            .ok_or_else(|| ComposatError::Writer("WebP block byte size overflow".to_string()))?;
        if data.len() != expected_len {
            return Err(ComposatError::Writer(format!(
                "WebP block ({tx},{ty}) byte length {} != expected {expected_len}",
                data.len()
            )));
        }

        if self.written_blocks[block_idx] {
            return Err(ComposatError::Writer(format!(
                "duplicate WebP block index ({tx},{ty})"
            )));
        }

        let bpp = self.bytes_per_pixel;
        let row_stride = self.width * bpp;
        if x0 == 0 && w == self.width {
            let dst_start = y0 * row_stride;
            self.pixels[dst_start..dst_start + expected_len].copy_from_slice(data);
        } else {
            let src_stride = w * bpp;
            for r in 0..h {
                let src_start = r * src_stride;
                let dst_start = (y0 + r) * row_stride + x0 * bpp;
                self.pixels[dst_start..dst_start + src_stride]
                    .copy_from_slice(&data[src_start..src_start + src_stride]);
            }
        }

        self.written_blocks[block_idx] = true;
        self.blocks_written += 1;
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<()> {
        (*self).finish_owned()
    }
}

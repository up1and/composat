use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::writer::atomic::{AtomicFile, SharedAtomicWriter};
use crate::writer::ImageWriter;

/// Default strip height used when `Scene` converts a tiled layout to stripped for PNG streaming.
pub const DEFAULT_PNG_STRIP_ROWS: usize = 128;

/// Maximum pixel dimension allowed by the PNG specification (31-bit signed integer).
const MAX_PNG_DIM: usize = i32::MAX as usize;

/// Options controlling `PngWriter` encoding and strip height.
#[derive(Copy, Clone, Debug)]
pub struct PngOptions {
    pub format: PixelFormat,
    pub rows_per_strip: usize,
}

impl Default for PngOptions {
    fn default() -> Self {
        Self {
            format: PixelFormat::Rgba8,
            rows_per_strip: DEFAULT_PNG_STRIP_ROWS,
        }
    }
}

/// Streaming pure-Rust PNG writer backed by `AtomicFile`.
///
/// Uses a bounded reorder buffer (`BTreeMap<usize, Vec<u8>>`) so strips arriving out of order
/// from parallel `TileScheduler` workers are written sequentially in `ty = 0, 1, 2, ...` order.
pub struct PngWriter {
    atomic: SharedAtomicWriter,
    stream: ::png::StreamWriter<'static, SharedAtomicWriter>,
    width: usize,
    height: usize,
    rows_per_strip: usize,
    expected_strips: usize,
    bytes_per_pixel: usize,
    next_ty: usize,
    pending: BTreeMap<usize, Vec<u8>>,
}

impl PngWriter {
    pub fn create(
        path: impl AsRef<Path>,
        width: usize,
        height: usize,
        options: PngOptions,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ComposatError::Writer(format!(
                "PNG dimensions must be > 0, got {width}x{height}"
            )));
        }
        if width > MAX_PNG_DIM || height > MAX_PNG_DIM {
            return Err(ComposatError::Writer(format!(
                "PNG dimensions {width}x{height} exceed maximum supported size {MAX_PNG_DIM}x{MAX_PNG_DIM}"
            )));
        }
        if options.rows_per_strip == 0 {
            return Err(ComposatError::Writer(
                "PNG rows_per_strip must be > 0".to_string(),
            ));
        }

        let color_type = match options.format {
            PixelFormat::Rgba8 => ::png::ColorType::Rgba,
            PixelFormat::Rgb8 { .. } => ::png::ColorType::Rgb,
            PixelFormat::Gray8 { .. } => ::png::ColorType::Grayscale,
            PixelFormat::Float32 => {
                return Err(ComposatError::Writer(
                    "PNG output does not support Float32 pixel format (use rgba8, rgb8, or gray8)"
                        .to_string(),
                ));
            }
        };

        let atomic = SharedAtomicWriter::new(AtomicFile::create(path)?);
        let mut encoder = ::png::Encoder::new(atomic.clone(), width as u32, height as u32);
        encoder.set_color(color_type);
        encoder.set_depth(::png::BitDepth::Eight);
        encoder.set_compression(::png::Compression::Fast);
        let header_writer = encoder
            .write_header()
            .map_err(|e| ComposatError::Writer(format!("PNG encode error: {e}")))?;
        let stream = header_writer
            .into_stream_writer_with_size(64 * 1024)
            .map_err(|e| ComposatError::Writer(format!("PNG encode error: {e}")))?;

        Ok(Self {
            atomic,
            stream,
            width,
            height,
            rows_per_strip: options.rows_per_strip,
            expected_strips: height.div_ceil(options.rows_per_strip),
            bytes_per_pixel: options.format.bytes_per_pixel(),
            next_ty: 0,
            pending: BTreeMap::new(),
        })
    }

    pub fn finish_owned(self) -> Result<()> {
        let Self {
            atomic,
            stream,
            next_ty,
            expected_strips,
            pending,
            ..
        } = self;

        if next_ty != expected_strips || !pending.is_empty() {
            return Err(ComposatError::Writer(format!(
                "incomplete PNG output: wrote {next_ty}/{expected_strips} sequential strips ({} buffered)",
                pending.len()
            )));
        }

        // Drops the encoder's SharedAtomicWriter clone so `atomic.persist()` holds the sole reference.
        stream
            .finish()
            .map_err(|e| ComposatError::Writer(format!("PNG encode error: {e}")))?;
        atomic.persist()
    }
}

impl ImageWriter for PngWriter {
    fn write_tile(&mut self, tx: usize, ty: usize, w: usize, h: usize, data: &[u8]) -> Result<()> {
        if tx != 0 || ty >= self.expected_strips {
            return Err(ComposatError::Writer(format!(
                "PNG strip index ({tx},{ty}) invalid for {} strips",
                self.expected_strips
            )));
        }
        if w != self.width {
            return Err(ComposatError::Writer(format!(
                "PNG strip width {w} != image width {}",
                self.width
            )));
        }
        let expected_h = (self.height - ty * self.rows_per_strip).min(self.rows_per_strip);
        if h != expected_h {
            return Err(ComposatError::Writer(format!(
                "PNG strip {ty} height {h} != expected {expected_h}"
            )));
        }
        let expected_len = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(self.bytes_per_pixel))
            .ok_or_else(|| ComposatError::Writer("PNG strip byte size overflow".to_string()))?;
        if data.len() != expected_len {
            return Err(ComposatError::Writer(format!(
                "PNG strip {ty} byte length {} != expected {expected_len}",
                data.len()
            )));
        }
        if ty < self.next_ty || self.pending.contains_key(&ty) {
            return Err(ComposatError::Writer(format!(
                "duplicate PNG strip index {ty}"
            )));
        }

        if ty == self.next_ty {
            self.stream
                .write_all(data)
                .map_err(|e| ComposatError::Writer(format!("PNG write error: {e}")))?;
            self.next_ty += 1;
            while let Some(buf) = self.pending.remove(&self.next_ty) {
                self.stream
                    .write_all(&buf)
                    .map_err(|e| ComposatError::Writer(format!("PNG write error: {e}")))?;
                self.next_ty += 1;
            }
        } else {
            self.pending.insert(ty, data.to_vec());
        }
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<()> {
        (*self).finish_owned()
    }
}

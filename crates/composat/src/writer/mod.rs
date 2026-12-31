pub(crate) mod atomic;
pub mod cog;
pub(crate) mod crs_params;
pub mod geokeys;
pub mod geotiff_encoder;
pub mod netcdf;
pub mod png;
pub mod webp;

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::geo::AreaDefinition;
pub use crate::writer::cog::{compute_overview_dimensions, CogOptions, CogWriter};
use crate::writer::geokeys::build_geotiff_metadata;
pub use crate::writer::geokeys::{
    GeoTiffMetadata, TAG_GDAL_NODATA, TAG_GEO_ASCII_PARAMS, TAG_GEO_DOUBLE_PARAMS,
    TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};
use crate::writer::geotiff_encoder::{format_supports_sparse_zero, GeoTiffEncoder};
pub use crate::writer::geotiff_encoder::{
    BigTiffMode, Compression, TiffLayout, BIGTIFF_AUTO_THRESHOLD_BYTES,
};
pub use crate::writer::netcdf::{
    NetcdfMetadata, NetcdfOptions, NetcdfWriter, DEFAULT_NETCDF_DEFLATE_LEVEL,
};
pub use crate::writer::png::{PngOptions, PngWriter, DEFAULT_PNG_STRIP_ROWS};
pub use crate::writer::webp::{WebpOptions, WebpWriter, MAX_WEBP_DIMENSION};

/// Output container format for rendered composites.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum OutputFormat {
    #[default]
    GeoTiff,
    Png,
    Webp,
    NetCdf,
}

impl OutputFormat {
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::GeoTiff => "geotiff",
            Self::Png => "png",
            Self::Webp => "webp",
            Self::NetCdf => "netcdf",
        }
    }

    #[inline]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::GeoTiff => "tif",
            Self::Png => "png",
            Self::Webp => "webp",
            Self::NetCdf => "nc",
        }
    }

    /// Infer the output container format from the file extension of `path`.
    pub fn from_path(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        match ext.as_deref() {
            Some("tif" | "tiff") => Ok(Self::GeoTiff),
            Some("png") => Ok(Self::Png),
            Some("webp") => Ok(Self::Webp),
            Some("nc" | "nc4") => Ok(Self::NetCdf),
            _ => Err(ComposatError::Writer(format!(
                "cannot infer output format from path '{}' (expected .tif, .tiff, .png, .webp, .nc, or .nc4, or specify output_format explicitly)",
                path.display()
            ))),
        }
    }
}

impl fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for OutputFormat {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "geotiff" | "tif" | "tiff" => Ok(Self::GeoTiff),
            "png" => Ok(Self::Png),
            "webp" => Ok(Self::Webp),
            "netcdf" | "nc" | "nc4" | "netcdf4" => Ok(Self::NetCdf),
            other => Err(format!(
                "unsupported output format '{other}' (expected geotiff, tif, tiff, png, webp, netcdf, nc, or nc4)"
            )),
        }
    }
}

/// Encoding specification advertising that a writer accepts worker-prepared blocks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TileEncodeSpec {
    pub layout: TiffLayout,
    pub compression: Compression,
    pub format: PixelFormat,
    pub sparse_zero_tiles: bool,
    pub downsample_2x2: bool,
}

/// Block payload produced by scheduler worker threads before handoff to the writer.
pub enum PreparedTile {
    Raw(Vec<u8>),
    Sparse,
    Compressed {
        payload: Vec<u8>,
        downsampled: Option<(usize, usize, Vec<u8>)>,
    },
}

/// Abstract streaming image writer trait (extensible to WebP/NetCDF/Zarr later).
pub trait ImageWriter: Send {
    /// Optional worker pre-encoding specification. When `Some`, `TileScheduler` may
    /// compress blocks (and optionally skip sparse zero tiles or downsample 2×2) in workers.
    fn tile_encode_spec(&self) -> Option<TileEncodeSpec> {
        None
    }

    /// Write one tiled or stripped RGBA8 / RGB8 block at tile index `(tx, ty)`.
    fn write_tile(&mut self, tx: usize, ty: usize, w: usize, h: usize, data: &[u8]) -> Result<()>;

    /// Write a worker-prepared block at tile index `(tx, ty)`.
    fn write_prepared_tile(
        &mut self,
        tx: usize,
        ty: usize,
        w: usize,
        h: usize,
        tile: &PreparedTile,
    ) -> Result<()> {
        match tile {
            PreparedTile::Raw(bytes) => self.write_tile(tx, ty, w, h, bytes),
            PreparedTile::Sparse | PreparedTile::Compressed { .. } => Err(ComposatError::Writer(
                "writer does not support pre-encoded tiles".to_string(),
            )),
        }
    }

    /// Finalize metadata headers/IFD and flush to disk.
    fn finish(self: Box<Self>) -> Result<()>;

    /// Abort an incomplete write and release/remove any temporary output artifacts.
    fn abort(self: Box<Self>) {}
}

/// Options controlling `GeoTiffWriter` output layout, compression, and masking.
#[derive(Copy, Clone, Debug)]
pub struct GeoTiffOptions {
    pub layout: TiffLayout,
    pub compression: Compression,
    pub format: PixelFormat,
    pub bigtiff: BigTiffMode,
    pub bigtiff_threshold_bytes: u64,
}

impl Default for GeoTiffOptions {
    fn default() -> Self {
        Self {
            layout: TiffLayout::default(),
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Auto,
            bigtiff_threshold_bytes: BIGTIFF_AUTO_THRESHOLD_BYTES,
        }
    }
}

/// Streaming pure-Rust GeoTIFF / BigTIFF writer.
pub struct GeoTiffWriter {
    encoder: GeoTiffEncoder,
    width: usize,
    height: usize,
    layout: TiffLayout,
    compression: Compression,
    format: PixelFormat,
    bytes_per_pixel: usize,
}

impl GeoTiffWriter {
    pub fn create(
        path: impl AsRef<Path>,
        area: &AreaDefinition,
        options: GeoTiffOptions,
    ) -> Result<Self> {
        let metadata = build_geotiff_metadata(area)?;
        let encoder = GeoTiffEncoder::create(
            path.as_ref(),
            area.width(),
            area.height(),
            options.layout,
            options.compression,
            options.format,
            options.bigtiff,
            options.bigtiff_threshold_bytes,
            metadata,
        )?;
        Ok(Self {
            encoder,
            width: area.width(),
            height: area.height(),
            layout: options.layout,
            compression: options.compression,
            format: options.format,
            bytes_per_pixel: options.format.bytes_per_pixel(),
        })
    }

    #[inline]
    pub fn is_bigtiff(&self) -> bool {
        self.encoder.is_bigtiff()
    }

    #[inline]
    pub(crate) fn bigtiff_flag(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.encoder.bigtiff_flag()
    }

    #[inline]
    pub fn finish_owned(self) -> Result<()> {
        self.encoder.finish()
    }
}

impl ImageWriter for GeoTiffWriter {
    fn tile_encode_spec(&self) -> Option<TileEncodeSpec> {
        Some(TileEncodeSpec {
            layout: self.layout,
            compression: self.compression,
            format: self.format,
            sparse_zero_tiles: self.layout.is_tiled() && format_supports_sparse_zero(self.format),
            downsample_2x2: false,
        })
    }

    fn write_tile(&mut self, tx: usize, ty: usize, w: usize, h: usize, data: &[u8]) -> Result<()> {
        let (_, _, block_index) = self.layout.validate_block(
            "GeoTIFF",
            self.width,
            self.height,
            self.bytes_per_pixel,
            tx,
            ty,
            w,
            h,
            data.len(),
        )?;
        self.encoder.write_block(block_index, data, w, h)
    }

    fn write_prepared_tile(
        &mut self,
        tx: usize,
        ty: usize,
        w: usize,
        h: usize,
        tile: &PreparedTile,
    ) -> Result<()> {
        match tile {
            PreparedTile::Raw(bytes) => self.write_tile(tx, ty, w, h, bytes),
            PreparedTile::Sparse => {
                let (_, _, block_index) =
                    self.layout
                        .validate_block_dims("GeoTIFF", self.width, self.height, tx, ty, w, h)?;
                self.encoder.write_block_sparse(block_index)
            }
            PreparedTile::Compressed { payload, .. } => {
                let (_, _, block_index) =
                    self.layout
                        .validate_block_dims("GeoTIFF", self.width, self.height, tx, ty, w, h)?;
                self.encoder.write_block_raw(block_index, payload)
            }
        }
    }

    fn finish(self: Box<Self>) -> Result<()> {
        self.encoder.finish()
    }
}

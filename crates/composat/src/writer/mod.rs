pub(crate) mod atomic;
pub mod cog;
pub(crate) mod crs_params;
pub mod geokeys;
pub mod geotiff_encoder;
pub mod netcdf;
pub mod png;
pub(crate) mod tiff_ifd;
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
use crate::writer::geotiff_encoder::GeoTiffEncoder;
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

/// Abstract streaming image writer trait (extensible to WebP/NetCDF/Zarr later).
pub trait ImageWriter: Send {
    /// Write one tiled or stripped RGBA8 / RGB8 block at tile index `(tx, ty)`.
    fn write_tile(&mut self, tx: usize, ty: usize, w: usize, h: usize, data: &[u8]) -> Result<()>;

    /// Finalize metadata headers/IFD and flush to disk.
    fn finish(self: Box<Self>) -> Result<()>;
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
}

impl GeoTiffWriter {
    pub fn create(
        path: impl AsRef<Path>,
        area: &AreaDefinition,
        options: GeoTiffOptions,
    ) -> Result<Self> {
        let metadata = build_geotiff_metadata(area);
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
        })
    }

    #[inline]
    pub fn is_bigtiff(&self) -> bool {
        self.encoder.is_bigtiff()
    }

    #[inline]
    pub fn finish_owned(self) -> Result<()> {
        self.encoder.finish()
    }
}

impl ImageWriter for GeoTiffWriter {
    fn write_tile(&mut self, tx: usize, ty: usize, w: usize, h: usize, data: &[u8]) -> Result<()> {
        let block_index = match self.layout {
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => {
                let tiles_x = self.width.div_ceil(tile_width);
                let tiles_y = self.height.div_ceil(tile_height);
                if tx >= tiles_x || ty >= tiles_y {
                    return Err(ComposatError::Writer(format!(
                        "tile index ({tx},{ty}) out of bounds ({tiles_x}x{tiles_y})"
                    )));
                }
                ty * tiles_x + tx
            }
            TiffLayout::Stripped { rows_per_strip } => {
                let strips = self.height.div_ceil(rows_per_strip);
                if tx != 0 || ty >= strips {
                    return Err(ComposatError::Writer(format!(
                        "strip index ({tx},{ty}) invalid for {strips} strips"
                    )));
                }
                if w != self.width {
                    return Err(ComposatError::Writer(format!(
                        "strip width {w} != image width {}",
                        self.width
                    )));
                }
                let expected_h = (self.height - ty * rows_per_strip).min(rows_per_strip);
                if h != expected_h {
                    return Err(ComposatError::Writer(format!(
                        "strip {ty} height {h} != expected {expected_h}"
                    )));
                }
                ty
            }
        };
        self.encoder.write_block(block_index, data, w, h)
    }

    fn finish(self: Box<Self>) -> Result<()> {
        self.encoder.finish()
    }
}

use std::io::Write;
use std::path::Path;

use hdf5_writer::{
    AttributeBuilder, ByteOrder, DatasetBuilder, Datatype, FilterDescription, Hdf5Builder,
    WriteOptions, FILTER_DEFLATE, FILTER_SHUFFLE,
};

use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::geo::{AreaDefinition, CrsDescriptor};
use crate::writer::atomic::AtomicFile;
use crate::writer::crs_params::{
    geostationary_wkt, proj4_wkt, Ellipsoid, Proj4Params, WEB_MERCATOR_WKT, WGS84_INV_FLATTENING,
    WGS84_SEMI_MAJOR_M, WGS84_WKT,
};
use crate::writer::{ImageWriter, TiffLayout};

/// Default zlib/deflate compression level for NetCDF-4 datasets.
pub const DEFAULT_NETCDF_DEFLATE_LEVEL: u8 = 4;

/// Optional CF-1.8 variable and global metadata attached by [`NetcdfWriter`].
#[derive(Clone, Debug, Default)]
pub struct NetcdfMetadata {
    pub variable_name: Option<String>,
    pub long_name: Option<String>,
    pub units: Option<String>,
    pub platform: Option<String>,
    pub sensor: Option<String>,
    pub observation_time: Option<String>,
    pub composite: Option<String>,
}

/// Options controlling [`NetcdfWriter`] chunking, compression, pixel format, and metadata.
#[derive(Clone, Debug)]
pub struct NetcdfOptions {
    pub layout: TiffLayout,
    pub format: PixelFormat,
    pub deflate_level: Option<u8>,
    pub shuffle: bool,
    pub metadata: NetcdfMetadata,
}

impl Default for NetcdfOptions {
    fn default() -> Self {
        Self {
            layout: TiffLayout::default(),
            format: PixelFormat::Rgba8,
            deflate_level: Some(DEFAULT_NETCDF_DEFLATE_LEVEL),
            shuffle: true,
            metadata: NetcdfMetadata::default(),
        }
    }
}

/// Pure-Rust NetCDF-4 writer backed directly by `hdf5-writer` and `AtomicFile`.
///
/// Emits standard HDF5 Dimension Scales (`CLASS`, `NAME`, `_Netcdf4Dimid`, `REFERENCE_LIST`,
/// `DIMENSION_LIST`) and CF-1.8 / GDAL-compatible coordinate and grid-mapping metadata.
///
/// Tiles/strips arriving in arbitrary order from parallel `TileScheduler` workers are placed
/// directly into the final HDF5 little-endian buffer layout: `(y, x)` for `Float32`/`Gray8` and
/// planar `(band, y, x)` for `Rgb8`/`Rgba8`, avoiding any extra transpose or byte-swap copy.
pub struct NetcdfWriter {
    atomic: AtomicFile,
    area: AreaDefinition,
    width: usize,
    height: usize,
    layout: TiffLayout,
    format: PixelFormat,
    bytes_per_pixel: usize,
    deflate_level: Option<u8>,
    shuffle: bool,
    metadata: NetcdfMetadata,
    data: Vec<u8>,
    written_blocks: Vec<bool>,
    blocks_written: usize,
}

impl NetcdfWriter {
    pub fn create(
        path: impl AsRef<Path>,
        area: &AreaDefinition,
        options: NetcdfOptions,
    ) -> Result<Self> {
        let width = area.width();
        let height = area.height();
        if width == 0 || height == 0 {
            return Err(ComposatError::Writer(format!(
                "NetCDF dimensions must be > 0, got {width}x{height}"
            )));
        }
        if let Some(level) = options.deflate_level {
            if level > 9 {
                return Err(ComposatError::Writer(format!(
                    "NetCDF deflate level must be in 0..=9, got {level}"
                )));
            }
        }

        let total_blocks = match options.layout {
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => {
                if tile_width == 0 || tile_height == 0 {
                    return Err(ComposatError::Writer(
                        "NetCDF tile dimensions must be > 0".to_string(),
                    ));
                }
                width
                    .div_ceil(tile_width)
                    .checked_mul(height.div_ceil(tile_height))
                    .ok_or_else(|| {
                        ComposatError::Writer("NetCDF tile count overflow".to_string())
                    })?
            }
            TiffLayout::Stripped { rows_per_strip } => {
                if rows_per_strip == 0 {
                    return Err(ComposatError::Writer(
                        "NetCDF rows_per_strip must be > 0".to_string(),
                    ));
                }
                height.div_ceil(rows_per_strip)
            }
        };

        let bytes_per_pixel = options.format.bytes_per_pixel();
        let total_bytes = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(bytes_per_pixel))
            .ok_or_else(|| {
                ComposatError::Writer("NetCDF data buffer size overflow".to_string())
            })?;

        let atomic = AtomicFile::create(path)?;
        Ok(Self {
            atomic,
            area: area.clone(),
            width,
            height,
            layout: options.layout,
            format: options.format,
            bytes_per_pixel,
            deflate_level: options.deflate_level,
            shuffle: options.shuffle,
            metadata: options.metadata,
            data: vec![0u8; total_bytes],
            written_blocks: vec![false; total_blocks],
            blocks_written: 0,
        })
    }

    pub fn finish_owned(self) -> Result<()> {
        let Self {
            mut atomic,
            area,
            width,
            height,
            layout,
            format,
            deflate_level,
            shuffle,
            metadata,
            data,
            written_blocks,
            blocks_written,
            ..
        } = self;

        if blocks_written != written_blocks.len() {
            return Err(ComposatError::Writer(format!(
                "incomplete NetCDF output: wrote {blocks_written}/{} blocks",
                written_blocks.len()
            )));
        }

        let bytes = {
            let builder =
                build_hdf5_netcdf4(&area, width, height, layout, format, deflate_level, shuffle, &metadata, data)?;
            let plan = builder
                .into_plan()
                .map_err(|e| ComposatError::Writer(format!("NetCDF-4 HDF5 plan error: {e}")))?;
            plan.encode(WriteOptions::default())
                .map_err(|e| ComposatError::Writer(format!("NetCDF-4 HDF5 encode error: {e}")))?
        };

        atomic.write_all(&bytes)?;
        atomic.persist()
    }
}

impl ImageWriter for NetcdfWriter {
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
                        "NetCDF tile index ({tx},{ty}) out of bounds ({tiles_x}x{tiles_y})"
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
                        "NetCDF strip index ({tx},{ty}) invalid for {strips} strips"
                    )));
                }
                let y0 = ty * rows_per_strip;
                let expected_h = (self.height - y0).min(rows_per_strip);
                (0, y0, self.width, expected_h, ty)
            }
        };

        if w != expected_w || h != expected_h {
            return Err(ComposatError::Writer(format!(
                "NetCDF block ({tx},{ty}) dimensions {w}x{h} != expected {expected_w}x{expected_h}"
            )));
        }

        let expected_len = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(self.bytes_per_pixel))
            .ok_or_else(|| ComposatError::Writer("NetCDF block byte size overflow".to_string()))?;
        if data.len() != expected_len {
            return Err(ComposatError::Writer(format!(
                "NetCDF block ({tx},{ty}) byte length {} != expected {expected_len}",
                data.len()
            )));
        }

        if self.written_blocks[block_idx] {
            return Err(ComposatError::Writer(format!(
                "duplicate NetCDF block index ({tx},{ty})"
            )));
        }

        match self.format {
            PixelFormat::Float32 | PixelFormat::Gray8 { .. } => {
                let bpp = self.bytes_per_pixel;
                let row_stride = self.width * bpp;
                if x0 == 0 && w == self.width {
                    let dst_start = y0 * row_stride;
                    self.data[dst_start..dst_start + expected_len].copy_from_slice(data);
                } else {
                    let src_stride = w * bpp;
                    for r in 0..h {
                        let src_start = r * src_stride;
                        let dst_start = (y0 + r) * row_stride + x0 * bpp;
                        self.data[dst_start..dst_start + src_stride]
                            .copy_from_slice(&data[src_start..src_start + src_stride]);
                    }
                }
            }
            PixelFormat::Rgb8 { .. } | PixelFormat::Rgba8 => {
                let bands = self.bytes_per_pixel;
                let plane_size = self.width * self.height;
                for r in 0..h {
                    let dst_row_off = (y0 + r) * self.width + x0;
                    let src_row_off = r * w * bands;
                    for c in 0..w {
                        let src_px = src_row_off + c * bands;
                        let dst_px = dst_row_off + c;
                        for b in 0..bands {
                            self.data[b * plane_size + dst_px] = data[src_px + b];
                        }
                    }
                }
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

fn h5_err(context: &str, err: hdf5_writer::Error) -> ComposatError {
    ComposatError::Writer(format!("NetCDF-4 {context} error: {err}"))
}

fn sanitize_variable_name(raw: Option<&str>) -> String {
    let base = raw.unwrap_or("data");
    let mut name: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if name.is_empty() || name.as_bytes()[0].is_ascii_digit() {
        name.insert_str(0, "var_");
    }
    if matches!(name.as_str(), "x" | "y" | "lon" | "lat" | "band" | "crs") {
        name.push_str("_data");
    }
    name
}

fn is_geographic_crs(desc: &CrsDescriptor) -> bool {
    matches!(
        desc,
        CrsDescriptor::GeographicWgs84
            | CrsDescriptor::Proj4 {
                is_geographic: true,
                ..
            }
    )
}

#[allow(clippy::too_many_arguments)]
fn build_hdf5_netcdf4(
    area: &AreaDefinition,
    width: usize,
    height: usize,
    layout: TiffLayout,
    format: PixelFormat,
    deflate_level: Option<u8>,
    shuffle: bool,
    metadata: &NetcdfMetadata,
    data: Vec<u8>,
) -> Result<Hdf5Builder> {
    let var_name = sanitize_variable_name(metadata.variable_name.as_deref());
    let crs_desc = area.projection().crs_descriptor();
    let is_geo = is_geographic_crs(&crs_desc);

    let (y_name, y_std, y_long, y_units, x_name, x_std, x_long, x_units) = if is_geo {
        (
            "lat",
            "latitude",
            "latitude",
            "degrees_north",
            "lon",
            "longitude",
            "longitude",
            "degrees_east",
        )
    } else {
        (
            "y",
            "projection_y_coordinate",
            "y coordinate of projection",
            "m",
            "x",
            "projection_x_coordinate",
            "x coordinate of projection",
            "m",
        )
    };

    let y_coords: Vec<f64> = (0..height)
        .map(|row| area.pixel_to_xy(0.0, row as f64).1)
        .collect();
    let x_coords: Vec<f64> = (0..width)
        .map(|col| area.pixel_to_xy(col as f64, 0.0).0)
        .collect();

    let mut builder = Hdf5Builder::new()
        .attribute(AttributeBuilder::fixed_string("Conventions", "CF-1.8"))
        .attribute(AttributeBuilder::fixed_string("creator", "composat"));
    if let Some(ref platform) = metadata.platform {
        builder = builder.attribute(AttributeBuilder::fixed_string("platform", platform));
    }
    if let Some(ref sensor) = metadata.sensor {
        builder = builder.attribute(AttributeBuilder::fixed_string("sensor", sensor));
    }
    if let Some(ref obs_time) = metadata.observation_time {
        builder = builder.attribute(AttributeBuilder::fixed_string("observation_time", obs_time));
    }
    if let Some(ref composite) = metadata.composite {
        builder = builder.attribute(AttributeBuilder::fixed_string("composite", composite));
    }

    let (is_3d, bands): (bool, usize) = match format {
        PixelFormat::Float32 | PixelFormat::Gray8 { .. } => (false, 1),
        PixelFormat::Rgb8 { .. } => (true, 3),
        PixelFormat::Rgba8 => (true, 4),
    };

    let (y_dim_id, x_dim_id) = if is_3d {
        let band_values: Vec<u8> = (1..=(bands as u8)).collect();
        let band_names = if bands == 3 {
            "red, green, blue"
        } else {
            "red, green, blue, alpha"
        };
        let band_ds = DatasetBuilder::typed_data("band", vec![bands as u64], &band_values)
            .map_err(|e| h5_err("band coordinate", e))?
            .attribute(AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(AttributeBuilder::fixed_string("NAME", "band"))
            .attribute(
                AttributeBuilder::scalar("_Netcdf4Dimid", 0_i32)
                    .map_err(|e| h5_err("_Netcdf4Dimid", e))?,
            )
            .attribute(AttributeBuilder::object_reference_list(
                "REFERENCE_LIST",
                vec![(var_name.clone(), 0)],
            ))
            .attribute(AttributeBuilder::fixed_string("long_name", "band"))
            .attribute(AttributeBuilder::fixed_string("band_names", band_names));
        builder = builder.dataset(band_ds);
        (1_u32, 2_u32)
    } else {
        (0_u32, 1_u32)
    };

    let y_ds = DatasetBuilder::typed_data(y_name, vec![height as u64], &y_coords)
        .map_err(|e| h5_err("y coordinate", e))?
        .attribute(AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(AttributeBuilder::fixed_string("NAME", y_name))
        .attribute(
            AttributeBuilder::scalar("_Netcdf4Dimid", y_dim_id as i32)
                .map_err(|e| h5_err("_Netcdf4Dimid", e))?,
        )
        .attribute(AttributeBuilder::object_reference_list(
            "REFERENCE_LIST",
            vec![(var_name.clone(), y_dim_id)],
        ))
        .attribute(AttributeBuilder::fixed_string("standard_name", y_std))
        .attribute(AttributeBuilder::fixed_string("long_name", y_long))
        .attribute(AttributeBuilder::fixed_string("units", y_units))
        .attribute(AttributeBuilder::fixed_string("axis", "Y"));

    let x_ds = DatasetBuilder::typed_data(x_name, vec![width as u64], &x_coords)
        .map_err(|e| h5_err("x coordinate", e))?
        .attribute(AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(AttributeBuilder::fixed_string("NAME", x_name))
        .attribute(
            AttributeBuilder::scalar("_Netcdf4Dimid", x_dim_id as i32)
                .map_err(|e| h5_err("_Netcdf4Dimid", e))?,
        )
        .attribute(AttributeBuilder::object_reference_list(
            "REFERENCE_LIST",
            vec![(var_name.clone(), x_dim_id)],
        ))
        .attribute(AttributeBuilder::fixed_string("standard_name", x_std))
        .attribute(AttributeBuilder::fixed_string("long_name", x_long))
        .attribute(AttributeBuilder::fixed_string("units", x_units))
        .attribute(AttributeBuilder::fixed_string("axis", "X"));

    let crs_ds = build_crs_dataset(area, &crs_desc)?;

    let (datatype, elem_size) = match format {
        PixelFormat::Float32 => (
            Datatype::FloatingPoint {
                size: 4,
                byte_order: ByteOrder::LittleEndian,
            },
            4_usize,
        ),
        PixelFormat::Gray8 { .. } | PixelFormat::Rgb8 { .. } | PixelFormat::Rgba8 => (
            Datatype::FixedPoint {
                size: 1,
                signed: false,
                byte_order: ByteOrder::LittleEndian,
            },
            1_usize,
        ),
    };

    let (chunk_h, chunk_w) = match layout {
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => (tile_height.min(height), tile_width.min(width)),
        TiffLayout::Stripped { rows_per_strip } => (rows_per_strip.min(height), width),
    };

    let (shape, chunk_shape, dim_targets) = if is_3d {
        (
            vec![bands as u64, height as u64, width as u64],
            vec![1_u64, chunk_h as u64, chunk_w as u64],
            vec![
                vec!["band".to_string()],
                vec![y_name.to_string()],
                vec![x_name.to_string()],
            ],
        )
    } else {
        (
            vec![height as u64, width as u64],
            vec![chunk_h as u64, chunk_w as u64],
            vec![vec![y_name.to_string()], vec![x_name.to_string()]],
        )
    };

    let mut data_ds = DatasetBuilder::new(var_name, datatype, shape)
        .raw_data(data)
        .chunked(chunk_shape)
        .attribute(AttributeBuilder::vlen_object_references(
            "DIMENSION_LIST",
            dim_targets,
        ))
        .attribute(AttributeBuilder::fixed_string("grid_mapping", "crs"));

    if let Some(level) = deflate_level {
        if shuffle && elem_size > 1 {
            data_ds = data_ds.filter(FilterDescription {
                id: FILTER_SHUFFLE,
                name: None,
                client_data: vec![elem_size as u32],
            });
        }
        data_ds = data_ds.filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![u32::from(level)],
        });
    }

    match format {
        PixelFormat::Float32 => {
            data_ds = data_ds
                .fill_value(f32::NAN.to_le_bytes().to_vec())
                .attribute(
                    AttributeBuilder::scalar("_FillValue", f32::NAN)
                        .map_err(|e| h5_err("_FillValue", e))?,
                );
        }
        PixelFormat::Gray8 { nodata } | PixelFormat::Rgb8 { nodata } => {
            data_ds = data_ds.fill_value(vec![nodata]).attribute(
                AttributeBuilder::scalar("_FillValue", nodata)
                    .map_err(|e| h5_err("_FillValue", e))?,
            );
        }
        PixelFormat::Rgba8 => {}
    }

    if let Some(ref long_name) = metadata.long_name {
        data_ds = data_ds.attribute(AttributeBuilder::fixed_string("long_name", long_name));
    }
    if let Some(ref units) = metadata.units {
        data_ds = data_ds.attribute(AttributeBuilder::fixed_string("units", units));
    }

    Ok(builder
        .dataset(y_ds)
        .dataset(x_ds)
        .dataset(crs_ds)
        .dataset(data_ds))
}

fn build_crs_dataset(area: &AreaDefinition, crs_desc: &CrsDescriptor) -> Result<DatasetBuilder> {
    let extent = area.extent();
    let geo_transform = format!(
        "{} {} 0 {} 0 {}",
        extent[0],
        area.pixel_size_x(),
        extent[3],
        -area.pixel_size_y()
    );
    let proj4 = area.projection().proj4_string();

    let mut ds = DatasetBuilder::typed_data("crs", vec![], &[0_i32])
        .map_err(|e| h5_err("crs dataset", e))?
        .attribute(AttributeBuilder::fixed_string(
            "GeoTransform",
            &geo_transform,
        ))
        .attribute(AttributeBuilder::fixed_string("proj4", &proj4));

    let set_f64 = |ds: DatasetBuilder, name: &str, value: f64| -> Result<DatasetBuilder> {
        Ok(ds.attribute(AttributeBuilder::scalar(name, value).map_err(|e| h5_err(name, e))?))
    };
    let set_f64_vec = |ds: DatasetBuilder, name: &str, values: &[f64]| -> Result<DatasetBuilder> {
        Ok(ds.attribute(AttributeBuilder::vector(name, values).map_err(|e| h5_err(name, e))?))
    };
    let write_ellipsoid = |mut ds: DatasetBuilder, e: &Ellipsoid| -> Result<DatasetBuilder> {
        ds = set_f64(ds, "semi_major_axis", e.a)?;
        ds = set_f64(ds, "semi_minor_axis", e.b)?;
        if let Some(inv_f) = e.inv_f {
            ds = set_f64(ds, "inverse_flattening", inv_f)?;
        }
        Ok(ds)
    };

    match *crs_desc {
        CrsDescriptor::GeographicWgs84 => {
            ds = ds
                .attribute(AttributeBuilder::fixed_string("grid_mapping_name", "latitude_longitude"))
                .attribute(AttributeBuilder::fixed_string("crs_wkt", WGS84_WKT))
                .attribute(AttributeBuilder::fixed_string("spatial_ref", WGS84_WKT));
            ds = set_f64(ds, "longitude_of_prime_meridian", 0.0)?;
            ds = set_f64(ds, "semi_major_axis", WGS84_SEMI_MAJOR_M)?;
            ds = set_f64(ds, "inverse_flattening", WGS84_INV_FLATTENING)?;
        }
        CrsDescriptor::WebMercator => {
            // Keep EPSG:3857 WKT paired with spherical CF `mercator` axes (a = b = 6378137.0):
            // CF-1.8 has no `pseudo_mercator`, and WGS84 flattening makes pure-CF readers
            // decode as ellipsoidal Mercator (EPSG:3395) with ~20-30 km latitude shift.
            ds = ds
                .attribute(AttributeBuilder::fixed_string("grid_mapping_name", "mercator"))
                .attribute(AttributeBuilder::fixed_string("crs_wkt", WEB_MERCATOR_WKT))
                .attribute(AttributeBuilder::fixed_string("spatial_ref", WEB_MERCATOR_WKT));
            ds = set_f64(ds, "longitude_of_projection_origin", 0.0)?;
            ds = set_f64(ds, "standard_parallel", 0.0)?;
            ds = set_f64(ds, "false_easting", 0.0)?;
            ds = set_f64(ds, "false_northing", 0.0)?;
            ds = set_f64(ds, "semi_major_axis", WGS84_SEMI_MAJOR_M)?;
            ds = set_f64(ds, "semi_minor_axis", WGS84_SEMI_MAJOR_M)?;
        }
        CrsDescriptor::Geostationary { lon_0, h, a, b, sweep } => {
            let e = Ellipsoid::from_axes(a, b);
            let wkt = geostationary_wkt(lon_0, h, &e, &proj4);
            ds = ds
                .attribute(AttributeBuilder::fixed_string("grid_mapping_name", "geostationary"))
                .attribute(AttributeBuilder::fixed_string("sweep_angle_axis", sweep.to_string()))
                .attribute(AttributeBuilder::fixed_string("crs_wkt", &wkt))
                .attribute(AttributeBuilder::fixed_string("spatial_ref", &wkt));
            ds = set_f64(ds, "longitude_of_projection_origin", lon_0)?;
            ds = set_f64(ds, "latitude_of_projection_origin", 0.0)?;
            ds = set_f64(ds, "perspective_point_height", h)?;
            ds = write_ellipsoid(ds, &e)?;
            ds = set_f64(ds, "false_easting", 0.0)?;
            ds = set_f64(ds, "false_northing", 0.0)?;
        }
        CrsDescriptor::Proj4 { ref proj4, is_geographic, .. } => {
            let p = Proj4Params::parse(proj4);
            let e = Ellipsoid::from_proj4(&p);
            if let Some(wkt) = proj4_wkt(&p, &e, is_geographic, proj4) {
                ds = ds
                    .attribute(AttributeBuilder::fixed_string("crs_wkt", &wkt))
                    .attribute(AttributeBuilder::fixed_string("spatial_ref", &wkt));
            }
            if is_geographic {
                ds = ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "latitude_longitude"));
                ds = set_f64(ds, "longitude_of_prime_meridian", 0.0)?;
                ds = write_ellipsoid(ds, &e)?;
            } else {
                let (lon_0, lat_0, x_0, y_0) = (p.f64("lon_0", 0.0), p.f64("lat_0", 0.0), p.f64("x_0", 0.0), p.f64("y_0", 0.0));
                match p.str("proj") {
                    Some("lcc") => {
                        let lat_1 = p.f64("lat_1", 0.0);
                        ds = ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "lambert_conformal_conic"));
                        ds = set_f64_vec(ds, "standard_parallel", &[lat_1, p.f64("lat_2", lat_1)])?;
                        ds = set_f64(ds, "longitude_of_central_meridian", lon_0)?;
                        ds = set_f64(ds, "latitude_of_projection_origin", lat_0)?;
                        ds = set_f64(ds, "false_easting", x_0)?;
                        ds = set_f64(ds, "false_northing", y_0)?;
                    }
                    Some("stere") => {
                        if (lat_0.abs() - 90.0).abs() < 1e-6 {
                            ds = ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "polar_stereographic"));
                            ds = set_f64(ds, "straight_vertical_longitude_from_pole", lon_0)?;
                        } else {
                            ds = ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "stereographic"));
                            ds = set_f64(ds, "longitude_of_projection_origin", lon_0)?;
                        }
                        ds = set_f64(ds, "latitude_of_projection_origin", lat_0)?;
                        match p.opt_f64("lat_ts").filter(|_| (lat_0.abs() - 90.0).abs() < 1e-6) {
                            Some(ts) => ds = set_f64(ds, "standard_parallel", ts)?,
                            None => ds = set_f64(ds, "scale_factor_at_projection_origin", p.scale())?,
                        }
                        ds = set_f64(ds, "false_easting", x_0)?;
                        ds = set_f64(ds, "false_northing", y_0)?;
                    }
                    Some("eqc") => {
                        // CF-1.8 has no `grid_mapping_name` for projected eqc; crs_wkt carries it.
                        ds = set_f64(ds, "standard_parallel", p.f64("lat_ts", 0.0))?;
                        ds = set_f64(ds, "longitude_of_central_meridian", lon_0)?;
                        ds = set_f64(ds, "latitude_of_projection_origin", lat_0)?;
                        ds = set_f64(ds, "false_easting", x_0)?;
                        ds = set_f64(ds, "false_northing", y_0)?;
                    }
                    Some("merc") => {
                        ds = ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "mercator"));
                        ds = set_f64(ds, "longitude_of_projection_origin", lon_0)?;
                        match p.opt_f64("lat_ts") {
                            Some(ts) => ds = set_f64(ds, "standard_parallel", ts)?,
                            None => ds = set_f64(ds, "scale_factor_at_projection_origin", p.scale())?,
                        }
                        ds = set_f64(ds, "false_easting", x_0)?;
                        ds = set_f64(ds, "false_northing", y_0)?;
                    }
                    Some("tmerc") => {
                        ds = ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "transverse_mercator"));
                        ds = set_f64(ds, "longitude_of_central_meridian", lon_0)?;
                        ds = set_f64(ds, "latitude_of_projection_origin", lat_0)?;
                        ds = set_f64(ds, "scale_factor_at_central_meridian", p.scale())?;
                        ds = set_f64(ds, "false_easting", x_0)?;
                        ds = set_f64(ds, "false_northing", y_0)?;
                    }
                    _ => {}
                }
                ds = write_ellipsoid(ds, &e)?;
            }
        }
    }

    Ok(ds)
}

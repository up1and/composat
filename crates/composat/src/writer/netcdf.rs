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
    geostationary_wkt, Ellipsoid, NormalizedProj4, NormalizedProjKind, WEB_MERCATOR_WKT,
    WGS84_INV_FLATTENING, WGS84_SEMI_MAJOR_M, WGS84_WKT,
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

        let total_blocks = options.layout.block_count("NetCDF", width, height)?;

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
        let (x0, y0, block_idx) = self.layout.validate_block(
            "NetCDF",
            self.width,
            self.height,
            self.bytes_per_pixel,
            tx,
            ty,
            w,
            h,
            data.len(),
        )?;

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
                    self.data[dst_start..dst_start + data.len()].copy_from_slice(data);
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
                scatter_interleaved_tile_to_planar(
                    data,
                    w,
                    h,
                    self.bytes_per_pixel,
                    &mut self.data,
                    self.width,
                    self.height,
                    x0,
                    y0,
                );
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

/// Transpose an interleaved RGB/RGBA tile into planar `(band, y, x)` layout using
/// L1-friendly 64×16 staging blocks to avoid cross-plane strided byte writes.
#[allow(clippy::too_many_arguments)]
fn scatter_interleaved_tile_to_planar(
    src: &[u8],
    w: usize,
    h: usize,
    bands: usize,
    dst: &mut [u8],
    dst_width: usize,
    dst_height: usize,
    x0: usize,
    y0: usize,
) {
    const BLOCK_W: usize = 64;
    const BLOCK_H: usize = 16;
    let plane_size = dst_width * dst_height;
    let src_row_stride = w * bands;
    let mut stage = [[0u8; BLOCK_W * BLOCK_H]; 4];

    for r0 in (0..h).step_by(BLOCK_H) {
        let rh = (h - r0).min(BLOCK_H);
        for c0 in (0..w).step_by(BLOCK_W) {
            let cw = (w - c0).min(BLOCK_W);
            match bands {
                4 => scatter_bands::<4>(src, r0, c0, rh, cw, src_row_stride, &mut stage),
                3 => scatter_bands::<3>(src, r0, c0, rh, cw, src_row_stride, &mut stage),
                _ => unreachable!("unsupported interleaved band count {bands}"),
            }

            for (b, band_stage) in stage[..bands].iter().enumerate() {
                let plane_base = b * plane_size;
                for lr in 0..rh {
                    let st_off = lr * cw;
                    let d_off = plane_base + (y0 + r0 + lr) * dst_width + x0 + c0;
                    dst[d_off..d_off + cw].copy_from_slice(&band_stage[st_off..st_off + cw]);
                }
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn scatter_bands<const N: usize>(
    src: &[u8],
    r0: usize,
    c0: usize,
    rh: usize,
    cw: usize,
    src_row_stride: usize,
    stage: &mut [[u8; 64 * 16]; 4],
) {
    let block_row_bytes = cw * N;
    for lr in 0..rh {
        let s_off = (r0 + lr) * src_row_stride + c0 * N;
        let st_off = lr * cw;
        for (lc, px) in src[s_off..s_off + block_row_bytes].chunks_exact(N).enumerate() {
            for b in 0..N {
                stage[b][st_off + lc] = px[b];
            }
        }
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

fn attach_dim_scale(
    ds: DatasetBuilder,
    name: &str,
    dim_id: u32,
    var_name: &str,
    str_attrs: &[(&str, &str)],
) -> Result<DatasetBuilder> {
    let mut ds = ds
        .attribute(AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(AttributeBuilder::fixed_string("NAME", name))
        .attribute(
            AttributeBuilder::scalar("_Netcdf4Dimid", dim_id as i32)
                .map_err(|e| h5_err("_Netcdf4Dimid", e))?,
        )
        .attribute(AttributeBuilder::object_reference_list(
            "REFERENCE_LIST",
            vec![(var_name.to_string(), dim_id)],
        ));
    for &(k, v) in str_attrs {
        ds = ds.attribute(AttributeBuilder::fixed_string(k, v));
    }
    Ok(ds)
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
    let (y_name, y_std, y_long, y_units, x_name, x_std, x_long, x_units) = if is_geographic_crs(&crs_desc) {
        ("lat", "latitude", "latitude", "degrees_north", "lon", "longitude", "longitude", "degrees_east")
    } else {
        ("y", "projection_y_coordinate", "y coordinate of projection", "m", "x", "projection_x_coordinate", "x coordinate of projection", "m")
    };

    let y_coords: Vec<f64> = (0..height).map(|row| area.pixel_to_xy(0.0, row as f64).1).collect();
    let x_coords: Vec<f64> = (0..width).map(|col| area.pixel_to_xy(col as f64, 0.0).0).collect();

    let mut builder = Hdf5Builder::new()
        .attribute(AttributeBuilder::fixed_string("Conventions", "CF-1.8"))
        .attribute(AttributeBuilder::fixed_string("creator", "composat"));
    for (k, v) in [
        ("platform", metadata.platform.as_deref()),
        ("sensor", metadata.sensor.as_deref()),
        ("observation_time", metadata.observation_time.as_deref()),
        ("composite", metadata.composite.as_deref()),
    ] {
        if let Some(val) = v {
            builder = builder.attribute(AttributeBuilder::fixed_string(k, val));
        }
    }

    let (is_3d, bands): (bool, usize) = match format {
        PixelFormat::Float32 | PixelFormat::Gray8 { .. } => (false, 1),
        PixelFormat::Rgb8 { .. } => (true, 3),
        PixelFormat::Rgba8 => (true, 4),
    };

    let (y_dim_id, x_dim_id) = if is_3d {
        let band_values: Vec<u8> = (1..=(bands as u8)).collect();
        let band_names = if bands == 3 { "red, green, blue" } else { "red, green, blue, alpha" };
        let band_ds = attach_dim_scale(
            DatasetBuilder::typed_data("band", vec![bands as u64], &band_values)
                .map_err(|e| h5_err("band coordinate", e))?,
            "band",
            0,
            &var_name,
            &[("long_name", "band"), ("band_names", band_names)],
        )?;
        builder = builder.dataset(band_ds);
        (1_u32, 2_u32)
    } else {
        (0_u32, 1_u32)
    };

    let y_ds = attach_dim_scale(
        DatasetBuilder::typed_data(y_name, vec![height as u64], &y_coords)
            .map_err(|e| h5_err("y coordinate", e))?,
        y_name,
        y_dim_id,
        &var_name,
        &[("standard_name", y_std), ("long_name", y_long), ("units", y_units), ("axis", "Y")],
    )?;
    let x_ds = attach_dim_scale(
        DatasetBuilder::typed_data(x_name, vec![width as u64], &x_coords)
            .map_err(|e| h5_err("x coordinate", e))?,
        x_name,
        x_dim_id,
        &var_name,
        &[("standard_name", x_std), ("long_name", x_long), ("units", x_units), ("axis", "X")],
    )?;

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
    let set_f64s = |mut ds: DatasetBuilder, pairs: &[(&str, f64)]| -> Result<DatasetBuilder> {
        for &(k, v) in pairs { ds = set_f64(ds, k, v)?; }
        Ok(ds)
    };
    let set_wkt = |ds: DatasetBuilder, wkt: &str| {
        ds.attribute(AttributeBuilder::fixed_string("crs_wkt", wkt))
            .attribute(AttributeBuilder::fixed_string("spatial_ref", wkt))
    };
    let write_ellipsoid = |mut ds: DatasetBuilder, e: &Ellipsoid| -> Result<DatasetBuilder> {
        ds = set_f64s(ds, &[("semi_major_axis", e.a), ("semi_minor_axis", e.b)])?;
        if let Some(inv_f) = e.inv_f { ds = set_f64(ds, "inverse_flattening", inv_f)?; }
        Ok(ds)
    };

    match *crs_desc {
        CrsDescriptor::GeographicWgs84 => {
            ds = set_wkt(ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "latitude_longitude")), WGS84_WKT);
            ds = set_f64s(ds, &[("longitude_of_prime_meridian", 0.0), ("semi_major_axis", WGS84_SEMI_MAJOR_M), ("inverse_flattening", WGS84_INV_FLATTENING)])?;
        }
        CrsDescriptor::WebMercator => {
            // Keep EPSG:3857 WKT paired with spherical CF `mercator` axes (a = b = 6378137.0):
            // CF-1.8 has no `pseudo_mercator`, and WGS84 flattening shifts pure-CF readers ~20-30 km.
            ds = set_wkt(ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "mercator")), WEB_MERCATOR_WKT);
            ds = set_f64s(ds, &[
                ("longitude_of_projection_origin", 0.0), ("standard_parallel", 0.0),
                ("false_easting", 0.0), ("false_northing", 0.0),
                ("semi_major_axis", WGS84_SEMI_MAJOR_M), ("semi_minor_axis", WGS84_SEMI_MAJOR_M),
            ])?;
        }
        CrsDescriptor::Geostationary { lon_0, h, a, b, sweep } => {
            let e = Ellipsoid::from_axes(a, b);
            let wkt = geostationary_wkt(lon_0, h, &e, &proj4);
            ds = set_wkt(
                ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "geostationary"))
                    .attribute(AttributeBuilder::fixed_string("sweep_angle_axis", sweep.to_string())),
                &wkt,
            );
            ds = set_f64s(ds, &[("longitude_of_projection_origin", lon_0), ("latitude_of_projection_origin", 0.0), ("perspective_point_height", h)])?;
            ds = write_ellipsoid(ds, &e)?;
            ds = set_f64s(ds, &[("false_easting", 0.0), ("false_northing", 0.0)])?;
        }
        CrsDescriptor::Proj4 { ref proj4, is_geographic, .. } => {
            let norm = NormalizedProj4::parse(proj4, is_geographic);
            if let Some(err) = norm.ellipsoid_error {
                return Err(ComposatError::Projection(format!("invalid ellipsoid parameters in PROJ4 '{proj4}': {err}")));
            }
            if let Some(wkt) = norm.to_wkt(proj4) { ds = set_wkt(ds, &wkt); }
            match norm.kind {
                NormalizedProjKind::Geographic => {
                    ds = ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", "latitude_longitude"));
                    ds = set_f64(ds, "longitude_of_prime_meridian", 0.0)?;
                }
                NormalizedProjKind::Projected(ref meta) => {
                    if let Some(name) = meta.cf_grid_mapping {
                        ds = ds.attribute(AttributeBuilder::fixed_string("grid_mapping_name", name));
                    }
                    if let Some((key, vs)) = meta.cf_pair {
                        ds = ds.attribute(AttributeBuilder::vector(key, &vs).map_err(|e| h5_err(key, e))?);
                    }
                    ds = set_f64s(ds, &meta.cf_scalars)?;
                }
                NormalizedProjKind::Unknown => {}
            }
            if let Some(ref e) = norm.ellipsoid { ds = write_ellipsoid(ds, e)?; }
        }
    }

    Ok(ds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_interleaved_tile_to_planar_matches_naive_reference() {
        let dst_w = 131usize;
        let dst_h = 37usize;
        let tile_w = 65usize;
        let tile_h = 19usize;

        for bands in [3usize, 4usize] {
            let mut got = vec![0u8; dst_w * dst_h * bands];
            let mut expected = vec![0u8; dst_w * dst_h * bands];
            let plane_size = dst_w * dst_h;

            for y0 in (0..dst_h).step_by(tile_h) {
                let h = (dst_h - y0).min(tile_h);
                for x0 in (0..dst_w).step_by(tile_w) {
                    let w = (dst_w - x0).min(tile_w);
                    let mut tile = vec![0u8; w * h * bands];
                    for r in 0..h {
                        for c in 0..w {
                            for b in 0..bands {
                                let gx = x0 + c;
                                let gy = y0 + r;
                                tile[(r * w + c) * bands + b] =
                                    ((gx * 7 + gy * 13 + b * 53) & 0xFF) as u8;
                            }
                        }
                    }

                    scatter_interleaved_tile_to_planar(
                        &tile, w, h, bands, &mut got, dst_w, dst_h, x0, y0,
                    );

                    for r in 0..h {
                        let dst_row = (y0 + r) * dst_w + x0;
                        let src_row = r * w * bands;
                        for c in 0..w {
                            for b in 0..bands {
                                expected[b * plane_size + dst_row + c] =
                                    tile[src_row + c * bands + b];
                            }
                        }
                    }
                }
            }

            assert_eq!(got, expected, "planar transpose mismatch for bands={bands}");
        }
    }
}

pub mod band;
pub mod compositor;
pub mod enhancer;
pub mod error;
pub mod geo;
pub mod reader;
pub mod recipe;
pub mod resample;
pub mod scene;
pub mod scheduler;
pub mod store;
pub mod writer;

pub use band::{BandId, ByteOrder, PhysicalQuantity};
pub use compositor::{eval_channel_expr, evaluate_composite_tile, BandTileMap, CompositeScratch};
pub use enhancer::{encode_rgb_tile, quantize_unit_to_u8, ChannelStretch, PixelFormat};
pub use error::{Result, SatrsError};
pub use geo::{
    compute_tile_angles, fill_tile_angles, pixel_angles, relative_azimuth_deg, satellite_angles,
    solar_angles, solar_position_from_mjd, wrap_lon_180, AreaDefinition, CrsDescriptor,
    GeosProjection, PixelAngles, Proj4Projection, Projection, SatellitePosition, SolarPosition,
    TileAngles, DEFAULT_ANGLE_COARSE_STEP,
};
pub use reader::hsd::{
    mjd_to_utc_string, parse_hsd_header, read_hsd_header_from_path, BandCalibrationHeader,
    BandSegments, BasicInfo, CalibMode, CalibrationInfo, CalibrationLut, Calibrator, DataInfo,
    HsdDataset, HsdHeader, HsdSegmentFile, IrCalibration, NavigationInfo, ProjectionInfo,
    SegmentInfo, VnirCalibration,
};
pub use recipe::{ChannelExpr, ChannelSpec, CompositeKind, CompositeRecipe, RecipeRegistry};
pub use resample::{
    detect_strategy, BandResampler, ResampleMethod, ResampleScratch, ResampleStrategy,
    TileCoordMap, TileRect,
};
pub use scene::{CompositeRequest, RenderOptions, RenderReport, Scene};
pub use scheduler::{RenderStats, ScheduleOptions, TileScheduler};
pub use store::{
    BandStore, BandStoreMode, BandStripStream, StoreStats, StripRef, CACHE_BLOCK_ROWS,
    DEFAULT_LRU_BUDGET_BYTES,
};
pub use writer::{
    BigTiffMode, Compression, GeoTiffMetadata, GeoTiffOptions, GeoTiffWriter, ImageWriter,
    TiffLayout, BIGTIFF_AUTO_THRESHOLD_BYTES, TAG_GDAL_NODATA, TAG_GEO_ASCII_PARAMS,
    TAG_GEO_DOUBLE_PARAMS, TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};

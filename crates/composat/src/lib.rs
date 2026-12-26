pub mod band;
pub mod compositor;
pub mod enhancer;
pub mod error;
pub mod geo;
pub mod modifier;
pub mod reader;
pub mod recipe;
pub mod resample;
pub mod scene;
pub mod scheduler;
pub mod store;
pub mod writer;

pub use band::{
    BandId, BandKey, BandMeta, ByteOrder, CalibMode, CalibrationLut, CalibrationTarget,
    PhysicalQuantity, SensorKind,
};
pub use compositor::{
    eval_channel_expr, evaluate_composite_tile, evaluate_composite_tile_with_context, BandTileMap,
    CompositeContext, CompositeScratch, NightBackground,
};
pub use enhancer::{
    apply_enhancement_in_place, cira_stretch_pixel, encode_rgb_tile, encode_scalar_tile,
    encode_unit_rgb_tile, quantize_unit_to_u8, ChannelStretch, ColorStop, Colormap,
    ColormapSegmentSpec, EnhancementPreset, PiecewiseLinearStretch, PixelFormat, RgbEnhancement,
    ScalarEnhancement, CIRA_MIN_REFLECTANCE,
};
pub use error::{Result, ComposatError};
pub use geo::{
    compute_tile_angles, fill_tile_angles, pixel_angles, project_lonlat_bbox, relative_azimuth_deg,
    satellite_angles, solar_angles, solar_position_from_mjd, wrap_lon_180, AreaDefinition,
    CrsDescriptor, GeosProjection, PixelAngles, Proj4Projection, Projection, SatellitePosition,
    SolarPosition, SweepAxis, TileAngles, DEFAULT_ANGLE_COARSE_STEP,
};
pub use modifier::{
    analytic_rayleigh_optical_depth, cloud_attenuation_weight, crc32_ieee,
    default_lut_search_dirs, high_zenith_reduction, nir_reflectance_pixel, nir_reflectance_slice,
    planck_radiance_um, rayleigh_correct_slice, solar_irradiance_um, sunz_correct_pixel,
    sunz_correct_slice, sunz_reduce_in_place, sunz_reduce_pixel, sunz_reduce_slice,
    NirReflectanceConfig, RayleighBandSet, RayleighConfig, RayleighLut, RayleighMode,
    RayleighSource, SunZenithConfig, SunZenithReducerConfig, DEFAULT_ATMOSPHERE,
    RLUT_FLAG_HAS_CRC32, RLUT_MAGIC, RLUT_VERSION,
};
pub use reader::abi::{
    is_abi_dir, is_abi_file, parse_abi_band_file, AbiBandFile, AbiBandSource, AbiCalibParams,
    AbiDataset,
};
pub use reader::fci::{
    is_fci_dir, is_fci_file, FciBandChunk, FciBandEntry, FciBandSource, FciCalibParams, FciDataset,
};
pub use reader::hsd::{
    ahi_segments_for_bbox, is_hsd_dir, is_hsd_file, mjd_to_utc_string, parse_hsd_header,
    read_hsd_header_from_path, BandCalibrationHeader, BandSegments, BasicInfo, CalibrationInfo,
    Calibrator, DataInfo, HsdBandSource, HsdDataset, HsdHeader, HsdSegmentFile, HsdStripStream,
    IrCalibration, NavigationInfo, ProjectionInfo, SegmentInfo, VnirCalibration,
};
pub use reader::{BandAccessPattern, BandSource, RowStripStream, SatelliteDataset, StripRef};
pub use recipe::{
    ChannelExpr, ChannelSpec, CompositeKind, CompositeRecipe, DayNightSpec, GeoColorNightSpec,
    ModifierKind, NamedEnhancement, NightChannelSpec, NightIrAlphaSpec, NightLayerSpec,
    RecipeRegistry, SharpenSpec, TrueColorBandSpec, TrueColorGreenSpec, TrueColorSpec,
};
pub use resample::{
    detect_strategy, BandResampler, ResampleMethod, ResampleScratch, ResampleStrategy,
    TileCoordMap, TileRect,
};
pub use scene::{CompositeRequest, RenderOptions, RenderReport, Scene};
pub use scheduler::{target_pixel_size_m, RenderStats, ScheduleOptions, TileScheduler};
pub use store::{
    AtomicStoreStats, BandStore, BandStoreContext, BandStoreMode, BlockCacheKey, SharedBlockCache,
    StoreStats, CACHE_BLOCK_ROWS, DEFAULT_LRU_BUDGET_BYTES,
};
pub use writer::{
    compute_overview_dimensions, BigTiffMode, CogOptions, CogWriter, Compression, GeoTiffMetadata,
    GeoTiffOptions, GeoTiffWriter, ImageWriter, TiffLayout, BIGTIFF_AUTO_THRESHOLD_BYTES,
    TAG_GDAL_NODATA, TAG_GEO_ASCII_PARAMS, TAG_GEO_DOUBLE_PARAMS, TAG_GEO_KEY_DIRECTORY,
    TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};

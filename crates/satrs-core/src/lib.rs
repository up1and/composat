pub mod band;
pub mod error;
pub mod geo;
pub mod reader;
pub mod resample;
pub mod store;

pub use band::{BandId, ByteOrder, PhysicalQuantity};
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
pub use resample::{
    detect_strategy, BandResampler, ResampleMethod, ResampleScratch, ResampleStrategy,
    TileCoordMap, TileRect,
};
pub use store::{
    BandStore, BandStoreMode, BandStripStream, StoreStats, StripRef, CACHE_BLOCK_ROWS,
    DEFAULT_LRU_BUDGET_BYTES,
};

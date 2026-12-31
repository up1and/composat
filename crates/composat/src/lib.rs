//! High-level API for low-memory geostationary satellite imagery processing.
//!
//! The crate root re-exports the stable high-level facade ([`Scene`],
//! [`RenderOptions`], [`RenderReport`],
//! [`AreaDefinition`], [`RecipeRegistry`], [`ComposatError`], and related
//! configuration/value types).
//!
//! Lower-level building blocks remain accessible through their submodules
//! (`band`, `compositor`, `enhancer`, `geo`, `modifier`, `reader`, `recipe`,
//! `resample`, `scheduler`, `store`, `writer`) for advanced and diagnostic
//! usage, and their APIs may evolve more frequently than the crate-root facade.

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

pub use band::{BandKey, BandMeta, CalibMode, SensorKind};
pub use enhancer::{PixelFormat, PixelFormatMode};
pub use error::{ComposatError, Result};
pub use geo::{AreaDefinition, CrsDescriptor};
pub use modifier::RayleighMode;
pub use reader::{segments_for_bbox, SatelliteDataset};
pub use recipe::RecipeRegistry;
pub use resample::{CoordMapCacheStats, ResampleMethod};
pub use scene::{BatchRenderJob, PreparedBatch, RenderOptions, RenderReport, RenderTimings, Scene};
pub use store::{BandStoreMode, StoreStats};
pub use writer::{BigTiffMode, Compression, OutputFormat, TiffLayout};

use std::path::PathBuf;
use thiserror::Error;

use crate::band::BandKey;

pub type Result<T> = std::result::Result<T, ComposatError>;

#[derive(Debug, Error)]
pub enum ComposatError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid HSD header in {path}: {message}")]
    InvalidHsdHeader { path: PathBuf, message: String },

    #[error("Unexpected HSD block number in {path}: expected {expected}, found {found}")]
    UnexpectedBlockNumber {
        path: PathBuf,
        expected: u8,
        found: u8,
    },

    #[error("Invalid HSD header length in {path}: {message}")]
    InvalidHeaderLength { path: PathBuf, message: String },

    #[error("Band {0} not found in dataset")]
    BandNotFound(BandKey),

    #[error("Incomplete segments for band {band}: found {found}/{expected} (missing: {missing:?})")]
    IncompleteSegments {
        band: BandKey,
        found: usize,
        expected: usize,
        missing: Vec<u8>,
    },

    #[error("Invalid row range for band {band}: start={start}, count={count}, height={height}")]
    InvalidRowRange {
        band: BandKey,
        start: usize,
        count: usize,
        height: usize,
    },

    #[error("Invalid rect for band {band}: x={x}, y={y}, w={w}, h={h} (dims {width}x{height})")]
    InvalidRect {
        band: BandKey,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        width: usize,
        height: usize,
    },

    #[error("Calibration error for band {band}: {message}")]
    Calibration { band: BandKey, message: String },

    #[error("HDF5 error in {path}: {message}")]
    Hdf5 { path: PathBuf, message: String },

    #[error("BandStore error: {0}")]
    Store(String),

    #[error("Projection error: {0}")]
    Projection(String),

    #[error("Invalid area definition: {0}")]
    InvalidArea(String),

    #[error("Resampling error: {0}")]
    Resample(String),

    #[error("Recipe error: {0}")]
    Recipe(String),

    #[error("Modifier error: {0}")]
    Modifier(String),

    #[error("Composite '{0}' not found in recipe registry")]
    CompositeNotFound(String),

    #[error("Writer error: {0}")]
    Writer(String),
}

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::band::{BandId, BandKey, BandMeta, SensorKind};
use crate::error::{Result, ComposatError};
use crate::geo::{AreaDefinition, GeosProjection, SatellitePosition};
use crate::reader::hsd::header::{is_bzip2_file, read_hsd_header_from_path, HsdHeader};
use crate::reader::hsd::source::HsdBandSource;
use crate::reader::{BandAccessPattern, BandSource, SatelliteDataset};
use crate::store::BandStoreContext;

impl AreaDefinition {
    /// Derive the exact native GEOS `AreaDefinition` for a discovered HSD band.
    pub fn from_band_segments(segs: &BandSegments) -> Result<Self> {
        segs.area_definition()
    }
}

/// A single discovered HSD segment file with its parsed header.
#[derive(Clone, Debug)]
pub struct HsdSegmentFile {
    pub path: PathBuf,
    pub is_bzip2: bool,
    pub header: HsdHeader,
}

/// Ordered collection of segment files belonging to one AHI band.
#[derive(Clone, Debug)]
pub struct BandSegments {
    band: BandId,
    segments: Vec<HsdSegmentFile>,
    width: usize,
    height: usize,
    expected_segments: usize,
    missing_segments: Vec<u8>,
}

impl BandSegments {
    fn from_segments(band: BandId, mut segments: Vec<HsdSegmentFile>) -> Result<Self> {
        if segments.is_empty() {
            return Err(ComposatError::BandNotFound(BandKey::from(band)));
        }

        segments.sort_by_key(|s| s.header.segment.segment_seq_no);

        // Deduplicate check and consistency validation across segments.
        let expected_segments = segments[0].header.segment.total_segments as usize;
        let width = segments[0].header.data.num_cols as usize;
        let mut seen = vec![false; expected_segments + 1];
        let mut total_lines = 0usize;

        for seg in &segments {
            let hdr = &seg.header;
            if hdr.data.num_cols as usize != width {
                return Err(ComposatError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!(
                        "inconsistent column count for {band}: expected {width}, found {}",
                        hdr.data.num_cols
                    ),
                });
            }
            if hdr.segment.total_segments as usize != expected_segments {
                return Err(ComposatError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!(
                        "inconsistent total_segments for {band}: expected {expected_segments}, found {}",
                        hdr.segment.total_segments
                    ),
                });
            }
            let seq = hdr.segment.segment_seq_no as usize;
            if seq >= seen.len() {
                return Err(ComposatError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!("segment_seq_no {seq} exceeds total_segments {expected_segments}"),
                });
            }
            if seen[seq] {
                return Err(ComposatError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!("duplicate segment {seq}/{expected_segments} for {band}"),
                });
            }
            seen[seq] = true;
            total_lines += hdr.data.num_lines as usize;
        }

        let missing_segments: Vec<u8> = (1..=expected_segments)
            .filter(|&i| !seen[i])
            .map(|i| i as u8)
            .collect();

        // If all segments are present, verify contiguous 1-based line ranges.
        let height = if missing_segments.is_empty() {
            let mut expected_first_line = 1usize;
            for seg in &segments {
                let first_line = seg.header.segment.first_line_no as usize;
                if first_line != expected_first_line {
                    return Err(ComposatError::InvalidHsdHeader {
                        path: seg.path.clone(),
                        message: format!(
                            "non-contiguous first_line_no for {band} seg {}: expected {expected_first_line}, found {first_line}",
                            seg.header.segment.segment_seq_no
                        ),
                    });
                }
                expected_first_line += seg.header.data.num_lines as usize;
            }
            total_lines
        } else {
            // Best-effort full height from the furthest segment end line.
            segments
                .iter()
                .map(|s| {
                    (s.header.segment.first_line_no as usize).saturating_sub(1)
                        + s.header.data.num_lines as usize
                })
                .max()
                .unwrap_or(total_lines)
        };

        Ok(Self {
            band,
            segments,
            width,
            height,
            expected_segments,
            missing_segments,
        })
    }

    #[inline]
    pub fn band(&self) -> BandId {
        self.band
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn expected_segments(&self) -> usize {
        self.expected_segments
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.missing_segments.is_empty()
    }

    #[inline]
    pub fn missing_segments(&self) -> &[u8] {
        &self.missing_segments
    }

    #[inline]
    pub fn first_header(&self) -> &HsdHeader {
        &self.segments[0].header
    }

    #[inline]
    pub fn segments(&self) -> &[HsdSegmentFile] {
        &self.segments
    }

    /// Derive the exact native GEOS `AreaDefinition` for this band.
    pub fn area_definition(&self) -> Result<AreaDefinition> {
        let hdr = self.first_header();
        let geos = GeosProjection::from_header(hdr)?;
        let first_line_0 = (hdr.segment.first_line_no as usize).saturating_sub(1);
        let name = format!("himawari_geos_{}x{}", self.width, self.height);
        AreaDefinition::from_geos_grid(name, geos, self.width, self.height, first_line_0)
    }

    pub fn ensure_complete(&self) -> Result<()> {
        if !self.is_complete() {
            return Err(ComposatError::IncompleteSegments {
                band: BandKey::from(self.band),
                found: self.segments.len(),
                expected: self.expected_segments,
                missing: self.missing_segments.clone(),
            });
        }
        Ok(())
    }
}

/// Discovered Himawari HSD dataset grouping all available bands and segments.
#[derive(Clone, Debug)]
pub struct HsdDataset {
    bands: BTreeMap<BandId, BandSegments>,
    metas: BTreeMap<BandKey, BandMeta>,
    platform: String,
    obs_time_midpoint_mjd: f64,
    satellite_position: SatellitePosition,
}

impl HsdDataset {
    /// Scan a directory for `.DAT` and `.DAT.bz2` HSD files (case-insensitive) and group by band.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() && is_hsd_candidate_path(&path) {
                paths.push(path);
            }
        }
        paths.sort();
        Self::from_paths(&paths)
    }

    /// Build a dataset from an explicit list of HSD file paths.
    pub fn from_paths(paths: &[PathBuf]) -> Result<Self> {
        let mut grouped: BTreeMap<BandId, Vec<HsdSegmentFile>> = BTreeMap::new();

        for path in paths {
            let is_bzip2 = is_bzip2_file(path)?;
            let header = read_hsd_header_from_path(path)?;
            let band = header.band_id().ok_or_else(|| ComposatError::InvalidHsdHeader {
                path: path.clone(),
                message: format!("unsupported band number {}", header.calib.band_number),
            })?;
            grouped.entry(band).or_default().push(HsdSegmentFile {
                path: path.clone(),
                is_bzip2,
                header,
            });
        }

        let mut bands = BTreeMap::new();
        let mut metas = BTreeMap::new();
        for (band, segs) in grouped {
            let bs = BandSegments::from_segments(band, segs)?;
            let area = bs.area_definition()?;
            let key = BandKey::from(band);
            let meta = BandMeta {
                key: key.clone(),
                area,
                central_wavelength_um: bs.first_header().calib.central_wavelength_um,
                nominal_resolution_m: band.nominal_resolution_m(),
                quantity: band.quantity(),
            };
            metas.insert(key, meta);
            bands.insert(band, bs);
        }

        let (platform, obs_time_midpoint_mjd, satellite_position) =
            if let Some(hdr) = bands.values().next().map(|b| b.first_header()) {
                let start = hdr.basic.observation_start_time_mjd;
                let end = hdr.basic.observation_end_time_mjd;
                let midpoint = if end > start {
                    0.5 * (start + end)
                } else {
                    start
                };
                let sat = SatellitePosition {
                    lon_deg: hdr.proj.sub_lon,
                    lat_deg: 0.0,
                    r_s_km: hdr.proj.distance_from_earth_center,
                    r_eq_km: hdr.proj.earth_equatorial_radius,
                    r_pol_km: hdr.proj.earth_polar_radius,
                };
                (hdr.basic.satellite_name.clone(), midpoint, sat)
            } else {
                (
                    "Himawari".to_string(),
                    0.0,
                    SatellitePosition {
                        lon_deg: 140.7,
                        lat_deg: 0.0,
                        r_s_km: 42164.0,
                        r_eq_km: 6378.137,
                        r_pol_km: 6356.7523,
                    },
                )
            };

        Ok(Self {
            bands,
            metas,
            platform,
            obs_time_midpoint_mjd,
            satellite_position,
        })
    }

    #[inline]
    pub fn bands(&self) -> &BTreeMap<BandId, BandSegments> {
        &self.bands
    }

    #[inline]
    pub fn band(&self, band: BandId) -> Result<&BandSegments> {
        self.bands
            .get(&band)
            .ok_or_else(|| ComposatError::BandNotFound(BandKey::from(band)))
    }

    #[inline]
    pub fn band_count(&self) -> usize {
        self.bands.len()
    }

    #[inline]
    pub fn first_header(&self) -> Option<&HsdHeader> {
        self.bands.values().next().map(|b| b.first_header())
    }
}

impl SatelliteDataset for HsdDataset {
    #[inline]
    fn sensor(&self) -> SensorKind {
        SensorKind::Ahi
    }

    #[inline]
    fn platform(&self) -> &str {
        &self.platform
    }

    #[inline]
    fn obs_time_midpoint_mjd(&self) -> f64 {
        self.obs_time_midpoint_mjd
    }

    #[inline]
    fn satellite_position(&self) -> SatellitePosition {
        self.satellite_position
    }

    fn available_bands(&self) -> Vec<BandKey> {
        self.metas.keys().cloned().collect()
    }

    fn band_meta(&self, band: &BandKey) -> Result<&BandMeta> {
        self.metas
            .get(band)
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))
    }

    fn ensure_band_complete(&self, band: &BandKey) -> Result<()> {
        let id = band
            .as_str()
            .parse::<BandId>()
            .map_err(|_| ComposatError::BandNotFound(band.clone()))?;
        self.band(id)?.ensure_complete()
    }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern {
        BandAccessPattern::SequentialSegments
    }

    fn open_band(
        &self,
        band: &BandKey,
        store_ctx: &BandStoreContext,
    ) -> Result<Arc<dyn BandSource>> {
        let meta = self.band_meta(band)?.clone();
        let id = band
            .as_str()
            .parse::<BandId>()
            .map_err(|_| ComposatError::BandNotFound(band.clone()))?;
        let segs = self.band(id)?.clone();
        Ok(Arc::new(HsdBandSource::new(meta, segs, store_ctx)))
    }
}

/// Quick check whether a directory contains candidate HSD `.DAT` / `.DAT.bz2` files.
pub fn is_hsd_dir(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries
        .flatten()
        .any(|e| e.path().is_file() && is_hsd_candidate_path(&e.path()))
}

fn is_hsd_candidate_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".dat") || lower.ends_with(".dat.bz2")
}

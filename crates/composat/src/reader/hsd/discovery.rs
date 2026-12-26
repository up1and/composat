use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::band::{BandId, BandKey, BandMeta, SensorKind};
use crate::error::{Result, ComposatError};
use crate::geo::{AreaDefinition, GeosProjection, SatellitePosition, SweepAxis};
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
    first_line_0: usize,
    contiguous: bool,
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
            if hdr.segment.first_line_no == 0 {
                return Err(ComposatError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!(
                        "invalid first_line_no 0 for {band} seg {}",
                        hdr.segment.segment_seq_no
                    ),
                });
            }
            seen[seq] = true;
        }

        let missing_segments: Vec<u8> = (1..=expected_segments)
            .filter(|&i| !seen[i])
            .map(|i| i as u8)
            .collect();

        // Validate segment line ordering and detect gaps for partial-segment reads.
        let first_line_0 = (segments[0].header.segment.first_line_no as usize) - 1;
        let mut prev_end = first_line_0;
        let mut contiguous = true;
        for seg in &segments {
            let seg_start = (seg.header.segment.first_line_no as usize)
                .checked_sub(1)
                .ok_or_else(|| ComposatError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!(
                        "invalid first_line_no 0 for {band} seg {}",
                        seg.header.segment.segment_seq_no
                    ),
                })?;
            if seg_start < prev_end {
                return Err(ComposatError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!(
                        "overlapping or out-of-order first_line_no for {band} seg {}: expected >= {}, found {}",
                        seg.header.segment.segment_seq_no,
                        prev_end + 1,
                        seg.header.segment.first_line_no
                    ),
                });
            }
            if seg_start > prev_end {
                contiguous = false;
            }
            prev_end = seg_start + seg.header.data.num_lines as usize;
        }

        // If all segments are present, verify contiguous coverage starting at line 1.
        if missing_segments.is_empty() && (first_line_0 != 0 || !contiguous) {
            return Err(ComposatError::InvalidHsdHeader {
                path: segments[0].path.clone(),
                message: format!(
                    "complete segment set for {band} must be contiguous starting at line 1 (got first_line_no={}, contiguous={contiguous})",
                    segments[0].header.segment.first_line_no
                ),
            });
        }

        let height = prev_end - first_line_0;

        Ok(Self {
            band,
            segments,
            width,
            height,
            first_line_0,
            contiguous,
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
    pub fn first_line_0(&self) -> usize {
        self.first_line_0
    }

    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.contiguous
    }

    #[inline]
    pub fn invalid_fill_count(&self) -> u16 {
        self.first_header().calib.outside_scan_count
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
        let name = format!("himawari_geos_{}x{}", self.width, self.height);
        AreaDefinition::from_geos_grid(name, geos, self.width, self.height, self.first_line_0)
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
        self.band(id)?;
        Ok(())
    }

    fn band_supports_streaming(&self, band: &BandKey) -> bool {
        let Ok(id) = band.as_str().parse::<BandId>() else {
            return false;
        };
        self.band(id).map(|s| s.is_contiguous()).unwrap_or(false)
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
        if !segs.is_complete() {
            tracing::warn!(
                "HSD band {} is missing segments {:?} of {}; missing rows will be filled with nodata",
                band,
                segs.missing_segments(),
                segs.expected_segments()
            );
        }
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

/// Quick check whether a file path is a candidate HSD `.DAT` / `.DAT.bz2` file.
pub fn is_hsd_file(path: &Path) -> bool {
    path.is_file() && is_hsd_candidate_path(path)
}

/// Compute 1-based Himawari-8/9 full-disk segment numbers (`1..=10`) overlapping
/// a geographic bounding box `[lon_min, lat_min, lon_max, lat_max]` (WGS84 degrees).
///
/// Uses the nominal 2 km full-disk grid (5500 rows, 550 rows per segment). Points
/// outside the Earth disk are skipped; an empty `Vec` is returned if no sampled point
/// lies on the disk.
pub fn ahi_segments_for_bbox(bbox_deg: [f64; 4]) -> Result<Vec<u8>> {
    let [lon_min, lat_min, lon_max, lat_max] = bbox_deg;
    if !bbox_deg.iter().all(|v| v.is_finite()) {
        return Err(ComposatError::InvalidArea(format!(
            "geographic bbox must be finite, got {bbox_deg:?}"
        )));
    }
    if lat_min < -90.0 || lat_max > 90.0 || lat_max <= lat_min {
        return Err(ComposatError::InvalidArea(format!(
            "invalid geographic bbox latitudes [{lat_min}, {lat_max}] (expected -90 <= lat_min < lat_max <= 90)"
        )));
    }
    if lon_min < -180.0 || lon_max > 360.0 || lon_max <= lon_min || (lon_max - lon_min) > 360.0 {
        return Err(ComposatError::InvalidArea(format!(
            "invalid geographic bbox longitudes [{lon_min}, {lon_max}] (expected -180 <= lon_min < lon_max <= 360 and span <= 360)"
        )));
    }

    const ROWS: usize = 5500;
    const SEG_ROWS: usize = 550;
    const SAMPLES: usize = 65;

    let geos = GeosProjection::from_cgms(
        140.7,
        42_164.0,
        6_378.137,
        6_356.7523,
        20_466_275,
        20_466_275,
        2750.5,
        2750.5,
        SweepAxis::Y,
    )?;

    let mut lons = Vec::with_capacity(SAMPLES + 1);
    let mut lats = Vec::with_capacity(SAMPLES + 1);
    for i in 0..SAMPLES {
        let t = (i as f64) / ((SAMPLES - 1) as f64);
        lons.push(lon_min + t * (lon_max - lon_min));
        lats.push(lat_min + t * (lat_max - lat_min));
    }
    if lon_min < 140.7 && 140.7 < lon_max {
        lons.push(140.7);
    }
    if lat_min < 0.0 && 0.0 < lat_max {
        lats.push(0.0);
    }

    let mut min_line = f64::INFINITY;
    let mut max_line = f64::NEG_INFINITY;
    for &lat in &lats {
        for &lon in &lons {
            if let Some((_col, line)) = geos.lonlat_to_pixel(lon, lat) {
                if line.is_finite() {
                    min_line = min_line.min(line);
                    max_line = max_line.max(line);
                }
            }
        }
    }

    if !min_line.is_finite() || !max_line.is_finite() {
        return Ok(Vec::new());
    }

    let max_row = (ROWS - 1) as f64;
    let first_row = (min_line + 0.5).floor().clamp(0.0, max_row) as usize;
    let last_row = ((max_line - 0.5).ceil().clamp(0.0, max_row) as usize).max(first_row);
    let first_seg = (first_row / SEG_ROWS) as u8 + 1;
    let last_seg = (last_row / SEG_ROWS) as u8 + 1;
    Ok((first_seg..=last_seg).collect())
}

fn is_hsd_candidate_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".dat") || lower.ends_with(".dat.bz2")
}

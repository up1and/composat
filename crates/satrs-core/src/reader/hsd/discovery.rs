use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::band::BandId;
use crate::error::{Result, SatrsError};
use crate::reader::hsd::header::{is_bzip2_file, read_hsd_header_from_path, HsdHeader};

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
            return Err(SatrsError::BandNotFound(band));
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
                return Err(SatrsError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!(
                        "inconsistent column count for {band}: expected {width}, found {}",
                        hdr.data.num_cols
                    ),
                });
            }
            if hdr.segment.total_segments as usize != expected_segments {
                return Err(SatrsError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!(
                        "inconsistent total_segments for {band}: expected {expected_segments}, found {}",
                        hdr.segment.total_segments
                    ),
                });
            }
            let seq = hdr.segment.segment_seq_no as usize;
            if seq >= seen.len() {
                return Err(SatrsError::InvalidHsdHeader {
                    path: seg.path.clone(),
                    message: format!("segment_seq_no {seq} exceeds total_segments {expected_segments}"),
                });
            }
            if seen[seq] {
                return Err(SatrsError::InvalidHsdHeader {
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
                    return Err(SatrsError::InvalidHsdHeader {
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

    pub fn ensure_complete(&self) -> Result<()> {
        if !self.is_complete() {
            return Err(SatrsError::IncompleteSegments {
                band: self.band,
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
            let band = header.band_id().ok_or_else(|| SatrsError::InvalidHsdHeader {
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
        for (band, segs) in grouped {
            bands.insert(band, BandSegments::from_segments(band, segs)?);
        }

        Ok(Self { bands })
    }

    #[inline]
    pub fn bands(&self) -> &BTreeMap<BandId, BandSegments> {
        &self.bands
    }

    #[inline]
    pub fn band(&self, band: BandId) -> Result<&BandSegments> {
        self.bands.get(&band).ok_or(SatrsError::BandNotFound(band))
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

fn is_hsd_candidate_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".dat") || lower.ends_with(".dat.bz2")
}

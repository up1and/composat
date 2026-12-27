use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use bzip2::read::MultiBzDecoder;

use crate::band::{BandKey, ByteOrder};
use crate::error::{Result, ComposatError};
use crate::geo::{GeosProjection, SweepAxis};

impl GeosProjection {
    /// Construct a `GeosProjection` directly from JMA HSD Block #3 metadata (`+sweep=y`).
    pub fn from_hsd_projection(proj: &ProjectionInfo) -> Result<Self> {
        Self::from_cgms(
            proj.sub_lon,
            proj.distance_from_earth_center,
            proj.earth_equatorial_radius,
            proj.earth_polar_radius,
            proj.cfac,
            proj.lfac,
            proj.coff as f64,
            proj.loff as f64,
            SweepAxis::Y,
        )
    }

    /// Construct a `GeosProjection` from an `HsdHeader`.
    pub fn from_header(hdr: &HsdHeader) -> Result<Self> {
        Self::from_hsd_projection(&hdr.proj)
    }
}

pub const BLOCK1_LEN: usize = 282;
pub const BLOCK2_LEN: usize = 50;
pub const BLOCK3_LEN: usize = 127;
pub const BLOCK4_LEN: usize = 139;
pub const BLOCK5_LEN: usize = 147;
pub const BLOCK6_LEN: usize = 259;
pub const BLOCK7_LEN: usize = 47;

/// Complete parsed metadata header for a single Himawari HSD segment file.
#[derive(Clone, Debug)]
pub struct HsdHeader {
    pub basic: BasicInfo,
    pub data: DataInfo,
    pub proj: ProjectionInfo,
    pub nav: NavigationInfo,
    pub calib: CalibrationInfo,
    pub segment: SegmentInfo,
}

impl HsdHeader {
    #[inline]
    pub fn band_key(&self) -> Option<BandKey> {
        (1..=16)
            .contains(&self.calib.band_number)
            .then(|| BandKey::new(format!("B{:02}", self.calib.band_number)))
    }

    #[inline]
    pub fn data_offset(&self) -> usize {
        self.basic.total_header_length as usize
    }

    #[inline]
    pub fn byte_order(&self) -> ByteOrder {
        self.basic.byte_order
    }
}

/// Block #1: Basic Information (282 bytes).
#[derive(Clone, Debug)]
pub struct BasicInfo {
    pub total_header_blocks: u16,
    pub byte_order: ByteOrder,
    pub satellite_name: String,
    pub proc_center_name: String,
    pub observation_area: String,
    pub other_observation_info: String,
    pub observation_timeline: u16,
    pub observation_start_time_mjd: f64,
    pub observation_end_time_mjd: f64,
    pub file_creation_time_mjd: f64,
    pub total_header_length: u32,
    pub total_data_length: u32,
    pub quality_flags: [u8; 4],
    pub file_format_version: String,
    pub file_name: String,
}

/// Block #2: Data Information (50 bytes).
#[derive(Clone, Debug)]
pub struct DataInfo {
    pub bits_per_pixel: u16,
    pub num_cols: u16,
    pub num_lines: u16,
    pub compression_flag: u8,
}

/// Block #3: Projection Information (127 bytes).
#[derive(Clone, Debug)]
pub struct ProjectionInfo {
    pub sub_lon: f64,
    pub cfac: u32,
    pub lfac: u32,
    pub coff: f32,
    pub loff: f32,
    pub distance_from_earth_center: f64,
    pub earth_equatorial_radius: f64,
    pub earth_polar_radius: f64,
    pub req2_rpol2_by_req2: f64,
    pub rpol2_by_req2: f64,
    pub req2_by_rpol2: f64,
    pub coefficient_for_sd: f64,
    pub resampling_types: u16,
    pub resampling_size: u16,
}

/// Block #4: Navigation Information (139 bytes).
#[derive(Clone, Debug)]
pub struct NavigationInfo {
    pub nav_time_mjd: f64,
    pub ssp_lon: f64,
    pub ssp_lat: f64,
    pub distance_earth_center_to_sat: f64,
    pub nadir_lon: f64,
    pub nadir_lat: f64,
    pub sun_pos_km: [f64; 3],
    pub moon_pos_km: [f64; 3],
}

/// Block #5: Calibration Information (147 bytes).
#[derive(Clone, Debug)]
pub struct CalibrationInfo {
    pub band_number: u16,
    pub central_wavelength_um: f64,
    pub valid_bits_per_pixel: u16,
    pub error_pixel_count: u16,
    pub outside_scan_count: u16,
    pub gain: f64,
    pub offset: f64,
    pub band_specific: BandCalibrationHeader,
}

#[derive(Clone, Debug)]
pub enum BandCalibrationHeader {
    Vnir(VnirCalibration),
    Ir(IrCalibration),
}

#[derive(Clone, Debug)]
pub struct VnirCalibration {
    pub rad_to_albedo: f64,
    pub coeff_update_time_mjd: f64,
    pub cali_gain: f64,
    pub cali_offset: f64,
}

#[derive(Clone, Debug)]
pub struct IrCalibration {
    pub c0_rad2tb: f64,
    pub c1_rad2tb: f64,
    pub c2_rad2tb: f64,
    pub c0_tb2rad: f64,
    pub c1_tb2rad: f64,
    pub c2_tb2rad: f64,
    pub speed_of_light: f64,
    pub planck_constant: f64,
    pub boltzmann_constant: f64,
}

/// Block #7: Segment Information (47 bytes).
#[derive(Clone, Debug)]
pub struct SegmentInfo {
    pub total_segments: u8,
    pub segment_seq_no: u8,
    pub first_line_no: u16,
}

/// Check whether a file starts with the bzip2 magic signature `b"BZ"`.
pub fn is_bzip2_file(path: &Path) -> Result<bool> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = file.read(&mut magic)?;
    Ok(n == 2 && magic == *b"BZ")
}

/// Read and parse only the header blocks of a `.DAT` or `.DAT.bz2` HSD file.
/// For `.DAT.bz2`, only the compressed prefix covering Blocks #1..#11 is decoded.
pub fn read_hsd_header_from_path(path: &Path) -> Result<HsdHeader> {
    let is_bz2 = is_bzip2_file(path)?;
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    if is_bz2 {
        let mut decoder = MultiBzDecoder::new(reader);
        parse_hsd_header(&mut decoder, path)
    } else {
        let mut buf_reader = reader;
        parse_hsd_header(&mut buf_reader, path)
    }
}

/// Parse HSD header blocks #1..#7 from `reader` and advance precisely to Block #12.
pub fn parse_hsd_header<R: Read>(reader: &mut R, path: &Path) -> Result<HsdHeader> {
    let mut bytes_read: usize = 0;

    // --- Block #1: Basic Information (282 bytes) ---
    let mut b1 = [0u8; BLOCK1_LEN];
    read_exact_checked(reader, &mut b1, path, "Block #1")?;
    bytes_read += BLOCK1_LEN;

    let b1_num = b1[0];
    if b1_num != 1 {
        return Err(ComposatError::UnexpectedBlockNumber {
            path: path.to_path_buf(),
            expected: 1,
            found: b1_num,
        });
    }

    let bo = ByteOrder::from_hsd_flag(b1[5]).ok_or_else(|| ComposatError::InvalidHsdHeader {
        path: path.to_path_buf(),
        message: format!("invalid byte_order flag {} in Block #1", b1[5]),
    })?;

    let b1_len = bo.read_u16(&b1[1..3]);
    if b1_len as usize != BLOCK1_LEN {
        return Err(ComposatError::InvalidHeaderLength {
            path: path.to_path_buf(),
            message: format!("Block #1 length expected {BLOCK1_LEN}, found {b1_len}"),
        });
    }

    let basic = BasicInfo {
        total_header_blocks: bo.read_u16(&b1[3..5]),
        byte_order: bo,
        satellite_name: parse_ascii(&b1[6..22]),
        proc_center_name: parse_ascii(&b1[22..38]),
        observation_area: parse_ascii(&b1[38..42]),
        other_observation_info: parse_ascii(&b1[42..44]),
        observation_timeline: bo.read_u16(&b1[44..46]),
        observation_start_time_mjd: bo.read_f64(&b1[46..54]),
        observation_end_time_mjd: bo.read_f64(&b1[54..62]),
        file_creation_time_mjd: bo.read_f64(&b1[62..70]),
        total_header_length: bo.read_u32(&b1[70..74]),
        total_data_length: bo.read_u32(&b1[74..78]),
        quality_flags: [b1[78], b1[79], b1[80], b1[81]],
        file_format_version: parse_ascii(&b1[82..114]),
        file_name: parse_ascii(&b1[114..242]),
    };

    // --- Block #2: Data Information (50 bytes) ---
    let mut b2 = [0u8; BLOCK2_LEN];
    read_exact_checked(reader, &mut b2, path, "Block #2")?;
    bytes_read += BLOCK2_LEN;
    check_block_header(&b2, 2, BLOCK2_LEN, bo, path)?;

    let data = DataInfo {
        bits_per_pixel: bo.read_u16(&b2[3..5]),
        num_cols: bo.read_u16(&b2[5..7]),
        num_lines: bo.read_u16(&b2[7..9]),
        compression_flag: b2[9],
    };

    // --- Block #3: Projection Information (127 bytes) ---
    let mut b3 = [0u8; BLOCK3_LEN];
    read_exact_checked(reader, &mut b3, path, "Block #3")?;
    bytes_read += BLOCK3_LEN;
    check_block_header(&b3, 3, BLOCK3_LEN, bo, path)?;

    let proj = ProjectionInfo {
        sub_lon: bo.read_f64(&b3[3..11]),
        cfac: bo.read_u32(&b3[11..15]),
        lfac: bo.read_u32(&b3[15..19]),
        coff: bo.read_f32(&b3[19..23]),
        loff: bo.read_f32(&b3[23..27]),
        distance_from_earth_center: bo.read_f64(&b3[27..35]),
        earth_equatorial_radius: bo.read_f64(&b3[35..43]),
        earth_polar_radius: bo.read_f64(&b3[43..51]),
        req2_rpol2_by_req2: bo.read_f64(&b3[51..59]),
        rpol2_by_req2: bo.read_f64(&b3[59..67]),
        req2_by_rpol2: bo.read_f64(&b3[67..75]),
        coefficient_for_sd: bo.read_f64(&b3[75..83]),
        resampling_types: bo.read_u16(&b3[83..85]),
        resampling_size: bo.read_u16(&b3[85..87]),
    };

    // --- Block #4: Navigation Information (139 bytes) ---
    let mut b4 = [0u8; BLOCK4_LEN];
    read_exact_checked(reader, &mut b4, path, "Block #4")?;
    bytes_read += BLOCK4_LEN;
    check_block_header(&b4, 4, BLOCK4_LEN, bo, path)?;

    let nav = NavigationInfo {
        nav_time_mjd: bo.read_f64(&b4[3..11]),
        ssp_lon: bo.read_f64(&b4[11..19]),
        ssp_lat: bo.read_f64(&b4[19..27]),
        distance_earth_center_to_sat: bo.read_f64(&b4[27..35]),
        nadir_lon: bo.read_f64(&b4[35..43]),
        nadir_lat: bo.read_f64(&b4[43..51]),
        sun_pos_km: [
            bo.read_f64(&b4[51..59]),
            bo.read_f64(&b4[59..67]),
            bo.read_f64(&b4[67..75]),
        ],
        moon_pos_km: [
            bo.read_f64(&b4[75..83]),
            bo.read_f64(&b4[83..91]),
            bo.read_f64(&b4[91..99]),
        ],
    };

    // --- Block #5: Calibration Information (147 bytes) ---
    let mut b5 = [0u8; BLOCK5_LEN];
    read_exact_checked(reader, &mut b5, path, "Block #5")?;
    bytes_read += BLOCK5_LEN;
    check_block_header(&b5, 5, BLOCK5_LEN, bo, path)?;

    let band_number = bo.read_u16(&b5[3..5]);
    if !(1..=16).contains(&band_number) {
        return Err(ComposatError::InvalidHsdHeader {
            path: path.to_path_buf(),
            message: format!("invalid band_number {band_number} in Block #5"),
        });
    }

    let band_specific = if band_number <= 6 {
        BandCalibrationHeader::Vnir(VnirCalibration {
            rad_to_albedo: bo.read_f64(&b5[35..43]),
            coeff_update_time_mjd: bo.read_f64(&b5[43..51]),
            cali_gain: bo.read_f64(&b5[51..59]),
            cali_offset: bo.read_f64(&b5[59..67]),
        })
    } else {
        BandCalibrationHeader::Ir(IrCalibration {
            c0_rad2tb: bo.read_f64(&b5[35..43]),
            c1_rad2tb: bo.read_f64(&b5[43..51]),
            c2_rad2tb: bo.read_f64(&b5[51..59]),
            c0_tb2rad: bo.read_f64(&b5[59..67]),
            c1_tb2rad: bo.read_f64(&b5[67..75]),
            c2_tb2rad: bo.read_f64(&b5[75..83]),
            speed_of_light: bo.read_f64(&b5[83..91]),
            planck_constant: bo.read_f64(&b5[91..99]),
            boltzmann_constant: bo.read_f64(&b5[99..107]),
        })
    };

    let calib = CalibrationInfo {
        band_number,
        central_wavelength_um: bo.read_f64(&b5[5..13]),
        valid_bits_per_pixel: bo.read_u16(&b5[13..15]),
        error_pixel_count: bo.read_u16(&b5[15..17]),
        outside_scan_count: bo.read_u16(&b5[17..19]),
        gain: bo.read_f64(&b5[19..27]),
        offset: bo.read_f64(&b5[27..35]),
        band_specific,
    };

    // --- Block #6: Inter-calibration Information (259 bytes) ---
    let mut b6_hdr = [0u8; 3];
    read_exact_checked(reader, &mut b6_hdr, path, "Block #6 header")?;
    let b6_num = b6_hdr[0];
    if b6_num != 6 {
        return Err(ComposatError::UnexpectedBlockNumber {
            path: path.to_path_buf(),
            expected: 6,
            found: b6_num,
        });
    }
    let b6_len = bo.read_u16(&b6_hdr[1..3]) as usize;
    if b6_len < 3 {
        return Err(ComposatError::InvalidHeaderLength {
            path: path.to_path_buf(),
            message: format!("Block #6 length {b6_len} < 3"),
        });
    }
    skip_bytes(reader, b6_len - 3, path, "Block #6 body")?;
    bytes_read += b6_len;

    // --- Block #7: Segment Information (47 bytes) ---
    let mut b7 = [0u8; BLOCK7_LEN];
    read_exact_checked(reader, &mut b7, path, "Block #7")?;
    bytes_read += BLOCK7_LEN;
    check_block_header(&b7, 7, BLOCK7_LEN, bo, path)?;

    let segment = SegmentInfo {
        total_segments: b7[3],
        segment_seq_no: b7[4],
        first_line_no: bo.read_u16(&b7[5..7]),
    };

    if segment.total_segments == 0
        || segment.segment_seq_no == 0
        || segment.segment_seq_no > segment.total_segments
    {
        return Err(ComposatError::InvalidHsdHeader {
            path: path.to_path_buf(),
            message: format!(
                "invalid segment numbering {}/{}",
                segment.segment_seq_no, segment.total_segments
            ),
        });
    }

    // --- Blocks #8..#11: Skip exact remaining header bytes ---
    let total_header_len = basic.total_header_length as usize;
    if bytes_read > total_header_len {
        return Err(ComposatError::InvalidHeaderLength {
            path: path.to_path_buf(),
            message: format!(
                "parsed {bytes_read} bytes through Block #7, exceeding total_header_length {total_header_len}"
            ),
        });
    }
    let remaining = total_header_len - bytes_read;
    skip_bytes(reader, remaining, path, "Blocks #8..#11")?;

    // Validate expected payload byte length for 16-bit uncompressed image data.
    if data.bits_per_pixel == 16 {
        let expected_data_len = (data.num_cols as u64) * (data.num_lines as u64) * 2;
        if basic.total_data_length as u64 != expected_data_len {
            return Err(ComposatError::InvalidHeaderLength {
                path: path.to_path_buf(),
                message: format!(
                    "total_data_length {} != {}x{}x2 ({})",
                    basic.total_data_length, data.num_cols, data.num_lines, expected_data_len
                ),
            });
        }
    }

    Ok(HsdHeader {
        basic,
        data,
        proj,
        nav,
        calib,
        segment,
    })
}

fn read_exact_checked<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    path: &Path,
    label: &str,
) -> Result<()> {
    reader.read_exact(buf).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            ComposatError::InvalidHsdHeader {
                path: path.to_path_buf(),
                message: format!("unexpected EOF while reading {label}"),
            }
        } else {
            ComposatError::Io(e)
        }
    })
}

fn skip_bytes<R: Read>(reader: &mut R, mut count: usize, path: &Path, label: &str) -> Result<()> {
    let mut scratch = [0u8; 4096];
    while count > 0 {
        let chunk = count.min(scratch.len());
        read_exact_checked(reader, &mut scratch[..chunk], path, label)?;
        count -= chunk;
    }
    Ok(())
}

fn check_block_header(
    buf: &[u8],
    expected_num: u8,
    expected_len: usize,
    bo: ByteOrder,
    path: &Path,
) -> Result<()> {
    let found_num = buf[0];
    if found_num != expected_num {
        return Err(ComposatError::UnexpectedBlockNumber {
            path: path.to_path_buf(),
            expected: expected_num,
            found: found_num,
        });
    }
    let found_len = bo.read_u16(&buf[1..3]) as usize;
    if found_len != expected_len {
        return Err(ComposatError::InvalidHeaderLength {
            path: path.to_path_buf(),
            message: format!(
                "Block #{expected_num} length expected {expected_len}, found {found_len}"
            ),
        });
    }
    Ok(())
}

fn parse_ascii(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

/// Convert Modified Julian Date (MJD, epoch 1858-11-17 00:00:00 UTC) to ISO-8601 UTC string.
/// Uses Howard Hinnant's civil-from-days algorithm with zero external dependencies.
pub fn mjd_to_utc_string(mjd: f64) -> String {
    if !mjd.is_finite() {
        return "invalid".to_string();
    }
    // 1858-11-17 is 40587 days before Unix epoch (1970-01-01).
    let unix_days_f = mjd - 40587.0;
    let total_secs_f = (unix_days_f * 86_400.0).round();
    let total_secs = total_secs_f as i64;
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);

    let (year, month, day) = civil_from_days(days);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Convert days since 1970-01-01 to `(year, month, day)` in the proleptic Gregorian calendar.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

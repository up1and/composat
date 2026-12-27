/// Modified Julian Date of the Unix epoch (`1970-01-01T00:00:00Z`).
const UNIX_EPOCH_MJD: f64 = 40_587.0;

/// Convert civil date `(year, month, day)` in the proleptic Gregorian calendar to days since 1970-01-01.
/// Uses Howard Hinnant's civil-from-days / days-from-civil algorithm with zero external dependencies.
pub(crate) fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Convert days since 1970-01-01 to `(year, month, day)` in the proleptic Gregorian calendar.
pub(crate) fn civil_from_days(z: i64) -> (i64, u32, u32) {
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

/// Parse a timestamp string containing at least `YYYYMMDDHHMMSS` digits into Modified Julian Date.
pub(crate) fn parse_ymd_hms_to_mjd(s: &str) -> Option<f64> {
    let digits: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() < 14 {
        return None;
    }
    let year: i64 = digits[0..4].parse().ok()?;
    let month: u32 = digits[4..6].parse().ok()?;
    let day: u32 = digits[6..8].parse().ok()?;
    let hour: f64 = digits[8..10].parse().ok()?;
    let min: f64 = digits[10..12].parse().ok()?;
    let sec: f64 = digits[12..14].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let days_since_unix = days_from_civil(year, month, day);
    let frac = (hour * 3600.0 + min * 60.0 + sec) / 86_400.0;
    Some(UNIX_EPOCH_MJD + (days_since_unix as f64) + frac)
}

/// Convert Modified Julian Date (MJD, epoch 1858-11-17 00:00:00 UTC) to ISO-8601 UTC string.
pub fn mjd_to_utc_string(mjd: f64) -> String {
    if !mjd.is_finite() {
        return "invalid".to_string();
    }
    let unix_days_f = mjd - UNIX_EPOCH_MJD;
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

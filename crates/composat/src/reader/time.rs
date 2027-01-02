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
    let hour: u32 = digits[8..10].parse().ok()?;
    let min: u32 = digits[10..12].parse().ok()?;
    let sec: u32 = digits[12..14].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour >= 24 || min >= 60 || sec >= 60 {
        return None;
    }
    let days_since_unix = days_from_civil(year, month, day);
    if civil_from_days(days_since_unix) != (year, month, day) {
        return None;
    }
    let frac = ((hour * 3600 + min * 60 + sec) as f64) / 86_400.0;
    Some(UNIX_EPOCH_MJD + (days_since_unix as f64) + frac)
}

/// Parse an ISO-like date (`YYYY-MM-DD`) and time (`HH:MM:SS` or `HH:MM:SS.fff`) pair into
/// Modified Julian Date plus a normalized whole-second `YYYYMMDDHHMMSS` grouping key.
pub(crate) fn parse_iso_date_time_to_mjd(date_str: &str, time_str: &str) -> Option<(f64, String)> {
    let mut dp = date_str.trim().split('-');
    let year: i64 = dp.next()?.parse().ok()?;
    let month: u32 = dp.next()?.parse().ok()?;
    let day: u32 = dp.next()?.parse().ok()?;
    if dp.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let days_since_unix = days_from_civil(year, month, day);
    if civil_from_days(days_since_unix) != (year, month, day) {
        return None;
    }

    let mut tp = time_str.trim().split(':');
    let hour: u32 = tp.next()?.parse().ok()?;
    let min: u32 = tp.next()?.parse().ok()?;
    let sec: f64 = tp.next()?.parse().ok()?;
    if tp.next().is_some()
        || hour >= 24
        || min >= 60
        || !sec.is_finite()
        || !(0.0..60.0).contains(&sec)
    {
        return None;
    }

    let frac = (hour as f64 * 3600.0 + min as f64 * 60.0 + sec) / 86_400.0;
    let mjd = UNIX_EPOCH_MJD + (days_since_unix as f64) + frac;
    let sec_int = sec.floor() as u32;
    let key = format!("{year:04}{month:02}{day:02}{hour:02}{min:02}{sec_int:02}");
    Some((mjd, key))
}

/// Convert Modified Julian Date (MJD, epoch 1858-11-17 00:00:00 UTC) to ISO-8601 UTC string.
pub fn mjd_to_utc_string(mjd: f64) -> String {
    if !mjd.is_finite() {
        return "invalid".to_string();
    }
    let unix_days_f = mjd - UNIX_EPOCH_MJD;
    let total_secs_f = (unix_days_f * 86_400.0).round();
    if !total_secs_f.is_finite()
        || total_secs_f < (i64::MIN as f64)
        || total_secs_f >= (i64::MAX as f64)
    {
        return "invalid".to_string();
    }
    let total_secs = total_secs_f as i64;
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);

    let (year, month, day) = civil_from_days(days);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_format_bounds_validation() {
        let leap = parse_ymd_hms_to_mjd("20240229235959").unwrap();
        assert_eq!(mjd_to_utc_string(leap), "2024-02-29T23:59:59Z");

        for bad in [
            "20250229000000",
            "20250230000000",
            "20250431000000",
            "20250101240000",
            "20250101006000",
            "20250101000060",
        ] {
            assert_eq!(parse_ymd_hms_to_mjd(bad), None, "should reject {bad}");
        }

        for bad_mjd in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e20, -1e20] {
            assert_eq!(mjd_to_utc_string(bad_mjd), "invalid");
        }

        let (mjd_a, key_a) = parse_iso_date_time_to_mjd("2026-12-31", "01:00:02.100").unwrap();
        let (mjd_b, key_b) = parse_iso_date_time_to_mjd("2026-12-31", "01:00:02.950").unwrap();
        assert_eq!(key_a, "20261231010002");
        assert_eq!(key_b, "20261231010002");
        assert!(mjd_b > mjd_a);
        assert!(parse_iso_date_time_to_mjd("2024-02-29", "23:59:59.5").is_some());

        for (d, t) in [
            ("2026-02-30", "01:00:00"),
            ("2026-04-31", "01:00:00"),
            ("2025-02-29", "01:00:00"),
            ("2026-12-31", "01.5:00:00"),
            ("2026-12-31", "01:02.5:00"),
            ("2026-12-31", "24:00:00"),
            ("2026-12-31", "00:60:00"),
            ("2026-12-31", "00:00:60"),
            ("2026-12-31", "00:00:NaN"),
            ("2026-12-31", "00:00:-1"),
        ] {
            assert_eq!(parse_iso_date_time_to_mjd(d, t), None, "should reject ({d}, {t})");
        }
    }

    proptest::proptest! {
        #[test]
        fn prop_parse_and_format_roundtrip(
            year in 1970_i64..=2100_i64,
            month in 1_u32..=12_u32,
            day in 1_u32..=28_u32,
            hour in 0_u32..24_u32,
            min in 0_u32..60_u32,
            sec in 0_u32..60_u32,
        ) {
            let stamp = format!("{year:04}{month:02}{day:02}{hour:02}{min:02}{sec:02}");
            let expected = format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z");
            let mjd = parse_ymd_hms_to_mjd(&stamp).expect("valid date must parse");
            proptest::prop_assert_eq!(mjd_to_utc_string(mjd), expected);
        }
    }
}

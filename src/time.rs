//! Zero-dependency civil calendar & timezone offset formatting (`"IANA;+HH:MM"` / `"UTC"`).

/// Parses the UTC offset in seconds from `"Asia/Tokyo;+09:00"`, `"+09:00"`, `"-0530"`, or `"UTC"`.
pub fn parse_utc_offset_secs(tz: &str) -> i64 {
    let raw = tz.split_once(';').map_or(tz, |(_, off)| off).trim();
    let bytes = raw.as_bytes();
    if bytes.len() < 2 {
        return 0;
    }
    let sign = match bytes[0] {
        b'+' => 1i64,
        b'-' => -1i64,
        _ => return 0,
    };
    let rest = &raw[1..];
    if !rest.is_ascii() {
        return 0;
    }
    let (h_str, m_str) = if let Some((h, m)) = rest.split_once(':') {
        (h, m)
    } else if rest.len() >= 3 {
        let split = rest.len() - 2;
        (&rest[..split], &rest[split..])
    } else {
        (rest, "0")
    };
    let Ok(h) = h_str.parse::<i64>() else { return 0 };
    let Ok(m) = m_str.parse::<i64>() else { return 0 };
    if !(0..=23).contains(&h) || !(0..=59).contains(&m) {
        return 0;
    }
    sign * (h * 3600 + m * 60)
}

/// Formats a UTC offset in seconds as `±HH:MM`.
pub fn format_utc_offset(offset_secs: i64) -> String {
    let sign = if offset_secs < 0 { '-' } else { '+' };
    let mins = (offset_secs / 60).unsigned_abs();
    let h = mins / 60;
    let m = mins % 60;
    format!("{sign}{h:02}:{m:02}")
}

/// Formats `unix_secs` in `tz` (`"Asia/Tokyo;+09:00"` or `"UTC"`) as `"YYYY-MM-DD HH:MM ±HH:MM"`.
/// Uses Howard Hinnant's civil-from-days algorithm: handles arbitrary years (including negative & >9999).
pub fn fmt_local(unix_secs: i64, tz: &str) -> String {
    let offset = parse_utc_offset_secs(tz);
    let local = unix_secs.saturating_add(offset);
    let days = local.div_euclid(86_400);
    let sod = local.rem_euclid(86_400);
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;

    // Howard Hinnant civil_from_days (days since 1970-01-01)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    if m <= 2 {
        y += 1;
    }
    let off_str = format_utc_offset(offset);
    if y < 0 {
        format!("-{:03}-{m:02}-{d:02} {hour:02}:{min:02} {off_str}", y.unsigned_abs())
    } else {
        format!("{y:04}-{m:02}-{d:02} {hour:02}:{min:02} {off_str}")
    }
}

/// Current wall-clock Unix seconds (`std::time::SystemTime` on native targets).
#[cfg(not(target_arch = "wasm32"))]
pub fn system_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

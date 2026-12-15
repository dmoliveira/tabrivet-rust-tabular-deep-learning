//! A measured airfoil spectrum and two fits at the same frequency bands.
use super::escape;
use std::{fmt::Write, io};

/// Each row is [Hz, measured dB, raw-input dB, logged-input dB].
/// Return an SVG and a text table with one row per plotted frequency.
pub fn spectrum(title: &str, points: &[[f64; 4]]) -> io::Result<(String, String)> {
    if !(2..=20).contains(&points.len())
        || !points.windows(2).all(|p| p[0][0] < p[1][0])
        || points.iter().any(|p| {
            !(1.0..=100_000.).contains(&p[0]) || !p[1..].iter().all(|x| (-200.0..=200.).contains(x))
        })
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected 2–20 ascending frequency bands and finite sound levels",
        ));
    }
    let mut text = format!(
        "{title}\nScaled sound pressure level (dB)\n     Hz   Measured        Raw     Logged\n"
    );
    let first = points[0][0];
    let last = points[points.len() - 1][0];
    let x = |hz: f64| 62. + 620. * (hz / first).ln() / (last / first).ln();
    let levels = points.iter().flat_map(|p| p[1..].iter().copied());
    let low = (levels.clone().fold(f64::INFINITY, f64::min) / 5.).floor() as i32;
    let high = (levels.fold(f64::NEG_INFINITY, f64::max) / 5.).ceil() as i32;
    let span = (high - low).max(1);
    let y = |db: f64| 300. - 210. * (db / 5. - low as f64) / span as f64;
    let mut plot = String::new();
    for tick in (low..=low + span).step_by((span as usize).div_ceil(8)) {
        let db = 5 * tick;
        let py = y(db as f64);
        writeln!(plot, r##"<path d="M62 {py:.2}H682" stroke="#426565"/><text x="34" y="{py:.2}" dy="5">{db}</text>"##).unwrap();
    }
    for &[hz, db, raw, logged] in points {
        writeln!(text, "{hz:7.0} {db:10.3} {raw:10.3} {logged:10.3}").unwrap();
        let px = x(hz);
        writeln!(
            plot,
            r##"<path d="M{px:.2} 300v5" stroke="#f9f5e8"/>
<text transform="translate({px:.2} 318) rotate(-45)" text-anchor="end">{hz}</text>"##
        )
        .unwrap();
    }
    for (col, name, color, dash) in [
        (1, "Measured", "#f9f5e8", "none"),
        (2, "Raw", "#ffc493", "10 5"),
        (3, "Logged", "#94e2c3", "3 4"),
    ] {
        let left = 155 * col;
        let mut line = String::new();
        for p in points {
            write!(line, "{:.2},{:.2} ", x(p[0]), y(p[col])).unwrap();
        }
        writeln!(
            plot,
            r#"<g stroke="{color}" stroke-width="3" stroke-dasharray="{dash}">
<path d="M{left} 59h32"/><polyline fill="none" points="{line}"/></g>
<text x="{}" y="64" text-anchor="start">{name}</text>"#,
            left + 40
        )
        .unwrap();
    }
    for &[hz, db, ..] in points {
        writeln!(
            plot,
            r#"<circle cx="{:.2}" cy="{:.2}" r="4"/>"#,
            x(hz),
            y(db)
        )
        .unwrap();
    }
    let title = escape(title);
    let svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="740" height="395" viewBox="0 0 740 395" role="img">
<title>{title}</title><desc>{}</desc>
<rect width="740" height="395" rx="16" fill="#092f32"/>
<g font-family="system-ui,sans-serif" font-size="15" text-anchor="middle" fill="#f9f5e8">
<text x="370" y="29" font-weight="bold">{title}</text>
<text x="34" y="64">dB</text>
<text x="370" y="377">Frequency (Hz · log scale)</text>
{plot}</g></svg>
"##,
        escape(&text)
    );
    Ok((svg, text))
}

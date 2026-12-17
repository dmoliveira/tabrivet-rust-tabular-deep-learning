//! Presentation helpers shared by the Cargo examples and Evcxr cells.
//! No renderer, server or display dependencies.

use std::{fmt::Write, fs, io, path::Path, time::Instant};

mod changes;
mod digits;
mod spectrum;
pub use changes::changes;
pub use digits::{digit_scores, digit_strip};
pub use spectrum::spectrum;

/// Print resolved values, including defaults omitted from a short recipe.
#[macro_export]
macro_rules! settings {
    ($config:expr) => {{
        let c = &$config;
        let t = &c.training;
        println!(
            "⚙ {:?} → {} · width {} · blocks {} · batch {} · ≤{} epochs · seed {}",
            c.schema.task,
            c.schema.target,
            c.model.width,
            c.model.blocks,
            t.batch_size,
            t.epochs,
            t.seed
        );
        println!(
            "  {:?} · threads {} · learning rate {} · dropout {} · patience {} · shuffle batches {}",
            t.device, t.threads, t.learning_rate, t.dropout, t.patience, t.shuffle_batches
        );
    }};
}

/// Plot the 12 largest shifts and include every input in the text alternative.
#[macro_export]
macro_rules! category_shift {
    ($path:expr, $report:expr) => {{
        let report = &$report;
        let mut table = format!(
            "{} training rows · {} incoming rows\nInput         Raw TV   Encoded TV   Unseen rows\n",
            report.train.rows, report.comparison.rows
        );
        for c in &report.categorical {
            table.push_str(&format!(
                "{:12} {:6.2}%      {:6.2}%   {}\n",
                c.name,
                c.shift.total_variation * 100.,
                c.shift.encoded_total_variation * 100.,
                c.comparison_unseen
            ));
        }
        $crate::save_svg($path, &report.category_shift_svg()?, &table)
    }};
}

/// Display a reliability diagram in Evcxr and the same bands as a text table in Cargo.
#[macro_export]
macro_rules! reliability {
    ($path:expr, $label:expr, $report:expr) => {{
        let report = &$report;
        let table = format!("{} · {}", $label, report.reliability_table()?);
        $crate::save_svg($path, &report.reliability_svg()?, &table)
    }};
}

/// Time the actual work inside a cell, excluding interactive compilation and reading time.
pub fn timed<T>(name: &str, run: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = run();
    println!("⏱ {name} · {:.1} ms", start.elapsed().as_secs_f64() * 1000.);
    result
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Compare nonnegative values with zero-based bars, one common scale and
/// explicit units/direction in the title. The labels are short plain text.
pub fn bars(
    path: &Path,
    title: &str,
    values: &[(impl AsRef<str>, f64)],
    digits: usize,
) -> io::Result<()> {
    if values.is_empty() || values.iter().any(|(_, x)| !x.is_finite() || *x < 0.) || digits > 6 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected nonnegative finite bars and 0..6 decimals",
        ));
    }
    let max = values.iter().map(|(_, x)| *x).fold(0., f64::max);
    let mut plain = format!("{title}\n");
    let mut description = String::new();
    let height = 70 + 38 * values.len();
    let heading = escape(title);
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="560" height="{height}" viewBox="0 0 560 {height}" role="img">
<title>{heading}</title>
<desc>
"##
    );
    let mut plot = format!(
        r##"</desc>
<rect width="560" height="{height}" rx="16" fill="#092f32"/>
<g font-family="system-ui,sans-serif" fill="#f9f5e8" font-size="16">
<text x="20" y="32" font-weight="700" font-size="18">{heading}</text>
<path d="M20 46H540" stroke="#365c5b"/>
"##
    );
    for (i, (name, value)) in values.iter().enumerate() {
        let name = name.as_ref();
        let y = 74 + 38 * i;
        let fraction = if max > 0. { value / max } else { 0. };
        let width = 270. * fraction;
        let label = escape(name);
        let blocks = "█".repeat((26. * fraction).round() as usize);
        writeln!(plain, "{name:16} {blocks:26} {value:.digits$}").unwrap();
        writeln!(description, "{label}: {value:.digits$}").unwrap();
        writeln!(plot, r##"<g transform="translate(0 {y})">
<text x="20">{label}</text>
<rect x="164" y="-13" width="270" height="14" rx="4" fill="#244d4e"/>
<rect x="164" y="-13" width="{width:.2}" height="14" rx="4" fill="#94e2c3"/>
<text x="540" text-anchor="end" fill="#ffc493" font-family="monospace" font-weight="bold">{value:.digits$}</text>
</g>"##).unwrap();
    }
    svg.push_str(&description);
    svg.push_str(&plot);
    svg.push_str("</g>\n</svg>\n");
    save_svg(path, &svg, &plain)
}

/// Compare fractions across three periods. Each cell prints the percentage
/// above a bar on the same 0–100% scale, so readers can compare across rows.
pub fn windows(
    path: &Path,
    title: &str,
    periods: [&str; 3],
    rows: &[(&str, [f64; 3])],
) -> io::Result<()> {
    if rows.is_empty()
        || rows
            .iter()
            .any(|(_, v)| v.iter().any(|x| !(0.0..=1.).contains(x)))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected fractions in [0, 1]",
        ));
    }
    let height = 96 + 56 * rows.len();
    let mut plain = format!("{title}\n{:16}", "");
    let mut grid = String::new();
    let x = |j: usize| 185 + 138 * j;
    for (j, period) in periods.iter().enumerate() {
        write!(plain, "{period:>12}").unwrap();
        writeln!(
            grid,
            r#"<text x="{}" y="68" text-anchor="middle">{}</text>"#,
            x(j),
            escape(period)
        )
        .unwrap();
    }
    plain.push('\n');
    for (i, (name, values)) in rows.iter().enumerate() {
        let y = 104 + 56 * i;
        write!(plain, "{name:16}").unwrap();
        writeln!(
            grid,
            r#"<text x="18" y="{}">{}</text>"#,
            y + 6,
            escape(name)
        )
        .unwrap();
        for (j, value) in values.iter().enumerate() {
            let percent = format!("{:.2}%", 100. * value);
            write!(plain, "{percent:>12}").unwrap();
            writeln!(
                grid,
                r##"<g transform="translate({} {y})">
<text text-anchor="middle" font-weight="700" fill="#ffc493">{percent}</text>
<rect x="-54" y="9" width="108" height="8" rx="3" fill="#244d4e"/>
<rect x="-54" y="9" width="{:.2}" height="8" rx="3" fill="#94e2c3"/>
</g>"##,
                x(j),
                108. * value
            )
            .unwrap();
        }
        plain.push('\n');
    }
    let title = escape(title);
    let svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="560" height="{height}" viewBox="0 0 560 {height}" role="img">
<title>{title}</title>
<desc>{}</desc>
<rect width="560" height="{height}" rx="16" fill="#092f32"/>
<g font-family="system-ui,sans-serif" fill="#f9f5e8" font-size="16" style="font-variant-numeric:tabular-nums">
<text x="18" y="32" font-size="18" font-weight="700">{title}</text>
<path d="M18 46H542" stroke="#365c5b"/>
{grid}</g>
</svg>
"##,
        escape(&plain)
    );
    save_svg(path, &svg, &plain)
}

/// Save a generated figure and show the same result in Cargo and Evcxr.
pub fn save_svg(path: &Path, svg: &str, plain: &str) -> io::Result<()> {
    fs::write(path, svg)?;
    #[cfg(not(feature = "evcxr"))]
    print!("{plain}");
    #[cfg(feature = "evcxr")]
    println!(
        "EVCXR_BEGIN_CONTENT text/plain\n{plain}EVCXR_END_CONTENT\nEVCXR_BEGIN_CONTENT image/svg+xml\n{svg}EVCXR_END_CONTENT"
    );
    Ok(())
}

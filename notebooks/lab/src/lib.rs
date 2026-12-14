//! Presentation helpers shared by the Cargo examples and Evcxr cells.
//! No renderer, server or display dependencies.

use std::{fmt::Write, fs, io, path::Path, time::Instant};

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

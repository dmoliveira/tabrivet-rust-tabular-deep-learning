//! Standalone SVG with signed values and the number of complete pairs.
use super::{Correlation, Description};
use anyhow::{Result, ensure};
use std::{fmt::Write, io::Write as _, path::Path};

impl Description {
    /// Render the requested Pearson correlations as a standalone SVG. The
    /// exact pair counts and all column names are in its text description.
    pub fn correlation_svg(&self) -> Result<String> {
        heatmap(&self.correlations)
    }

    /// Save a complete new SVG, refusing to replace an existing file.
    pub fn save_heatmap(&self, path: &Path) -> Result<()> {
        let svg = self.correlation_svg()?;
        crate::storage::atomic(path, false, |file| Ok(file.write_all(svg.as_bytes())?))
    }
}

// Column names are user data. They only appear in XML text nodes.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn label(name: &str, i: usize) -> String {
    let mut width = 0;
    let short: String = name
        .chars()
        .take_while(|c| {
            width += if c.is_ascii() { 1 } else { 2 };
            width <= 12
        })
        .collect();
    if short.len() == name.len() {
        escape(name)
    } else {
        let prefix: String = short
            .chars()
            .take(if short.is_ascii() { 7 } else { 3 })
            .collect();
        format!("{}… #{}", escape(&prefix), i + 1)
    }
}

fn heatmap(pairs: &[Correlation]) -> Result<String> {
    ensure!(
        (1..=496).contains(&pairs.len()),
        "heatmap needs 2..32 correlated columns"
    );
    let mut names = Vec::new();
    let mut description = String::new();
    let mut cells = String::new();
    let mut seen = [0u32; 32];
    for pair in pairs {
        let mut index = |name: &str| -> Result<usize> {
            ensure!(
                (1..=256).contains(&name.len())
                    && !name.contains(['\u{fffe}', '\u{ffff}'])
                    && !name.contains(char::is_control),
                "invalid heatmap label"
            );
            if let Some(i) = names.iter().position(|n| n == name) {
                return Ok(i);
            }
            ensure!(names.len() < 32, "heatmap exceeds 32 columns");
            names.push(name.to_owned());
            Ok(names.len() - 1)
        };
        let a = index(&pair.left)?;
        let b = index(&pair.right)?;
        ensure!(a != b && seen[a] & (1 << b) == 0, "repeated heatmap pair");
        seen[a] |= 1 << b;
        seen[b] |= 1 << a;
        let (color, strength, value) = if let Some(r) = pair.pearson {
            ensure!((-1. ..=1.).contains(&r), "invalid Pearson correlation");
            let color = if r < 0. { "negative" } else { "positive" };
            (color, 0.06 + 0.39 * r.abs(), format!("{r:+.2}"))
        } else {
            ("muted", 0.07, "n/a".into())
        };
        let text = format!(
            "{} and {}: {value} ({} pairs).",
            escape(&pair.left),
            escape(&pair.right),
            pair.pairs
        );
        writeln!(description, "{text}")?;
        for (row, col) in [(a, b), (b, a)] {
            let x = 148 + col * 116;
            let y = 114 + row * 68;
            let count = pair.pairs;
            writeln!(
                cells,
                r#"<g transform="translate({x} {y})">
<title>{text}</title>
<rect width="110" height="62" rx="8" fill="var(--{color})" fill-opacity="{strength:.3}"/>
<text x="55" y="28" font-size="20" font-weight="700">{value}</text>
<text x="55" y="47" font-size="12">n = {count}</text>
</g>"#
            )?;
        }
    }
    let n = names.len();
    ensure!(
        pairs.len() == n * (n - 1) / 2,
        "incomplete correlation matrix"
    );
    let width = 162 + 116 * n;
    let height = 130 + 68 * n;
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" class="tr-pearson" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">
<title>Training correlations · Pearson r</title>
<desc>
{description}</desc>
<style>
.tr-pearson {{ --paper:#f2f8f5; --ink:#102f2f; --muted:#48655f; --positive:#11997e; --negative:#ec802e; }}
@media (prefers-color-scheme:dark) {{
  .tr-pearson {{ --paper:#122d2f; --ink:#f5fff9; --muted:#c3d9cf; --positive:#18a88c; --negative:#e67526; }}
}}
</style>
<rect width="{width}" height="{height}" rx="16" fill="var(--paper)"/>
<g font-family="system-ui,sans-serif" fill="var(--ink)">
<text x="20" y="33" font-size="21" font-weight="700">Training correlations · Pearson r</text>
<text x="20" y="58" font-size="14" fill="var(--muted)">−1 opposite · 0 no linear trend · +1 together</text>
<g text-anchor="middle" font-size="14" font-variant-numeric="tabular-nums">
"#
    );
    for (i, name) in names.iter().enumerate() {
        let x = 203 + i * 116;
        let y = 150 + i * 68;
        let short = label(name, i);
        let full = escape(name);
        writeln!(
            svg,
            r#"<g font-family="ui-monospace,monospace" font-weight="600">
<title>{full}</title>
<text x="{x}" y="98">{short}</text>
<text x="135" y="{y}" text-anchor="end">{short}</text>
<text x="{x}" y="{y}" fill="var(--muted)">—</text>
</g>"#
        )?;
    }
    svg.push_str(&cells);
    svg.push_str("</g></g>\n</svg>\n");
    Ok(svg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_headers_and_keeps_undefined_correlations_distinct_from_zero() -> Result<()> {
        let pair = Correlation {
            left: "a&b<weight>".into(),
            right: "東京の自動車の燃費".into(),
            pairs: 1,
            pearson: None,
        };
        let chart = heatmap(std::slice::from_ref(&pair))?;
        assert!(chart.contains("a&amp;b&lt;weight&gt; and 東京の自動車の燃費: n/a"));
        assert!(!chart.contains("<weight>") && !chart.contains("NaN"));
        assert!(heatmap(&[pair.clone(), pair]).is_err());
        Ok(())
    }
}

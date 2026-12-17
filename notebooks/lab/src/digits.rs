use std::{fmt::Write, io, path::Path};

fn ink_row(plain: &mut String, digit: &[u8; 64], row: usize) {
    // Double each mark to keep cells nearly square in a terminal.
    const SHADES: &[u8; 17] = b" .,:;irsXA253hM#@";
    plain.push('|');
    for &value in &digit[row * 8..row * 8 + 8] {
        let mark = SHADES[value as usize] as char;
        plain.push(mark);
        plain.push(mark);
    }
    plain.push('|');
}

fn ink_grid(svg: &mut String, digit: &[u8; 64]) {
    // One compound path per shade, with two-pixel gutters between cells.
    let mut paths = [const { String::new() }; 17];
    for (cell, &value) in digit.iter().enumerate() {
        let (x, y) = (cell % 8 * 16, cell / 8 * 16);
        write!(paths[value as usize], "M{x} {y}h14v14h-14Z").unwrap();
    }
    for (value, d) in paths.iter().enumerate() {
        if !d.is_empty() {
            let opacity = 0.08 + 0.92 * value as f32 / 16.;
            writeln!(svg, r#"<path fill-opacity="{opacity:.3}" d="{d}"/>"#).unwrap();
        }
    }
}

/// Show a UCI optical digits query followed by three training neighbors.
/// Each row-major 8×8 cell counts ink pixels in a 4×4 source block.
/// Labels fit 14 monospace columns (allow two for unfamiliar glyphs).
pub fn digit_strip(path: &Path, labels: [&str; 4], pixels: &[[u8; 64]; 4]) -> io::Result<()> {
    for label in labels {
        let mut width = 0;
        for c in label.chars() {
            width += if c.is_ascii() || c == '·' { 1 } else { 2 };
            if width > 14
                || c.is_control()
                || matches!(c, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{fffe}' | '\u{ffff}')
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected a printable digit label up to 14 columns",
                ));
            }
        }
        if label.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty digit label",
            ));
        }
    }
    if pixels.iter().flatten().any(|&v| v > 16) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected ink counts in 0..=16",
        ));
    }

    let mut plain =
        String::from("Query and training neighbors · 8×8 · Ink pixels/cell: 0 blank to 16 full\n");
    for label in labels {
        write!(plain, " {label:^16} ").unwrap();
    }
    plain.push('\n');
    for row in 0..8 {
        for digit in pixels {
            ink_row(&mut plain, digit, row);
        }
        plain.push('\n');
    }

    let labels = labels.map(super::escape);
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" class="tr-digits" width="660" height="220" viewBox="0 0 660 220" role="img">
<title>Handwritten digits · Query and training neighbors</title>
<desc>UCI optical digits. Query: {}. Training neighbors in rank order: {}, {}, {}. Each 8×8 grid shows ink pixels per 4×4 block, from 0 (blank) to 16 (full).</desc>
<style>
.tr-digits {{ --paper:#f8f6ee; --ink:#163b3a; --dim:#446761; --rail:#d8e5df; --query:#a74015; --neighbor:#08675e }}
@media (prefers-color-scheme:dark) {{
  .tr-digits {{ --paper:#092f32; --ink:#f9f5e8; --dim:#bdd6ce; --rail:#24494a; --query:#ffc493; --neighbor:#94e2c3 }}
}}
</style>
<rect width="660" height="220" rx="16" fill="var(--paper)"/>
<g font-family="system-ui,sans-serif" font-size="15">
<text x="20" y="30" fill="var(--ink)" font-size="18" font-weight="700">Query + training neighbors</text>
<text x="640" y="30" text-anchor="end" fill="var(--dim)">8×8 · Ink pixels/cell: 0 blank → 16 full</text>
<path d="M20 44H640M170 56V204" stroke="var(--rail)" stroke-width="2"/>
"#,
        labels[0], labels[1], labels[2], labels[3]
    );
    for (i, (label, digit)) in labels.iter().zip(pixels).enumerate() {
        let x = 27 + 160 * i;
        let color = if i == 0 { "query" } else { "neighbor" };
        writeln!(svg, r#"<g transform="translate({x} 56)" fill="var(--{color})">
<text x="63" y="148" text-anchor="middle" font-family="ui-monospace,monospace" font-weight="700">{label}</text>
<g shape-rendering="crispEdges">"#).unwrap();

        ink_grid(&mut svg, digit);
        svg.push_str("</g></g>\n");
    }
    svg.push_str("</g></svg>\n");
    super::save_svg(path, &svg, &plain)
}

/// Plot all ten class probabilities for one test grid, in original rank
/// order. The short bars share a 0–100% scale, even for very small scores.
pub fn digit_scores(
    path: &Path,
    row: usize,
    ink: &[u8; 64],
    actual: usize,
    raw: &[(usize, f64); 10],
    scaled: &[(usize, f64); 10],
) -> io::Result<()> {
    let mut ids = raw.map(|pair| pair.0);
    ids.sort_unstable();
    if row == 0
        || actual >= 10
        || ink.iter().any(|&v| v > 16)
        || ids != std::array::from_fn(|i| i)
        || raw.iter().zip(scaled).any(|(a, b)| a.0 != b.0)
        || [raw, scaled].iter().any(|scores| {
            scores.iter().any(|(_, p)| !(0.0..=1.).contains(p))
                || scores.windows(2).any(|w| w[0].1 < w[1].1)
                || (scores.iter().map(|v| v.1).sum::<f64>() - 1.).abs() > 1e-12
        })
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a digit grid and two full distributions in the same rank order",
        ));
    }
    let title = format!("Test row {row} · true {actual} · guessed {}", raw[0].0);
    let mut plain = format!("{title}\n8×8 · Ink pixels/cell: 0 blank to 16 full\n");
    for i in 0..8 {
        ink_row(&mut plain, ink, i);
        plain.push('\n');
    }
    plain.push_str("Digit              Raw          Scaled\n");
    let percent = |p: f64| {
        if p > 0. && p < 1e-8 {
            format!("{:.2e}%", p * 100.)
        } else if p < 1. && 1. - p < 1e-8 {
            ">99.999999%".to_owned()
        } else {
            format!("{:.6}%", p * 100.)
        }
    };
    let mut grid = String::new();
    ink_grid(&mut grid, ink);
    let mut rows = String::new();
    for (i, (&(digit, a), &(_, b))) in raw.iter().zip(scaled).enumerate() {
        let label = if digit == actual {
            format!("{digit} · true")
        } else {
            digit.to_string()
        };
        writeln!(plain, "{label:8}{:>14}{:>16}", percent(a), percent(b)).unwrap();
        let y = 97 + i * 34;
        writeln!(
            rows,
            r#"<g transform="translate(0 {y})"><text x="210">{label}</text>"#
        )
        .unwrap();
        for (x, color, p) in [(300, "raw", a), (484, "scaled", b)] {
            let display = percent(p);
            let width = 150. * p;
            writeln!(
                rows,
                r#"<g transform="translate({x} 0)" fill="var(--{color})">
<text x="150" text-anchor="end" font-family="ui-monospace,monospace">{display}</text>
<rect y="5" width="150" height="5" fill="var(--rail)"/><rect y="5" width="{width:.4}" height="5"/>
</g>"#
            )
            .unwrap();
        }
        rows.push_str("</g>\n");
    }
    let svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" class="tr-prism" width="660" height="434" viewBox="0 0 660 434" role="img">
<title>{title}</title>
<desc>{plain}</desc>
<style>
.tr-prism {{ --paper:#f8f6ee; --ink:#163b3a; --rail:#d8e5df; --raw:#a74015; --scaled:#08675e }}
@media (prefers-color-scheme:dark) {{
  .tr-prism {{ --paper:#092f32; --ink:#f9f5e8; --rail:#24494a; --raw:#ffc493; --scaled:#94e2c3 }}
}}
</style>
<rect width="660" height="434" rx="16" fill="var(--paper)"/>
<g font-family="system-ui,sans-serif" fill="var(--ink)" font-size="15">
<text x="24" y="32" font-size="19" font-weight="700">{title}</text>
<text x="634" y="32" text-anchor="end">Probability · 0% to 100%</text>
<path d="M24 47H636M186 60V412" stroke="var(--rail)" stroke-width="2"/>
<g transform="translate(30 96)" shape-rendering="crispEdges">{grid}</g>
<g text-anchor="middle"><text x="93" y="249">Ink per cell</text>
<text x="93" y="272">0 blank · 16 full</text></g>
<g font-weight="700"><text x="210" y="71">Digit</text>
<text x="450" y="71" text-anchor="end">Raw</text><text x="634" y="71" text-anchor="end">Scaled</text></g>
{rows}</g></svg>
"#
    );
    super::save_svg(path, &svg, &plain)
}

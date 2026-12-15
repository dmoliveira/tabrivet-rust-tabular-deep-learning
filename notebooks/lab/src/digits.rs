use std::{fmt::Write, io, path::Path};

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
    // Double each mark to keep cells nearly square in a terminal.
    const SHADES: &[u8; 17] = b" .,:;irsXA253hM#@";
    for row in 0..8 {
        for digit in pixels {
            plain.push('|');
            for &value in &digit[row * 8..row * 8 + 8] {
                let mark = SHADES[value as usize] as char;
                plain.push(mark);
                plain.push(mark);
            }
            plain.push('|');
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
        svg.push_str("</g></g>\n");
    }
    svg.push_str("</g></svg>\n");
    super::save_svg(path, &svg, &plain)
}

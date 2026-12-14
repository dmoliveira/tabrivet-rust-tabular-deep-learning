//! Signed, paired differences for metrics where higher is better.
use super::escape;
use std::{fmt::Write, io};

/// Return the same ten changes for a notebook, plain terminal or manual.
/// Each value is the new score minus its baseline. Keep zero in the center
/// and scale both sides by the largest absolute difference.
pub fn changes(title: &str, values: &[f64]) -> io::Result<(String, String)> {
    if values.len() != 10 || values.iter().any(|x| !x.is_finite() || x.abs() > 1.) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected ten differences between scores in [0, 1]",
        ));
    }
    let max = values.iter().map(|v| v.abs()).fold(0., f64::max);
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mut plain = format!("{title}\nScore minus original ↑ · positive is better\n");
    let mut description = String::from("Shuffled score minus original. Higher is better. ");
    let mut plot = String::new();
    for (i, &value) in values.iter().chain([&mean]).enumerate() {
        let summary = i == values.len();
        let label = if summary {
            "Mean".into()
        } else {
            (i + 1).to_string()
        };
        let y = 92 + 24 * i + usize::from(summary) * 12;
        let fraction = if max == 0. { 0. } else { value / max };
        let width = fraction.abs() * 110.;
        let (start, color) = if value < 0. {
            (202. - width, "down")
        } else {
            (202., "up")
        };
        let number = if value == 0. {
            "0".into()
        } else if value.abs() < 0.00001 {
            format!("{value:+.1e}")
        } else {
            format!("{value:+.5}")
        };
        let bars = "█".repeat((14. * fraction.abs()).round() as usize);
        let (left, right) = if value < 0. {
            (bars.as_str(), "")
        } else {
            ("", bars.as_str())
        };
        writeln!(plain, "{label:>5} {left:>14}│{right:14} {number:>9}").unwrap();
        let prefix = if summary { "" } else { "Round " };
        write!(description, "{prefix}{label}: {number}. ").unwrap();
        writeln!(plot, r#"<g transform="translate(0 {y})">
<title>{label}: {number}</title>
<text x="20">{label}</text>
<rect x="92" y="-11" width="220" height="11" rx="3" fill="var(--rail)"/>
<rect x="{start:.3}" y="-11" width="{width:.3}" height="11" rx="2" fill="var(--{color})"/>
<text x="406" text-anchor="end" font-family="ui-monospace,monospace" font-weight="650">{number}</text>
</g>"#).unwrap();
    }
    let title = escape(title);
    let svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" class="tr-changes" width="426" height="365" viewBox="0 0 426 365" role="img">
<title>{title}</title>
<desc>{description}</desc>
<style>
.tr-changes {{ --paper:#f2f8f5; --ink:#163b3a; --dim:#446761; --rail:#d8e8e2; --up:#087367; --down:#b74919; }}
@media (prefers-color-scheme:dark) {{
  .tr-changes {{ --paper:#122d2f; --ink:#edf7f2; --dim:#b9d2cc; --rail:#2b4949; --up:#8fdec5; --down:#ffac78; }}
}}
</style>
<rect width="426" height="365" rx="15" fill="var(--paper)"/>
<g fill="var(--ink)" font-family="system-ui,sans-serif" font-size="15">
<text x="20" y="32" font-size="20" font-weight="700">{title}</text>
<g fill="var(--dim)" font-size="14" font-weight="600">
<text x="20" y="63">Round</text><text x="92" y="63">Lower</text>
<text x="202" y="63" text-anchor="middle">0</text><text x="312" y="63" text-anchor="end">Higher</text>
<text x="406" y="63" text-anchor="end">Change ↑</text>
</g>
{plot}<path d="M202 73V316 M202 325V351 M20 321H406" stroke="var(--dim)" stroke-opacity=".7"/>
</g>
</svg>
"#
    );
    Ok((svg, plain))
}

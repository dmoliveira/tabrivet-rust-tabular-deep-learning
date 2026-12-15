//! Paired differences about zero. Each mark shows the estimate and both
//! bootstrap percentiles, with the same scale for both metrics and samples.
use super::number;
use anyhow::{Result, ensure};
use serde_json::Value;
use std::fmt::Write;

pub(super) struct Panel<'a> {
    pub title: &'a str,
    pub contrast: &'a str,
    pub radius: f64,
    pub estimate: &'a str,
    pub metrics: [(&'a str, &'a str); 2],
    pub samples: [(&'a str, &'a Value); 2],
}

impl Panel<'_> {
    pub fn render(self) -> Result<String> {
        let Self {
            title,
            contrast,
            radius,
            estimate,
            metrics,
            samples,
        } = self;
        ensure!(radius.is_finite() && radius > 0.);
        let mut desc = format!(
            "{}. Higher is better. 95% paired shopper bootstrap intervals.",
            contrast.replace('−', "minus")
        );
        let mut marks = String::new();
        let mut y = 90;
        for (key, metric) in metrics {
            writeln!(
                marks,
                r#"<text x="18" y="{y}" font-weight="700">{metric} ↑</text>"#
            )?;
            for ((split, data), color) in samples.into_iter().zip(["rust", "ink"]) {
                let row = &data[key];
                let (lo, delta, hi) = (
                    number(&row["ci95"][0])?,
                    number(&row[estimate])?,
                    number(&row["ci95"][1])?,
                );
                ensure!(-radius <= lo && lo <= delta && delta <= hi && hi <= radius);
                let [a, x, b] = [lo, delta, hi].map(|d| 260. + 150. * d / radius);
                let label = format!("{delta:+.6}  [{lo:+.6}, {hi:+.6}]");
                write!(desc, " {metric} {split}: {label}.")?;
                y += 24;
                writeln!(
                    marks,
                    r#"<g transform="translate(0 {y})">
<text x="18" y="5">{split}</text>
<path stroke="var(--dim)" stroke-dasharray="3 3" d="M110 0H410"/>
<path stroke="var(--dim)" stroke-width="1.5" d="M260 -11V11"/>
<path stroke="var(--{color})" fill="none" stroke-width="3" d="M{a:.2} -6v12m0 -6H{b:.2}m0 -6v12"/>
<circle cx="{x:.2}" cy="0" r="6" fill="var(--{color})" stroke="var(--paper)"/>
<text x="260" y="23" text-anchor="middle" font-family="ui-monospace,monospace" font-size="14">{label}</text>
</g>"#
                )?;
                y += 28;
            }
            y += 27;
        }
        Ok(format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="430" height="352" viewBox="0 0 430 352" role="img">
<title>{title}</title>
<desc>{desc}</desc>
<style>
svg {{ --paper:#f2f8f5; --ink:#163b3a; --dim:#678781; --rust:#b74919; }}
@media (prefers-color-scheme:dark) {{ svg {{ --paper:#122d2f; --ink:#edf7f2; --dim:#74998c; --rust:#ffac78; }} }}
</style>
<rect width="430" height="352" rx="15" fill="var(--paper)"/>
<g fill="var(--ink)" font-family="system-ui,sans-serif" font-size="16">
<text x="18" y="30" font-size="19" font-weight="700">{contrast} · 95% intervals</text>
<g text-anchor="middle" font-size="14"><text x="110" y="59">−{radius:.3}</text><text x="260" y="59">0</text><text x="404" y="59">+{radius:.3}</text></g>
{marks}</g>
</svg>
"##
        ))
    }
}

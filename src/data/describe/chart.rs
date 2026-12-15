//! Standalone charts for the streaming input comparison.
use super::Description;
use crate::svg::{escape, label, percent};
use anyhow::{Result, ensure};
use std::{fmt::Write, path::Path};

// Column names are user data. They only appear in XML text nodes.
pub(super) fn valid_label(name: &str) -> bool {
    (1..=256).contains(&name.len())
        && !name.contains(['\u{fffe}', '\u{ffff}'])
        && !name.contains(char::is_control)
}

impl Description {
    /// Plot the 12 largest categorical shifts before rare-level pooling,
    /// breaking ties in schema order. For hashed columns, all three
    /// measures refer to bucket IDs rather than the original strings.
    pub fn category_shift_svg(&self) -> Result<String> {
        let mut rows = self.categorical.iter().collect::<Vec<_>>();
        let n = rows.len();
        ensure!(n > 0, "category shift chart needs a categorical input");
        let (train, comparison) = (self.train.rows, self.comparison.rows);
        ensure!(train > 0 && comparison > 0, "expected two nonempty files");
        let mut buckets = crate::config::MAX_HASH_BUCKETS;
        for row in &rows {
            if let Some(n) = row.hash_buckets {
                ensure!(
                    (1..=buckets).contains(&n) && row.train_levels <= n,
                    "invalid hash bucket count"
                );
                buckets -= n;
            }
            let shift = &row.shift;
            ensure!(
                valid_label(&row.name)
                    && (0. ..=1.).contains(&shift.total_variation)
                    && (0. ..=shift.total_variation).contains(&shift.encoded_total_variation)
                    && row.comparison_unseen <= comparison,
                "invalid category shift"
            );
        }
        rows.sort_by(|a, b| b.shift.total_variation.total_cmp(&a.shift.total_variation));
        rows.truncate(12);
        let shown = rows.len();
        let hashed = rows.iter().any(|row| row.hash_buckets.is_some());
        let height = 154 + 40 * shown + if hashed { 24 } else { 0 };
        let legend_y = height - 20;
        let (heading, meaning, key) = if hashed {
            (
                "Before",
                "Before and after pooling; # marks hashed inputs measured by bucket",
                r#"<text x="0" y="-24"># Bucket shares before and after pooling; unseen means a new bucket.</text>"#,
            )
        } else {
            ("Raw", "Raw and encoded total variation", "")
        };
        let scope =
            format!("{train} training rows · {comparison} comparison rows · {shown} of {n} inputs");
        let mut description = String::new();
        let mut bars = String::new();
        for (i, row) in rows.into_iter().enumerate() {
            let raw = row.shift.total_variation;
            let encoded = row.shift.encoded_total_variation;
            let unseen = percent(row.comparison_unseen as f64 / comparison as f64);
            let tv = percent(raw);
            let pooled = percent(encoded);
            let (name, short, kind) = if let Some(n) = row.hash_buckets {
                (
                    format!("{} ({n} buckets)", escape(&row.name)),
                    label(&format!("#{}", row.name), i),
                    "bucket",
                )
            } else {
                (escape(&row.name), label(&row.name, i), "raw")
            };
            let text = format!(
                "{name}: {kind} {tv}, encoded {pooled}, unseen {unseen} ({} rows).",
                row.comparison_unseen
            );
            writeln!(description, "{text}")?;
            let y = 132 + 40 * i;
            let width = 218. * raw;
            let kept = 218. * encoded;
            writeln!(
                bars,
                r#"<g transform="translate(0 {y})">
<title>{text}</title>
<text x="20" font-family="ui-monospace,monospace">{short}</text>
<rect x="150" y="-13" width="218" height="14" fill="var(--rail)" rx="3"/>
<rect x="150" y="-13" width="{width:.3}" height="14" fill="var(--pooled)"/>
<rect x="150" y="-13" width="{kept:.3}" height="14" fill="var(--kept)"/>
<g text-anchor="end" font-weight="600">
<text x="456">{tv}</text><text x="550">{pooled}</text><text x="644">{unseen}</text>
</g></g>"#
            )?;
        }
        Ok(format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="664" height="{height}" viewBox="0 0 664 {height}" class="tr-shift" role="img">
<title>Category shift · total variation</title>
<desc>{scope}. {meaning}, then share of comparison rows unseen in training.
{description}</desc>
<style>
.tr-shift {{ --paper:#f2f8f5; --ink:#163b3a; --muted:#446761; --rail:#d8e8e2; --kept:#087367; --pooled:#b74919; }}
@media (prefers-color-scheme:dark) {{
  .tr-shift {{ --paper:#122d2f; --ink:#edf7f2; --muted:#b9d2cc; --rail:#2b4949; --kept:#8fdec5; --pooled:#ffac78; }}
}}
</style>
<rect width="664" height="{height}" rx="16" fill="var(--paper)"/>
<g font-family="system-ui,sans-serif" font-size="15" fill="var(--ink)" font-variant-numeric="tabular-nums">
<text x="20" y="33" font-size="21" font-weight="700">Category shift · total variation</text>
<text x="20" y="58" fill="var(--muted)">{scope}</text>
<g fill="var(--muted)" font-weight="600" font-size="14">
<text x="20" y="93">Input</text>
<text x="150" y="93">0% same</text>
<g text-anchor="end">
<text x="368" y="93">100% no overlap</text>
<text x="456" y="93">{heading}</text><text x="550" y="93">Encoded</text><text x="644" y="93">Unseen</text>
</g></g>
<path d="M20 105H644" stroke="var(--rail)"/>
{bars}<g transform="translate(20 {legend_y})" font-size="14" fill="var(--muted)">
{key}<rect y="-11" width="12" height="12" rx="2" fill="var(--kept)"/>
<text x="19">Shift after encoding</text>
<rect x="187" y="-11" width="12" height="12" rx="2" fill="var(--pooled)"/>
<text x="206">Shift hidden by pooling rare levels</text>
</g></g>
</svg>
"#
        ))
    }

    /// Save a new standalone category-shift chart, refusing to replace an existing file.
    pub fn save_category_shift(&self, path: &Path) -> Result<()> {
        crate::svg::save(path, &self.category_shift_svg()?)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Config, data};

    #[test]
    fn shift_chart_reports_rare_tails_and_limits_ties_in_schema_order() -> anyhow::Result<()> {
        let config = Config::load("examples/shelf/recommend.yaml".as_ref())?;
        let mut report = data::describe(&config, &[])?;
        let example = &report.categorical[0];
        report.categorical = (0..14)
            .map(|i| {
                let mut c = example.clone();
                c.name = format!("column{i:02}");
                c.shift.total_variation = if i == 13 { 0.99999 } else { 0.00001 };
                c.shift.encoded_total_variation = 0.;
                c
            })
            .collect();
        let svg = report.category_shift_svg()?;
        assert!(svg.contains("12 of 14 inputs") && svg.contains("column13: raw &gt;99.99%"));
        assert!(svg.contains("column10: raw &lt;0.01%") && !svg.contains("column11"));
        report.categorical[0].shift.encoded_total_variation = 0.5;
        assert!(report.category_shift_svg().is_err());
        Ok(())
    }
}

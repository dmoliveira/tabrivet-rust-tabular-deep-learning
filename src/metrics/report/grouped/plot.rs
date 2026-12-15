//! Compact views of the same per-group classifier reports.
use super::{GroupedClassificationReport, MAX_GROUPS};
use crate::{
    Metrics,
    svg::{escape, label, percent_text},
};
use anyhow::{Result, ensure};
use std::{fmt::Write, path::Path};

fn loss(x: f64) -> String {
    if x == 0. {
        "0".into()
    } else if (0.00001..10000.).contains(&x) {
        format!("{x:.5}")
    } else {
        format!("{x:.3e}")
    }
}

struct Row<'a> {
    name: &'a str,
    count: u64,
    loss: f64,
    accuracy: String,
}

impl GroupedClassificationReport {
    fn rows(&self) -> Result<Vec<Row<'_>>> {
        ensure!(
            (1..=MAX_GROUPS).contains(&self.groups.len()),
            "invalid group count"
        );
        let mut rows = Vec::with_capacity(self.groups.len() + 1);
        let mut previous = "";
        for (i, (name, scores)) in std::iter::once(("All rows", &self.overall))
            .chain(self.groups.iter().map(|g| (g.group.as_str(), &g.scores)))
            .enumerate()
        {
            if i > 0 {
                ensure!(
                    name > previous
                        && name.len() <= 256
                        && name.trim() == name
                        && !name.contains(char::is_control),
                    "expected distinct group IDs in ascending order"
                );
                previous = name;
            }
            let Metrics::Classification {
                rows: count,
                log_loss,
                accuracy,
                ..
            } = scores.metrics
            else {
                anyhow::bail!("expected a classification report");
            };
            ensure!(
                count > 0 && scores.metrics.valid_values(),
                "invalid group metrics"
            );
            rows.push(Row {
                name,
                count,
                loss: log_loss,
                accuracy: percent_text(accuracy),
            });
        }
        let count = rows[1..].iter().map(|r| u128::from(r.count)).sum::<u128>();
        let mean = rows[1..].iter().map(|r| r.loss).sum::<f64>() / self.groups.len() as f64;
        ensure!(
            count == u128::from(rows[0].count)
                && mean.is_finite()
                && mean == self.mean_group_log_loss,
            "group totals disagree with the report"
        );
        Ok(rows)
    }

    /// List row counts, log loss and accuracy without abbreviating the IDs.
    pub fn table(&self) -> Result<String> {
        let mut out = format!(
            "Log loss ↓ · one vote per group: {}\n",
            loss(self.mean_group_log_loss)
        );
        writeln!(out, "Rows          Log loss ↓  Accuracy ↑  Group")?;
        for (i, row) in self.rows()?.iter().enumerate() {
            let name = if i == 0 {
                row.name.to_owned()
            } else {
                format!("{:?}", row.name)
            };
            writeln!(
                out,
                "{:<12}  {:>10}  {:>10}  {name}",
                row.count,
                loss(row.loss),
                row.accuracy
            )?;
        }
        Ok(out)
    }

    /// Plot overall and per-group log loss on a shared linear scale from
    /// zero. Long IDs are abbreviated on the axis and included in full in
    /// the text description and tooltips.
    pub fn loss_svg(&self) -> Result<String> {
        let rows = self.rows()?;
        let max = rows.iter().map(|r| r.loss).fold(0., f64::max);
        let count = 212 + (rows[0].count.to_string().len() * 11 + 18).max(76);
        let start = count + 24;
        let value = start + 322;
        let accuracy = value + 108;
        let width = accuracy + 24;
        let height = 136 + 30 * rows.len();
        let summary = format!(
            "One vote per row: {} · One vote per group: {}",
            loss(rows[0].loss),
            loss(self.mean_group_log_loss)
        );
        let mut desc = format!(
            "{summary}. Lower log loss and higher accuracy are better. Bars start at zero.\n"
        );
        let mut bars = String::new();
        for (i, row) in rows.iter().enumerate() {
            let number = loss(row.loss);
            let mut name = row
                .name
                .replace('\u{fffe}', "\\u{fffe}")
                .replace('\u{ffff}', "\\u{ffff}");
            if i != 0 && name == rows[0].name {
                name = format!("\"{name}\"");
            }
            let unit = if row.count == 1 { "row" } else { "rows" };
            let title = escape(&format!(
                "{name}: {} {unit}, log loss {number}, accuracy {}.",
                row.count, row.accuracy
            ));
            writeln!(desc, "{title}")?;
            let y = 126 + 30 * i;
            let length = if max > 0. { row.loss / max * 214. } else { 0. };
            let color = if i == 0 { "overall" } else { "group" };
            let short = label(&name, i.saturating_sub(1));
            let rate = escape(&row.accuracy);
            writeln!(
                bars,
                r#"<g transform="translate(0 {y})">
<title>{title}</title>
<text x="24" font-weight="600" style="unicode-bidi:plaintext">{short}</text>
<text x="{count}" text-anchor="end">{}</text>
<rect x="{start}" y="-12" width="214" height="13" rx="3" fill="var(--rail)"/>
<rect x="{start}" y="-12" width="{length:.3}" height="13" rx="3" fill="var(--{color})"/>
<text x="{value}" text-anchor="end" font-weight="650">{number}</text>
<text x="{accuracy}" text-anchor="end">{rate}</text></g>"#,
                row.count
            )?;
        }
        Ok(format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" role="img" class="tr-groups" width="{width}" height="{height}" viewBox="0 0 {width} {height}" aria-labelledby="group-title" aria-describedby="group-desc">
<title id="group-title">Log loss by group · lower is better</title>
<desc id="group-desc">{desc}</desc>
<style>
.tr-groups {{ --paper:#f5f9f8; --ink:#153437; --muted:#486462; --rail:#dce7e5; --group:#007369; --overall:#5948aa; }}
@media (prefers-color-scheme:dark) {{
  .tr-groups {{ --paper:#11292d; --ink:#effaf6; --muted:#bad2ce; --rail:#345154; --group:#6ce1c8; --overall:#c4baff; }}
}}
</style>
<rect width="{width}" height="{height}" rx="16" fill="var(--paper)"/>
<g font-family="system-ui,sans-serif" font-size="15" style="font-variant-numeric:tabular-nums" fill="var(--ink)">
<text x="24" y="33" font-size="21" font-weight="700">Log loss by group ↓</text>
<text x="24" y="60">{summary}</text>
<g fill="var(--muted)" font-size="14" font-weight="600">
<text x="24" y="92">Group</text>
<text x="{count}" y="92" text-anchor="end">Rows</text>
<text x="{start}" y="92">0 → {}</text>
<text x="{value}" y="92" text-anchor="end">Log loss ↓</text>
<text x="{accuracy}" y="92" text-anchor="end">Accuracy ↑</text>
</g>
<path d="M24 101H{accuracy}" stroke="var(--rail)" stroke-width="2"/>
{bars}</g></svg>
"#,
            loss(max)
        ))
    }

    /// Save [`Self::loss_svg`] atomically without replacing an existing file.
    pub fn save_loss(&self, path: &Path) -> Result<()> {
        crate::svg::save(path, &self.loss_svg()?)
    }
}

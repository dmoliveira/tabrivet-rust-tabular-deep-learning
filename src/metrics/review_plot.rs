//! Standalone views of fixed-capacity binary review queues.
use super::{ReviewAtPercent, ReviewReport, review::budget};
use crate::svg::{escape, percent_text};
use anyhow::{Result, ensure};
use std::{fmt::Write, path::Path};

const NOTE: &str = "Boundary ties: mean and range over all tie orders. N/A = undefined.";

fn rate(value: Option<f64>, minimum: u64, total: u64) -> String {
    match value {
        None => "N/A".into(),
        Some(1.) if minimum < total => ">99.99%".into(),
        Some(x) => percent_text(x),
    }
}

fn hits(b: &ReviewAtPercent) -> (String, String) {
    let Some(t) = b.tie.filter(|_| b.min_positives != b.max_positives) else {
        return (b.min_positives.to_string(), String::new());
    };
    // Beyond 2^53 the floating mean can print outside the exact tie range.
    // Scale only the remainder so even a full-width product fits in u128.
    let n = u128::from(t.taken) * u128::from(t.positives);
    let d = u128::from(t.rows);
    let whole = u128::from(b.max_positives - t.taken.min(t.positives)) + n / d;
    let cents = whole * 100 + (n % d * 100 + d / 2) / d;
    let mean = if whole == 0 && n % d * 100 < d {
        "<0.01".into()
    } else {
        format!("{}.{:02}", cents / 100, cents % 100)
    };
    (mean, format!("{}–{}", b.min_positives, b.max_positives))
}

impl ReviewReport {
    // Reconstruct each observed boundary and let the scorer check the derived
    // values, including other budgets ending in the same group.
    fn check_review(&self) -> Result<()> {
        ensure!(
            self.rows > 0 && self.positives <= self.rows && (1..=100).contains(&self.budgets.len()),
            "invalid review totals or budget count"
        );
        let mut percentages = Vec::new();
        for b in &self.budgets {
            ensure!(
                b.percent > percentages.last().copied().unwrap_or(0)
                    && b.percent <= 100
                    && b.reviewed == budget(self.rows, b.percent),
                "invalid review budget"
            );
            percentages.push(b.percent);
        }
        let mut check = Self::new(self.rows, self.positives, percentages.len());
        let mut end = [0, 0];
        while let Some(b) = self.budgets.get(check.budgets.len()) {
            let (taken, neg, pos) = if let Some(t) = b.tie {
                ensure!(
                    t.positives <= t.rows && t.taken > 0 && t.taken < t.rows,
                    "invalid review tie"
                );
                (t.taken, t.rows - t.positives, t.positives)
            } else {
                (0, 0, 0)
            };
            let p = b.max_positives.checked_sub(taken.min(pos));
            let n = p.and_then(|p| b.reviewed.checked_sub(taken)?.checked_sub(p));
            let (Some(n), Some(p)) = (n, p) else {
                anyhow::bail!("invalid review prefix");
            };
            ensure!(
                n >= end[0]
                    && p >= end[1]
                    && n <= self.rows - self.positives
                    && neg <= self.rows - self.positives - n
                    && p <= self.positives
                    && pos <= self.positives - p,
                "inconsistent review counts"
            );
            check.advance(&percentages, [n, p], [neg, pos]);
            end = [n + neg, p + pos];
        }
        ensure!(*self == check, "inconsistent review statistics");
        Ok(())
    }

    /// Show expected results and the attainable positive counts at split ties.
    pub fn table(&self) -> Result<String> {
        self.check_review()?;
        let mut out = format!(
            "Rows: {} · Positives: {} · Highest scores first\n{NOTE}\n",
            self.rows, self.positives
        );
        let w = self.rows.to_string().len().max(8);
        writeln!(
            out,
            "Budget  {:>w$}  {:>width$}  Precision    Recall  Range",
            "Reviewed",
            "Positives",
            width = w + 3
        )?;
        for b in &self.budgets {
            let (mean, range) = hits(b);
            let precision = rate(b.precision, b.min_positives, b.reviewed);
            let recall = rate(b.recall, b.min_positives, self.positives);
            let gap = if range.is_empty() { "" } else { "  " };
            writeln!(
                out,
                "{:>5}%  {:>w$}  {mean:>width$}  {precision:>9}  {recall:>8}{gap}{range}",
                b.percent,
                b.reviewed,
                width = w + 3
            )?;
        }
        Ok(out)
    }

    /// Plot expected precision and recall on a common 0–100% scale.
    pub fn svg(&self) -> Result<String> {
        self.check_review()?;
        let scope = format!(
            "Rows: {} · Positives: {} · Highest scores first",
            self.rows, self.positives
        );
        let mut desc = format!("{scope}. {NOTE}\n");
        let mut rows = String::new();
        let found = 104 + 11 * self.rows.to_string().len().max(10);
        let mut span = 120;
        let mut bars = String::new();
        for (i, b) in self.budgets.iter().enumerate() {
            let (mean, range) = hits(b);
            span = span.max(20 + 11 * mean.len().max(range.chars().count()));
            let mut text = format!(
                "Top {}%: reviewed {}; expected positives {mean}",
                b.percent, b.reviewed
            );
            if !range.is_empty() {
                write!(text, ", range {range}")?;
            }
            let precision = rate(b.precision, b.min_positives, b.reviewed);
            let recall = rate(b.recall, b.min_positives, self.positives);
            write!(text, "; precision {precision}; recall {recall}.")?;
            let text = escape(&text);
            writeln!(desc, "{text}")?;
            let y = 136 + 60 * i;
            let mean = escape(&mean);
            let baseline = if range.is_empty() { 5 } else { -6 };
            writeln!(
                rows,
                r#"<g transform="translate(0 {y})">
<title>{text}</title>
<text x="24" y="5" font-weight="700">{}%</text>
<text x="104" y="5">{}</text>
<text x="{found}" y="{baseline}" font-weight="700">{mean}</text>
<text x="{found}" y="16" font-size="14" fill="var(--muted)">{range}</text>
</g>"#,
                b.percent, b.reviewed
            )?;
            for (dy, label, value, number) in [
                (-11, "Precision", b.precision, precision),
                (11, "Recall", b.recall, recall),
            ] {
                let line = y as i32 + dy;
                let number = escape(&number);
                writeln!(
                    bars,
                    r#"<g transform="translate(0 {line})" fill="var(--{label})">
<text y="5">{label} ↑</text><text x="390" y="5" text-anchor="end" font-weight="600">{number}</text>"#
                )?;
                if let Some(v) = value {
                    writeln!(
                        bars,
                        r#"<rect x="88" y="-5" width="212" height="10" rx="3" fill="var(--rail)"/>
<rect x="88" y="-5" width="{}" height="10" rx="3"/>"#,
                        v * 212.
                    )?;
                }
                writeln!(bars, "</g>")?;
            }
        }
        let offset = found + span;
        let width = offset + 414;
        let height = 190 + 60 * self.budgets.len();
        let foot = height - 44;
        Ok(format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" class="tr-review" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="review-title" aria-describedby="review-desc">
<title id="review-title">Fixed review budgets · positives, precision and recall</title>
<desc id="review-desc">{desc}</desc>
<style>
.tr-review {{ --paper:#f5f9f8; --ink:#153437; --muted:#486462; --rail:#dce7e5; --Precision:#007369; --Recall:#5948aa; }}
@media (prefers-color-scheme:dark) {{
  .tr-review {{ --paper:#11292d; --ink:#effaf6; --muted:#bad2ce; --rail:#345154; --Precision:#6ce1c8; --Recall:#c4baff; }}
}}
</style>
<rect width="{width}" height="{height}" rx="16" fill="var(--paper)"/>
<g font-family="system-ui,sans-serif" font-size="15" fill="var(--ink)" style="font-variant-numeric:tabular-nums">
<text x="24" y="34" font-size="21" font-weight="700">How many positives can we find?</text>
<text x="24" y="60">{scope}</text>
<g fill="var(--muted)" font-size="14" font-weight="600">
<text x="24" y="93">Budget</text><text x="104" y="93">Reviewed</text><text x="{found}" y="93">Positives</text>
<g transform="translate({offset} 93)">
<text x="88">0%</text><text x="194" text-anchor="middle">50%</text><text x="300" text-anchor="end">100%</text>
</g></g>
<path d="M24 104h{}" stroke="var(--rail)" stroke-width="2"/>
{rows}<g transform="translate({offset} 0)">{bars}</g>
<g font-size="14" fill="var(--muted)" transform="translate(24 {foot})">
<text>Precision = share of reviewed rows that are positive. Recall = share of all positives found.</text>
<text y="22">{NOTE}</text>
</g></g>
</svg>
"#,
            width - 48
        ))
    }

    /// Save a standalone SVG without replacing an existing file.
    pub fn save_svg(&self, path: &Path) -> Result<()> {
        crate::svg::save(path, &self.svg()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undefined_is_distinct_from_zero() -> Result<()> {
        let mut report = ReviewReport::new(2, 0, 2);
        report.advance(&[1, 50], [0, 0], [2, 0]);
        let svg = report.svg()?;
        assert!(svg.contains("precision N/A; recall N/A"));
        assert!(svg.contains("precision 0.00%; recall N/A"));
        report.budgets[0].precision = Some(0.);
        assert!(report.table().is_err() && report.svg().is_err());
        Ok(())
    }

    #[test]
    fn large_tie_stays_in_range() -> Result<()> {
        let mut report = ReviewReport::new(u64::MAX, u64::MAX - 1, 1);
        report.advance(&[50], [0, 0], [1, u64::MAX - 1]);
        assert!(report.table()?.contains("9223372036854775806.50"));
        assert!(report.svg()?.contains("precision &gt;99.99%"));
        report.budgets[0].tie.as_mut().unwrap().taken = u64::MAX;
        assert!(report.svg().is_err());
        Ok(())
    }
}

//! Standalone calibration diagram for classifier reports.
use super::{ClassificationReport, Metrics};
use crate::svg::{escape, percent, percent_text};
use anyhow::{Result, ensure};
use std::{fmt::Write, path::Path};

// Gaps are differences in percentage points, not relative changes.
fn points(fraction: f64, digits: usize) -> String {
    let x = 100. * fraction;
    let step = 10_f64.powi(-(digits as i32));
    if x > 0. && x < step {
        format!("<{step:.digits$}")
    } else {
        format!("{x:.digits$}")
    }
}

fn count(n: u64) -> String {
    if n == 1 {
        "1 row".into()
    } else {
        format!("{n} rows")
    }
}

impl ClassificationReport {
    /// Format the occupied confidence bands as a plain-text table, with
    /// absolute gaps and expected calibration error in percentage points.
    /// Small positive gaps are distinguished from exact agreement.
    pub fn reliability_table(&self) -> Result<String> {
        let scope = count(self.check_bands()?);
        let ece = points(self.expected_calibration_error, 3);
        let mut table = format!(
            "{scope} · ECE ↓ {ece} percentage points\nBand       Rows    Confidence   Accuracy      Gap ↓\n"
        );
        for b in &self.confidence_bins {
            let edge = if b.upper == 1. { "" } else { "<" };
            let band = format!("{:.0}–{edge}{:.0}%", 100. * b.lower, 100. * b.upper);
            writeln!(
                table,
                "{band:<9}{:6}      {:>8}   {:>8}  {:>6} pt",
                b.rows,
                percent_text(b.mean_confidence),
                percent_text(b.accuracy),
                points((b.accuracy - b.mean_confidence).abs(), 2)
            )?;
        }
        Ok(table)
    }

    fn check_bands(&self) -> Result<u64> {
        let Metrics::Classification { rows: total, .. } = self.metrics else {
            anyhow::bail!("expected classification metrics")
        };
        let bins = &self.confidence_bins;
        ensure!(
            (1..=10).contains(&bins.len()),
            "expected 1 to 10 occupied bands"
        );
        let mut rows = 0_u128;
        let mut error = 0.;
        let mut edge = 0.;
        for b in bins {
            let i = (b.lower * 10.).round();
            ensure!(
                b.rows > 0
                    && b.lower >= edge
                    && b.upper <= 1.
                    && b.lower == i / 10.
                    && b.upper == (i + 1.) / 10.
                    && (b.lower..=b.upper).contains(&b.mean_confidence)
                    && (0. ..=1.).contains(&b.accuracy),
                "invalid confidence band"
            );
            rows += u128::from(b.rows);
            error += (b.mean_confidence - b.accuracy).abs() * b.rows as f64;
            edge = b.upper;
        }
        ensure!(
            rows == u128::from(total)
                && (0. ..=1.).contains(&self.expected_calibration_error)
                && (error / total as f64 - self.expected_calibration_error).abs() < 1e-12,
            "confidence bands disagree with row count or calibration error"
        );
        Ok(total)
    }

    /// Plot the average winning probability and accuracy in each occupied
    /// confidence band. A circle to the right of the diamond means the
    /// classifier was overconfident on those rows. Gaps use percentage points.
    ///
    /// Returns a standalone light/dark SVG with a text description. This uses
    /// the report's ten bands and does not read the dataset again.
    ///
    /// ```
    /// use tabrivet::metrics::ClassificationScores;
    /// let mut scores = ClassificationScores::new(2)?;
    /// for actual in [1, 0, 1, 1] {
    ///     scores.push_logits(actual, &[2.])?;
    /// }
    /// let svg = scores.finish()?.reliability_svg()?;
    /// assert!(svg.contains("accuracy 75.00%"));
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn reliability_svg(&self) -> Result<String> {
        let total = self.check_bands()?;
        let bins = &self.confidence_bins;
        let ece = escape(&points(self.expected_calibration_error, 3));
        let scope = count(total);
        let mut description = format!(
            "{scope}. Expected calibration error {ece} percentage points; lower is better. \
             It is the row-weighted mean absolute difference between accuracy and mean winning confidence. \
             Bands include the lower edge and exclude the upper edge, except 100% is included. \
             Empty bands are omitted.\n"
        );
        let mut rows = String::new();
        for (i, bin) in bins.iter().enumerate() {
            let lower = (bin.lower * 100.).round() as u32;
            let upper = (bin.upper * 100.).round() as u32;
            let limit = if upper == 100 {
                "100%".into()
            } else {
                format!("&lt;{upper}%")
            };
            let accuracy = percent(bin.accuracy);
            let confidence = percent(bin.mean_confidence);
            let gap = escape(&points((bin.accuracy - bin.mean_confidence).abs(), 2));
            let (direction, label) = if bin.accuracy > bin.mean_confidence {
                ("confidence below accuracy", "below")
            } else if bin.accuracy < bin.mean_confidence {
                ("confidence above accuracy", "above")
            } else {
                ("confidence equals accuracy", "equal")
            };
            let count = count(bin.rows);
            let text = format!(
                "Band {lower}% to {limit}: {count}; \
                 accuracy {accuracy}; mean winning confidence {confidence}; \
                 gap {gap} percentage points, {direction}."
            );
            writeln!(description, "{text}")?;
            let y = 158 + i * 62;
            let ax = 148. + 348. * bin.accuracy;
            let cx = 148. + 348. * bin.mean_confidence;
            let left = ax.min(cx);
            let right = ax.max(cx);
            writeln!(
                rows,
                r#"<g transform="translate(0 {y})">
<title>{text}</title>
<text x="22" y="4" font-weight="700">{lower}–{limit}</text>
<text x="22" y="26" fill="var(--muted)" font-size="14">{count}</text>
<path d="M148 0H496 M235 -3v6 M322 -4v8 M409 -3v6" stroke="var(--rail)" stroke-width="2"/>
<path d="M{left:.3} 0H{right:.3}" stroke="var(--gap)" stroke-width="4"/>
<circle cx="{cx:.3}" cy="-9" r="6" fill="var(--paper)" stroke="var(--confidence)" stroke-width="3"/>
<path d="M{ax:.3} 2 l7 7 -7 7 -7 -7Z" fill="var(--accuracy)"/>
<text x="148" y="34" font-size="14" fill="var(--confidence)">Confidence {confidence}</text>
<text x="496" y="34" font-size="14" fill="var(--accuracy)" text-anchor="end">Accuracy {accuracy}</text>
<text x="642" y="4" text-anchor="end" font-weight="700">{gap} pt</text>
<text x="642" y="26" text-anchor="end" font-size="14" fill="var(--muted)">{label}</text>
</g>"#
            )?;
        }
        let height = 188 + 62 * bins.len();
        let foot = height - 18;
        Ok(format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" class="tr-reliability" width="664" height="{height}" viewBox="0 0 664 {height}" role="img" aria-labelledby="reliability-title" aria-describedby="reliability-desc">
<title id="reliability-title">Calibration · winning confidence and accuracy</title>
<desc id="reliability-desc">{description}</desc>
<style>
.tr-reliability {{ --paper:#f2f8f5; --ink:#163b3a; --muted:#446761; --rail:#9ab8ad; --accuracy:#087367; --confidence:#a43c13; --gap:#6b8179; }}
@media (prefers-color-scheme:dark) {{
  .tr-reliability {{ --paper:#122d2f; --ink:#edf7f2; --muted:#b9d2cc; --rail:#648780; --accuracy:#8fdec5; --confidence:#ffb489; --gap:#a4bcb4; }}
}}
</style>
<rect width="664" height="{height}" rx="16" fill="var(--paper)"/>
<g font-family="system-ui,sans-serif" font-size="15" fill="var(--ink)" font-variant-numeric="tabular-nums">
<text x="22" y="34" font-size="21" font-weight="700">How reliable is the first guess?</text>
<text x="642" y="34" text-anchor="end" fill="var(--muted)">{scope}</text>
<text x="22" y="60">Expected calibration error ↓ {ece} percentage points · lower is better</text>
<circle cx="30" cy="88" r="6" fill="var(--paper)" stroke="var(--confidence)" stroke-width="3"/>
<text x="46" y="93" fill="var(--confidence)">Mean winning confidence</text>
<path d="M275 88 l7 -7 7 7 -7 7Z" fill="var(--accuracy)"/>
<text x="298" y="93" fill="var(--accuracy)">Accuracy</text>
<g font-size="14" fill="var(--muted)" font-weight="600">
<text x="22" y="121">Band</text>
<text x="148" y="121">0%</text><text x="322" y="121" text-anchor="middle">50%</text><text x="496" y="121" text-anchor="end">100%</text>
<text x="642" y="121" text-anchor="end">Gap ↓</text>
</g>
<path d="M22 132H642" stroke="var(--rail)"/>
{rows}<text x="22" y="{foot}" fill="var(--muted)" font-size="14">Gap = how far confidence is above or below accuracy. Empty bands omitted.</text>
</g>
</svg>
"#
        ))
    }

    /// Save a complete new SVG, refusing to replace an existing file.
    pub fn save_reliability(&self, path: &Path) -> Result<()> {
        crate::svg::save(path, &self.reliability_svg()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::report::{ClassificationScores, ConfidenceBin};

    #[test]
    fn ten_way_ties_stay_on_the_boundary_of_the_second_band() -> Result<()> {
        let mut scores = ClassificationScores::new(10)?;
        for label in 0..10 {
            scores.push_logits(label, &[0.; 10])?;
        }
        let report = scores.finish()?;
        assert_eq!(report.expected_calibration_error, 0.);
        assert_eq!(report.confidence_bins[0].mean_confidence, 0.1);
        let svg = report.reliability_svg()?;
        assert!(svg.contains("Band 10% to &lt;20%: 10 rows"));
        assert!(svg.contains("confidence equals accuracy"));
        Ok(())
    }

    #[test]
    fn describes_bands_and_handles_empty_and_invalid_values() -> Result<()> {
        let mut scores = ClassificationScores::new(2)?;
        scores.push_logits(0, &[0.])?;
        let mut report = scores.finish()?;
        let svg = report.reliability_svg()?;
        assert!(svg.contains("1 row; accuracy 100.00%; mean winning confidence 50.00%"));
        assert!(svg.contains("confidence below accuracy"));
        assert!(svg.contains("Expected calibration error ↓ 50.000 percentage points"));
        report.confidence_bins.clear();
        assert!(report.reliability_svg().is_err());
        report.confidence_bins.push(ConfidenceBin {
            lower: 0.5,
            upper: 0.6,
            rows: 1,
            mean_confidence: f64::NAN,
            accuracy: 0.,
        });
        assert!(report.reliability_svg().is_err());
        Ok(())
    }

    #[test]
    fn saves_without_overwriting() -> Result<()> {
        let mut scores = ClassificationScores::new(2)?;
        scores.push_logits(1, &[0.])?;
        let report = scores.finish()?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("reliability.svg");
        report.save_reliability(&path)?;
        let saved = std::fs::read(&path)?;
        assert!(report.save_reliability(&path).is_err());
        assert_eq!(std::fs::read(&path)?, saved);
        Ok(())
    }

    #[test]
    fn near_perfect_confidence_is_distinct_from_certainty() -> Result<()> {
        let mut scores = ClassificationScores::new(2)?;
        scores.push_logits(1, &[16.])?;
        let mut report = scores.finish()?;
        let svg = report.reliability_svg()?;
        assert!(svg.contains(
            "Band 90% to 100%: 1 row; accuracy 100.00%; mean winning confidence &gt;99.99%"
        ));
        assert!(svg.contains("gap &lt;0.01 percentage points, confidence below accuracy"));
        assert!(svg.contains("calibration error ↓ &lt;0.001 percentage points"));
        let table = report.reliability_table()?;
        assert!(table.contains("1 row · ECE ↓ <0.001 percentage points"));
        assert_eq!(
            table
                .lines()
                .last()
                .unwrap()
                .split_whitespace()
                .collect::<Vec<_>>(),
            ["90–100%", "1", ">99.99%", "100.00%", "<0.01", "pt"]
        );
        report.confidence_bins[0].rows = 2;
        assert!(report.reliability_svg().is_err());
        assert!(report.reliability_table().is_err());
        report.confidence_bins[0].rows = 1;
        report.expected_calibration_error = 0.5;
        assert!(report.reliability_svg().is_err());
        Ok(())
    }
}

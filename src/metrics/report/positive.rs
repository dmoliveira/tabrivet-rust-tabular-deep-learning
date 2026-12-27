use serde::Serialize;
use std::fmt::Write;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PositiveBin {
    pub lower: f64,
    pub upper: f64,
    pub rows: u64,
    pub events: u64,
    pub mean_probability: f64,
    pub event_rate: f64,
}

/// Occupied left-closed tenths of class-1 probability; 1 belongs to the last.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PositiveReliability {
    pub bins: Vec<PositiveBin>,
    pub expected_calibration_error: f64,
}

impl PositiveReliability {
    /// Class-1 reliability diagram with a diagonal for perfect calibration.
    pub fn svg(&self) -> String {
        let mut svg = String::from(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="460" height="450" viewBox="0 0 460 450" role="img" aria-label="Class 1 probability calibration">
<rect width="460" height="450" fill="white"/>
<g font-family="system-ui,sans-serif" text-anchor="middle" fill="black">
<path d="M70 30V380H420" fill="none" stroke="black"/>
<path d="M70 380L420 30" stroke="gray" stroke-dasharray="5 4"/>
<text x="245" y="432">Mean probability of class 1</text>
<text transform="translate(20 205) rotate(-90)">Observed fraction of class 1</text>
<text x="70" y="404">0</text><text x="420" y="404">1</text><text x="50" y="36">1</text>"#,
        );
        for b in &self.bins {
            writeln!(svg,r#"<circle cx="{}" cy="{}" r="5" fill="teal"><title>{}/{} events; mean probability {:.6}; rate {:.6}</title></circle>"#,
                70.+350.*b.mean_probability,380.-350.*b.event_rate,b.events,b.rows,b.mean_probability,b.event_rate).unwrap();
        }
        svg.push_str("</g></svg>");
        svg
    }
}

#[derive(Default)]
pub(super) struct Bands([super::Band; 10]);

impl Bands {
    pub fn record(&mut self, p: f64, y: usize) {
        // A multiply by ten can round a predecessor onto the next edge.
        let i = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].partition_point(|&edge| p >= edge);
        let b = &mut self.0[i];
        b.rows += 1;
        b.correct += y as u64;
        b.confidence += p;
    }
    pub fn finish(self, n: f64) -> PositiveReliability {
        let mut gap = 0.;
        let mut bins = Vec::new();
        for (i, b) in self.0.into_iter().enumerate().filter(|(_, b)| b.rows != 0) {
            let (lower, upper) = (i as f64 / 10., (i + 1) as f64 / 10.);
            let rows = b.rows as f64;
            let sum = b.confidence.clamp(lower * rows, upper * rows);
            gap += (b.correct as f64 - sum).abs();
            bins.push(PositiveBin {
                lower,
                upper,
                rows: b.rows,
                events: b.correct,
                mean_probability: (sum / rows).clamp(lower, upper),
                event_rate: b.correct as f64 / rows,
            });
        }
        PositiveReliability {
            bins,
            expected_calibration_error: gap / n,
        }
    }
}

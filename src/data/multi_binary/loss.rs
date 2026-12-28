use super::*;

/// Each shard borrows only its rows, with the mass of the full minibatch.
#[derive(Clone, Copy)]
pub(crate) struct Cells<'a> {
    labels: &'a [Option<bool>],
    rows: &'a [f32],
    targets: &'a [Target],
    total: f64,
}

impl<'a> Cells<'a> {
    pub(crate) fn new(
        labels: &'a [Option<bool>],
        rows: &'a [f32],
        targets: &'a [Target],
    ) -> Option<Self> {
        let mut cells = Self {
            labels,
            rows,
            targets,
            total: 0.,
        };
        cells.total = labels
            .iter()
            .enumerate()
            .filter(|(_, y)| y.is_some())
            .map(|(i, _)| cells.weight(i))
            .sum();
        (cells.total > 0.).then_some(cells)
    }

    fn weight(&self, i: usize) -> f64 {
        let n = self.targets.len();
        let row = if self.rows.is_empty() {
            1.
        } else {
            self.rows[i / n]
        };
        f64::from(row) * f64::from(self.targets[i % n].weight)
    }

    pub(crate) fn shard(&mut self, range: std::ops::Range<usize>) {
        let n = self.targets.len();
        self.labels = &self.labels[range.start * n..range.end * n];
        if !self.rows.is_empty() {
            self.rows = &self.rows[range];
        }
    }

    pub(crate) fn backward(self, logits: &mut [f32]) -> Result<f64> {
        ensure!(
            self.labels.len() == logits.len(),
            "inconsistent output dimensions"
        );
        let mut loss = 0.;
        for (i, (label, z)) in self.labels.iter().zip(logits).enumerate() {
            let Some(y) = label else {
                *z = 0.;
                continue;
            };
            let factor = self.weight(i) / self.total;
            if factor == 0. {
                *z = 0.;
                continue;
            }
            ensure!(z.is_finite(), "non-finite observed logit");
            let x = f64::from(*z);
            loss += factor * (x.max(0.) - x * f64::from(*y) + (-x.abs()).exp().ln_1p());
            *z = factor as f32 * (1. / (1. + (-*z).exp()) - f32::from(*y));
        }
        Ok(loss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_cell_loss_and_inactive_gradients() -> Result<()> {
        let labels = [
            Some(true),
            Some(true),
            Some(true),
            Some(false),
            Some(true),
            Some(true),
            Some(false),
            Some(false),
            Some(true),
            Some(false),
            None,
            None,
            Some(false),
            Some(false),
            None,
            Some(false),
            Some(false),
            Some(false),
        ];
        let logits = [0.2f32, 0.4, 0.6].map(|p| (p / (1. - p)).ln()).repeat(6);
        let targets = [0, 1, 2].map(|i| Target {
            name: i.to_string(),
            mask: None,
            weight: 1.,
        });
        let mut dz = logits.clone();
        let loss = Cells::new(&labels, &[], &targets)
            .unwrap()
            .backward(&mut dz)?;
        assert!((loss - 0.569265440).abs() < 1e-7);
        let filled = labels.map(|y| Some(y.unwrap_or(false)));
        let mut other = logits.clone();
        let value = Cells::new(&filled, &[], &targets)
            .unwrap()
            .backward(&mut other)?;
        assert!((value - 0.604577150).abs() < 1e-7);
        let mut changed = logits;
        changed[10] = f32::NAN;
        let rescaled = Cells::new(&labels, &[8.; 6], &targets)
            .unwrap()
            .backward(&mut changed)?;
        assert_eq!((rescaled, changed), (loss, dz));
        let mut cols = [1.; 6];
        let labels = [Some(true), None, Some(true), Some(false), None, Some(false)];
        let mut heads = targets.clone();
        heads[2].weight = 0.;
        let cells = Cells::new(&labels, &[3., 1.], &heads).unwrap();
        cells.backward(&mut cols)?;
        assert_eq!([cols[1], cols[2], cols[4], cols[5]], [0.; 4]);
        assert!((cols[0] / cols[3] + 3. * (-1f32).exp()).abs() < 1e-6);
        assert!(Cells::new(&[None; 6], &[], &heads).is_none());
        Ok(())
    }
}

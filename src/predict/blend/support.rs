use anyhow::{Result, ensure};

/// One presence flag per model class. Build this from **all** indexed labels,
/// even when a particular lookup considers only part of the reference.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceSupport {
    flags: Vec<bool>,
    count: usize,
}

impl ReferenceSupport {
    pub fn new(classes: usize, labels: &[u8]) -> Result<Self> {
        ensure!(
            (2..=256).contains(&classes) && !labels.is_empty(),
            "expected 2..256 classes and a nonempty reference"
        );
        let mut flags = vec![false; classes];
        for &label in labels {
            let i = usize::from(label);
            ensure!(i < classes, "reference label outside the model class range");
            flags[i] = true;
        }
        let count = flags.iter().filter(|&&v| v).count();
        Ok(Self { flags, count })
    }

    /// In model class order, starting with class zero.
    pub fn flags(&self) -> &[bool] {
        &self.flags
    }

    /// Number of distinct class IDs represented in the index.
    pub fn represented(&self) -> usize {
        self.count
    }

    pub(super) fn complete(&self) -> bool {
        self.count == self.flags.len()
    }

    /// Standalone probability blend for precomputed or filtered hits.
    /// `votes` contains raw counts by class. No hits keeps the network
    /// probabilities. A vote for an unrepresented class is invalid.
    ///
    /// ```
    /// let site = tabrivet::ReferenceSupport::new(3, &[0, 0, 1, 1])?;
    /// let p = site.blend(&[0.2, 0.3, 0.5], &[2, 1, 0], 0.6)?;
    /// assert_eq!(p[2], 0.5);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn blend(&self, network: &[f64], votes: &[u32], weight: f64) -> Result<Vec<f64>> {
        let n = self.flags.len();
        ensure!(
            network.len() == n && votes.len() == n,
            "expected one probability and vote count per class"
        );
        ensure!(
            network.iter().all(|p| (0.0..=1.).contains(p))
                && (network.iter().sum::<f64>() - 1.).abs() <= 1e-12,
            "invalid network probability distribution"
        );
        ensure!(
            (0.0..=1.).contains(&weight),
            "neighbor weight must be in [0, 1]"
        );
        ensure!(
            self.flags
                .iter()
                .zip(votes)
                .all(|(&present, &n)| present || n == 0),
            "vote for a class missing from the reference"
        );
        let k = votes.iter().map(|&n| u64::from(n)).sum::<u64>();
        ensure!(k <= 65536, "expected at most 65536 votes");
        let mut output = network.to_vec();
        if k != 0 && weight != 0. {
            mix(
                network,
                votes,
                k as usize,
                weight,
                (!self.complete()).then_some(self),
                &mut output,
            );
        }
        Ok(output)
    }
}

// The classifier checks support once per batch. Keep the original arithmetic
// and tie handling when disabled or when every class has a reference label.
pub(super) fn mix(
    network: &[f64],
    votes: &[u32],
    k: usize,
    weight: f64,
    support: Option<&ReferenceSupport>,
    output: &mut [f64],
) -> usize {
    let mut best = 0;
    if let Some(s) = support {
        let mass = network
            .iter()
            .zip(&s.flags)
            .filter_map(|(&p, &seen)| seen.then_some(p))
            .sum::<f64>()
            .min(1.);
        for (i, &p) in network.iter().enumerate() {
            output[i] = if s.flags[i] && s.count > 1 {
                (1. - weight) * p + weight * mass * (f64::from(votes[i]) / k as f64)
            } else {
                p
            };
            if output[i] > output[best] {
                best = i;
            }
        }
    } else {
        for (i, &p) in network.iter().enumerate() {
            output[i] = super::blend(p, votes[i], k, weight);
            if output[i] > output[best] {
                best = i;
            }
        }
    }
    best
}

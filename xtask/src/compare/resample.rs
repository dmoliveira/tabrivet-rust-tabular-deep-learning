//! Paired percentile intervals. Keep one independent sampling unit per
//! row, in stable order, with one shared stream across all columns.
pub(super) struct Draws {
    state: u64,
    n: u64,
    limit: u64,
}

impl Draws {
    pub(super) fn new(seed: u64, len: usize) -> Self {
        let n = len as u64;
        Self {
            state: seed,
            n,
            limit: u64::MAX - u64::MAX % n,
        }
    }

    // SplitMix64; reject the incomplete final block before reducing modulo n.
    pub(super) fn index(&mut self) -> usize {
        loop {
            self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            if z < self.limit {
                return (z % self.n) as usize;
            }
        }
    }
}

pub(super) fn interval(mut values: Vec<f64>) -> [f64; 2] {
    values.sort_unstable_by(f64::total_cmp);
    [0.025, 0.975].map(|p| {
        let x = p * (values.len() - 1) as f64;
        let j = x as usize;
        values[j] + x.fract() * (values[j + 1] - values[j])
    })
}

/// Draw `rows.len()` observations with replacement on every replicate.
/// Requires nonempty rows and at least two replicates.
pub(super) fn paired<const N: usize>(rows: &[[f64; N]], reps: usize, seed: u64) -> [[f64; 2]; N] {
    let mut rng = Draws::new(seed, rows.len());
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let mut total = [0.; N];
        for _ in 0..rows.len() {
            let row = &rows[rng.index()];
            let mut j = 0;
            while j < N {
                total[j] += row[j];
                j += 1;
            }
        }
        samples.push(total.map(|x| x / rows.len() as f64));
    }
    std::array::from_fn(|i| interval(samples.iter().map(|s| s[i]).collect()))
}

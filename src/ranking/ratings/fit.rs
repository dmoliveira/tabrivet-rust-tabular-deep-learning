use super::{Model, estimate, row_width};
use anyhow::{Context, Result, ensure};
use rand::{RngExt, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

/// One observed rating. Repeated pairs each contribute one update per epoch.
#[derive(Debug, Clone, Copy)]
pub struct Rating {
    pub user: u32,
    pub item: u32,
    pub value: f64,
}

/// Stochastic gradient descent on squared error with per-observation L2.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// Factors per user and item. Zero trains just the two biases.
    pub factors: usize,
    pub seed: u64,
    pub epochs: usize,
    pub learning_rate: f64,
    /// Multiply the learning rate by this value after each full epoch.
    pub decay: f64,
    /// Penalize both biases and both factor rows, never the fit mean.
    pub regularization: f64,
}

/// The earliest checkpoint minimizing validation RMSE, without refitting.
#[derive(Debug)]
pub struct Fit {
    pub model: Model,
    /// One-based epoch number.
    pub best_epoch: usize,
    pub validation_rmse: Vec<f64>,
}

fn zeros(n: usize) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    values.try_reserve_exact(n)?;
    values.resize(n, 0.);
    Ok(values)
}

impl Config {
    /// A starting point for one-to-five ratings. The mean, parameters and
    /// losses use f64. Choose a suitable step size for other rating scales.
    pub fn new(factors: usize, seed: u64) -> Self {
        Self {
            factors,
            seed,
            epochs: 40,
            learning_rate: 0.01,
            decay: 0.98,
            regularization: 0.05,
        }
    }

    /// Numeric buffers for two model copies, one u32 per training row
    /// and one f64 per epoch. Excludes caller inputs, stack, spare capacity
    /// and allocator overhead. No user-by-item matrix is constructed.
    pub fn fit_bytes(self, (users, items): (usize, usize), rows: usize) -> Result<usize> {
        let width = row_width(self.factors)?;
        ensure!(
            [users, items, rows]
                .into_iter()
                .all(|n| (1..=u32::MAX as usize).contains(&n)),
            "expected nonempty rating dimensions within u32"
        );
        ensure!(
            self.epochs > 0
                && self.learning_rate > 0.
                && self.learning_rate.is_finite()
                && self.decay > 0.
                && self.decay <= 1.
                && self.regularization >= 0.
                && self.regularization.is_finite(),
            "invalid rating optimizer settings"
        );
        users
            .checked_add(items)
            .and_then(|n| n.checked_mul(width * 2))
            .and_then(|n| n.checked_add(self.epochs))
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .and_then(|n| n.checked_add(rows.checked_mul(size_of::<u32>())?))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .context("rating workspace size overflow")
    }

    /// Supply `(users, items)` and separate training and validation ratings.
    /// Training IDs must fit the supplied dimensions. Validation may include
    /// unknown IDs. Only training entries set the mean and activate rows.
    pub fn fit(
        self,
        shape: (usize, usize),
        train: &[Rating],
        valid: &[Rating],
        max_bytes: usize,
    ) -> Result<Fit> {
        let bytes = self.fit_bytes(shape, train.len())?;
        ensure!(bytes <= max_bytes, "rating fit requires {bytes} bytes");
        ensure!(!valid.is_empty(), "expected validation ratings");
        ensure!(
            train.iter().chain(valid).all(|r| r.value.is_finite()),
            "non-finite rating"
        );
        let (users, items) = shape;
        let width = self.factors + 1;
        let mean = train.iter().map(|r| r.value).sum::<f64>() / train.len() as f64;
        ensure!(mean.is_finite(), "rating mean overflow");
        let empty = || -> Result<Model> {
            Ok(Model {
                mean,
                width,
                users: zeros(width * users)?,
                items: zeros(width * items)?,
            })
        };
        let mut model = empty()?;
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        // Temporarily mark observed rows in their bias slots. Holes in either
        // ID space stay all-zero and behave exactly like out-of-range IDs.
        for r in train {
            let (u, i) = (r.user as usize, r.item as usize);
            ensure!(u < users && i < items, "training rating ID out of range");
            model.users[u * width] = 1.;
            model.items[i * width] = 1.;
        }
        for table in [&mut model.users, &mut model.items] {
            for row in table.chunks_exact_mut(width) {
                if row[0] != 0. {
                    row[0] = 0.;
                    for v in &mut row[1..] {
                        *v = rng.random_range(-0.15..0.15);
                    }
                }
            }
        }
        // Matched seeds see the same shuffles at every factor count.
        rng.set_stream(1);
        rng.set_word_pos(0);
        let mut order = Vec::new();
        order.try_reserve_exact(train.len())?;
        order.extend(0..train.len() as u32);
        let mut best = empty()?;
        let mut history = zeros(self.epochs)?;
        let mut best_epoch = 0;
        let mut best_loss = f64::INFINITY;
        let mut rate = self.learning_rate;
        for (index, loss) in history.iter_mut().enumerate() {
            ensure!(rate > 0., "rating step underflow");
            order.shuffle(&mut rng);
            for &j in &order {
                let r = train[j as usize];
                let u = r.user as usize * width;
                let i = r.item as usize * width;
                let user = &mut model.users[u..u + width];
                let item = &mut model.items[i..i + width];
                let error = r.value - estimate(mean, user, item);
                update(user, item, error, rate, self.regularization);
            }
            ensure!(
                model
                    .users
                    .iter()
                    .chain(&model.items)
                    .all(|v| v.is_finite()),
                "rating update overflow"
            );
            let mut squared = 0.;
            for r in valid {
                let error = model.predict(r.user, r.item)? - r.value;
                squared += error * error;
            }
            *loss = (squared / valid.len() as f64).sqrt();
            ensure!(loss.is_finite(), "rating validation overflow");
            if *loss < best_loss {
                best_epoch = index + 1;
                best_loss = *loss;
                best.users.copy_from_slice(&model.users);
                best.items.copy_from_slice(&model.items);
            }
            rate *= self.decay;
        }
        Ok(Fit {
            model: best,
            best_epoch,
            validation_rmse: history,
        })
    }
}

fn update(user: &mut [f64], item: &mut [f64], error: f64, rate: f64, penalty: f64) {
    user[0] += rate * (error - penalty * user[0]);
    item[0] += rate * (error - penalty * item[0]);
    for (u, i) in user[1..].iter_mut().zip(&mut item[1..]) {
        let old = *u;
        *u += rate * (error * *i - penalty * old);
        *i += rate * (error * old - penalty * *i);
    }
}

#[test]
fn one_update_uses_both_original_vectors() {
    let mut user = [1., 2., -1.];
    let mut item = [-1., 0.5, 2.];
    // Mean 3 + biases 0 + interaction -1 = 2. A rating of 4 leaves error 2.
    let error = 4. - estimate(3., &user, &item);
    update(&mut user, &mut item, error, 0.25, 0.5);
    assert_eq!(user, [1.375, 2., 0.125]);
    assert_eq!(item, [-0.375, 1.4375, 1.25]);
}

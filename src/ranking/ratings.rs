//! Explicit-feedback recommendations using a mean, two biases and a dot product.
//!
//! Map users and items to separate zero-based ID spaces using the fit split.
//! Keep these mappings with the model. Missing pairs are unobserved, not zero
//! ratings. A new user can still get the item bias, and vice versa.
//! For a new item with known tags, [`ColdItems`] can also use the user's
//! rating history on items with those tags.
//!
//! ```
//! # #[cfg(feature = "train")]
//! # {
//! use tabrivet::ranking::ratings::{Config, Rating};
//! let train = [
//!     Rating { user: 0, item: 0, value: 5. },
//!     Rating { user: 0, item: 1, value: 3. },
//!     Rating { user: 1, item: 1, value: 1. },
//! ];
//! let valid = [Rating { user: 1, item: 0, value: 3. }];
//! let config = Config::new(4, 42);
//! let bytes = config.fit_bytes((2, 2), train.len())?;
//! let fit = config.fit((2, 2), &train, &valid, bytes)?;
//! assert_eq!(fit.model.predict(u32::MAX, u32::MAX)?, 3.);
//! # }
//! # Ok::<(), anyhow::Error>(())
//! ```
//!
//! Fitting needs the default `train` feature. Restoring and predicting do not.
use anyhow::{Result, ensure};

mod cold;
pub use cold::ColdItems;

#[cfg(feature = "train")]
mod fit;
#[cfg(feature = "train")]
pub use fit::{Config, Fit, Rating};

/// Row-major user and item tables. Each row starts with its bias.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    mean: f64,
    width: usize,
    users: Vec<f64>,
    items: Vec<f64>,
}

impl Model {
    /// Restore the fit mean and both flat tables. Use zero-filled rows for
    /// IDs without observations. With zero factors, each row is just a bias.
    pub fn from_parameters(
        mean: f64,
        factors: usize,
        users: Vec<f64>,
        items: Vec<f64>,
    ) -> Result<Self> {
        let width = row_width(factors)?;
        ensure!(mean.is_finite(), "non-finite rating mean");
        for table in [&users, &items] {
            ensure!(
                table.len().is_multiple_of(width)
                    && (1..=u32::MAX as usize).contains(&(table.len() / width))
                    && table.iter().all(|v| v.is_finite()),
                "invalid rating table"
            );
        }
        Ok(Self {
            mean,
            width,
            users,
            items,
        })
    }

    /// Fit mean, number of factors, user table and item table, in the
    /// same order as [`Self::from_parameters`].
    pub fn parameters(&self) -> (f64, usize, &[f64], &[f64]) {
        (self.mean, self.width - 1, &self.users, &self.items)
    }

    /// Predict without clipping or allocating. Any out-of-range ID,
    /// including `u32::MAX`, denotes an unknown user or item.
    pub fn predict(&self, user: u32, item: u32) -> Result<f64> {
        let row = |table: &[f64], id: u32| {
            let i = id as usize;
            (i < table.len() / self.width).then(|| i * self.width)
        };
        let score = match (row(&self.users, user), row(&self.items, item)) {
            (Some(u), Some(i)) => estimate(
                self.mean,
                &self.users[u..u + self.width],
                &self.items[i..i + self.width],
            ),
            (Some(u), None) => self.mean + self.users[u],
            (None, Some(i)) => self.mean + self.items[i],
            (None, None) => self.mean,
        };
        ensure!(score.is_finite(), "rating prediction overflow");
        Ok(score)
    }
}

fn row_width(factors: usize) -> Result<usize> {
    ensure!(factors <= 65_536, "expected at most 65536 rating factors");
    Ok(factors + 1)
}

fn estimate(mean: f64, user: &[f64], item: &[f64]) -> f64 {
    let dot: f64 = user[1..].iter().zip(&item[1..]).map(|(u, i)| u * i).sum();
    mean + user[0] + item[0] + dot
}

#[cfg(test)]
mod tests;

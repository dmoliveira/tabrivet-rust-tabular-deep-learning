use anyhow::{Context, Result, ensure};

/// Predict ratings for unseen items using a small set of tags, such as genres.
///
/// Each row contains a base rating and one offset per tag. A user's offsets
/// are shrunk towards the global offsets. Unknown users use the global row.
/// Keep the training user and tag ID maps with this table. Scoring needs
/// neither the original factor model nor the training catalogue.
///
/// ```
/// use tabrivet::ranking::ratings::ColdItems;
///
/// // Two tags. First the global row, then the row for user 0.
/// let scores = ColdItems::from_parameters(2, vec![3., 0.5, -0.5, 4., 0., -1.])?;
/// assert_eq!(scores.predict(0, &[0, 1])?, 3.5);
/// assert_eq!(scores.predict(0, &[])?, 4.);
/// assert_eq!(scores.predict(u32::MAX, &[0])?, 3.5);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ColdItems {
    width: usize,
    table: Vec<f64>,
}

fn width(tags: usize) -> Result<usize> {
    ensure!((1..=u32::MAX as usize).contains(&tags), "invalid tag count");
    tags.checked_add(1).context("tag row too large")
}

fn check_tags(tags: &[u32], width: usize) -> Result<()> {
    ensure!(
        tags.last().is_none_or(|&id| (id as usize) < width - 1)
            && tags.windows(2).all(|p| p[0] < p[1]),
        "expected strictly increasing in-range tag IDs"
    );
    Ok(())
}

impl ColdItems {
    /// Restore `[base, offset_0, …]` rows: global first, then users in ID order.
    pub fn from_parameters(tags: usize, table: Vec<f64>) -> Result<Self> {
        let width = width(tags)?;
        let rows = table.len() / width;
        ensure!(
            rows >= 2
                && rows - 1 <= u32::MAX as usize
                && table.len().is_multiple_of(width)
                && table.iter().all(|v| v.is_finite()),
            "invalid cold-item table"
        );
        Ok(Self { width, table })
    }

    /// Tag count and flat table, in the order accepted by [`Self::from_parameters`].
    pub fn parameters(&self) -> (usize, &[f64]) {
        (self.width - 1, &self.table)
    }

    /// Add the average personal offset for the item's sorted, distinct tags.
    /// Empty lists return the base alone. The result is not clipped.
    pub fn predict(&self, user: u32, tags: &[u32]) -> Result<f64> {
        self.score(user, tags, false)
    }

    /// Use the same user's base but global tag offsets, ignoring personal tastes.
    pub fn predict_global(&self, user: u32, tags: &[u32]) -> Result<f64> {
        self.score(user, tags, true)
    }

    fn score(&self, user: u32, tags: &[u32], global: bool) -> Result<f64> {
        check_tags(tags, self.width)?;
        let id = user as usize;
        let start = if id < self.table.len() / self.width - 1 {
            (id + 1) * self.width
        } else {
            0
        };
        let base = self.table[start];
        if tags.is_empty() {
            return Ok(base);
        }
        let row = if global { 0 } else { start };
        let sum: f64 = tags.iter().map(|&t| self.table[row + 1 + t as usize]).sum();
        let score = base + sum / tags.len() as f64;
        ensure!(score.is_finite(), "cold-item prediction overflow");
        Ok(score)
    }
}

#[cfg(feature = "train")]
impl ColdItems {
    /// Bytes for the returned table and temporary counts, excluding the
    /// caller's model, ratings, tags and allocator overhead.
    pub fn fit_bytes(users: usize, tags: usize) -> Result<usize> {
        ensure!(
            (1..=u32::MAX as usize).contains(&users),
            "invalid user count"
        );
        let width = width(tags)?;
        users
            .checked_add(1)
            .and_then(|n| n.checked_mul(width))
            .and_then(|n| n.checked_mul(size_of::<f64>() + size_of::<u32>()))
            .filter(|&n| n <= isize::MAX as usize)
            .context("cold-item workspace overflow")
    }

    /// Use only the original fit ratings and their item tags. Each tag list
    /// must be sorted, distinct and indexed from zero. An observation counts
    /// once for each of its tags. For a user and tag, average the observed
    /// residuals from the user's base with `prior` copies of the global
    /// mean residual for that tag. A tag with no observations adds zero.
    pub fn fit(
        model: &super::Model,
        train: &[super::Rating],
        item_tags: &[&[u32]],
        tags: usize,
        prior: f64,
        max_bytes: usize,
    ) -> Result<Self> {
        let users = model.users.len() / model.width;
        let bytes = Self::fit_bytes(users, tags)?;
        ensure!(bytes <= max_bytes, "cold-item fit requires {bytes} bytes");
        ensure!(prior > 0. && prior.is_finite(), "invalid tag prior");
        ensure!(
            (1..=u32::MAX as usize).contains(&train.len())
                && item_tags.len() == model.items.len() / model.width,
            "invalid rating count or item tag map"
        );
        let width = width(tags)?;
        for row in item_tags {
            check_tags(row, width)?;
        }
        let size = (users + 1) * width;
        let mut table = Vec::new();
        table.try_reserve_exact(size)?;
        table.resize(size, 0.);
        let mut counts = Vec::new();
        counts.try_reserve_exact(size)?;
        counts.resize(size, 0_u32);
        table[0] = model.mean;
        for u in 0..users {
            table[(u + 1) * width] = model.predict(u as u32, u32::MAX)?;
        }
        for r in train {
            ensure!((r.user as usize) < users, "user ID out of range");
            let &item = item_tags
                .get(r.item as usize)
                .context("item ID out of range")?;
            let row = (r.user as usize + 1) * width;
            let residual = r.value - table[row];
            ensure!(residual.is_finite(), "invalid rating residual");
            for &tag in item {
                let column = 1 + tag as usize;
                for index in [column, row + column] {
                    table[index] += residual;
                    counts[index] += 1;
                }
            }
        }
        let (global, personal) = table.split_at_mut(width);
        for j in 1..width {
            global[j] /= f64::from(counts[j].max(1));
        }
        for (row, n) in personal
            .chunks_exact_mut(width)
            .zip(counts[width..].chunks_exact(width))
        {
            for j in 1..width {
                row[j] = if n[j] == 0 {
                    global[j]
                } else {
                    (row[j] + prior * global[j]) / (f64::from(n[j]) + prior)
                };
            }
        }
        Self::from_parameters(tags, table)
    }
}

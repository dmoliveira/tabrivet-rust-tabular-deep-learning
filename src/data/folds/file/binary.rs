use super::*;
use crate::data::folds::tie;
use std::{cmp::Reverse, collections::BinaryHeap};

/// Policy for the groups left after securing both classes in every fold.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BinaryBalance {
    /// Preserve the original seeded, lightest-fold assignment.
    #[default]
    Rows,
    /// Reassign equal-size groups to reduce variation in class support.
    Classes,
}

/// Binary label support, counting physical rows.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ClassCounts {
    pub negative: u64,
    pub positive: u64,
}

impl ClassCounts {
    fn add(&mut self, other: Self) {
        self.negative += other.negative;
        self.positive += other.positive;
    }

    /// ROC AUC needs at least one observation from each class.
    pub fn auc_defined(self) -> bool {
        self.negative > 0 && self.positive > 0
    }

    /// Physical rows on this side of the split.
    pub fn rows(self) -> u128 {
        u128::from(self.negative) + u128::from(self.positive)
    }

    /// Positive-negative pairs available for ROC AUC, including score ties.
    pub fn pairs(self) -> u128 {
        u128::from(self.negative) * u128::from(self.positive)
    }
}

/// Support on both sides of a group split.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct BinaryCoverage {
    pub validation: ClassCounts,
    pub train: ClassCounts,
}

/// Whole-group assignments and support in zero-based fold order.
#[derive(Debug, PartialEq, Eq)]
pub struct BinaryPlan<P> {
    pub plan: P,
    pub coverage: Vec<BinaryCoverage>,
}

impl<P> BinaryPlan<P> {
    /// Largest minus smallest holdout count, separately for each class.
    pub fn class_spread(&self) -> ClassCounts {
        let spread = |count: fn(ClassCounts) -> u64| {
            let values = self.coverage.iter().map(|side| count(side.validation));
            values.clone().max().unwrap_or(0) - values.min().unwrap_or(0)
        };
        ClassCounts {
            negative: spread(|c| c.negative),
            positive: spread(|c| c.positive),
        }
    }
}

// Each movable group has a slot of exactly its size. Coverage carriers never
// enter these buckets. Lay down positives largest first, at each step choosing
// the smallest (positive - negative) assuming all unfilled slots are negative.
// Keep a bucket only if it reduces the joint sum of squared class counts.
// This fits u128: even the square of the checked grand total fits.
fn refine<K>(
    order: &[(Reverse<u64>, u64, K, ClassCounts)],
    movable: &mut [usize],
    targets: &mut [Option<usize>],
    held: &mut [ClassCounts],
) {
    let cost = |c: ClassCounts| u128::from(c.negative).pow(2) + u128::from(c.positive).pow(2);
    for indices in movable.chunk_by_mut(|&a, &b| order[a].0 == order[b].0) {
        if indices.len() < 2 {
            continue;
        }
        let mut slots = BTreeMap::new();
        for &i in indices.iter() {
            let fold = targets[i].unwrap();
            let (left, proposed) = slots.entry(fold).or_insert((0usize, held[fold]));
            *left += 1;
            proposed.positive -= order[i].3.positive;
            proposed.negative += order[i].3.positive;
        }
        if slots.len() == 1 {
            continue;
        }
        indices.sort_unstable_by_key(|&i| (Reverse(order[i].3.positive), i));
        let priority =
            |fold, c: ClassCounts| Reverse((i128::from(c.positive) - i128::from(c.negative), fold));
        let mut queue: BinaryHeap<_> = slots
            .iter()
            .map(|(&fold, &(_, c))| priority(fold, c))
            .collect();
        let mut candidate = Vec::with_capacity(indices.len());
        for &i in indices.iter() {
            let Reverse((_, fold)) = queue.pop().unwrap();
            let (left, proposed) = slots.get_mut(&fold).unwrap();
            proposed.negative -= order[i].3.positive;
            proposed.positive += order[i].3.positive;
            *left -= 1;
            if *left > 0 {
                queue.push(priority(fold, *proposed));
            }
            candidate.push(fold);
        }
        let before: u128 = slots.keys().map(|&i| cost(held[i])).sum();
        let after: u128 = slots.values().map(|&(_, c)| cost(c)).sum();
        if after < before {
            for (fold, (_, counts)) in slots {
                held[fold] = counts;
            }
            for (&i, fold) in indices.iter().zip(candidate) {
                targets[i] = Some(fold);
            }
        }
    }
}

fn coverage(held: Vec<ClassCounts>) -> Vec<BinaryCoverage> {
    let mut total = ClassCounts::default();
    for &counts in &held {
        total.add(counts);
    }
    held.into_iter()
        .map(|validation| BinaryCoverage {
            validation,
            train: ClassCounts {
                negative: total.negative - validation.negative,
                positive: total.positive - validation.positive,
            },
        })
        .collect()
}

impl<K: Ord> GroupFolds<K> {
    /// Supply `(id, [negative, positive])` once per group. Guarantee both
    /// classes in every holdout and complement, then balance remaining rows.
    /// Exact size balance is not required. No model or row matrix is built.
    pub fn from_binary_counts(
        counts: impl IntoIterator<Item = (K, [u64; 2])>,
        folds: usize,
        seed: u64,
    ) -> Result<BinaryPlan<Self>> {
        Self::from_binary_counts_with(counts, folds, seed, BinaryBalance::Rows)
    }

    /// Choose a post-coverage balance policy. `Classes` keeps each fold's
    /// exact row and group totals. It is a heuristic; inspect the resulting
    /// [`BinaryPlan::class_spread`] even when coverage is feasible.
    pub fn from_binary_counts_with(
        counts: impl IntoIterator<Item = (K, [u64; 2])>,
        folds: usize,
        seed: u64,
        balance: BinaryBalance,
    ) -> Result<BinaryPlan<Self>> {
        ensure!(folds >= 2, "expected at least two folds");
        let mut groups = BTreeMap::new();
        let mut total = 0u64;
        let mut carriers = [0usize; 2];
        for (id, [negative, positive]) in counts {
            let rows = negative
                .checked_add(positive)
                .context("group row count overflow")?;
            ensure!(rows > 0, "group counts must be positive");
            total = total
                .checked_add(rows)
                .context("group row count overflow")?;
            carriers[0] += usize::from(negative > 0);
            carriers[1] += usize::from(positive > 0);
            ensure!(
                groups
                    .insert(id, ClassCounts { negative, positive })
                    .is_none(),
                "duplicate group ID"
            );
        }
        for (label, n) in ["negative", "positive"].into_iter().zip(carriers) {
            ensure!(
                n >= folds,
                "ROC AUC coverage impossible: only {n} {label}-bearing groups for {folds} folds"
            );
        }
        let mut order: Vec<_> = groups
            .into_iter()
            .enumerate()
            .map(|(i, (id, c))| (Reverse(c.negative + c.positive), tie(seed, i), id, c))
            .collect();
        order.sort_unstable_by_key(|x| (x.0, x.1));
        let Reverse(largest) = order[0].0;
        // A mixed group covers both labels. Each remaining uncovered fold
        // needs a distinct pure group of each kind. The carrier checks above
        // prove both lists are long enough, with no constraint on fold size.
        let mut mixed = 0;
        let mut targets = vec![None; order.len()];
        for (slot, (_, _, _, counts)) in targets.iter_mut().zip(&order) {
            if mixed < folds && counts.auc_defined() {
                *slot = Some(mixed);
                mixed += 1;
            }
        }
        let (mut neg, mut pos) = (mixed, folds);
        for (slot, (_, _, _, c)) in targets.iter_mut().zip(&order) {
            if c.positive == 0 && neg < folds {
                *slot = Some(neg);
                neg += 1;
            } else if c.negative == 0 && pos > mixed {
                pos -= 1;
                *slot = Some(pos);
            }
        }
        let mut sizes = vec![FoldSize::default(); folds];
        let mut held = vec![ClassCounts::default(); folds];
        for (slot, (Reverse(rows), _, _, counts)) in targets.iter().zip(&order) {
            if let Some(i) = *slot {
                sizes[i].rows += rows;
                held[i].add(*counts);
            }
        }
        let mut queue: BinaryHeap<_> = sizes
            .iter()
            .enumerate()
            .map(|(i, s)| Reverse((s.rows, i)))
            .collect();
        let mut movable = Vec::new();
        for (index, (slot, (Reverse(rows), _, _, counts))) in
            targets.iter_mut().zip(&order).enumerate()
        {
            if slot.is_none() {
                let mut lightest = queue.peek_mut().unwrap();
                let Reverse((load, i)) = *lightest;
                sizes[i].rows = load + rows;
                *lightest = Reverse((sizes[i].rows, i));
                held[i].add(*counts);
                *slot = Some(i);
                if balance == BinaryBalance::Classes {
                    movable.push(index);
                }
            }
        }
        refine(&order, &mut movable, &mut targets, &mut held);
        let mut groups = BTreeMap::new();
        for (slot, (Reverse(rows), _, id, _)) in targets.into_iter().zip(order) {
            let fold = slot.expect("all groups assigned");
            sizes[fold].groups += 1;
            groups.insert(id, Group { rows, fold });
        }
        Ok(BinaryPlan {
            plan: Self {
                groups,
                sizes,
                largest,
            },
            coverage: coverage(held),
        })
    }
}

fn label(s: &str) -> Result<usize> {
    match s {
        "0" => Ok(0),
        "1" => Ok(1),
        _ => anyhow::bail!("expected binary target 0 or 1"),
    }
}

impl CsvFolds {
    /// Plan from one scan of exact group IDs and binary `0`/`1` labels.
    pub fn from_binary_csv(
        path: &Path,
        group: &str,
        target: &str,
        folds: usize,
        seed: u64,
    ) -> Result<BinaryPlan<Self>> {
        Self::from_binary_csv_with(path, group, target, folds, seed, BinaryBalance::Rows)
    }

    /// One CSV scan, with the same policy and diagnostics as
    /// [`GroupFolds::from_binary_counts_with`].
    pub fn from_binary_csv_with(
        path: &Path,
        group: &str,
        target: &str,
        folds: usize,
        seed: u64,
        balance: BinaryBalance,
    ) -> Result<BinaryPlan<Self>> {
        ensure!((2..=1024).contains(&folds), "expected 2 to 1024 folds");
        let path = path.canonicalize()?;
        let (mut rows, cols) = Rows::columns(&path, group, &[target])?;
        let mut counts = BTreeMap::<String, [u64; 2]>::new();
        let mut id_bytes = 0;
        while let Some((id, fields)) = rows.next()? {
            let y = label(fields.field(cols[0]))?;
            if let Some(c) = counts.get_mut(id) {
                c[y] += 1;
            } else {
                id_bytes += id.len();
                ensure!(
                    counts.len() < MAX_GROUPS && id_bytes <= MAX_ID_BYTES,
                    "group index exceeds ID or byte limit"
                );
                let mut pair = [0; 2];
                pair[y] = 1;
                counts.insert(id.to_owned(), pair);
            }
        }
        let input = Dataset {
            rows: rows.count,
            groups: Some(counts.len() as u64),
            sha256: rows.decoder.into_sha256()?,
        };
        let BinaryPlan { plan, coverage } =
            GroupFolds::from_binary_counts_with(counts, folds, seed, balance)?;
        Ok(BinaryPlan {
            plan: Self {
                path,
                input,
                group: group.into(),
                seed,
                id_bytes,
                plan,
                config: None,
            },
            coverage,
        })
    }

    /// Audit a plan (including a size-only plan) before materializing any rows.
    pub fn binary_coverage(&self, target: &str) -> Result<Vec<BinaryCoverage>> {
        let (rows, cols) = Rows::columns(&self.path, &self.group, &[target])?;
        let mut held = vec![ClassCounts::default(); self.plan.sizes.len()];
        self.visit(
            rows,
            || Ok(()),
            |_, fold, fields| {
                if label(fields.field(cols[0]))? == 1 {
                    held[fold].positive += 1;
                } else {
                    held[fold].negative += 1;
                }
                Ok(())
            },
        )?;
        Ok(coverage(held))
    }
}

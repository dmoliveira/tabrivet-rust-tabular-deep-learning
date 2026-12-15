//! Stream candidates through the same model and stable heap as CSV scoring.
use super::{COLUMNS, Candidate, CsrMatrix, Scratch, Snapshot, columns, peers};
use crate::{Predictor, Row, Task, ranking::TopK};
use anyhow::{Context, Result, ensure};

/// One product in a shopper's best-first list. Scores can be zero or negative.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct ProductScore {
    /// Zero-based product column in the history.
    pub item: u32,
    /// RankNet score, comparable within this shopper.
    pub score: f32,
}

// The first two CSV columns identify the query and item, never inputs.
const FEATURES: usize = COLUMNS.len() - 2;

impl Candidate {
    fn values(&self) -> [Option<f32>; FEATURES] {
        [
            Some(self.buyers as f32),
            Some(self.recent_buyers as f32),
            Some(self.days),
            Some(self.distinct_items as f32),
            Some(self.similarity),
            Some(self.co_purchase),
            self.days_since.map(|days| days as f32),
        ]
    }
}

struct Pending {
    row: usize,
    item: u32,
    sources: u64,
}

// Compute each requested neighborhood once, in increasing order. Gather all
// features in the artifact's original order, including interleaved vote slots.
fn feature_order(features: &[String]) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut neighbors = features
        .iter()
        .filter_map(|name| name.strip_prefix("vote"))
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()
        .context("expected a shopper count after vote")?;
    neighbors.sort_unstable();
    peers::validate(&neighbors)?;
    let names = columns(false, &neighbors);
    let order = features
        .iter()
        .map(|name| {
            names[2..]
                .iter()
                .position(|column| column == name)
                .with_context(|| format!("unknown purchase feature {name}"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((neighbors, order))
}

impl Snapshot<'_> {
    /// Return up to `k` product IDs per shopper, best first. `Some(pool)`
    /// uses the nonzero locations of a shopper × product matrix, just like
    /// [`Self::shortlist_csv`]. Use `None` to rank the entire catalog.
    /// Ties favor smaller item IDs. Empty lists keep their shopper's place.
    ///
    /// The ranking model may use any ordered subset of `buyers`, `recent_buyers`,
    /// `days`, `distinct_items`, `similarity`, `co_purchase` and `days_since`.
    /// `days_since` is missing for products the shopper has never bought.
    /// It may also include up to eight `vote{k}` features, e.g. `vote200`.
    /// See [`Self::shopper_votes`]. Omitting these skips the buyer index.
    /// Omitting `co_purchase` skips the dense co-purchase table. Omitting
    /// `similarity` skips the text projection.
    ///
    /// ```no_run
    /// # use tabrivet::{baskets::Snapshot, matrix::CsrMatrix, Predictor};
    /// # fn example(past: &Snapshot<'_>, model: &Predictor, pool: &CsrMatrix,
    /// #            bought: &CsrMatrix) -> anyhow::Result<()> {
    /// let lists = past.rerank(model, Some(pool), 128, 10)?;
    /// let report = tabrivet::ranking::report_shortlists(bought, &lists, &[10])?;
    /// println!("Mean recall: {:.2}%", report.at_k[0].recall * 100.);
    /// # Ok(()) }
    /// ```
    pub fn rerank(
        &self,
        model: &Predictor,
        pool: Option<&CsrMatrix>,
        batch_size: usize,
        k: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let mut lists = Vec::new();
        self.rerank_each(model, pool, batch_size, k, |_, ranked| {
            lists.push(ranked.iter().map(|hit| hit.item).collect());
            Ok(())
        })?;
        Ok(lists)
    }

    /// Like [`Self::rerank`], but stream each original shopper ID and its
    /// best-first scores to `emit`, including empty lists. Holds one scoring
    /// batch and one top-k heap, even when a shopper spans multiple batches.
    /// A callback error stops the stream; previous calls are not rolled back.
    pub fn rerank_each(
        &self,
        model: &Predictor,
        pool: Option<&CsrMatrix>,
        batch_size: usize,
        k: usize,
        mut emit: impl FnMut(u64, &[ProductScore]) -> Result<()>,
    ) -> Result<()> {
        self.rerank_sources(model, pool.as_slice(), batch_size, k, |id, lists| {
            emit(id, &lists[0])
        })?;
        Ok(())
    }

    /// Rerank 1–64 candidate pools using the same model and snapshot.
    /// Compute features and a score just once for a product shared by
    /// several pools **for the same shopper**. Each pool keeps its own
    /// best `k`, including the same tie order as [`Self::rerank`].
    ///
    /// Results follow input pool order, then shopper order, then best
    /// product first. Retrieval scores select membership only. A shared
    /// scoring batch can differ in shape from separate calls; on backends
    /// with batch-dependent rounding, very close ranks may change.
    ///
    /// ```no_run
    /// # use tabrivet::{baskets::Snapshot, matrix::CsrMatrix, Predictor};
    /// # fn example(past: &Snapshot<'_>, model: &Predictor, main: &CsrMatrix,
    /// #            unseen: &CsrMatrix) -> anyhow::Result<()> {
    /// let [regular, new] = past.rerank_pools(model, [main, unseen], 128, 10)?;
    /// let shelves = tabrivet::ranking::interleave_lists(&regular, &new, 3, 10)?;
    /// for ids in shelves { println!("{ids:?}"); }
    /// # Ok(()) }
    /// ```
    pub fn rerank_pools<const N: usize>(
        &self,
        model: &Predictor,
        pools: [&CsrMatrix; N],
        batch_size: usize,
        k: usize,
    ) -> Result<[Vec<Vec<u32>>; N]> {
        let mut output = std::array::from_fn(|_| Vec::new());
        self.rerank_pools_each(model, &pools, batch_size, k, |_, lists| {
            for (rows, hits) in output.iter_mut().zip(lists) {
                rows.push(hits.iter().map(|hit| hit.item).collect());
            }
            Ok(())
        })?;
        Ok(output)
    }

    /// Stream [`Self::rerank_pools`] in shopper order. For each shopper,
    /// `emit` receives the original ID and one scored list per input pool,
    /// including empty lists. Return the number of shopper–product pairs
    /// scored. A callback error stops the stream.
    ///
    /// Keeps one scoring batch, one top-k heap and output buffer per pool,
    /// and one shopper's union with a 64-bit membership mask per catalog
    /// product. No shopper × catalog score matrix is needed.
    pub fn rerank_pools_each(
        &self,
        model: &Predictor,
        pools: &[&CsrMatrix],
        batch_size: usize,
        k: usize,
        emit: impl FnMut(u64, &[Vec<ProductScore>]) -> Result<()>,
    ) -> Result<u64> {
        ensure!(
            (1..=64).contains(&pools.len()),
            "expected 1..64 candidate pools"
        );
        self.rerank_sources(model, pools, batch_size, k, emit)
    }

    // Only rerank_each(None) passes an empty slice: one full-catalog ranking.
    fn rerank_sources(
        &self,
        model: &Predictor,
        pools: &[&CsrMatrix],
        batch_size: usize,
        k: usize,
        mut emit: impl FnMut(u64, &[Vec<ProductScore>]) -> Result<()>,
    ) -> Result<u64> {
        let profile = model.profile();
        let schema = &profile.schema;
        ensure!(
            schema.task == Task::Ranking && schema.categorical.is_empty(),
            "expected a ranking model with numeric purchase features"
        );
        profile.validate_batch(batch_size)?;
        for pool in pools {
            self.check_shape(pool)?;
        }
        let (neighbors, columns) = feature_order(&schema.features)?;
        let count = pools.len().max(1);
        let mut heaps = (0..count)
            .map(|_| TopK::new(k))
            .collect::<Result<Vec<_>>>()?;
        let mut next = 0;
        let mut ranked = vec![Vec::new(); count];
        // No markers are sent to the network for empty lists. Reconstruct
        // them from gaps between the row numbers of successive candidates.
        let mut finish_before = |end: usize, heaps: &mut [TopK<u32>]| -> Result<()> {
            while next < end {
                for (top, list) in heaps.iter_mut().zip(&mut ranked) {
                    top.with_sorted(|hits| {
                        list.clear();
                        list.extend(hits.iter().map(|entry| ProductScore {
                            item: entry.value,
                            score: entry.score as f32,
                        }));
                    });
                }
                emit(self.shoppers[next], &ranked)?;
                next += 1;
            }
            Ok(())
        };
        let mut batch = Vec::with_capacity(batch_size);
        let mut values = Vec::with_capacity(batch_size * columns.len());
        let mut scored = 0;
        let mut score = |batch: &mut Vec<Pending>, values: &mut Vec<Option<f32>>| -> Result<()> {
            let rows = values.chunks_exact(columns.len()).map(|v| Row::new(v, &[]));
            let logits = model.score_rows(rows)?;
            values.clear();
            scored += logits.len() as u64;
            for (candidate, logit) in batch.drain(..).zip(logits) {
                finish_before(candidate.row, &mut heaps)?;
                let mut mask = candidate.sources;
                while mask != 0 {
                    let index = mask.trailing_zeros() as usize;
                    heaps[index].add(f64::from(logit), candidate.item)?;
                    mask &= mask - 1;
                }
            }
            Ok(())
        };
        let mut scratch = Scratch {
            neighbors: &neighbors,
            skip_similarity: !schema.features.iter().any(|name| name == "similarity"),
            skip_co_purchase: !schema.features.iter().any(|name| name == "co_purchase"),
            ..Scratch::default()
        };
        let mut membership = if count > 1 {
            vec![0u64; self.items.shape().0]
        } else {
            vec![]
        };
        let mut union = Vec::new();
        for row in 0..self.shoppers.len() {
            let selected = match pools {
                [] => None,
                [pool] => Some(pool.row(row)?),
                _ => {
                    for (i, pool) in pools.iter().enumerate() {
                        for &entry in pool.row(row)? {
                            let sources = &mut membership[entry.0 as usize];
                            if *sources == 0 {
                                union.push(entry);
                            }
                            *sources |= 1 << i;
                        }
                    }
                    // visit() advances through sorted history; equal model
                    // scores also rely on ascending item order in every heap.
                    union.sort_unstable_by_key(|e| e.0);
                    Some(union.as_slice())
                }
            };
            self.visit(row, selected, &mut scratch, |candidate, votes| {
                let source = candidate.values();
                values.extend(columns.iter().map(|&col| {
                    if col < FEATURES {
                        source[col]
                    } else {
                        Some(votes[col - FEATURES])
                    }
                }));
                batch.push(Pending {
                    row,
                    item: candidate.item as u32,
                    // A scoring batch can outlive the current shopper.
                    sources: if count == 1 {
                        1
                    } else {
                        std::mem::take(&mut membership[candidate.item])
                    },
                });
                if batch.len() == batch_size {
                    score(&mut batch, &mut values)?;
                }
                Ok(())
            })?;
            union.clear();
        }
        if !batch.is_empty() {
            score(&mut batch, &mut values)?;
        }
        finish_before(self.shoppers.len(), &mut heaps)?;
        Ok(scored)
    }
}

#[cfg(all(test, feature = "train"))]
mod tests {
    use super::*;
    use crate::{
        Config, Schema,
        baskets::{PurchaseLog, Split},
        fit,
        matrix::DenseMatrix,
    };

    #[test]
    fn vote_names_are_canonical_and_bounded() -> Result<()> {
        for name in [
            "vote", "vote-1", "vote+2", "vote0", "vote01", "vote4097", "scores",
        ] {
            assert!(feature_order(&[name.into()]).is_err(), "{name}");
        }
        let features: Vec<_> = (1..=9).map(|k| format!("vote{k}")).collect();
        assert!(feature_order(&features).is_err());
        Ok(())
    }

    #[test]
    fn streaming_matches_csv_with_reordered_inputs_ties_and_empty_shoppers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        // The last two products have identical vectors and no purchase history.
        let items = DenseMatrix::from_flat(2, vec![1., 0., 0., 1., 2., 1., 1., 2., 1., 2.])?;
        let log = PurchaseLog::new(
            items,
            [
                (1, 3, 0),
                (1, 9, 1),
                (1, 24, 2),
                (2, 9, 0),
                (2, 24, 2),
                (3, 83, 1),
                (4, 96, 0),
                (5, 9, 1),
                (6, 24, 0),
                (7, 83, 2),
                (10, 9, 2),
                (11, 83, 0),
            ],
        )?;
        let mut schema = Schema::new(
            Task::Ranking,
            "bought",
            COLUMNS[2..].iter().rev().map(|&s| s.to_owned()).collect(),
        );
        schema.group = Some("query".into());
        let mut config = Config::new(schema, root.join("train.csv"), root.join("valid.csv"));
        config.training.epochs = 1;
        let ks = [1, 2, 4];
        log.write_csv_with_votes(
            &config.data.train,
            std::slice::from_ref(&(5..10)),
            Split::Train,
            &[10],
            &ks,
        )?;
        log.write_csv_with_votes(
            &config.data.validation,
            std::slice::from_ref(&(10..15)),
            Split::Evaluate,
            &[10],
            &ks,
        )?;
        let model = fit(&config, root.join("model"))?;
        let past = log.before(10)?;
        // A model without similarity or co_purchase should score the same
        // rows as CSV without ever building the square table.
        config.schema.features = vec!["days_since".into(), "buyers".into(), "days".into()];
        let reduced = fit(&config, root.join("reduced"))?;
        let fresh = log.before(10)?;
        config.schema.features = ["vote4", "days_since", "vote1", "buyers"]
            .map(String::from)
            .to_vec();
        let voter = fit(&config, root.join("voter"))?;
        let indexed = log.before(10)?;
        let variants = [
            ("all", &model, &past),
            ("reduced", &reduced, &fresh),
            ("votes", &voter, &indexed),
        ];
        let mask = CsrMatrix::from_triplets(
            5,
            5,
            [(1, 3, -1.), (1, 4, 9.), (3, 0, 9.), (3, 1, 1.), (3, 2, 1.)],
        )?;
        for (name, pool) in [("all", None), ("sparse", Some(&mask))] {
            let file = root.join(format!("{name}.csv"));
            past.candidates_csv_with_votes(&file, pool, &ks)?;
            for (batch, k) in [(1, 1), (2, 3), (3, 2), (64, 8)] {
                for (variant, scorer, view) in variants {
                    let output = root.join(format!("{variant}-{name}-{batch}.csv"));
                    scorer.recommend_csv(&file, &output, batch, "query", "item", k)?;
                    let mut expected = vec![Vec::new(); 5];
                    for record in csv::Reader::from_path(output)?.deserialize() {
                        let (key, rank, item, score): (String, usize, u32, f64) = record?;
                        let id = key.split_once('-').unwrap().1.parse()?;
                        let index = past.shoppers().binary_search(&id).unwrap();
                        assert_eq!(rank, expected[index].len() + 1);
                        expected[index].push(ProductScore {
                            item,
                            score: score as f32,
                        });
                    }
                    let mut actual = Vec::new();
                    view.rerank_each(scorer, pool, batch, k, |id, hits| {
                        assert_eq!(past.shoppers()[actual.len()], id);
                        actual.push(hits.to_vec());
                        Ok(())
                    })?;
                    assert_eq!(actual, expected);
                    if pool.is_some() && k == 1 {
                        assert_eq!(actual[1][0].item, 3); // prior scores do not break ties
                    }
                }
            }
        }
        assert!(fresh.related.get().is_none());
        let empty = CsrMatrix::from_triplets(5, 5, [])?;
        let other = CsrMatrix::from_triplets(
            5,
            5,
            [(0, 1, 2.), (1, 4, -1.), (1, 2, 2.), (3, 0, 1.), (4, 3, 1.)],
        )?;
        // Score the hand-built union in the same row order and batch shapes.
        // With LibTorch even identical products can round differently when
        // one lands in a partial GEMM tile after adding the other pool.
        let union = CsrMatrix::from_triplets(
            5,
            5,
            [
                (0, 1),
                (1, 2),
                (1, 3),
                (1, 4),
                (3, 0),
                (3, 1),
                (3, 2),
                (4, 3),
            ]
            .map(|(r, c)| (r, c, 1.)),
        )?;
        // Rows 1 and 3 overlap; row 2 is empty everywhere. The same item
        // can change sources while earlier rows are still in the batch.
        for (_, scorer, view) in variants {
            for (batch, k) in [(1, 1), (3, 2), (8, 10), (64, 8)] {
                let pools = [&mask, &other, &empty, &mask];
                let mut all = Vec::new();
                view.rerank_each(scorer, Some(&union), batch, 5, |_, hits| {
                    all.push(hits.to_vec());
                    Ok(())
                })?;
                let ids = view.rerank_pools(scorer, pools, batch, k)?;
                if !cfg!(feature = "torch") || batch == 1 {
                    for (pool, actual) in pools.iter().zip(&ids) {
                        assert_eq!(*actual, view.rerank(scorer, Some(pool), batch, k)?);
                    }
                }
                let mut row = 0;
                let count = view.rerank_pools_each(scorer, &pools, batch, k, |id, lists| {
                    assert_eq!(view.shoppers()[row], id);
                    assert_eq!(lists[0], lists[3]);
                    assert!(lists[2].is_empty());
                    for ((hits, pool), items) in lists.iter().zip(pools).zip(&ids) {
                        let members = pool.row(row)?;
                        let expected = all[row]
                            .iter()
                            .filter(|hit| members.iter().any(|&(item, _)| item == hit.item))
                            .take(k);
                        assert!(hits.iter().eq(expected));
                        assert!(hits.iter().map(|h| h.item).eq(items[row].iter().copied()));
                    }
                    row += 1;
                    Ok(())
                })?;
                assert_eq!((count, row), (8, 5));
            }
        }
        assert!(fresh.related.get().is_none());
        assert!(fresh.postings.get().is_none());
        assert!(indexed.related.get().is_none());
        assert!(indexed.postings.get().is_some());
        let mut many = [&empty; 64];
        many[63] = &mask;
        many[0] = &mask;
        let count = past.rerank_pools_each(&model, &many, 3, 2, |_, rows| {
            assert_eq!(rows[0], rows[63]);
            assert!(rows[1..63].iter().all(Vec::is_empty));
            Ok(())
        })?;
        assert_eq!(count, 5);
        for pools in [&[][..], &[&mask; 65][..]] {
            assert!(
                past.rerank_pools_each(&model, pools, 1, 1, |_, _| Ok(()))
                    .is_err()
            );
        }
        assert_eq!(
            fresh.rerank(&model, Some(&empty), 3, 2)?,
            vec![Vec::<u32>::new(); 5]
        );
        assert!(fresh.related.get().is_none());
        fresh.rerank(&model, Some(&mask), 3, 2)?;
        assert!(fresh.related.get().is_some());
        let wrong = CsrMatrix::from_triplets(4, 5, [])?;
        assert!(past.rerank_pools(&model, [&mask, &wrong], 4, 2).is_err());
        assert!(past.rerank(&model, Some(&wrong), 4, 2).is_err());
        assert!(past.rerank(&model, None, 0, 2).is_err());
        assert!(past.rerank(&model, None, 4, 0).is_err());
        let mut emitted = 0;
        let err = past
            .rerank_each(&model, Some(&mask), 2, 1, |_, _| {
                emitted += 1;
                ensure!(emitted < 2, "sink stopped");
                Ok(())
            })
            .unwrap_err();
        assert_eq!(err.to_string(), "sink stopped");
        assert_eq!(emitted, 2);

        Ok(())
    }
}

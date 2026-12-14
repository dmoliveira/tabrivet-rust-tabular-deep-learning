//! Stream candidates through the same model and stable heap as CSV scoring.
use super::{COLUMNS, Candidate, CsrMatrix, Scratch, Snapshot};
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
    values: [Option<f32>; FEATURES],
}

impl Snapshot<'_> {
    /// Return up to `k` product IDs per shopper, best first. `Some(pool)`
    /// uses the nonzero locations of a shopper × product matrix, just like
    /// [`Self::shortlist_csv`]. Use `None` to rank the entire catalog.
    /// Ties favor smaller item IDs. Empty lists keep their shopper's place.
    ///
    /// The ranking model may use any ordered subset of `buyers`, `recent_buyers`,
    /// `days`, `distinct_items`, `similarity`, `co_purchase` and `days_since`.
    /// The last feature is missing for products the shopper has never bought.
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
        let profile = model.profile();
        let schema = &profile.schema;
        ensure!(
            schema.task == Task::Ranking && schema.categorical.is_empty(),
            "expected a ranking model with numeric purchase features"
        );
        profile.validate_batch(batch_size)?;
        if let Some(pool) = pool {
            self.check_shape(pool)?;
        }
        let columns = schema
            .features
            .iter()
            .map(|name| {
                COLUMNS[2..]
                    .iter()
                    .position(|&column| column == name)
                    .with_context(|| format!("unknown purchase feature {name}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut top = TopK::new(k)?;
        let mut next = 0;
        let mut ranked = Vec::new();
        // No markers are sent to the network for empty lists. Reconstruct
        // them from gaps between the row numbers of successive candidates.
        let mut finish_before = |end: usize, top: &mut TopK<u32>| -> Result<()> {
            while next < end {
                top.with_sorted(|hits| {
                    ranked.clear();
                    ranked.extend(hits.iter().map(|entry| ProductScore {
                        item: entry.value,
                        score: entry.score as f32,
                    }));
                });
                emit(self.shoppers[next], &ranked)?;
                next += 1;
            }
            Ok(())
        };
        let mut batch = Vec::with_capacity(batch_size);
        let mut score = |batch: &mut Vec<Pending>| -> Result<()> {
            let rows = batch
                .iter()
                .map(|p| Row::new(&p.values[..columns.len()], &[]));
            let logits = model.score_rows(rows)?;
            for (candidate, logit) in batch.drain(..).zip(logits) {
                finish_before(candidate.row, &mut top)?;
                top.add(f64::from(logit), candidate.item)?;
            }
            Ok(())
        };
        let mut scratch = Scratch {
            skip_similarity: !schema.features.iter().any(|name| name == "similarity"),
            skip_co_purchase: !schema.features.iter().any(|name| name == "co_purchase"),
            ..Scratch::default()
        };
        for row in 0..self.shoppers.len() {
            let selected = pool.map(|m| m.row(row)).transpose()?;
            self.visit(row, selected, &mut scratch, |candidate| {
                let source = candidate.values();
                let mut values = [None; FEATURES];
                for (dst, &col) in values.iter_mut().zip(&columns) {
                    *dst = source[col];
                }
                batch.push(Pending {
                    row,
                    item: candidate.item as u32,
                    values,
                });
                if batch.len() == batch_size {
                    score(&mut batch)?;
                }
                Ok(())
            })?;
        }
        if !batch.is_empty() {
            score(&mut batch)?;
        }
        finish_before(self.shoppers.len(), &mut top)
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
        log.write_csv(
            &config.data.train,
            std::slice::from_ref(&(5..10)),
            Split::Train,
        )?;
        log.write_csv(
            &config.data.validation,
            std::slice::from_ref(&(10..15)),
            Split::Evaluate,
        )?;
        let model = fit(&config, root.join("model"))?;
        let past = log.before(10)?;
        // A model without similarity or co_purchase should score the same
        // rows as CSV without ever building the square table.
        config.schema.features = vec!["days_since".into(), "buyers".into(), "days".into()];
        let reduced = fit(&config, root.join("reduced"))?;
        let fresh = log.before(10)?;
        let mask = CsrMatrix::from_triplets(
            5,
            5,
            [(1, 3, -1.), (1, 4, 9.), (3, 0, 9.), (3, 1, 1.), (3, 2, 1.)],
        )?;
        for (name, pool) in [("all", None), ("sparse", Some(&mask))] {
            let file = root.join(format!("{name}.csv"));
            match pool {
                Some(m) => past.shortlist_csv(&file, m)?,
                None => past.candidates_csv(&file)?,
            }
            for (batch, k) in [(1, 1), (2, 3), (3, 2), (64, 8)] {
                for (variant, scorer, view) in
                    [("all", &model, &past), ("reduced", &reduced, &fresh)]
                {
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
        assert_eq!(
            fresh.rerank(&model, Some(&empty), 3, 2)?,
            vec![Vec::<u32>::new(); 5]
        );
        assert!(fresh.related.get().is_none());
        fresh.rerank(&model, Some(&mask), 3, 2)?;
        assert!(fresh.related.get().is_some());
        let wrong = CsrMatrix::from_triplets(4, 5, [])?;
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

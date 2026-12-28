pub(super) mod monitor;
pub(super) mod recovery;
use super::{bundle::Checkpoint, *};
use crate::{
    config::StoppingPreview,
    data::{Cursor, Inputs, Moments, Scale, Shuffle, categories, order::permute, piecewise},
    model::{AdamW, Tensor, Trainer, TrainingStep, initialize_outputs},
    train::Status,
};
use monitor::Monitor;

/// Metrics are from the selected checkpoint. Selection defaults to the primary target.
/// `steps` counts optimizer updates, excluding zero-mass batches.
#[derive(Debug, Serialize)]
pub struct Report<M = SelectionMetric> {
    pub primary: String,
    pub selection_metric: M,
    #[serde(flatten)]
    pub stopping: StoppingPreview,
    pub steps: u64,
    pub skipped_batches: u64,
    pub inputs: Inputs,
    pub validation: Vec<Scores>,
    /// Wall time from feature fitting through export of the selected model.
    pub elapsed_seconds: f64,
    /// High-water mark of this process, including preflight.
    #[serde(flatten)]
    pub memory: crate::ProcessMemory,
}

// Preflight both splits. Features see every physical training row, including
// rows with zero objective weight, just as in the scalar trainer.
fn inspect(
    recipe: &Recipe,
    primary: usize,
    decoded: Option<&DecodedRmse>,
) -> Result<(Profile, Inputs)> {
    let schema = &recipe.schema;
    let settings = &recipe.training;
    let heads = &recipe.targets;
    if let Some(spec) = decoded {
        spec.validate(
            schema,
            heads,
            settings.weight_column.as_deref(),
            settings.selection_metric,
        )?;
    }
    let mut stats = vec![Moments::default(); schema.features.len()];
    let mut counts = categories::Counts::new(schema);
    let mut knots =
        (!schema.piecewise_bins.is_empty()).then(|| piecewise::fit::Fitter::new(schema));
    let mut support = vec![[false; 2]; heads.len()];
    let mut values = Vec::with_capacity(heads.len());
    let (mut rows, labels) = Labels::open(
        &recipe.data.train,
        schema,
        heads,
        settings.weight_column.as_deref(),
        None,
    )?;
    while let Some(row) = rows.next()? {
        values.clear();
        labels.append(&row, &mut values)?;
        if row.weight.unwrap_or(1.) > 0. {
            for (seen, label) in support.iter_mut().zip(&values) {
                if let Some(y) = label {
                    seen[usize::from(*y)] = true;
                }
            }
        }
        for (moment, &x) in stats.iter_mut().zip(row.values) {
            moment.add(x);
        }
        if let Some(knots) = &mut knots {
            knots.push(row.values)?;
        }
        counts.observe(row.categories())?;
    }
    for (head, seen) in heads.iter().zip(support) {
        ensure!(
            head.weight == 0. || seen == [true; 2],
            "target {} requires both training classes on observed rows with positive weight",
            head.name
        );
    }
    let train = rows.dataset()?;
    let profile = Profile {
        schema: schema.clone(),
        model: recipe.model,
        columns: stats
            .into_iter()
            .zip(&schema.features)
            .map(|(s, n)| s.finish(n))
            .collect::<Result<_>>()?,
        vocabularies: counts.finish(schema.min_frequency.unwrap_or(1)),
        piecewise_edges: match knots {
            Some(knots) => knots.finish(|_| Ok(()))?.0,
            None => vec![],
        },
        target: Scale { mean: 0., std: 1. },
    };
    validate_profile(&profile, heads.len())?;
    profile.validate_training(settings)?;
    validate_batch(
        &profile,
        heads.len(),
        settings.batch_size,
        decoded.is_some(),
    )?;
    let cells = settings.batch_size * heads.len() * size_of::<Option<bool>>();
    ensure!(
        settings.batch_bytes(profile.inputs()) + cells <= config::MAX_BATCH_BYTES,
        "multi-binary training batch exceeds 64 MiB, reduce batch_size"
    );
    ensure!(
        profile.inputs() <= usize::from(u16::MAX),
        "too many packed columns"
    );
    let (mut rows, labels) = Labels::open(&recipe.data.validation, schema, heads, None, decoded)?;
    let mut seen = [false; 2];
    let mut has_reference = false;
    while let Some(row) = rows.next()? {
        values.clear();
        labels.append(&row, &mut values)?;
        has_reference |= labels.reference(&row)?.is_some();
        if let Some(y) = values[primary] {
            seen[usize::from(y)] = true;
        }
    }
    ensure!(
        decoded.is_none() || has_reference,
        "no observed decoded RMSE validation references"
    );
    ensure!(
        decoded.is_some() || seen != [false; 2],
        "no observed validation labels for primary target {}",
        schema.target
    );
    ensure!(
        settings.selection_metric != SelectionMetric::RocAuc || seen == [true; 2],
        "ROC AUC is undefined with one validation class for primary target {}",
        schema.target
    );
    let validation = rows.dataset()?;
    ensure!(
        train.sha256 != validation.sha256,
        "training and validation have identical contents"
    );
    Ok((profile, Inputs { train, validation }))
}

struct Run<'a> {
    recipe: &'a Recipe,
    profile: &'a Profile,
    net: Trainer,
    optimizer: AdamW,
    steps: u64,
    skipped: u64,
    cursor: Cursor,
    stopping: StoppingPreview,
    decoded: Option<&'a DecodedRmse>,
    last: Option<DecodedScore>,
    best: Option<(Vec<Tensor>, Vec<Scores>)>,
}

impl<'a> Run<'a> {
    fn new(
        recipe: &'a Recipe,
        profile: &'a Profile,
        decoded: Option<&'a DecodedRmse>,
    ) -> Result<Self> {
        let settings = &recipe.training;
        let weights = initialize_outputs(profile, settings.seed, recipe.targets.len())
            .map(|(_, w)| w)
            .collect();
        let net = Trainer::load(weights, settings.threads)?;
        Ok(Self {
            recipe,
            profile,
            optimizer: AdamW::new(&net)?,
            net,
            steps: 0,
            skipped: 0,
            cursor: Cursor::default(),
            stopping: StoppingPreview::EMPTY,
            decoded,
            last: None,
            best: None,
        })
    }

    fn update(&mut self, batch: &Batch, labels: &[Option<bool>]) -> Result<bool> {
        let recipe = self.recipe;
        let settings = &recipe.training;
        // Use the scalar reduction (including its rounding order) whenever
        // the batch is exactly an ordinary fully observed binary batch.
        let step = if recipe.targets.len() == 1 && labels.iter().all(Option::is_some) {
            TrainingStep::for_batch(settings, self.steps, None, batch)?
        } else {
            Cells::new(labels, &batch.weights, &recipe.targets)
                .map(|cells| TrainingStep::masked(settings, self.steps, cells))
        };
        if let Some(step) = step {
            self.net.backward(self.profile, batch, step)?;
            self.steps += 1;
            self.optimizer.step(&mut self.net, settings, self.steps)?;
            Ok(true)
        } else {
            self.skipped += 1;
            Ok(false)
        }
    }

    fn status(&self) -> Option<Status> {
        if self.stopping.early_stopped {
            Some(Status::EarlyStopped)
        } else if self.stopping.completed_epochs == self.recipe.training.epochs {
            Some(Status::Completed)
        } else {
            None
        }
    }

    // Visit every physical boundary exactly once, after validation on the
    // last batch. The boolean distinguishes optimizer steps from skipped batches.
    fn drive(
        &mut self,
        inputs: &Inputs,
        primary: usize,
        mut visit: impl FnMut(&Self, bool) -> Result<bool>,
    ) -> Result<Status> {
        let settings = &self.recipe.training;
        let mut shuffle = Shuffle::new(self.profile, settings, inputs.train.rows);
        loop {
            if let Some(status) = self.status() {
                return Ok(status);
            }
            let Some(updated) = self.epoch(&mut shuffle, &inputs.train, &mut visit)? else {
                return Ok(Status::Paused);
            };
            let (scores, data) = score(
                &self.net.scorer(),
                self.profile,
                &self.recipe.targets,
                &self.recipe.data.validation,
                settings.batch_size,
                self.decoded,
            )?;
            ensure!(
                data == inputs.validation,
                "validation CSV changed during fitting"
            );
            self.last = scores.decoded;
            if scores.observe(&mut self.stopping, settings, primary)? {
                self.best = Some((self.net.snapshot()?, scores.heads));
            }
            self.cursor = Cursor::default();
            if visit(self, updated)? {
                return Ok(self.status().unwrap_or(Status::Paused));
            }
        }
    }

    fn epoch(
        &mut self,
        shuffle: &mut Shuffle,
        expected: &Dataset,
        visit: &mut impl FnMut(&Self, bool) -> Result<bool>,
    ) -> Result<Option<bool>> {
        let recipe = self.recipe;
        let settings = &recipe.training;
        let n = recipe.targets.len();
        let (mut rows, labels) = Labels::open(
            &recipe.data.train,
            &recipe.schema,
            &recipe.targets,
            settings.weight_column.as_deref(),
            None,
        )?;
        let size = settings.batch_size * settings.shuffle_batches;
        let mut outcomes = Vec::with_capacity(size.min(expected.rows as usize) * n);
        let mut selected = Vec::with_capacity(settings.batch_size * n);
        // Keep hashing the whole file, including committed blocks. Rebuild
        // only the current shuffle block and skip its consumed prefix.
        while rows.count < self.cursor.block_start {
            ensure!(rows.next()?.is_some(), "missing checkpoint block");
        }
        ensure!(
            self.cursor.offset == 0 || self.cursor.offset == rows.position(),
            "checkpoint offset differs from training CSV"
        );
        let mut updated = false;
        loop {
            let start = rows.count;
            self.cursor.offset = rows.position();
            let block = &mut shuffle.block;
            block.clear();
            outcomes.clear();
            for _ in 0..size {
                let Some(row) = rows.next()? else { break };
                labels.append(&row, &mut outcomes)?;
                // Only the single-output fast path reads the scalar label.
                let scalar = match outcomes.last() {
                    Some(Some(y)) if n == 1 => f32::from(*y),
                    _ => f32::NAN,
                };
                block.push(
                    self.profile,
                    row.values,
                    row.categories().map(Some),
                    scalar,
                    row.weight,
                );
            }
            let count = rows.count - start;
            if count == 0 {
                break;
            }
            shuffle.order.clear();
            shuffle.order.extend(0..count as u32);
            ensure!(
                rows.count <= expected.rows && self.cursor.consumed < count as usize,
                "training CSV changed during fitting"
            );
            permute(
                &mut shuffle.order,
                settings.seed,
                self.stopping.completed_epochs,
                start,
            );
            for indices in shuffle.order[self.cursor.consumed..].chunks(settings.batch_size) {
                block.gather(self.profile, indices.iter().copied(), &mut shuffle.batch)?;
                selected.clear();
                for &i in indices {
                    let j = i as usize * n;
                    selected.extend_from_slice(&outcomes[j..j + n]);
                }
                updated = self.update(&shuffle.batch, &selected)?;
                self.cursor = self
                    .cursor
                    .advance(settings.batch_size, count as usize, rows.position())
                    .1;
                if self.cursor.rows() < expected.rows && visit(self, updated)? {
                    return Ok(None);
                }
            }
        }
        ensure!(
            &rows.dataset()? == expected,
            "training CSV changed during fitting"
        );
        Ok(Some(updated))
    }
}

fn selection(scores: &[Scores], primary: usize, metric: SelectionMetric) -> Result<f64> {
    let head = &scores[primary];
    Ok(match metric {
        SelectionMetric::TaskDefault => head
            .metrics
            .as_ref()
            .context("missing primary validation labels")?
            .score(),
        SelectionMetric::RocAuc => {
            1. - head
                .roc_auc
                .context("undefined primary validation ROC AUC")?
        }
    })
}

#[cfg(test)]
#[test]
fn improving_auxiliary_scores_cannot_override_primary() -> Result<()> {
    let head = |name: &str, log_loss, roc_auc| Scores {
        name: name.to_owned(),
        observed: 8,
        positive: 4,
        metrics: Some(Metrics::Classification {
            rows: 8,
            log_loss,
            accuracy: 0.5,
            macro_f1: 0.5,
        }),
        roc_auc: Some(roc_auc),
    };
    let curve = [
        [head("aux", 1.5, 0.25), head("main", 0.3, 0.75)],
        [head("aux", 0.1, 1.), head("main", 0.4, 0.5)],
    ];
    let settings = config::Training {
        epochs: 2,
        patience: 1,
        ..Default::default()
    };
    for metric in [SelectionMetric::TaskDefault, SelectionMetric::RocAuc] {
        let preview = |i| -> Result<_> {
            let losses = curve
                .iter()
                .map(|scores| selection(scores, i, metric))
                .collect::<Result<Vec<_>>>()?;
            settings.preview_stopping(losses)
        };
        assert_eq!(preview(0)?.best_epoch, 2);
        assert_eq!(preview(1)?.best_epoch, 1);
        assert!(preview(1)?.early_stopped);
    }
    Ok(())
}

/// Fit the shared network and atomically publish its best inference checkpoint
/// to a new file. Both CSVs must stay immutable for the duration of the fit.
pub fn train(recipe: &Recipe, output: &Path) -> Result<Report> {
    train_with(recipe, output, &recipe.training.selection_metric)
}

fn train_with<M: Monitor>(
    recipe: &Recipe,
    output: &Path,
    monitor: &M,
) -> Result<Report<M::Summary>> {
    let primary = recipe.primary()?;
    ensure!(
        !output.try_exists()?,
        "{} exists, choose a new output",
        output.display()
    );
    let start = std::time::Instant::now();
    let (profile, inputs) = inspect(recipe, primary, monitor.spec())?;
    let settings = &recipe.training;
    let mut run = Run::new(recipe, &profile, monitor.spec())?;
    run.drive(&inputs, primary, |_, _| Ok(false))?;
    let stopping = run.stopping;
    let selection_metric = monitor.summary(run.last, stopping);
    let (weights, validation) = run.best.take().context("no valid checkpoint")?;
    let (steps, skipped_batches) = (run.steps, run.skipped);
    drop(run);
    Checkpoint {
        version: 1,
        profile,
        targets: recipe.targets.clone(),
        epoch: stopping.best_epoch,
        selection: settings.selection_metric,
        decoded_rmse: monitor.spec().cloned(),
    }
    .save(output, &weights)?;
    Ok(Report {
        primary: recipe.schema.target.clone(),
        selection_metric,
        stopping,
        steps,
        skipped_batches,
        inputs,
        validation,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        memory: crate::ProcessMemory::capture(),
    })
}

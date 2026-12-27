//! A partitioner supplies exact identities. The same fit, selection and
//! scoring path handles both kinds of fold without retaining the predictor.
use super::{FoldResult, WeightedFolds, check_interrupt};
use crate::{
    Backend, Config, Metrics, Predictor,
    data::{Dataset, Scale},
    metrics::folds::{Scores, Weights, equal_fold},
    train,
};
use anyhow::{Context, Result, ensure};
use std::{path::Path, sync::atomic::AtomicBool};

pub(super) struct Partition<'a> {
    pub fold: usize,
    pub train: Dataset,
    pub selection: &'a Dataset,
    pub outer: Dataset,
    pub outer_file: &'static str,
}

pub(super) struct Evaluation<'a> {
    scores: Scores,
    weights: Option<Weights<'a>>,
    interrupt: Option<&'a AtomicBool>,
}

impl<'a> Evaluation<'a> {
    pub fn new(
        config: &Config,
        weights: Option<Weights<'a>>,
        interrupt: Option<&'a AtomicBool>,
    ) -> Result<Self> {
        Ok(Self {
            scores: Scores::new(&config.schema, weights.is_some())?,
            weights,
            interrupt,
        })
    }

    pub fn fit(
        &mut self,
        recipe: &Config,
        dir: &Path,
        split: Partition<'_>,
        mut export: impl FnMut(Scale, &[f32], &[crate::data::Offset]) -> Result<()>,
    ) -> Result<(FoldResult, Scale)> {
        let fold = split.fold;
        let check = || check_interrupt(self.interrupt);
        let (fit, exported) = train::start(
            recipe,
            &dir.join("fit"),
            None,
            train::Options {
                interrupt: self.interrupt,
                ..Default::default()
            },
            None,
        )
        .with_context(|| format!("training fold {fold}"))?;
        ensure!(
            fit.status != train::Status::Paused,
            "cross-validation interrupted at fold {fold}"
        );
        fit.inputs.verify(recipe, |_| check())?;
        // Grouped splits also count IDs for non-ranking tasks. The trainer
        // only counts queries, so compare physical rows and the full digest.
        let matches = |a: &Dataset, b: &Dataset| a.rows == b.rows && a.sha256 == b.sha256;
        ensure!(
            matches(&fit.inputs.train, &split.train)
                && matches(&fit.inputs.validation, split.selection),
            "fold {fold} training or selection inputs changed"
        );
        let best = fit.best.context("missing best validation epoch")?;
        let model = fit.best_model.context("missing best model")?;
        let content_sha256 = exported.context("missing selected model digest")?;
        let predictor = Predictor::load(&model, Backend::Cpu)?;
        ensure!(
            predictor.content_sha256() == content_sha256,
            "fold {fold} selected model changed before scoring"
        );
        let target = predictor.profile().target;
        let (outer, metrics, weighted) = self
            .scores
            .holdout(
                &predictor,
                &dir.join(split.outer_file),
                recipe.training.batch_size,
                self.weights,
                check,
                |logits, offsets| export(target, logits, offsets),
            )
            .with_context(|| format!("scoring fold {fold}"))?;
        ensure!(
            matches(&outer, &split.outer) && metrics.rows() == outer.rows,
            "fold {fold} outer input changed"
        );
        let result = FoldResult {
            fold,
            train: split.train,
            outer: split.outer,
            completed_epochs: fit.completed_epochs,
            best_epoch: best.epoch,
            selection: best.metrics,
            selection_roc_auc: best.roc_auc,
            metrics,
            weighted,
            model,
            content_sha256,
        };
        Ok((result, target))
    }

    pub fn finish<'b>(
        self,
        rows: u64,
        folds: impl ExactSizeIterator<Item = &'b FoldResult> + Clone,
    ) -> Result<(Metrics, Metrics, Option<WeightedFolds>)> {
        check_interrupt(self.interrupt)?;
        let (pooled, weighted) = self.scores.finish()?;
        ensure!(pooled.rows() == rows, "incomplete outer coverage");
        let equal = equal_fold(&pooled, folds.clone().map(|f| &f.metrics));
        let weighted = weighted.zip(self.weights).map(|(pooled, source)| {
            let equal_fold = equal_fold(
                &pooled.metrics,
                folds.map(|f| &f.weighted.as_ref().expect("same scoring options").metrics),
            );
            WeightedFolds {
                column: source.column().into(),
                inverse_group_size: matches!(source, Weights::EqualGroups(_)),
                pooled,
                equal_fold,
            }
        });
        Ok((pooled, equal, weighted))
    }
}

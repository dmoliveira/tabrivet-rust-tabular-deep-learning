//! Checkpoint selection depends only on validation history and the recipe.
use super::{Cursor, Metrics, Progress, Status, Validation};

impl Progress {
    pub(super) fn finish_epoch(&mut self, metrics: Metrics, roc_auc: Option<f64>) -> bool {
        self.completed_epochs += 1;
        self.cursor = Cursor::default();
        let improved = self.improves(&metrics, roc_auc);
        if improved {
            self.best = Some(Validation {
                epoch: self.completed_epochs,
                metrics: metrics.clone(),
                roc_auc,
            });
        }
        self.last = Some(metrics);
        self.last_roc_auc = roc_auc;
        improved
    }

    pub(super) fn status(&self) -> Option<Status> {
        if self.best.as_ref().is_some_and(|b| {
            self.settings
                .stopping_rule()
                .exhausted(self.completed_epochs - b.epoch)
        }) {
            Some(Status::EarlyStopped)
        } else if self.completed_epochs >= self.epoch_limit {
            Some(Status::Completed)
        } else {
            None
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_min_delta_matches_selection_and_stopping() -> anyhow::Result<()> {
    use std::{path::Path, process::Command};
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("lean")
        .current_dir(root.join("proofs"))
        .args(["-j1", "--run", "Stopping.lean"])
        .output()?;
    anyhow::ensure!(output.status.success(), "{output:?}");
    let config = crate::Config::load(&root.join("examples/iris/multiclass.toml"))?;
    let scan = crate::data::inspect(&config)?;
    let cases = std::str::from_utf8(&output.stdout)?;
    assert_eq!(cases.lines().count(), 1024 * 3 * 4);
    for line in cases.lines() {
        let values = line
            .split_whitespace()
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        let [a, b, c, d, e, margin, patience, epoch, completed, loss] = values[..] else {
            anyhow::bail!("malformed stopping fixture {line}");
        };
        let mut p = Progress {
            settings: crate::config::Training {
                epochs: 5,
                patience,
                min_delta: f64::from(margin) / 8.,
                ..config.training.clone()
            },
            device: crate::Backend::Cpu,
            inputs: scan.inputs.clone(),
            epoch_limit: 5,
            completed_epochs: 0,
            updates: 0,
            skipped_zero_batches: 0,
            best: None,
            last: None,
            last_roc_auc: None,
            cursor: Cursor::default(),
        };
        let curve = [a, b, c, d, e].map(|x| f64::from(x) / 8.);
        let preview = p.settings.preview_stopping(curve)?;
        assert_eq!(
            (preview.best_epoch, preview.completed_epochs),
            (epoch, completed),
            "{line}"
        );
        assert_eq!(preview.best_score, f64::from(loss) / 8., "{line}");
        for log_loss in curve {
            p.finish_epoch(
                Metrics::Classification {
                    rows: p.inputs.validation.rows,
                    log_loss,
                    accuracy: 1.,
                    macro_f1: 1.,
                },
                None,
            );
            if p.status().is_some() {
                break;
            }
        }
        let selected = p.best.unwrap();
        assert_eq!(
            (selected.epoch, p.completed_epochs),
            (epoch, completed),
            "{line}"
        );
        assert_eq!(selected.metrics.score(), f64::from(loss) / 8., "{line}");
    }
    Ok(())
}

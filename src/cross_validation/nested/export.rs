use super::{Dataset, LabelUse, Lineage, Membership, Outer};
use crate::cross_validation::{
    Evaluation, Partition, check_interrupt, export::Spool, parent_dir, preflight, snapshot,
};
use crate::storage;
use anyhow::{Result, ensure};
use std::{fs, path::Path, sync::atomic::AtomicBool};

impl Membership {
    fn dataset(&self, sha256: String) -> Dataset {
        Dataset {
            rows: self.rows,
            groups: Some(self.groups),
            sha256,
        }
    }
}

impl Outer<'_> {
    /// Fit each inner complement and one outer refit, sequentially. Write
    /// `out-of-fold.csv` and `lineage.json` together to a new local directory.
    /// CSV `fold` indexes [`Lineage::fits`]; the last slot is the refit.
    /// No raw splits or checkpoints are published. Keep inputs immutable.
    pub fn run(&self, output: &Path, interrupt: Option<&AtomicBool>) -> Result<Lineage> {
        let config = &self.plan.config;
        preflight(config, output, interrupt)?;
        let check = || check_interrupt(interrupt);
        let record = self.lineage(String::new(), check)?;
        let scratch = tempfile::tempdir_in(parent_dir(output)?)?;
        let (mut recipe, selection) =
            snapshot(config, &scratch.path().join("fixed"), &self.routes, check)?;
        ensure!(
            selection == record.selection,
            "fixed selection changed after planning"
        );
        let mut spool = Spool::new(scratch.path(), &config.schema)?;
        let refit = record.split.inner_folds;
        for (slot, fit) in record.fits.iter().enumerate() {
            check()?;
            let tmp = tempfile::tempdir_in(scratch.path())?;
            let dir = tmp.path().join("split");
            let exclude = (slot != refit).then_some(refit);
            let [train_hash, held_hash] = self.routes.write_split(slot, exclude, &dir, check)?;
            recipe.data.train = dir.join("train.csv");
            let train = fit.training_and_preprocessing.dataset(train_hash);
            let outer = fit.held_out.dataset(held_hash);
            self.routes
                .check_partition(&recipe.data.train, &train, check, |id| {
                    self.check_label(fit.predictions, LabelUse::Training, id)?;
                    self.check_label(fit.predictions, LabelUse::Preprocessing, id)
                })?;
            self.routes
                .check_partition(&dir.join("outer.csv"), &outer, check, |id| {
                    ensure!(
                        self.assignment(id) == Some(fit.predictions),
                        "wrong prediction group"
                    );
                    Ok(())
                })?;
            let split = Partition {
                fold: slot,
                train,
                selection: &selection,
                outer,
                outer_file: "outer.csv",
            };
            let mut evaluation = Evaluation::new(&recipe, None, interrupt)?;
            let (result, scale) =
                evaluation.fit(&recipe, &dir, split, |_, logits, _| spool.append(logits))?;
            spool.seal(result.outer.rows, scale)?;
            tmp.close()?;
        }
        self.publish(output, record, spool, check)
    }

    fn publish(
        &self,
        output: &Path,
        mut record: Lineage,
        spool: Spool,
        check: impl Fn() -> Result<()>,
    ) -> Result<Lineage> {
        let stage = tempfile::tempdir_in(parent_dir(output)?)?;
        record.predictions_sha256 = spool
            .publish(stage.path(), &self.routes, &self.plan.config.schema, &check)?
            .sha256;
        storage::atomic(&stage.path().join("lineage.json"), false, |file| {
            serde_json::to_writer(file, &record)?;
            check()
        })?;
        check()?;
        ensure!(!output.try_exists()?, "nested output already exists");
        fs::rename(stage.path(), output)?;
        Ok(record)
    }
}

#[cfg(test)]
#[test]
fn interruption_between_csv_and_lineage_discards_both() -> Result<()> {
    use super::{Plan, Split};
    use crate::{Config, Schema, Task, data::Scale};
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let config = Config::new(
        Schema::new(Task::Regression, "y", vec!["x".into()]),
        root.join("train.csv"),
        root.join("fixed.csv"),
    );
    fs::write(&config.data.train, "id,x,y\na,1,2\nb,2,3\nc,3,4\nd,4,5\n")?;
    fs::write(&config.data.validation, "id,x,y\ne,5,6\n")?;
    let split = Split {
        outer_folds: 2,
        inner_folds: 2,
        outer_seed: 1,
        inner_seed: 2,
    };
    let plan = Plan::new(&config, Some("id"), split)?;
    let outer = plan.outer(0)?;
    let record = outer.lineage(String::new(), || Ok(()))?;
    let mut spool = Spool::new(root, &config.schema)?;
    for fit in &record.fits {
        let rows = fit.held_out.rows;
        spool.append(&vec![1.; rows as usize])?;
        spool.seal(rows, Scale { mean: 0., std: 1. })?;
    }
    let output = root.join("published");
    let error = outer
        .publish(&output, record, spool, || {
            for entry in fs::read_dir(root)? {
                if entry?.path().join("out-of-fold.csv").is_file() {
                    anyhow::bail!("interrupted after CSV");
                }
            }
            Ok(())
        })
        .unwrap_err();
    assert_eq!(error.to_string(), "interrupted after CSV");
    assert!(!output.exists());
    assert_eq!(fs::read_dir(root)?.count(), 2);
    Ok(())
}

#[cfg(test)]
#[test]
fn vocabulary_counts_only_the_training_complement_of_each_fit() -> Result<()> {
    use super::{Plan, Split};
    use crate::{
        Config, Schema, Task,
        data::{VocabularyBudgetExceeded, vocabulary_csv},
    };
    use std::fmt::Write;

    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let mut schema = Schema::new(Task::Regression, "y", vec![]);
    schema.categorical = vec!["store".into()];
    let config = Config::new(schema, dir.join("full.csv"), dir.join("fixed.csv"));
    let mut csv = String::from("id,store,y\n");
    for group in 0..8 {
        for i in 0..550 {
            writeln!(&mut csv, "g{group},s{group}-{i},{i}")?;
        }
    }
    fs::write(&config.data.train, csv)?;
    fs::write(
        &config.data.validation,
        "id,store,y\nfixed-a,unseen,1\nfixed-b,validation-only,2\n",
    )?;
    let err = vocabulary_csv(&config.schema, &config.data.train).unwrap_err();
    assert!(err.downcast_ref::<VocabularyBudgetExceeded>().is_some());
    let split = Split {
        outer_folds: 2,
        inner_folds: 2,
        outer_seed: 7,
        inner_seed: 17,
    };
    let plan = Plan::new(&config, Some("id"), split)?;
    let outer = plan.outer(0)?;
    let refit = split.inner_folds;
    for slot in 0..=refit {
        let dest = dir.join(format!("slot-{slot}"));
        let exclude = (slot != refit).then_some(refit);
        outer.routes.write_split(slot, exclude, &dest, || Ok(()))?;
        let report = vocabulary_csv(&config.schema, &dest.join("train.csv"))?;
        assert_eq!(report.rows, if slot == refit { 2200 } else { 1100 });
        assert_eq!(report.exact.levels as u64, report.rows);
        assert_eq!(report.columns[0].missing_rows, 0);
    }
    Ok(())
}

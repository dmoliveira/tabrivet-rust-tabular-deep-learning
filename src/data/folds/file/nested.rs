//! One routing index for an outer split. Inner folds are local to its
//! training complement. The last slot always belongs to the outer refit.
use super::*;

impl CsvFolds {
    // Check the IDs in the physical files the trainer is about to consume.
    // The trainer independently checks the row counts and file digests.
    pub(crate) fn check_partition(
        &self,
        path: &Path,
        expected: &Dataset,
        check: impl Fn() -> Result<()>,
        mut accept: impl FnMut(&str) -> Result<()>,
    ) -> Result<()> {
        let counts = GroupCounts::scan(path, &self.group, |row, _| {
            if row.is_multiple_of(65536) {
                check()?;
            }
            Ok(())
        })?;
        ensure!(counts.input == *expected, "nested partition changed");
        for (id, group) in counts.groups {
            accept(&id)?;
            ensure!(
                self.plan.group_rows(&id) == Some(group.rows),
                "incomplete group in split"
            );
        }
        Ok(())
    }

    pub(crate) fn nested_routes(&self, outer: usize, folds: usize, seed: u64) -> Result<Self> {
        let size = *self.plan.sizes().get(outer).context("unknown outer fold")?;
        let counts = self
            .plan
            .groups
            .iter()
            .filter(|(_, g)| g.fold != outer)
            .map(|(id, g)| (id.clone(), g.rows));
        let mut plan = GroupFolds::from_counts(counts, folds, seed)?;
        plan.sizes.push(size);
        plan.largest = self.plan.largest;
        for (id, g) in &self.plan.groups {
            if g.fold == outer {
                plan.groups.insert(
                    id.clone(),
                    Group {
                        rows: g.rows,
                        fold: folds,
                    },
                );
            }
        }
        Ok(Self {
            path: self.path.clone(),
            input: self.input.clone(),
            group: self.group.clone(),
            seed,
            id_bytes: self.id_bytes,
            plan,
            config: None,
        })
    }

    // Validate availability before any fit. Never fit a profile to this
    // combined population or use label values to choose the partitions.
    pub(crate) fn nested_labels(
        &self,
        config: &Config,
    ) -> Result<(Dataset, BTreeMap<String, u64>)> {
        use crate::data::csv::Rows as Labeled;
        let selection = &config.data.validation;
        let fixed = GroupCounts::scan(selection, &self.group, |_, id| {
            ensure!(
                self.plan.fold(id).is_none(),
                "group appears in both source and selection data"
            );
            Ok(())
        })?;
        ensure!(fixed.input.rows > 0, "empty selection data");
        for (path, expected, weight) in [
            (
                &self.path,
                &self.input,
                config.training.weight_column.as_deref(),
            ),
            (selection, &fixed.input, None),
        ] {
            let mut rows = Labeled::training(path, &config.schema, weight, true)?;
            while rows.next()?.is_some() {}
            ensure!(
                rows.dataset()?.sha256 == expected.sha256,
                "data changed while checking labels"
            );
        }
        let ids = fixed
            .groups
            .into_iter()
            .map(|(id, group)| (id, group.rows))
            .collect();
        Ok((fixed.input, ids))
    }
}

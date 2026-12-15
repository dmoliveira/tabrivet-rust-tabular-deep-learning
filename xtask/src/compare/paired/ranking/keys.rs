//! Fit a wider serving fixture without opening the held-out split.
use super::{
    super::{Run, fixtures, invoke, width},
    Case, Dataset, Fit, Method, Plan, UniformPrefix, digest,
};
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::Read,
    path::Path,
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Selection {
    pub train_sha256: String,
    pub recipe_sha256: String,
    pub selected_epoch: usize,
    pub validation_loss: Vec<f64>,
}

impl Dataset {
    pub(in crate::compare) fn keyed_width(self) -> usize {
        self.width()
            + 2
            + match self {
                Self::Retail => 128,
                Self::Msweb => 294,
                Self::Restaurants => 129,
            }
    }

    fn key_recipe(self) -> Result<String> {
        let path = self.source().join("ranking.yaml");
        ensure!(digest(&path)? == self.recipe(), "changed base recipe");
        let input = fs::read_to_string(path)?;
        Ok(match self {
            Self::Retail => input.replace("model:", "  categorical: [item]\nmodel:"),
            Self::Msweb => input.replace("model:", "  categorical: [area]\nmodel:"),
            Self::Restaurants => input.replace("franchise, area]", "franchise, area, venue]"),
        })
    }
}

// The original query lengths come from the pinned validation trace. Keep
// the same prefix for both builds, without expanding a million-row matrix.
fn export_prefix(csv: &Path, output: &Path, n: usize) -> Result<()> {
    let mut src = csv::Reader::from_path(csv)?;
    let mut dest = csv::Writer::from_path(output)?;
    dest.write_record(src.headers()?)?;
    let mut row = csv::StringRecord::new();
    for _ in 0..n {
        ensure!(src.read_record(&mut row)?, "short validation CSV");
        dest.write_record(&row)?;
    }
    dest.flush()?;
    Ok(())
}

pub(in crate::compare) fn fit(
    source: &Path,
    root: &Path,
    base: &UniformPrefix,
) -> Result<(UniformPrefix, Selection)> {
    let d = base.dataset;
    let dir = root.join(d.key());
    fs::create_dir_all(&dir)?;
    for name in ["train.csv", "validation.csv", "prefix.groups"] {
        fs::copy(source.join(name), dir.join(name))?;
    }
    let yaml = dir.join("key.yaml");
    fs::write(&yaml, d.key_recipe()?)?;
    let run = Run::new(None, false)?;
    let check = invoke(run.cli.command().arg("check").arg(&yaml))?;
    ensure!(
        check["inputs"]["train"]["sha256"] == base.train_sha256
            && check["inputs"]["validation"]["sha256"] == base.validation_sha256
            && width(&check["profile"])? == d.keyed_width(),
        "changed ranking data or key width"
    );
    let case = Case {
        dataset: d,
        method: Method::Uniform,
        seed: 42,
    };
    let fit = Fit::native(&run, root, case, &yaml, &check)?;
    fit.check_selection(Some(root))?;
    let input = dir.join("prefix.csv");
    let matrix = dir.join("prefix.f32");
    let scores = dir.join("scores.csv");
    let rows: usize = base.queries.iter().map(Vec::len).sum();
    export_prefix(&dir.join("validation.csv"), &input, rows)?;
    fixtures::encoded_matrix(
        &run.cli.bin,
        &case.model(root),
        &input,
        &matrix,
        d.keyed_width(),
        rows,
    )?;
    fit.predict(&run, root, &input, &scores, rows)?;
    let values = fixtures::csv_predictions(&scores)?;
    ensure!(
        values.len() == rows
            && values
                .iter()
                .all(|&v| v.is_finite() && f64::from(v as f32) == v),
        "expected finite float32 candidate scores"
    );
    let mut values = values.into_iter().map(|x| x as f32);
    let queries = base
        .queries
        .iter()
        .map(|q| values.by_ref().take(q.len()).collect())
        .collect();
    let groups = File::open(dir.join("prefix.groups"))?;
    Ok((
        UniformPrefix {
            dataset: d,
            train_sha256: base.train_sha256.clone(),
            content_sha256: fit.content_sha256.context("missing key model")?,
            validation_sha256: base.validation_sha256.clone(),
            prefix_sha256: sha256(groups.chain(File::open(matrix)?))?,
            queries,
        },
        Selection {
            train_sha256: base.train_sha256.clone(),
            recipe_sha256: digest(&yaml)?,
            selected_epoch: fit.selected,
            validation_loss: fit.validation_loss,
        },
    ))
}

//! Two bounded scans: count exact IDs, then route rows to one of two files.
use super::{FoldSize, Group, GroupFolds};
use crate::{
    Config,
    data::{
        Dataset, Decoder,
        csv::{Fields, key},
        inspect,
    },
};
use anyhow::{Context, Result, ensure};
use csv::Writer;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
};

const MAX_GROUPS: usize = 262_144;
const MAX_ID_BYTES: usize = 16 << 20;

/// Metadata for a partition, without exposing any individual IDs.
#[derive(Debug, Serialize)]
pub struct FoldSummary<'a> {
    /// Original CSV, including the header in the byte digest only.
    pub input: &'a Dataset,
    /// Column holding the IDs.
    pub group: &'a str,
    /// Seed for ordering equal-sized groups.
    pub seed: u64,
    /// Total UTF-8 bytes of distinct IDs. Excludes map and allocation overhead.
    pub id_bytes: usize,
    /// Rows in the largest group.
    pub largest_group: u64,
    /// Validation sizes in zero-based fold order.
    pub folds: &'a [FoldSize],
}

/// Plan once, then materialize selected training/validation pairs on demand.
/// Each pair preserves the order of the source rows. No row data is held
/// between scans. A changed input invalidates the plan, even if the group
/// counts remain the same.
///
/// ```
/// use tabrivet::{Config, data::CsvFolds};
/// let c = Config::load("examples/cars/ranking.yaml".as_ref())?;
/// let plan = CsvFolds::from_config(&c, None, 5, 42)?;
/// assert_eq!(plan.summary().input.groups, Some(32));
/// let sizes: Vec<_> = plan.summary().folds.iter().map(|s| s.rows).collect();
/// assert_eq!(sizes, [252, 252, 216, 216, 216]);
/// let tmp = tempfile::tempdir()?;
/// let output = tmp.path().join("fold-0");
/// plan.write(0, &output)?;
/// let fold = Config::load(&output.join("config.yaml"))?;
/// assert_eq!(tabrivet::data::inspect(&fold)?.inputs.train.rows, 900);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug)]
pub struct CsvFolds {
    path: PathBuf,
    input: Dataset,
    group: String,
    seed: u64,
    id_bytes: usize,
    plan: GroupFolds<String>,
    config: Option<Config>,
}

struct Rows {
    decoder: Decoder,
    width: usize,
    column: usize,
    count: u64,
}

impl Rows {
    fn open(path: &Path, group: &str) -> Result<Self> {
        let (decoder, columns) = Decoder::open_strict(path, true)?;
        Ok(Self {
            decoder,
            width: columns.len(),
            column: *columns.get(group).context("missing CSV group column")?,
            count: 0,
        })
    }

    fn next(&mut self) -> Result<Option<(&str, Fields<'_>)>> {
        let Some(fields) = self.decoder.read()? else {
            return Ok(None);
        };
        self.count = self
            .count
            .checked_add(1)
            .context("CSV row count overflow")?;
        let row = self.count;
        ensure!(
            fields.len() == self.width,
            "data row {row}: expected {} columns, got {}",
            self.width,
            fields.len()
        );
        let id = key(fields.raw_field(self.column), row)?;
        // The tabular reader trims fields. Reject padding rather than allow
        // two distinct raw IDs to collapse into one query after splitting.
        ensure!(id.trim() == id, "data row {row}: group ID must be trimmed");
        Ok(Some((id, fields)))
    }
}

fn write_row(out: &mut Writer<File>, fields: Fields<'_>) -> Result<()> {
    out.write_record((0..fields.len()).map(|i| fields.raw_field(i)))?;
    Ok(())
}

impl CsvFolds {
    /// Scan a UTF-8 CSV with a header. Group IDs need not be contiguous.
    /// They must be nonempty, already trimmed, free of control characters
    /// and at most 256 bytes. Case, leading zeros and Unicode spelling matter.
    /// Supports 2–1,024 folds, up to 262,144 IDs and 16 MiB of distinct ID text.
    pub fn from_csv(path: &Path, group: &str, folds: usize, seed: u64) -> Result<Self> {
        ensure!((2..=1024).contains(&folds), "expected 2 to 1024 folds");
        let path = path
            .canonicalize()
            .with_context(|| format!("cannot open {}", path.display()))?;
        let mut rows = Rows::open(&path, group)?;
        let mut groups = BTreeMap::<String, Group>::new();
        let mut id_bytes = 0;
        while let Some((id, _)) = rows.next()? {
            if let Some(g) = groups.get_mut(id) {
                g.rows += 1; // bounded by the checked CSV row count
            } else {
                id_bytes += id.len();
                ensure!(
                    groups.len() < MAX_GROUPS && id_bytes <= MAX_ID_BYTES,
                    "group index exceeds {MAX_GROUPS} IDs or 16 MiB of ID text"
                );
                groups.insert(id.into(), Group { rows: 1, fold: 0 });
            }
        }
        let input = Dataset {
            rows: rows.count,
            groups: Some(groups.len() as u64),
            sha256: rows.decoder.into_sha256()?,
        };
        Ok(Self {
            path,
            input,
            group: group.into(),
            seed,
            id_bytes,
            plan: GroupFolds::assign(groups, folds, seed)?,
            config: None,
        })
    }

    /// Plan on `config.data.train` alone. Ranking must use its declared query
    /// ID (pass `None` to infer it). Other tasks require a separate ID column
    /// that is neither the target nor an input. See [`Self::from_csv`] for limits.
    pub fn from_config(
        config: &Config,
        group: Option<&str>,
        folds: usize,
        seed: u64,
    ) -> Result<Self> {
        config.validate()?;
        let schema = &config.schema;
        let column = if let Some(query) = &schema.group {
            ensure!(
                group.is_none_or(|id| id == query),
                "ranking folds must use the configured query column {query}"
            );
            query
        } else {
            let id = group.context("supply a group column for this task")?;
            ensure!(
                id != schema.target
                    && !schema
                        .features
                        .iter()
                        .chain(&schema.categorical)
                        .any(|name| name == id),
                "group column must be separate from features and target"
            );
            id
        };
        let mut result = Self::from_csv(&config.data.train, column, folds, seed)?;
        result.config = Some(config.clone());
        Ok(result)
    }

    /// Look up individual groups without loading rows.
    pub fn plan(&self) -> &GroupFolds<String> {
        &self.plan
    }

    /// Original fingerprint, limits used and counts for each fold.
    pub fn summary(&self) -> FoldSummary<'_> {
        FoldSummary {
            input: &self.input,
            group: &self.group,
            seed: self.seed,
            id_bytes: self.id_bytes,
            largest_group: self.plan.largest_group(),
            folds: self.plan.sizes(),
        }
    }

    /// Write `train.csv` and `validation.csv` under a new directory. CSV
    /// quoting and line endings may change; decoded fields retain their values.
    /// `holdout` is the zero-based validation fold. With [`Self::from_config`],
    /// also write a portable `config.yaml` and check both new files with
    /// [`inspect`] before publishing. This can reject a fold, for example if
    /// a class is absent from its training rows.
    pub fn write(&self, holdout: usize, output: &Path) -> Result<()> {
        let expected = self
            .plan
            .sizes()
            .get(holdout)
            .context("holdout fold out of range")?;
        ensure!(
            !output.try_exists()?,
            "{} exists, choose a new directory",
            output.display()
        );
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let stage = tempfile::Builder::new()
            .prefix(".fold-")
            .tempdir_in(parent)?;
        let mut rows = Rows::open(&self.path, &self.group)?;
        let mut train = Writer::from_path(stage.path().join("train.csv"))?;
        let mut validation = Writer::from_path(stage.path().join("validation.csv"))?;
        let header = rows.decoder.replay(rows.width)?;
        write_row(&mut train, header)?;
        write_row(&mut validation, header)?;
        let mut held = 0;
        while let Some((id, fields)) = rows.next()? {
            let fold = self.plan.fold(id).context("new group in changed input")?;
            if fold == holdout {
                write_row(&mut validation, fields)?;
                held += 1;
            } else {
                write_row(&mut train, fields)?;
            }
        }
        ensure!(
            rows.count == self.input.rows
                && held == expected.rows
                && rows.decoder.into_sha256()? == self.input.sha256,
            "CSV changed since planning folds"
        );
        for out in [train, validation] {
            out.into_inner()?.sync_all()?;
        }
        if let Some(config) = &self.config {
            let mut recipe = config.clone();
            recipe.data.train = "train.csv".into();
            recipe.data.validation = "validation.csv".into();
            let path = stage.path().join("config.yaml");
            recipe.write_new(&path)?;
            inspect(&Config::load(&path)?).with_context(|| format!("checking fold {holdout}"))?;
        }
        ensure!(!output.try_exists()?, "output directory already exists");
        fs::rename(stage.path(), output)?;
        Ok(())
    }
}

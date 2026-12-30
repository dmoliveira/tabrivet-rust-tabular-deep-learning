//! Two bounded scans: count exact IDs, then route rows to one of two files.
mod binary;
mod crossed;
mod linked;
#[cfg(feature = "train")]
mod nested;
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
pub use binary::{BinaryBalance, BinaryCoverage, BinaryPlan, ClassCounts};
use csv::Writer;
pub use linked::{LinkAudit, LinkedPlan, MissingLink, SharedLinkAudit};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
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
/// let plan = CsvFolds::from_recipe("examples/cars/ranking.yaml", None, 5, 42)?;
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
        Ok(Self::columns(path, group, &[])?.0)
    }

    fn columns(path: &Path, group: &str, extra: &[&str]) -> Result<(Self, Vec<usize>)> {
        let (decoder, columns) = Decoder::open_strict(path, true)?;
        let rows = Self {
            decoder,
            width: columns.len(),
            column: *columns.get(group).context("missing CSV group column")?,
            count: 0,
        };
        let mut indices = Vec::new();
        for name in extra {
            let i = *columns
                .get(*name)
                .with_context(|| format!("missing CSV column {name}"))?;
            ensure!(
                i != rows.column && !indices.contains(&i),
                "expected distinct columns"
            );
            indices.push(i);
        }
        Ok((rows, indices))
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

pub(in crate::data) fn write_row(out: &mut Writer<impl Write>, fields: Fields<'_>) -> Result<()> {
    out.write_record((0..fields.len()).map(|i| fields.raw_field(i)))?;
    Ok(())
}

// Both partitioners validate the new files before exposing the directory.
// Fit preprocessing on the routed training subset only.
pub(super) fn publish(
    output: &Path,
    holdout: usize,
    config: Option<&Config>,
    write: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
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
    write(stage.path())?;
    if let Some(config) = config {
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

// Scoring needs the same exact IDs and bounds as partitioning, but does
// not assign folds or require a second distinct group.
pub(crate) struct GroupCounts {
    input: Dataset,
    groups: BTreeMap<String, Group>,
    id_bytes: usize,
}

impl GroupCounts {
    fn scan(
        path: &Path,
        group: &str,
        mut visit: impl FnMut(u64, &str) -> Result<()>,
    ) -> Result<Self> {
        let mut rows = Rows::open(path, group)?;
        let mut groups = BTreeMap::<String, Group>::new();
        let mut id_bytes = 0;
        let mut index = 0;
        while let Some((id, _)) = rows.next()? {
            index += 1;
            visit(index, id)?;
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
            input,
            groups,
            id_bytes,
        })
    }

    pub(crate) fn for_weights(path: &Path, group: &str) -> Result<Self> {
        let counts = Self::scan(path, group, |_, _| Ok(()))?;
        ensure!(
            counts.groups.values().all(|g| g.rows <= 1_000_000),
            "equal groups require at most 1000000 rows per group (minimum weight 1e-6)"
        );
        Ok(counts)
    }

    pub(crate) fn weight(&self, id: &str, row: u64) -> Result<f64> {
        let group = self
            .groups
            .get(id)
            .with_context(|| format!("data row {row}: group missing from first scan"))?;
        Ok(1. / group.rows as f64)
    }

    pub(crate) fn verified_len(&self, digest: &str) -> Result<usize> {
        ensure!(
            self.input.sha256 == digest,
            "input changed after counting groups"
        );
        Ok(self.groups.len())
    }
}

impl CsvFolds {
    /// Scan a UTF-8 CSV with a header. Group IDs need not be contiguous.
    /// They must be nonempty, already trimmed, free of control characters
    /// and at most 256 bytes. Case, leading zeros and Unicode spelling matter.
    /// Supports 2–1,024 folds, up to 262,144 IDs and 16 MiB of distinct ID text.
    pub fn from_csv(path: &Path, group: &str, folds: usize, seed: u64) -> Result<Self> {
        Self::scan(path, group, folds, seed, |_, _| Ok(()))
    }

    fn scan(
        path: &Path,
        group: &str,
        folds: usize,
        seed: u64,
        visit: impl FnMut(u64, &str) -> Result<()>,
    ) -> Result<Self> {
        ensure!((2..=1024).contains(&folds), "expected 2 to 1024 folds");
        let path = path
            .canonicalize()
            .with_context(|| format!("cannot open {}", path.display()))?;
        let counts = GroupCounts::scan(&path, group, visit)?;
        Ok(Self {
            path,
            input: counts.input,
            group: group.into(),
            seed,
            id_bytes: counts.id_bytes,
            plan: GroupFolds::assign(counts.groups, folds, seed)?,
            config: None,
        })
    }

    /// Read a YAML or TOML recipe and plan on `data.train` alone. Unlike
    /// [`Config::load`], this accepts an omitted `data.validation` and never
    /// resolves it. Each [`Self::write`] creates a new validation CSV.
    pub fn from_recipe(
        path: impl AsRef<Path>,
        group: Option<&str>,
        folds: usize,
        seed: u64,
    ) -> Result<Self> {
        Self::from_config(
            &crate::data::source_recipe::load(path.as_ref())?,
            group,
            folds,
            seed,
        )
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
        Self::from_config_with(config, group, folds, seed, |_, _| Ok(()))
    }

    pub(crate) fn from_config_with(
        config: &Config,
        group: Option<&str>,
        folds: usize,
        seed: u64,
        visit: impl FnMut(u64, &str) -> Result<()>,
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
                    && Some(id) != schema.offset_column.as_deref()
                    && !schema
                        .features
                        .iter()
                        .chain(&schema.categorical)
                        .any(|name| name == id),
                "group column must be separate from features and target or offset"
            );
            id
        };
        let mut result = Self::scan(&config.data.train, column, folds, seed, visit)?;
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
    /// `holdout` is the zero-based validation fold. Plans made with
    /// [`Self::from_config`] or [`Self::from_recipe`] also write a portable
    /// `config.yaml` and check both new files with
    /// [`inspect`] before publishing. This can reject a fold, for example if
    /// a class is absent from its training rows.
    pub fn write(&self, holdout: usize, output: &Path) -> Result<()> {
        ensure!(
            holdout < self.plan.sizes().len(),
            "holdout fold out of range"
        );
        publish(output, holdout, self.config.as_ref(), |dir| {
            let mut train = Writer::from_path(dir.join("train.csv"))?;
            let mut validation = Writer::from_path(dir.join("validation.csv"))?;
            self.route(holdout, None, &mut train, &mut validation, || Ok(()))?;
            for out in [train, validation] {
                out.into_inner()?.sync_all()?;
            }
            Ok(())
        })
    }

    fn route<W: Write>(
        &self,
        holdout: usize,
        exclude: Option<usize>,
        train: &mut Writer<W>,
        held_out: &mut Writer<W>,
        check: impl Fn() -> Result<()>,
    ) -> Result<()> {
        let expected = self
            .plan
            .sizes()
            .get(holdout)
            .context("holdout fold out of range")?;
        let rows = Rows::open(&self.path, &self.group)?;
        let header = rows.decoder.replay(rows.width)?;
        write_row(train, header)?;
        write_row(held_out, header)?;
        let mut held = 0;
        self.visit(rows, check, |_, fold, fields| {
            if fold == holdout {
                write_row(held_out, fields)?;
                held += 1;
            } else if Some(fold) != exclude {
                write_row(train, fields)?;
            }
            Ok(())
        })?;
        ensure!(held == expected.rows, "CSV changed since planning folds");
        Ok(())
    }

    // Routing, weight checks and source-order export must all consume
    // the same physical CSV, including the original order within each ID.
    fn visit(
        &self,
        mut rows: Rows,
        check: impl Fn() -> Result<()>,
        mut visit: impl FnMut(u64, usize, Fields<'_>) -> Result<()>,
    ) -> Result<()> {
        let mut row = 0;
        while let Some((id, fields)) = rows.next()? {
            row += 1;
            let fold = self.plan.fold(id).context("new group in changed input")?;
            visit(row, fold, fields)?;
            if row.is_multiple_of(65536) {
                check()?;
            }
        }
        ensure!(
            row == self.input.rows && rows.decoder.into_sha256()? == self.input.sha256,
            "CSV changed since planning folds"
        );
        Ok(())
    }

    #[cfg(feature = "train")]
    pub(crate) fn source_order(
        &self,
        check: impl Fn() -> Result<()>,
        offset: Option<&str>,
        mut emit: impl FnMut(u64, usize, Option<f64>) -> Result<()>,
    ) -> Result<()> {
        let (rows, columns) = Rows::columns(&self.path, &self.group, offset.as_slice())?;
        let offset = columns.first().copied();
        self.visit(rows, check, |row, fold, fields| {
            let value = offset
                .map(|i| crate::data::csv::offset_value(fields.field(i), row))
                .transpose()?;
            emit(row, fold, value)
        })
    }

    /// Check the selection IDs against the entire plan, not just the
    /// complement that happens to train first.
    #[cfg(feature = "train")]
    pub(crate) fn selection(&self, path: &Path, check: impl Fn() -> Result<()>) -> Result<Dataset> {
        let mut rows = Rows::open(path, &self.group)?;
        let mut ids = std::collections::BTreeSet::<String>::new();
        let mut bytes = 0;
        while let Some((id, _)) = rows.next()? {
            if !ids.contains(id) {
                ensure!(
                    self.plan.fold(id).is_none(),
                    "group appears in both source and selection data"
                );
                bytes += id.len();
                ensure!(
                    ids.len() < MAX_GROUPS && bytes <= MAX_ID_BYTES,
                    "selection exceeds {MAX_GROUPS} IDs or 16 MiB of ID text"
                );
                ids.insert(id.to_owned());
            }
            if rows.count.is_multiple_of(65536) {
                check()?;
            }
        }
        ensure!(rows.count > 0, "empty selection data");
        Ok(Dataset {
            rows: rows.count,
            groups: Some(ids.len() as u64),
            sha256: rows.decoder.into_sha256()?,
        })
    }

    /// Reject empty weighted populations before paying for any fits.
    #[cfg(feature = "train")]
    pub(crate) fn check_weights(&self, name: &str, check: impl Fn() -> Result<()>) -> Result<()> {
        let rows = Rows::open(&self.path, &self.group)?;
        let header = rows.decoder.replay(rows.width)?;
        let column = (0..rows.width)
            .find(|&i| header.field(i) == name)
            .with_context(|| format!("missing CSV weight column {name}"))?;
        let mut positive = vec![false; self.plan.sizes().len()];
        self.visit(rows, check, |number, fold, fields| {
            positive[fold] |= crate::data::parse_weight(fields.field(column), number, name)? > 0.;
            Ok(())
        })?;
        for (fold, any) in positive.into_iter().enumerate() {
            ensure!(any, "outer fold {fold} needs at least one positive weight");
        }
        Ok(())
    }

    // Unlike `write`, this must never create a recipe that selects
    // checkpoints using the held-out fold.
    #[cfg(feature = "train")]
    pub(crate) fn write_outer(
        &self,
        holdout: usize,
        output: &Path,
        check: impl Fn() -> Result<()>,
    ) -> Result<[String; 2]> {
        self.write_split(holdout, None, output, check)
    }

    // An inner fit has two forbidden sets: its own prediction groups
    // and the outer evaluation groups. The latter must reach neither file.
    #[cfg(feature = "train")]
    pub(crate) fn write_split(
        &self,
        holdout: usize,
        exclude: Option<usize>,
        output: &Path,
        check: impl Fn() -> Result<()>,
    ) -> Result<[String; 2]> {
        use crate::storage::DigestStream;
        fs::create_dir(output)?;
        let open = |name| -> Result<_> {
            let file = fs::File::create_new(output.join(name))?;
            Ok(Writer::from_writer(DigestStream::new(file)))
        };
        let finish = |writer: Writer<DigestStream<fs::File>>| -> Result<String> {
            let (file, hash) = writer
                .into_inner()
                .map_err(csv::IntoInnerError::into_error)?
                .finish();
            file.sync_all()?;
            Ok(hash)
        };
        let mut train = open("train.csv")?;
        let mut outer = open("outer.csv")?;
        self.route(holdout, exclude, &mut train, &mut outer, check)?;
        Ok([finish(train)?, finish(outer)?])
    }
}

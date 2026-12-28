//! Import a complete, smaller draw before any new training. The source is
//! held read-only; the destination is independent once its manifest commits.
use super::{Config, Grid, Identity, Trial, TuningPlan, local, prefix, storage};
use crate::tuning::trial_order;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs::File,
    io::{BufReader, Read},
    path::{Component, Path, PathBuf},
};

pub(super) struct Import<'a> {
    pub source: &'a Path,
    pub identity: Identity,
    pub stage: tempfile::TempDir,
    _lock: storage::Lock,
}

// Find the nearest existing ancestor *before* creating parents. A destination
// inside the source via a symlink must not create even an empty folder there.
fn parent(source: &Path, root: &Path) -> Result<PathBuf> {
    ensure!(
        !root.try_exists()?
            && !root.is_symlink()
            && root.file_name().is_some()
            && !root.components().any(|c| c == Component::ParentDir),
        "choose a new tuning directory without .."
    );
    let parent = root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let source = source.canonicalize()?;
    let path = std::env::current_dir()?.join(parent);
    let mut existing = path.as_path();
    while !existing.try_exists()? {
        ensure!(!existing.is_symlink(), "invalid destination parent");
        existing = existing.parent().context("missing destination parent")?;
    }
    let base = existing.canonicalize()?;
    ensure!(
        !base.starts_with(&source),
        "destination must be outside the source search"
    );
    #[cfg(unix)]
    {
        // Case-insensitive filesystems and alternate mounts can have more
        // than one spelling for a directory.
        use std::os::unix::fs::MetadataExt;
        let key = |p: &Path| -> Result<_> {
            let m = p.metadata()?;
            Ok((m.dev(), m.ino()))
        };
        let id = key(&source)?;
        for ancestor in base.ancestors() {
            ensure!(
                key(ancestor)? != id,
                "destination must be outside the source search"
            );
        }
    }
    storage::run::parents(&path)?;
    Ok(path)
}

impl<'a> Import<'a> {
    pub(super) fn open(
        source: &'a Path,
        root: &Path,
        base: &Config,
        grid: &Grid,
        plan: &mut TuningPlan,
    ) -> Result<Self> {
        local(source)?;
        let lock = File::open(source.join("search.lock")).context("missing source search.lock")?;
        let lock = storage::Lock::shared(lock).context("source search already in use")?;
        for name in ["report.json", "selected.yaml"] {
            let file = source.join(name);
            ensure!(
                !file.is_symlink() && file.is_file(),
                "expected a completed source search"
            );
        }
        let identity: Identity =
            storage::read_sidecar(&source.join("search.json"), "source tuning plan")?;
        ensure!(
            identity.fits.is_multiple_of(plan.seeds.len()),
            "source seed count differs"
        );
        let count = identity.fits / plan.seeds.len();
        plan.imports_first(count)?;
        // Checking the entire original identity also checks every undrawn
        // axis, both canonical CSV paths, seed order and training backend.
        let smaller = grid.clone().with_trials(count)?;
        let mut old = smaller.plan(base)?;
        ensure!(plan.trials[..count] == old.trials, "source trials differ");
        Identity::new(base, &smaller, &old)?.check(&identity, &mut old)?;
        ensure!(
            prefix(source, &old)? == old.fits,
            "incomplete source search"
        );
        let stage = tempfile::Builder::new()
            .prefix(".tuning-")
            .tempdir_in(parent(source, root)?)?;
        Ok(Self {
            source,
            identity,
            stage,
            _lock: lock,
        })
    }

    // Recompute rankings from verified receipts, never follow a path from
    // report.json. Only the selected recipe and standings need comparing.
    pub(super) fn check_winner(&self, trials: &[Trial], base: &Config) -> Result<()> {
        #[derive(Deserialize)]
        struct Standing {
            number: usize,
            mean_score: f64,
        }
        #[derive(Deserialize)]
        struct Published {
            leaderboard: Vec<Standing>,
        }
        let file = File::open(self.source.join("report.json"))?;
        const LIMIT: u64 = 64 * 1024 * 1024;
        ensure!(file.metadata()?.len() <= LIMIT, "oversized source report");
        let published: Published = serde_json::from_reader(BufReader::new(file.take(LIMIT + 1)))
            .context("invalid source report")?;
        let mut ranked = trials.iter().collect::<Vec<_>>();
        ranked.sort_by(|a, b| trial_order(a, b));
        ensure!(
            published
                .leaderboard
                .iter()
                .map(|t| (t.number, t.mean_score))
                .eq(ranked.iter().map(|t| (t.number, t.mean_score))),
            "source leaderboard differs from the verified fits"
        );
        let mut winner = base.clone();
        winner.data.train = winner.data.train.canonicalize()?;
        winner.data.validation = winner.data.validation.canonicalize()?;
        ranked[0].select(&mut winner, &base.schema)?;
        ensure!(
            Config::load(&self.source.join("selected.yaml"))? == winner,
            "source recipe differs from the verified winner"
        );
        Ok(())
    }
}

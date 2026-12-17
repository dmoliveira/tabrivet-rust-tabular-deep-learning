//! Frozen single (S), independent (I) and shared (H) comparison. The first
//! three fits, input matrices and export scorer are the independent study's.
pub(crate) mod csv_costs;
mod scores;
mod serving;
#[cfg(test)]
mod tests;

use super::{
    super::{Run, save, valid_hash},
    Case, DATASETS, Dataset, Engine, Experiment, Export, Fit, Plan, RESULTS, SEEDS, collect,
    digest, exports, inputs, quality, scoring_splits, service, sha256,
};
use crate::compare::{atlas::worker, document};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
};

const PROTOCOL: &str = "5c9727dc175aba7c49cbb76c2a97b5badceca04b33070f13789b05631bb0fbf7";
const FILE: &str = "native-shared-ensemble.json";
const TRACE: &str = "shared-ensemble.csv.gz";
const AUDITED: &str = "f608f2c640bd08407e3784dc2e9f3cebdb8119a9803e649125139675940beed6";
// One warm-up, then all six permutations of S, I, H.
pub(in crate::compare) const ORDERS: [[usize; 3]; 7] = [
    [0, 1, 2],
    [0, 1, 2],
    [1, 0, 2],
    [2, 0, 1],
    [0, 2, 1],
    [1, 2, 0],
    [2, 1, 0],
];
const COMPARISONS: [(&str, &str, &str); 3] = [
    ("H_vs_I", "I", "H"),
    ("H_vs_S", "S", "H"),
    ("I_vs_S", "S", "I"),
];
type Decisions = BTreeMap<String, bool>;
type Csvs = BTreeMap<&'static str, Vec<u8>>;

#[derive(clap::Args)]
pub struct Args {
    /// Export test predictions only after locking all validation decisions.
    #[arg(long)]
    include_test: bool,
    /// Replay the published archive, or a local run with its models and logs.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with="include_test")]
    archive: Option<PathBuf>,
    /// Print all member scores, choices, costs and six-round comparisons.
    #[arg(long, requires = "archive", conflicts_with = "include_test")]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StudyCase {
    independent: Experiment,
    shared: Fit,
    members: BTreeMap<String, [Export; 3]>,
    selected: Decisions,
    serving: Vec<serving::Workload>,
}

pub(super) fn check_size(fit: &super::Fit, profile: &Value, local: Option<&Path>) -> Result<()> {
    let payload = 4 * scores::parameter_count(fit.case.dataset, profile, fit.case.shared)? as u64;
    let header = fit
        .model_bytes
        .checked_sub(payload + 8)
        .context("model too small")?;
    ensure!(
        (8..=2_097_152).contains(&header) && header.is_multiple_of(8),
        "wrong deployed byte count"
    );
    if let Some(root) = local {
        let mut size = [0u8; 8];
        fs::File::open(fit.case.model(root))?.read_exact(&mut size)?;
        ensure!(
            u64::from_le_bytes(size) == header,
            "parameter count mismatch"
        );
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    protocol_sha256: String,
    reference_sha256: String,
    cli_sha256: String,
    include_test: bool,
    selection_sha256: String,
    trace_sha256: String,
    cases: Vec<StudyCase>,
}

fn reference() -> Result<super::Study> {
    super::protocol()?;
    let path = Path::new(RESULTS).join(super::FILE);
    ensure!(
        digest(&path)? == super::AUDITED
            && digest(Path::new("benchmarks/shared-ensemble-protocol.md"))? == PROTOCOL,
        "changed protocol or reference study"
    );
    // Only compare digests. No previous prediction or label files are needed.
    document(path)
}

fn joint(d: Dataset) -> Case {
    Case {
        dataset: d,
        seed: SEEDS[0],
        engine: Engine::TabRivet,
        shared: true,
    }
}

impl StudyCase {
    fn files<'a>(
        &'a self,
        root: &Path,
        split: &'static str,
    ) -> Vec<(&'static str, PathBuf, &'a Export)> {
        let ex = &self.independent;
        let dir = self.shared.case.folder(root);
        let mut files = Vec::with_capacity(8);
        for (name, fit) in ["S", "I7", "I123"].into_iter().zip(&ex.fits) {
            files.push((
                name,
                fit.case.folder(root).join(format!("{split}.csv")),
                &fit.exports[split],
            ));
        }
        files.push(("I", ex.dataset.mean_path(root, split), &ex.means[split]));
        for (j, name) in ["H0", "H1", "H2"].into_iter().enumerate() {
            files.push((
                name,
                dir.join(format!("member-{j}-{split}.csv")),
                &self.members[split][j],
            ));
        }
        files.push((
            "H",
            dir.join(format!("{split}.csv")),
            &self.shared.exports[split],
        ));
        files
    }

    fn local_csvs(&self, root: &Path, split: &'static str) -> Result<Csvs> {
        self.files(root, split)
            .into_iter()
            .map(|(name, path, e)| {
                let bytes = fs::read(path)?;
                ensure!(bytes.len() == e.csv_bytes && sha256(bytes.as_slice())? == e.csv_sha256);
                Ok((name, bytes))
            })
            .collect()
    }

    fn read_split(
        &self,
        reader: &mut exports::Reader,
        split: &'static str,
        local: Option<&Path>,
    ) -> Result<Csvs> {
        let ex = &self.independent;
        let rows = ex.design.splits[split].rows;
        // All six pinned splits have different row counts. Only members
        // within this split can share an exact export, so release it at once.
        let mut seen = BTreeMap::new();
        let mut csvs = Csvs::new();
        for (name, path, e) in self.files(local.unwrap_or(Path::new("")), split) {
            let id = &e.csv_sha256;
            if local.is_some() {
                ensure!(digest(&path)? == *id, "changed {}", path.display());
            }
            let bytes = if let Some(previous) = seen.insert(id, name) {
                csvs[previous].clone()
            } else {
                reader.bytes(id, e.csv_bytes, rows, ex.dataset.classes())?
            };
            ensure!(bytes.len() == e.csv_bytes, "conflicting CSV length");
            csvs.insert(name, bytes);
        }
        Ok(csvs)
    }

    fn export(&mut self, run: &Run, root: &Path, split: &'static str) -> Result<Decisions> {
        let ex = &self.independent;
        let dir = self.shared.case.folder(root);
        let input = root.join(ex.dataset.key()).join(format!("{split}.csv"));
        let model = self.shared.case.model(root);
        ensure!(digest(&model)? == self.shared.model_sha256);
        let one = |member: Option<usize>| -> Result<Export> {
            let mut cmd = run.cli.command();
            cmd.arg("predict").arg(&model).arg(&input).args([
                "--threads",
                "1",
                "--batch-size",
                "512",
            ]);
            let output = match member {
                Some(j) => {
                    cmd.arg("--member").arg(j.to_string());
                    dir.join(format!("member-{j}-{split}.csv"))
                }
                None => dir.join(format!("{split}.csv")),
            };
            let (process, report) = worker(cmd.arg("-o").arg(&output))?;
            ensure!(
                report["rows"] == ex.design.splits[split].rows
                    && report["shared_members"] == 3
                    && report["member"] == json!(member)
                    && report["batch_size"] == 512
                    && report["threads"] == 1
                    && report["model_content_sha256"] == json!(self.shared.content_sha256)
                    && report["output"] == json!(output),
                "unexpected shared export"
            );
            collect::record(&output, process)
        };
        let heads = [one(Some(0))?, one(Some(1))?, one(Some(2))?];
        let mean = one(None)?;
        self.members.insert(split.to_owned(), heads);
        self.shared.exports.insert(split.to_owned(), mean);
        self.check(split == "test", Some(root))?;
        Ok(self.scores(split, &self.local_csvs(root, split)?)?.1)
    }

    fn check(&self, test: bool, local: Option<&Path>) -> Result<()> {
        let ex = &self.independent;
        ex.check(false, test, local)?;
        let f = &self.shared;
        ensure!(
            ex.serving.is_empty()
                && ex.selected_mean.trees.is_none()
                && f.case == joint(ex.dataset)
                && ex
                    .fits
                    .iter()
                    .all(|single| single.content_sha256 != f.content_sha256)
                && self.members.len() == 1 + usize::from(test)
                && self.members.len() == f.exports.len(),
            "wrong shared case"
        );
        f.check_selection(local)?;
        for split in scoring_splits(test) {
            let heads = self.members.get(split).context("missing member exports")?;
            let mean = f.exports.get(split).context("missing shared mean")?;
            for e in heads.iter().chain([mean]) {
                e.process.check()?;
                ensure!(e.csv_bytes > 0 && valid_hash(&e.csv_sha256));
            }
        }
        if let Some(root) = local {
            collect::check_fit(root, ex, f)?;
        }
        for fit in ex.fits.iter().chain([f]) {
            check_size(fit, &ex.design.profile, local)?;
        }
        Ok(())
    }

    fn selection(&self) -> Value {
        let ex = &self.independent;
        let fits: Vec<_> = ex
            .fits
            .iter()
            .chain([&self.shared])
            .map(|f| {
                json!({"case":f.case,"epoch":f.selected,"history":f.validation_loss,
                "model":f.model_sha256,"content":f.content_sha256,"bytes":f.model_bytes})
            })
            .collect();
        let csvs: BTreeMap<_, _> = self
            .files(Path::new(""), "validation")
            .into_iter()
            .map(|(name, _, e)| (name, &e.csv_sha256))
            .collect();
        json!({"dataset":ex.dataset,"recipe":ex.design.recipe_sha256,
            "train":ex.design.splits["train"],"validation":ex.design.splits["validation"],
            "fits":fits, "csvs":csvs, "selected":self.selected})
    }

    fn reference_match(&self, prior: &Experiment, split: &str) -> Result<Value> {
        let ex = &self.independent;
        ensure!(
            ex.dataset == prior.dataset && ex.design.splits[split] == prior.design.splits[split]
        );
        let mut status = json!({});
        for ((name, now), old) in ["S", "I7", "I123"]
            .into_iter()
            .zip(&ex.fits)
            .zip(prior.members(Engine::TabRivet)?)
        {
            ensure!(now.case == old.case);
            status[name] = json!(now.exports[split].csv_sha256 == old.exports[split].csv_sha256);
        }
        status["I"] = json!(ex.means[split].csv_sha256 == prior.means[split].csv_sha256);
        Ok(status)
    }
}

impl Study {
    fn selection(&self) -> Value {
        let choices: Vec<_> = self.cases.iter().map(StudyCase::selection).collect();
        json!({"protocol":self.protocol_sha256, "reference":self.reference_sha256,
            "cli":self.cli_sha256,"choices":choices})
    }

    fn check_lock(&self, root: Option<&Path>) -> Result<()> {
        ensure!(
            sha256(serde_json::to_vec_pretty(&self.selection())?.as_slice())?
                == self.selection_sha256,
            "changed validation lock"
        );
        if let Some(root) = root {
            ensure!(
                digest(&root.join("selected.json"))? == self.selection_sha256,
                "changed selection file"
            );
        }
        Ok(())
    }

    fn processes(&self) -> Value {
        Value::Array(self.cases.iter().map(|case| {
            let mut record = collect::processes(std::slice::from_ref(&case.independent))[0].take();
            record["shared"] = json!({"fit":case.shared.process,"mean":case.shared.exports,"members":case.members});
            record
        }).collect())
    }
}

fn measure(test: bool) -> Result<PathBuf> {
    let prior = reference()?;
    let run = Run::new(None, test)?;
    let root = crate::output_dir("shared-ensemble.")?;
    println!("Saving shared comparison in {}", root.display());
    let mut study = Study {
        protocol_sha256: PROTOCOL.into(),
        reference_sha256: super::AUDITED.into(),
        cli_sha256: digest(&run.cli.bin)?,
        include_test: test,
        selection_sha256: String::new(),
        trace_sha256: String::new(),
        cases: Vec::new(),
    };
    for (d, old) in DATASETS.into_iter().zip(&prior.experiments) {
        let independent = collect::validation(&run, &root, d)?;
        let shared = collect::native(&run, &root, &independent, joint(d))?;
        let mut case = StudyCase {
            independent,
            shared,
            members: BTreeMap::new(),
            selected: Decisions::new(),
            serving: Vec::new(),
        };
        case.selected = case.export(&run, &root, "validation")?;
        println!(
            "{d:?} · shared epoch {} · selected {:?} · validation reference {}",
            case.shared.selected,
            case.selected,
            case.reference_match(old, "validation")?
        );
        study.cases.push(case);
    }
    let selected = root.join("selected.json");
    save(&selected, &study.selection())?;
    study.selection_sha256 = digest(&selected)?;
    study.check_lock(Some(&root))?;
    println!("Locked validation choices at {}", study.selection_sha256);
    for case in &mut study.cases {
        let csvs = case.local_csvs(&root, "validation")?;
        for copies in serving::COPIES {
            println!(
                "{:?} · {copies} copies · seven guarded triples",
                case.independent.dataset
            );
            case.serving.push(serving::Workload::collect(
                &run.cli, &root, case, &csvs, copies,
            )?);
        }
    }
    study.check_lock(Some(&root))?;
    ensure!(
        study.cli_sha256 == digest(&run.cli.bin)?,
        "CLI changed during collection"
    );
    if test {
        for case in &mut study.cases {
            collect::held_out(&run, &root, &mut case.independent)?;
            case.export(&run, &root, "test")?;
        }
        study.check_lock(Some(&root))?;
        ensure!(study.cli_sha256 == digest(&run.cli.bin)?);
    }
    save(&root.join("processes.json"), &study.processes())?;
    let dir = &root;
    let files = study.cases.iter().flat_map(|case| {
        scoring_splits(test)
            .flat_map(move |split| case.files(dir, split))
            .map(|(_, path, e)| (path, e.csv_sha256.as_str()))
    });
    study.trace_sha256 = exports::write(&root.join(TRACE), files)?;
    save(&root.join(FILE), &serde_json::to_value(study)?)?;
    Ok(root)
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Value> {
    let prior = reference()?;
    let local = (root != Path::new(RESULTS)).then_some(root);
    let manifest = root.join(FILE);
    ensure!(
        local.is_some() || digest(&manifest)? == AUDITED,
        "changed shared ensemble study"
    );
    let study: Study = document(manifest)?;
    let test = study.include_test;
    ensure!(
        study.protocol_sha256 == PROTOCOL
            && study.reference_sha256 == super::AUDITED
            && valid_hash(&study.cli_sha256)
            && (test || local.is_some())
            && study
                .cases
                .iter()
                .map(|c| c.independent.dataset)
                .eq(DATASETS),
        "wrong shared study"
    );
    for case in &study.cases {
        case.check(test, local)?;
        ensure!(
            case.serving.len() == serving::COPIES.len(),
            "missing validation workload"
        );
    }
    study.check_lock(local)?;
    if local.is_some() {
        let processes: Value = document(root.join("processes.json"))?;
        ensure!(
            processes == study.processes(),
            "changed fit or export measurements"
        );
    }
    let mut reader = exports::Reader::open(&root.join(TRACE), &study.trace_sha256)?;
    let mut datasets = Vec::new();
    for (case, old) in study.cases.iter().zip(&prior.experiments) {
        let ex = &case.independent;
        let d = ex.dataset;
        let mut report = json!({"dataset":d, "primary":d.primary(), "secondary":d.secondary(),
            "costs":case.costs()?, "selected":case.selected, "recommended":null});
        for split in scoring_splits(test) {
            let csvs = case.read_split(&mut reader, split, local)?;
            let (mut scores, decisions) = case.scores(split, &csvs)?;
            let matches = case.reference_match(old, split)?;
            ensure!(
                local.is_some()
                    || matches
                        .as_object()
                        .context("reference")?
                        .values()
                        .all(|v| v == true),
                "published reference mismatch"
            );
            scores["reference_matches"] = matches;
            report[split] = scores;
            if split == "validation" {
                ensure!(decisions == case.selected, "changed validation choices");
                let costs = case
                    .serving
                    .iter()
                    .zip(serving::COPIES)
                    .map(|(w, n)| w.verify(case, &csvs, n, local))
                    .collect::<Result<Vec<_>>>()?;
                report["serving"] = json!(costs);
            } else {
                for (key, pass) in decisions {
                    report["recommended"][&key] = json!(case.selected[&key] && pass);
                }
            }
        }
        datasets.push(report);
    }
    reader.finish()?;
    Ok(json!({"include_test":test, "selection_sha256":study.selection_sha256, "datasets":datasets}))
}

fn print(report: &Value) -> Result<()> {
    println!("S single · I independent · H shared · losses, bytes, times and peak RAM ↓");
    for d in report["datasets"].as_array().context("datasets")? {
        let name = d["dataset"].as_str().context("dataset")?;
        for split in scoring_splits(report["include_test"] == true) {
            let metrics = &d[split]["metrics"];
            for key in ["primary", "secondary"] {
                let metric = d[key].as_str().context("metric")?;
                let [s, i, h] = ["S", "I", "H"].map(|m| quality::number(&metrics[m], metric));
                println!(
                    "{name} · {split} {metric} S {:.6} · I {:.6} · H {:.6}",
                    s?, i?, h?
                );
            }
            println!(
                "  prior native CSV matches {}",
                d[split]["reference_matches"]
            );
        }
        println!(
            "  validation {} · recommended after test {}",
            d["selected"], d["recommended"]
        );
        let peak = |m: &Value| m.as_f64().map_or_else(|| "—".into(), |p| format!("{p:.3}"));
        for mode in ["S", "I", "H"] {
            let c = &d["costs"][mode];
            println!(
                "  {mode} · {} parameters · {} bytes · fit {:.2} ms · peak {} MiB",
                c["parameters"],
                c["best_bytes"],
                quality::number(c, "fit_wall_ms")?,
                peak(&c["fit_peak_mib"])
            );
        }
        for w in d["serving"].as_array().context("serving")? {
            let p = &w["H_vs_I"];
            let time = &p["predict_ms"];
            let rss = &p["peak_mib"];
            println!(
                "  {} rows · I → H · predict {:.3} → {:.3} ms ({:+.2}% paired, {}/6 lower) · peak {} → {} MiB",
                w["rows"],
                quality::number(time, "previous")?,
                quality::number(time, "current")?,
                quality::number(p, "paired_predict_percent")?,
                time["wins"],
                peak(&rss["previous"]),
                peak(&rss["current"])
            );
        }
    }
    Ok(())
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(root) => root,
        None => measure(args.include_test)?,
    };
    let report = verified(&dir)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        Ok(())
    } else {
        print(&report)
    }
}

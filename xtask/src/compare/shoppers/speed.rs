//! Same frozen vote200 model, two release rerank workers. CSV is never timed.
use super::{
    Fit, Study, compact_inputs, digest, invoke, number, read_json, save,
    serving::{Serving, command},
    valid_hash,
};
use crate::compare::trials::{self, SIDES, Trial};
use crate::{build, output_dir, replay::timed};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

const FILE: &str = "native-shopper-speed.json";
const AUDITED: &str = "37350774c0d2e92da3efabe2e6ac7361f705c35420a649837b8d86caf7eff914";
const REFIT: &str = "ad8a717b698e4bfc23546078f63cd86417bf7536bde2148b9c76a69d995360cf";

#[derive(clap::Args)]
pub struct Args {
    /// Separate copy of the former release rerank executable.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Archived seed-42 k200 best.safetensors. Otherwise refit once.
    #[arg(long, requires = "previous")]
    model: Option<PathBuf>,
    /// Verify and summarize published samples offline.
    #[arg(long)]
    archive: bool,
}

#[derive(Serialize, Deserialize)]
struct Evidence {
    previous_sha256: String,
    current_sha256: String,
    model_file_sha256: String,
    refit: Option<Fit>,
    cases: [Case; 2],
}

#[derive(Serialize, Deserialize)]
struct Case {
    csv: [Value; 2], // SIDES order, independent of timed order
    samples: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    result: Value,
}

fn refit(root: &Path, study: &Study) -> Result<Fit> {
    let cli = build("tabrivet", true)?;
    let playbook = build("playbook", true)?;
    invoke(
        Command::new(playbook)
            .args(["--only", "retail", "--shopper-votes", "--prepare"])
            .arg(root),
    )?;
    let inputs = json!({"train": study.inputs["train"], "validation": study.inputs["validation"]});
    super::fit(&cli, root, "k200", 42, &inputs)
}

fn measure([previous, current]: [&Path; 2], model: &Path, pool: Option<usize>) -> Result<Case> {
    let reference = |bin| invoke(&mut command(bin, model, pool, "csv"));
    let csv = [reference(previous)?, reference(current)?];
    let mut samples = vec![];
    for (round, side) in trials::schedule(&SIDES) {
        let bin = if side == SIDES[0] { previous } else { current };
        let mut job = timed(&command(bin, model, pool, "sparse"), None, 0)?;
        samples.push(Sample {
            trial: Trial::new(round, side, &job)?,
            result: job["result"].take(),
        });
    }
    Ok(Case { csv, samples })
}

fn collect(args: Args, study: &Study, root: &Path) -> Result<Evidence> {
    let path = args.previous.context("missing --previous")?;
    let previous = path.canonicalize()?;
    let previous_sha256 = digest(&previous)?;
    let current = build("rerank", true)?;
    let current_sha256 = digest(&current)?;
    ensure!(
        previous_sha256 != current_sha256 && digest(&previous)? == previous_sha256,
        "supply a distinct former release binary outside the build directory"
    );
    let data = root.join("data");
    let (model, refit) = match args.model {
        Some(path) => (path, None),
        None => {
            let fit = refit(&data, study)?;
            (super::model(&data, &fit), Some(fit))
        }
    };
    let model_file_sha256 = digest(&model)?;
    let bins = [previous.as_path(), current.as_path()];
    let case = |source: &Serving| measure(bins, &model, source.pool);
    let cases = [case(&study.serving[0])?, case(&study.serving[1])?];
    ensure!(
        digest(&previous)? == previous_sha256
            && digest(&current)? == current_sha256
            && digest(&model)? == model_file_sha256
            && compact_inputs("retail", false)? == study.compact_sha256,
        "binary, model or retail inputs changed during collection"
    );
    Ok(Evidence {
        previous_sha256,
        current_sha256,
        model_file_sha256,
        refit,
        cases,
    })
}

impl Case {
    fn check(&self, source: &Serving, fit: &Fit, exact: bool) -> Result<trials::Comparison> {
        let [reference, current] = &self.csv;
        let archived = &source.reports[1];
        let metrics = &reference["validation"];
        ensure!(
            reference["model_content_sha256"] == fit.identity.model_content_sha256
                && reference["ranking_sha256"].as_str().is_some_and(valid_hash),
            "expected seed-42 k200 model and scored list hash"
        );
        if exact {
            ensure!(
                reference["ranking_sha256"] == archived["ranking_sha256"]
                    && metrics == &archived["validation"],
                "archived ranking or metrics changed"
            );
        }
        for key in ["rows", "groups", "positive_rows", "skipped_zero_gain"] {
            ensure!(metrics[key] == archived["validation"][key], "changed {key}");
        }
        let at = &metrics["at_k"][0];
        ensure!(metrics["kind"] == "ranking" && at["k"] == 10);
        ensure!(at["returned"] == archived["validation"]["at_k"][0]["returned"]);
        for (key, name) in [("ndcg_at_10", "ndcg"), ("mrr_at_10", "mrr")] {
            ensure!((0.0..=1.).contains(&number(&metrics[key])?) && metrics[key] == at[name]);
            ensure!(source.pool.is_some() || metrics[key] == fit.validation[key]);
        }
        let verify = |r: &Value, method: &str| -> Result<()> {
            ensure!(
                r["method"] == method
                    && r.get("pool") == Some(&json!(source.pool))
                    && r["products"] == 128
                    && r["batch_size"] == 128
                    && r["validation_days"] == json!([243, 304])
                    && r["network_rows"] == source.rows
                    && r["csv_bytes"]
                        .as_u64()
                        .is_some_and(|n| (n > 0) == (method == "csv")),
                "wrong {method} workload"
            );
            for key in [
                "model_content_sha256",
                "ranking_sha256",
                "validation",
                "first_shopper",
            ] {
                ensure!(r[key] == reference[key], "{method} differs from CSV: {key}");
            }
            Ok(())
        };
        verify(reference, "csv")?;
        verify(current, "csv")?;
        let mut observations = vec![];
        for (i, sample) in self.samples.iter().enumerate() {
            verify(&sample.result, "sparse")
                .with_context(|| format!("sample {i} · {}", sample.trial.mode()))?;
            observations.push((&sample.trial, number(&sample.result["rank_seconds"])?));
        }
        trials::compare(observations.into_iter())
    }
}

fn check(e: &Evidence, study: &Study) -> Result<[trials::Comparison; 2]> {
    ensure!(
        e.previous_sha256 != e.current_sha256
            && valid_hash(&e.previous_sha256)
            && valid_hash(&e.current_sha256)
            && valid_hash(&e.model_file_sha256)
    );
    let archived = &study.fits[3];
    let fit = e.refit.as_ref().unwrap_or(archived);
    fit.identity.check()?;
    ensure!(fit.design == "k200" && fit.seed == 42 && fit.recipe_sha256 == archived.recipe_sha256);
    if let Some(local) = &e.refit {
        local.process.check()?;
        ensure!(local.test.is_none() && local.epochs <= 10);
        ensure!((1..=local.epochs).contains(&local.best_epoch));
        ensure!(local.fit_seconds > 0. && local.fit_seconds <= local.process.wall_seconds);
        for key in ["kind", "rows", "groups", "skipped_zero_gain"] {
            ensure!(local.validation[key] == archived.validation[key]);
        }
    }
    let exact = fit.identity.model_content_sha256 == archived.identity.model_content_sha256;
    let [full, text] = &study.serving;
    Ok([
        e.cases[0].check(full, fit, exact).context("full catalog")?,
        e.cases[1].check(text, fit, exact).context("text top-50")?,
    ])
}

pub(in crate::compare) fn archived(
    dir: &Path,
    study: &Study,
) -> Result<[[trials::Comparison; 2]; 2]> {
    let read = |name: &str, hash: &str| -> Result<Evidence> {
        let file = dir.join(name);
        ensure!(
            digest(&file)? == hash,
            "changed shopper timing study: {name}"
        );
        Ok(serde_json::from_value(read_json(&file)?)?)
    };
    let saved = read(FILE, AUDITED)?;
    let repeat = read("native-shopper-refit.json", REFIT)?;
    ensure!(
        saved.refit.is_none()
            && saved.previous_sha256 == study.rerank_sha256
            && saved.previous_sha256 == repeat.previous_sha256
            && saved.current_sha256 == repeat.current_sha256
            && repeat
                .refit
                .as_ref()
                .is_some_and(|f| f.identity == study.fits[3].identity)
    );
    Ok([check(&saved, study)?, check(&repeat, study)?])
}

pub fn run(args: Args) -> Result<()> {
    let dir = Path::new("benchmarks/results");
    let study = super::archived(dir)?;
    let print = |label: &str, id: &str, stats: [trials::Comparison; 2]| {
        println!("Validation · k200 seed 42 · {label} · {id}");
        for ((name, source), cost) in ["Full catalog", "Text top-50"]
            .into_iter()
            .zip(&study.serving)
            .zip(stats)
        {
            println!("{name} · {} network rows", source.rows);
            cost.print("rank");
        }
    };
    let original = &study.fits[3];
    if args.archive {
        let [saved, repeat] = archived(dir, &study)?;
        print(
            "archived model",
            &original.identity.model_content_sha256,
            saved,
        );
        print(
            "independent refit",
            &original.identity.model_content_sha256,
            repeat,
        );
        return Ok(());
    }
    let root = output_dir("shopper-speed.")?;
    let e = collect(args, &study, &root)?;
    let stats = check(&e, &study)?;
    let file = root.join(FILE);
    save(&file, &serde_json::to_value(&e)?)?;
    println!("Saved {}", file.display());
    let fit = e.refit.as_ref().unwrap_or(original);
    let id = &fit.identity.model_content_sha256;
    let label = if id == &original.identity.model_content_sha256 {
        "archived identity"
    } else {
        "local refit · CSV parity only"
    };
    print(label, id, stats);
    Ok(())
}

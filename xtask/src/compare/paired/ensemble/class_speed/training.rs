//! Replay tune's nine independent epoch decisions and the two calibrated
//! shared fits. Only validation (selection for shared models) is served.
use super::super::{Case, Dataset, Engine, Plan, SEEDS, design, fit, inputs, temperature::Fits};
use crate::compare::{
    calls::json_digest, class_session::JOBS, digest, paired::sections, read_json, valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path};

// The search ID includes absolute input paths, so it is specific to the
// training host. Verify all three seed receipts against that host's plan.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Search {
    version: u8,
    fits: usize,
    plan_sha256: String,
}

impl Search {
    fn result(&self, seed: u64, text: &str) -> Result<Value> {
        ensure!(
            self.version == 1 && self.fits == SEEDS.len() && valid_hash(&self.plan_sha256),
            "unexpected tune search"
        );
        let id = json_digest(&(self, 1, seed))?;
        // Preserve the trainer's field order and exact JSON float spelling.
        // Parsing to Value and serializing again would sort the keys.
        let (result, suffix) = text
            .strip_prefix("{\"result\":")
            .and_then(|s| s.rsplit_once(",\"binding_sha256\":"))
            .context("invalid tune receipt")?;
        let binding = super::sha256(format!("[\"{id}\",{result}]").as_bytes())?;
        ensure!(
            suffix == format!("\"{binding}\"}}"),
            "wrong tune receipt for seed {seed}"
        );
        Ok(serde_json::from_str(result)?)
    }
}

#[test]
fn receipts_belong_to_one_search_and_seed() -> Result<()> {
    let mut search = Search {
        version: 1,
        fits: 3,
        plan_sha256: "ab200e260e6ea85750a09241d054ca721000118f749e0dd108b631b22856cbcf".into(),
    };
    let text = r#"{"result":{"epoch":11,"elapsed_seconds":0.25},"binding_sha256":"b85c3f39a9d00c58b28de777a2068971358118ed1f3a6ea0dec5f279d72d2f2f"}"#;
    assert_eq!(search.result(42, text)?["epoch"], 11);
    assert!(search.result(7, text).is_err());
    assert!(search.result(42, &text.replace("11,", "12,")).is_err());
    search.plan_sha256 = "0".repeat(64);
    assert!(search.result(42, text).is_err());
    Ok(())
}

#[derive(PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Network {
    seed: u64,
    selected: usize,
    validation_loss: Vec<f64>,
    content_sha256: String,
    file_sha256: String,
}

#[derive(PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Series {
    dataset: String,
    inputs: Value,
    model: Value,
    training: Value,
    networks: [Network; 3],
}

fn numeric(dataset: Dataset) -> Case {
    Case {
        dataset,
        seed: SEEDS[0],
        engine: Engine::TabRivet,
        shared: false,
    }
}

fn visitors() -> sections::Case {
    sections::Case {
        engine: Engine::TabRivet,
        policy: sections::Policy::Visitor,
        seed: SEEDS[0],
    }
}

impl Series {
    fn read<C: Plan>(root: &Path, dataset: &str, case: C) -> Result<Self> {
        let dir = root.join(dataset);
        let search: Search = serde_json::from_slice(&fs::read(dir.join("search.json"))?)?;
        let report = read_json(&dir.join("report.json"))?;
        let trial = &report["leaderboard"][0];
        let runs = trial["runs"].as_array().context("missing tune runs")?;
        let inputs = &report["inputs"];
        ensure!(
            report["metric"] == "log_loss"
                && report.get("sampling").is_none()
                && report["leaderboard"]
                    .as_array()
                    .is_some_and(|v| v.len() == 1)
                && trial["number"] == 1
                && trial["drop_features"] == json!([])
                && runs.len() == SEEDS.len()
                && report["selected_model"] == runs[0]["model"]
                && trial["training"] == case.settings(),
            "unexpected {dataset} recipe or selection"
        );
        let rows = inputs["validation"]["rows"]
            .as_u64()
            .context("validation rows")?;
        let training_rows = inputs["train"]["rows"].as_u64().context("training rows")?;
        let steps = training_rows.div_ceil(
            trial["training"]["batch_size"]
                .as_u64()
                .context("batch size")?,
        );
        let patience: usize = serde_json::from_value(trial["training"]["patience"].clone())?;
        let mut networks = Vec::new();
        for (run, seed) in runs.iter().zip(SEEDS) {
            let folder = format!("trial-001/seed-{seed}");
            let base = dir.join(&folder);
            let result = search.result(seed, &fs::read_to_string(base.join("result.json"))?)?;
            let text = fs::read_to_string(base.join("metrics.jsonl"))?;
            let event = |line: Option<&str>| -> Result<Value> {
                Ok(serde_json::from_str(line.context("empty fit log")?)?)
            };
            let first = event(text.lines().next())?;
            let last = event(text.lines().next_back())?;
            let losses = fit::Fit::<C, ()>::epoch_losses(case, text.lines(), steps, rows)?;
            let selected = serde_json::from_value(run["best_epoch"].clone())?;
            case.check_epochs(selected, &losses)?;
            let processed = training_rows
                .checked_mul(losses.len() as u64)
                .context("invalid training count")?;
            let status = if losses.len() == selected + patience {
                "early_stopped"
            } else {
                "completed"
            };
            let path = Path::new(run["model"].as_str().context("tune model")?);
            ensure!(
                run["seed"] == seed
                    && run.get("recovery").is_none()
                    && path.ends_with(Path::new(dataset).join(&folder).join("best.safetensors"))
                    && first
                        == json!({"event":"start","seed":seed,"device":"cpu","inputs":inputs,"warm_start":false})
                    && last["event"] == "stop"
                    && last["epoch"] == losses.len()
                    && last["updates"] == steps * losses.len() as u64
                    && last["rows_processed"] == processed
                    && last["rows_in_epoch"] == 0
                    && last["status"] == status
                    && last["elapsed_seconds"] == run["elapsed_seconds"]
                    && result["elapsed_seconds"] == run["elapsed_seconds"]
                    && result["inputs"] == *inputs
                    && result["best"]["epoch"] == selected
                    && result["best"]["metrics"] == run["metrics"]
                    && run["metrics"]["rows"] == rows
                    && run["score"] == losses[selected - 1]
                    && run["metrics"]["log_loss"] == run["score"]
                    && run["completed_epochs"] == losses.len()
                    && result["completed_epochs"] == losses.len(),
                "inconsistent {dataset} seed {seed} training records"
            );
            networks.push(Network {
                seed,
                selected,
                validation_loss: losses,
                content_sha256: serde_json::from_value(result["content_sha256"].clone())?,
                file_sha256: digest(&base.join("best.safetensors"))?,
            });
        }
        let scores = networks.iter().map(|n| n.validation_loss[n.selected - 1]);
        let mean = scores.clone().sum::<f64>() / SEEDS.len() as f64;
        let variance = scores.map(|score| (score - mean).powi(2)).sum::<f64>() / SEEDS.len() as f64;
        ensure!(
            trial["mean_score"] == mean && trial["stddev"] == variance.sqrt(),
            "wrong {dataset} leaderboard scores"
        );
        Ok(Self {
            dataset: dataset.into(),
            inputs: inputs.clone(),
            model: trial["model"].clone(),
            training: trial["training"].clone(),
            networks: networks.try_into().ok().context("missing fit")?,
        })
    }

    fn check(&self, case: impl Plan, dataset: &str, target: &str, model: &Value) -> Result<()> {
        let base = Path::new("examples").join(dataset);
        ensure!(
            self.dataset == dataset
                && self.training == case.settings()
                && self.model == *model
                && self.inputs == inputs(&base, false, target)?.0,
            "wrong {dataset} data or recipe"
        );
        for (network, seed) in self.networks.iter().zip(SEEDS) {
            ensure!(
                network.seed == seed
                    && valid_hash(&network.content_sha256)
                    && valid_hash(&network.file_sha256),
                "wrong seed or model"
            );
            case.check_epochs(network.selected, &network.validation_loss)?;
        }
        Ok(())
    }

    fn models(&self, matrix: &str) -> [Value; 2] {
        [1, 3].map(|n| {
            let nets = &self.networks[..n];
            json!({"dataset":self.dataset,"inputs":self.inputs,"fitted_sha256":matrix,
                "epochs":nets.iter().map(|x|x.selected).collect::<Vec<_>>(),
                "model_sha256":nets.iter().map(|x|&x.content_sha256).collect::<Vec<_>>()})
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Training {
    independent: [Series; 3],
    pub scaled: Fits,
}

impl Training {
    fn read_series(root: &Path) -> Result<[Series; 3]> {
        Ok([
            Series::read(root, "spam", numeric(Dataset::Spam))?,
            Series::read(root, "digits", numeric(Dataset::Digits))?,
            Series::read(root, "msnbc", visitors())?,
        ])
    }

    pub fn read(root: &Path) -> Result<Self> {
        Ok(Self {
            independent: Self::read_series(root)?,
            scaled: Fits::read(&root.join("scaled"))?,
        })
    }

    pub fn independent_files(&self) -> impl Iterator<Item = (&str, u64, &str)> {
        self.independent.iter().flat_map(|series| {
            series
                .networks
                .iter()
                .map(move |n| (series.dataset.as_str(), n.seed, n.file_sha256.as_str()))
        })
    }

    pub fn check(&self, local: Option<&Path>) -> Result<Value> {
        if let Some(root) = local {
            ensure!(
                Self::read_series(root)? == self.independent,
                "changed tune fits"
            );
        }
        let mut models = Vec::with_capacity(JOBS.len());
        for (series, d) in self
            .independent
            .iter()
            .zip([Dataset::Spam, Dataset::Digits])
        {
            let design = design::build(d, false)?;
            series.check(numeric(d), d.key(), d.target(), &design.profile["model"])?;
            models.extend(series.models(&design.splits["validation"].matrix_sha256));
        }
        let news = &self.independent[2];
        news.check(visitors(), "msnbc", "next", &json!({"width":32,"blocks":1}))?;
        models.extend(news.models(&sections::validation_matrix()?));
        let shared = self
            .scaled
            .check(local.map(|p| p.join("scaled")).as_deref(), true)?;
        for i in 0..2 {
            let m = &shared["models"][i];
            models.push(json!({"dataset":m["dataset"], "inputs":m["inputs"],
                "fitted_sha256":m["fitted_sha256"],"epochs":[m["epoch"]],
                "model_sha256":[m["content_sha256"]],"sidecar_sha256":m["sidecar_sha256"],
                "temperature":m["temperature"]}));
        }
        let mut ids = BTreeSet::new();
        for (m, (dataset, mode, rows, _)) in models.iter_mut().zip(JOBS) {
            m["mode"] = mode.into();
            ensure!(m["dataset"] == dataset && m["inputs"]["validation"]["rows"] == rows);
            if mode != "solo" {
                for model in m["model_sha256"].as_array().context("model ids")? {
                    ensure!(
                        ids.insert(model.as_str().context("content hash")?.to_ascii_lowercase()),
                        "expected eleven different model contents"
                    );
                }
            }
        }
        Ok(
            json!({"cli_sha256":self.scaled.cli_sha256,"seeds":SEEDS,"models":models,
            "independent":self.independent}),
        )
    }
}

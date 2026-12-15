//! Validate the original experiment, all three equal-budget grids and the
//! later rehearsal independently of any holdout artifacts.
use super::*;

fn settings() -> Value {
    json!({
        "links":LINKS, "top_k":POOL, "half_life_days":HALF_LIFE,
        "max_bytes":BUDGET, "rules":RULES, "grid":GRID, "methods":METHODS,
        "criterion":"mean_buyer_ndcg_at_10", "windows":[121,182], "horizon":61,
        "catalog_size":2877, "bootstrap_draws":pairs::DRAWS, "seed":pairs::SEED,
    })
}

fn source() -> Result<Value> {
    let path = Path::new(RESULTS).join("native-repeats.json");
    ensure!(
        digest(Path::new("benchmarks/decay-protocol.md"))? == PLAN && digest(&path)? == CONTROL,
        "changed decay plan or repeat controls"
    );
    read_json(&path)
}

fn inputs(reference: &Value, local: bool) -> Result<[Value; 2]> {
    let mut inputs = [Value::Null, Value::Null];
    for (i, dir) in INPUTS.into_iter().enumerate() {
        let r = &reference["cases"][i];
        if local || i == 0 {
            let dir = Path::new(dir);
            ensure!(
                dir.is_dir(),
                "prepare {} with cargo xtask retail --all-items",
                dir.display()
            );
            for name in ["catalog", "events"] {
                ensure!(
                    digest(&dir.join(format!("{name}.csv")))? == r[format!("{name}_sha256")],
                    "changed {name} in {}",
                    dir.display()
                );
            }
        }
        inputs[i] = json!({"products":WIDTHS[i],"catalog_sha256":r["catalog_sha256"],"events_sha256":r["events_sha256"]});
    }
    Ok(inputs)
}

type Means = [[f64; GRID.len()]; RULES.len()];

fn choose(windows: &[Value; 2]) -> Result<(Means, [f32; 3])> {
    let mut means = [[0.; GRID.len()]; RULES.len()];
    for window in windows {
        for (rule, row) in RULES.into_iter().zip(&mut means) {
            let runs = window["grid"][rule].as_array().context("missing grid")?;
            ensure!(runs.len() == GRID.len(), "incomplete weight grid");
            for (j, trial) in runs.iter().enumerate() {
                ensure!(
                    trial["weight"] == json!(GRID[j])
                        && hash(&trial["candidates_sha256"])
                        && hash(&trial["ranked_sha256"]),
                    "invalid weight or result"
                );
                row[j] += number(&trial["ndcg"])? / 2.;
            }
            ensure!(
                runs[0] == window["grid"]["count"][0],
                "different zero bonus"
            );
        }
    }
    let weights = means.map(|row| {
        let index = (1..GRID.len()).fold(0, |best, j| if row[j] > row[best] { j } else { best });
        GRID[index]
    });
    Ok((means, weights))
}

fn same_window(w: &Value, control: &Value) -> Result<()> {
    for key in ["days", "graph", "graph_sha256", "history", "window_sha256"] {
        ensure!(w[key] == control[key], "changed repeat window: {key}");
    }
    for key in ["history_sha256", "decay_sha256", "scale_sha256"] {
        ensure!(hash(&w[key]), "missing {key}");
    }
    // Even the oldest December weight remains positive for these windows.
    ensure!(w["affinity"] == w["history"], "different affinity support");
    Ok(())
}

fn check_rehearsal(w: &Value, r: &Value, weights: [f32; 3]) -> Result<()> {
    let control = &r["windows"][2];
    same_window(w, control)?;
    ensure!(w["weights"] == json!(weights) && r["chosen_weight"] == 1.);
    let selected = GRID
        .iter()
        .position(|&v| v == weights[0])
        .context("invalid weight")?;
    for (name, j) in [
        ("votes", 0),
        ("count_one", 4),
        ("history", 5),
        ("count", selected),
    ] {
        let result = &w["methods"][name];
        let expected = &control["rows"][j];
        ensure!(
            result["candidates_sha256"] == expected["candidates_sha256"]
                && result["ranked_sha256"] == expected["outcome"]["ranked_sha256"]
                && result["report"] == expected["outcome"]["report"],
            "different {name} scores, IDs or metrics"
        );
    }
    let reserved = &w["methods"]["reserved"];
    ensure!(
        reserved["ranked_sha256"] == r["reserved"]["ranked_sha256"]
            && reserved["report"] == r["reserved"]["report"],
        "different reserved positions"
    );
    for method in METHODS {
        let m = &w["methods"][method];
        ensure!(
            hash(&m["ranked_sha256"]) && (method == "reserved" || hash(&m["candidates_sha256"]))
        );
        number(&m["report"]["recommendations"]["ranking"]["ndcg_at_10"])?;
    }
    Ok(())
}

impl Lock {
    pub(super) fn check_inputs(&self) -> Result<()> {
        ensure!(
            self.inputs == inputs(&source()?, true)?,
            "different Retail inputs"
        );
        Ok(())
    }

    pub(super) fn select(bin: &Path) -> Result<Self> {
        let reference = source()?;
        let ids = inputs(&reference, true)?;
        let worker_sha256 = digest(bin)?;
        let selection = serde_json::from_value(invoke(&mut command(bin, 1, "select"))?)?;
        let (means, weights) = choose(&selection)?;
        let rehearse = |i| invoke(command(bin, i, "rehearse").arg(weight_arg(weights)));
        let rehearsal = [rehearse(0)?, rehearse(1)?];
        ensure!(
            ids == inputs(&reference, true)? && worker_sha256 == digest(bin)?,
            "study inputs changed"
        );
        Ok(Self {
            protocol_sha256: PLAN.into(),
            control_sha256: CONTROL.into(),
            worker_sha256,
            settings: settings(),
            inputs: ids,
            selection,
            means,
            weights,
            rehearsal,
        })
    }

    pub(super) fn read(dir: &Path) -> Result<Self> {
        let reference = source()?;
        let lock: Self = serde_json::from_value(read_json(&dir.join(LOCK))?)?;
        let audited = Path::new(RESULTS).join(LOCK);
        ensure!(
            digest(&audited)? == AUDITED_LOCK,
            "published selection changed"
        );
        let mut expected: Self = serde_json::from_value(read_json(&audited)?)?;
        // Local builds can have a different binary hash. The frozen scores,
        // digests and decisions must still agree before scoring new labels.
        expected.worker_sha256.clone_from(&lock.worker_sha256);
        ensure!(
            expected == lock,
            "selection differs from the pre-holdout lock"
        );
        ensure!(
            lock.protocol_sha256 == PLAN
                && lock.control_sha256 == CONTROL
                && valid_hash(&lock.worker_sha256)
                && lock.settings == settings()
                && lock.inputs == inputs(&reference, false)?,
            "changed decay settings, inputs or plan"
        );
        ensure!(
            choose(&lock.selection)? == (lock.means, lock.weights),
            "selection does not match early NDCG"
        );
        for (j, w) in lock.selection.iter().enumerate() {
            let control = &reference["cases"][1]["report"]["windows"][j];
            same_window(w, control)?;
            for (k, trial) in w["grid"]["count"].as_array().unwrap().iter().enumerate() {
                let prior = &control["rows"][k];
                let r = &prior["outcome"];
                ensure!(
                    trial["candidates_sha256"] == prior["candidates_sha256"]
                        && trial["ranked_sha256"] == r["ranked_sha256"]
                        && trial["ndcg"] == r["report"]["recommendations"]["ranking"]["ndcg_at_10"],
                    "early count baseline changed"
                );
            }
        }
        for (i, w) in lock.rehearsal.iter().enumerate() {
            check_rehearsal(w, &reference["cases"][i]["report"], lock.weights)?;
        }
        Ok(lock)
    }
}

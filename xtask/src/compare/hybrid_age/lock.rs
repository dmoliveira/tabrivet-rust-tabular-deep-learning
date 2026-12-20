//! Bind each control to the original window, scoring implementation and
//! catalog. August incoming shoppers are an ID partition, not every other row.
use super::*;

const PLAN: &str = "f1135c46ae708f13f5a81974b5dfc3536439e1aa8cac28b4c8f6e8687bec5602";
const AUDITED: &str = "b73767be6b196dbbb13e9eaa9f6f9fe39a7746139ca374af692e49e29b552850";
const SOURCES: [(&str, &str); 4] = [
    (
        "native-index.json",
        "dac6566039d657e2e2836d672e8a21a11d1f8fe811c76d3c86a2d831ae95e04f",
    ),
    (
        "native-related.json",
        "614d7c32f60163e60bbea45246992000c7ce26c8c0f53c6e2e8d72cc982287de",
    ),
    (
        "native-requests.json",
        "79bd27f5d712b4ca86dc0df184cef17e133589b55ca23f1097eff177528582f2",
    ),
    (
        "native-decay-lock.json",
        "4b4e57964d96a33de25de7270af998d63ffc5f654195b9b8bf8ae1f317e550e1",
    ),
];

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Lock {
    protocol_sha256: String,
    controls: Value,
    pub worker_sha256: String,
    settings: Value,
    inputs: [Value; 2],
    pub rehearsal: [[Value; WINDOWS.len()]; CASES.len()],
}

fn settings() -> Value {
    json!({
        "products":WIDTHS, "cohorts":["all","incoming"], "methods": RULES.map(Rule::name),
        "windows":WINDOWS, "final":FINAL, "horizon":HORIZON, "half_life_days":HALF_LIFE,
        "terms":TERMS, "links":LINKS, "min_shared":1, "top_k":POOL, "rank_constant":CONSTANT,
        "fusion":[1,1], "exclude_seen":false, "max_bytes":BUDGET, "threads":1,
        "draws":DRAWS, "seed":SEED, "passes":PASSES, "orders":ORDERS, "cycles":2,
    })
}

fn sources() -> Result<[Value; 4]> {
    ensure!(
        digest(Path::new("benchmarks/hybrid-age-protocol.md"))? == PLAN,
        "changed protocol"
    );
    let mut sources = [const { Value::Null }; 4];
    for (out, (name, sha)) in sources.iter_mut().zip(SOURCES) {
        let path = Path::new(RESULTS).join(name);
        ensure!(digest(&path)? == sha, "changed control: {name}");
        *out = read_json(&path)?;
    }
    Ok(sources)
}

fn check_input(catalog: usize, input: &Value) -> Result<()> {
    let dir = purchases::input_dir(catalog)?;
    ensure!(
        dir.is_dir(),
        "prepare {} with cargo xtask retail --all-items",
        dir.display()
    );
    for key in ["catalog", "events"] {
        ensure!(
            digest(&dir.join(format!("{key}.csv")))? == input[format!("{key}_sha256")],
            "changed {key} in {}",
            dir.display()
        );
    }
    Ok(())
}

/// Used for the three rehearsals and again for the final comparison.
pub(super) fn check_window(w: &Value, case: usize, day: u32) -> Result<()> {
    let (catalog, cohort) = CASES[case];
    let width = WIDTHS[catalog];
    let h = &w["history"];
    ensure!(
        w["days"] == json!([day, day + HORIZON])
            && w["cohort"] == cohort.name()
            && w["affinity"] == *h
            && h["columns"] == width
            && w["reference"]["columns"] == width
            && w["graph"]["rows"] == width
            && w["graph"]["columns"] == width
            && w["text"]["rows"] == width
            && w["labels"]["rows"] == h["rows"]
            && w["labels"]["columns"] == width
            && w["extra_bytes"] == h["sparse_bytes"]
            && count(&w["index_bytes"])? <= BUDGET as u64
            && count(&w["full_affinity_bytes"])? <= BUDGET as u64,
        "wrong {width}-item population or clock"
    );
    for key in [
        "window",
        "queries",
        "text",
        "reference",
        "history",
        "graph",
        "decay",
    ] {
        ensure!(hash(&w[format!("{key}_sha256")]), "missing {key} checksum");
    }
    for input in ["count", "decay"] {
        for source in ["text", "buyers"] {
            ensure!(
                hash(&w["sources"][input][source]),
                "missing materialized {input} {source}"
            );
        }
    }
    for name in RULES.map(Rule::name) {
        let m = &w["methods"][name];
        let r = &m["report"]["recommendations"]["ranking"];
        ensure!(
            hash(&m["candidates_sha256"])
                && hash(&m["ranked_sha256"])
                && r["groups"] == h["rows"]
                && r["positive_rows"] == w["labels"]["nonzero"]
                && count(&r["groups"])? > count(&r["skipped_zero_gain"])?
                && count(&r["rows"])? <= POOL as u64 * count(&r["groups"])?
                && r["at_k"][0]["k"] == 10
                && r["at_k"][1]["k"] == POOL,
            "missing {name} results or wrong ranking population"
        );
    }
    Ok(())
}

pub(super) fn check_partition(all: &Value, incoming: &Value) -> Result<()> {
    let h = &all["history"];
    ensure!(
        all["queries_sha256"] == all["window_sha256"]
            && all["reference_sha256"] == all["history_sha256"]
            && all["reference"] == *h
            && all["extra_bytes"] == all["full_affinity_bytes"]
            && [
                "days",
                "window_sha256",
                "text_sha256",
                "text",
                "full_affinity_bytes"
            ]
            .into_iter()
            .all(|key| all[key] == incoming[key]),
        "different catalog or prefix across cohorts"
    );
    for field in ["rows", "nonzero"] {
        ensure!(
            count(&h[field])?
                == count(&incoming["history"][field])? + count(&incoming["reference"][field])?,
            "incomplete partition: {field}"
        );
    }
    Ok(())
}

fn august(w: &Value, case: usize, sources: &[Value; 4]) -> Result<()> {
    let (c, cohort) = CASES[case];
    let original = &sources[0]["studies"][c]["results"][0]["report"];
    let related = &sources[1]["studies"][c]["results"][0]["report"];
    let requests = &sources[2]["studies"][c]["report"];
    let (expected, graph) = match cohort {
        Cohort::All => {
            ensure!(
                w["history"] == original["history"]
                    && w["index_bytes"] == original["index_bytes"]
                    && related["neighbors"] == LINKS
                    && related["min_shared"] == 1
            );
            (original, related)
        }
        Cohort::Incoming => {
            ensure!(
                w["history"] == requests["queries"]
                    && w["reference"] == requests["reference"]
                    && w["queries_sha256"] == requests["queries_sha256"]
            );
            (requests, requests)
        }
    };
    let m = &w["methods"]["count"];
    ensure!(
        w["window_sha256"] == expected["window_sha256"]
            && w["graph_sha256"] == graph["graph_sha256"]
            && w["labels"] == expected["labels"]
            && m["candidates_sha256"] == expected["candidates_sha256"]
            && m["report"]["recommendations"] == expected["quality"]
            && expected["candidates"]["nonzero"] == [129538, 65345, 156550, 78267][case],
        "changed August Count control: {} {}",
        WIDTHS[c],
        cohort.name()
    );
    Ok(())
}

impl Lock {
    pub(super) fn check_inputs(&self) -> Result<()> {
        for (i, input) in self.inputs.iter().enumerate() {
            check_input(i, input)?;
        }
        Ok(())
    }

    pub(super) fn rehearse(bin: &Path) -> Result<Self> {
        let inputs: [Value; 2] = serde_json::from_value(sources()?[3]["inputs"].take())?;
        for (i, input) in inputs.iter().enumerate() {
            check_input(i, input)?;
        }
        let worker_sha256 = digest(bin)?;
        let mut rehearsal: [[Value; WINDOWS.len()]; CASES.len()] = Default::default();
        for (case, windows) in rehearsal.iter_mut().enumerate() {
            *windows = serde_json::from_value(invoke(&mut command(bin, case, "rehearse")?)?)?;
        }
        let lock = Self {
            protocol_sha256: PLAN.into(),
            controls: json!(SOURCES),
            worker_sha256,
            settings: settings(),
            inputs,
            rehearsal,
        };
        lock.check_inputs()?;
        ensure!(
            digest(bin)? == lock.worker_sha256,
            "changed rehearsal worker"
        );
        Ok(lock)
    }

    pub(super) fn read(dir: &Path) -> Result<Self> {
        let refs = sources()?;
        let lock: Self = serde_json::from_value(read_json(&dir.join(LOCK))?)?;
        let published = Path::new(RESULTS).join(LOCK);
        ensure!(
            digest(&published)? == AUDITED,
            "published rehearsal changed"
        );
        let mut expected: Self = serde_json::from_value(read_json(&published)?)?;
        // A local release build can differ. All settings, reference identities,
        // scored pools and metrics must still match before final scoring.
        expected.worker_sha256.clone_from(&lock.worker_sha256);
        ensure!(
            lock == expected
                && lock.protocol_sha256 == PLAN
                && lock.controls == json!(SOURCES)
                && lock.settings == settings()
                && valid_hash(&lock.worker_sha256)
                && json!(lock.inputs) == refs[3]["inputs"],
            "changed hybrid settings, plan, inputs or rehearsal scores"
        );
        check_input(0, &lock.inputs[0])?;
        for (case, windows) in lock.rehearsal.iter().enumerate() {
            for (j, w) in windows.iter().enumerate() {
                check_window(w, case, WINDOWS[j])?;
                ensure!(
                    w["text_sha256"] == windows[0]["text_sha256"],
                    "catalog drift"
                );
                if j == 2 {
                    august(w, case, &refs)?;
                }
                let (c, cohort) = CASES[case];
                if cohort == Cohort::Incoming {
                    check_partition(&lock.rehearsal[case - 1][j], w)?;
                } else if j == 2 || c == 1 {
                    let prior = if j == 2 {
                        &refs[3]["rehearsal"][c]
                    } else {
                        &refs[3]["selection"][j]
                    };
                    for key in ["history_sha256", "decay_sha256", "window_sha256"] {
                        ensure!(w[key] == prior[key], "changed {key} on day {}", WINDOWS[j]);
                    }
                }
            }
        }
        Ok(lock)
    }
}

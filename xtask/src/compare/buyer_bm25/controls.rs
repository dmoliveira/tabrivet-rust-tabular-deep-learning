//! The earlier studies fix every shopper and the old pools. The independent
//! implicit run also binds the new graph and product down to f32 score bits.
use super::*;

const SOURCES: [(&str, &str); 3] = [
    (
        "native-graph-sweep.json",
        "75abf96f5521f4e52af8cc8c5edca59c801542d864ee849ad660fddbd4269442",
    ),
    (
        "native-hybrid-age-lock.json",
        "b73767be6b196dbbb13e9eaa9f6f9fe39a7746139ca374af692e49e29b552850",
    ),
    (
        "native-hybrid-age.json",
        "0b047bf82146bce9a6b60b6fd2ca8097c05b2c622669e21b125d4e4fa5ff69d5",
    ),
];

pub(super) struct Controls {
    pub inputs: Value,
    day: u32,
    sweep: Value,
    historical: [Value; CASES.len()],
    oracle: Value,
}

fn pinned((file, sha): (&str, &str)) -> Result<Value> {
    let path = Path::new(RESULTS).join(file);
    ensure!(digest(&path)? == sha, "changed {file}");
    read_json(&path)
}

fn count(v: &Value) -> Result<usize> {
    v.as_u64()
        .filter(|&n| n <= 1 << 31)
        .map(|n| n as usize)
        .context("invalid count")
}

fn close(a: &Value, b: &Value) -> bool {
    a.as_f64()
        .zip(b.as_f64())
        .is_some_and(|(x, y)| (x - y).abs() <= 1e-12)
}

impl Controls {
    pub fn read(day: u32, sha: &str) -> Result<Self> {
        ensure!(
            digest(Path::new("benchmarks/buyer-bm25-protocol.md"))? == PLAN,
            "changed protocol"
        );
        let mut lock = pinned(SOURCES[1])?;
        let inputs = lock["inputs"].take();
        let historical = if day == REHEARSAL {
            std::array::from_fn(|i| lock["rehearsal"][i][2].take())
        } else {
            ensure!(day == FINAL);
            let mut old = pinned(SOURCES[2])?;
            std::array::from_fn(|i| old["cases"][i]["report"].take())
        };
        let oracle = pinned((&format!("implicit-bm25-{day}.json"), sha))?;
        ensure!(
            oracle["days"] == json!([day, day + HORIZON])
                && oracle["protocol_sha256"] == PLAN
                && oracle["script_sha256"] == digest(Path::new("benchmarks/implicit-bm25.py"))?
                && oracle["versions"]["implicit"] == "0.7.3"
                && oracle["settings"]
                    == json!({
                        "model":"BM25Recommender","K":"M","K1":K1,"B":B,"num_threads":1,
                        "fit":"float64","links":LINKS,"pool":POOL,
                        "product":"ascending source, float32 multiply then float32 add"
                    }),
            "different implicit reference or settings"
        );
        for (i, width) in WIDTHS.into_iter().enumerate() {
            let spec = &oracle["inputs"][i];
            ensure!(
                spec["products"] == width
                    && spec["directory"] == INPUTS[i]
                    && ["products", "catalog_sha256", "events_sha256"]
                        .iter()
                        .all(|&k| spec[k] == inputs[i][k]),
                "different source catalog"
            );
        }
        Ok(Self {
            inputs,
            day,
            sweep: pinned(SOURCES[0])?,
            historical,
            oracle,
        })
    }

    pub fn identity(&self) -> Value {
        json!({"historical":SOURCES,"implicit_rehearsal_sha256":AUGUST,
               "reference_script_sha256":self.oracle["script_sha256"]})
    }

    pub fn check_files(&self) -> Result<()> {
        for i in 0..WIDTHS.len() {
            let root = input_dir(i)?;
            for file in ["catalog", "events"] {
                let path = root.join(format!("{file}.csv"));
                ensure!(
                    digest(&path)? == self.inputs[i][format!("{file}_sha256")],
                    "changed {}",
                    path.display()
                );
            }
        }
        Ok(())
    }

    pub fn check_case(&self, i: usize, w: &Value) -> Result<()> {
        let (catalog, cohort) = CASES[i];
        let width = WIDTHS[catalog];
        let old = &self.historical[i];
        let oracle = &self.oracle["cases"][i];
        ensure!(
            w["cohort"] == cohort.name()
                && w["days"] == self.oracle["days"]
                && w["history"]["columns"] == width
                && oracle["products"] == width
                && oracle["cohort"] == w["cohort"]
                && oracle["window_sha256"] == w["queries_sha256"],
            "changed clock or cohort"
        );
        for field in [
            "days",
            "cohort",
            "window_sha256",
            "queries_sha256",
            "reference",
            "reference_sha256",
            "history",
            "history_sha256",
            "text",
            "text_sha256",
            "labels",
        ] {
            ensure!(w[field] == old[field], "changed {field} vs hybrid-age");
        }
        for field in ["reference", "history", "labels"] {
            let key = format!("{field}_sha256");
            ensure!(
                w[&key] == oracle[&key]
                    && w[field]["nonzero"] == oracle[field]["nonzero"]
                    && w[field]["rows"] == oracle[field]["rows"],
                "different implicit {field}"
            );
        }
        let graphs = &w["graphs"];
        let m = &w["methods"];
        ensure!(
            graphs["cosine"]["sha256"] == old["graph_sha256"]
                && graphs["cosine"]["matrix"] == old["graph"]
                && w["index_bytes"]["cosine"] == old["index_bytes"]
                && w["text_pool_sha256"] == old["sources"]["count"]["text"]
                && m["cosine"]["candidates_sha256"] == old["sources"]["count"]["buyers"],
            "changed cosine or text scores"
        );
        if self.day == REHEARSAL && cohort == Cohort::All {
            for (j, name) in ["cosine", "votes"].into_iter().enumerate() {
                let control = &self.sweep["cases"][catalog * 2 + j]["report"];
                let step = &control["steps"][2];
                ensure!(
                    control["method"] == name
                        && step["links"] == LINKS
                        && graphs[name]["sha256"] == step["graph_sha256"]
                        && m[name]["candidates_sha256"] == step["candidates_sha256"],
                    "changed {name} sweep control"
                );
            }
        }
        for &name in &METHODS[..4] {
            let g = &graphs[name]["matrix"];
            let n = count(&g["nonzero"])?;
            ensure!(
                hash(&graphs[name]["sha256"])
                    && g["rows"] == width
                    && g["columns"] == width
                    && n <= width * LINKS
                    && g["sparse_bytes"] == 8 * (width + 1 + n),
                "invalid {name} graph"
            );
        }
        for method in METHODS {
            let r = &m[method]["report"]["recommendations"]["ranking"];
            ensure!(
                hash(&m[method]["ranked_sha256"])
                    && hash(&m[method]["candidates_sha256"])
                    && r["groups"] == w["history"]["rows"]
                    && r["positive_rows"] == w["labels"]["nonzero"]
                    && count(&r["rows"])? <= POOL * count(&r["groups"])?
                    && r["at_k"][0]["k"] == 10
                    && r["at_k"][1]["k"] == POOL
                    && [0, 1].into_iter().all(|j| r["at_k"][j]["map"]
                        .as_f64()
                        .is_some_and(|v| (0.0..=1.).contains(&v))),
                "invalid {method} result"
            );
        }
        // The two historical files predate MAP. Compare every other field.
        let mut hybrid = m["cosine_text"].clone();
        for j in 0..2 {
            hybrid["report"]["recommendations"]["ranking"]["at_k"][j]
                .as_object_mut()
                .context("missing cutoff")?
                .remove("map");
        }
        ensure!(
            hybrid == old["methods"]["count"],
            "changed historical fused scores"
        );
        let r = &m["bm25"]["report"]["recommendations"]["ranking"];
        ensure!(
            graphs["bm25"]["sha256"] == oracle["graph_sha256"]
                && graphs["bm25"]["matrix"]["nonzero"] == oracle["graph"]["nonzero"]
                && m["bm25"]["candidates_sha256"] == oracle["pool_sha256"]
                && r["rows"] == oracle["pool"]["nonzero"]
                && count(&r["groups"])?.checked_sub(count(&r["skipped_zero_gain"])?)
                    == Some(count(&oracle["returning_buyers"])?)
                && close(&r["ndcg_at_10"], &oracle["ndcg_at_10"])
                && close(&r["at_k"][1]["recall"], &oracle["recall_at_50"]),
            "different BM25 graph, pool or quality from implicit"
        );
        Ok(())
    }
}

//! Compare exhaustive float32 and signed-byte lookup on validation data.
//! Each trace row holds the original probability vector and both top tens.
//! The replay derives every vote and label match from the two original CSVs.
use super::{
    Dataset, Outcome, SEEDS, SETS, Sample, Scores, Summary, Training, blend, check_hits, digest,
    fixtures, measure::Run, median, read_hits, read_json, summarize, trials, valid_hash, winner,
};
use crate::compare::save;
use anyhow::{Context, Result, ensure};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

#[derive(clap::Args)]
pub struct Args {
    /// Verify the published rankings and votes offline without fitting.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-compact-index.json";
const TRACE: &str = "compact-index.jsonl.gz";
const AUDITED: &str = "f494c306817a5a9d5701ff89205b4709686586d146887233cbbad643c7b4a365";
const MODES: [&str; 2] = ["f32", "int8"];
pub const NAMES: [&str; 2] = ["Float32", "Int8"];
const K: usize = 10;
type Hits = [(usize, f64); K];

fn validation() -> [Dataset; 2] {
    SETS.map(|s| Dataset {
        split: "validation",
        queries: s.validation,
        ..s
    })
}

#[derive(Serialize, Deserialize)]
struct Row(Vec<f64>, [Hits; 2]);

#[derive(Serialize, Deserialize, Default)]
pub(in crate::compare) struct Retrieval {
    pub same_label: [usize; K],
    hits_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Quality {
    pub retrieval: [Retrieval; 2],
    pub overlap: [usize; K],
    pub changed_votes: usize,
    pub changed_classes: Vec<usize>,
    pub network: Outcome,
    pub blended: [Outcome; 2],
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Fit {
    pub seed: u64,
    pub training: Training,
    pub quality: Quality,
}

#[derive(Serialize, Deserialize)]
struct Search {
    #[serde(flatten)]
    trial: trials::Trial,
    load_seconds: f64,
    index_seconds: f64,
    search_seconds: f64,
    hits_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Case {
    pub dataset: String,
    split: String,
    inputs_sha256: Vec<String>,
    pub queries: usize,
    pub index_bytes: [usize; 2],
    pub fits: Vec<Fit>,
    prediction: Vec<Sample>,
    search: Vec<Search>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    trainer_sha256: String,
    worker_sha256: String,
    trace_sha256: String,
    cases: Vec<Case>,
}

pub(in crate::compare) struct Report {
    pub cases: Vec<Case>,
    pub example: Option<Value>,
}

fn score(set: Dataset, rows: &[Row]) -> Result<Quality> {
    ensure!(rows.len() == set.queries, "incomplete compact index trace");
    let labels = set.labels("train")?;
    let actual = set.labels("validation")?;
    let mut network = Scores::default();
    let mut scores = [Scores::default(), Scores::default()];
    let mut retrieval = [Retrieval::default(), Retrieval::default()];
    let mut hashes = [Sha256::new(), Sha256::new()];
    let mut overlap = [0; K];
    let mut changed_votes = 0;
    let mut changed_classes = vec![];
    let mut mixed = vec![0.; set.classes];
    for (i, (Row(net, lists), y)) in rows.iter().zip(actual).enumerate() {
        ensure!(net.len() == set.classes);
        let top = winner(net);
        network.push(net, y, top, false, 1e-12)?;
        let mut classes = [0; 2];
        let mut votes = [[0; 3]; 2];
        for (m, hits) in lists.iter().enumerate() {
            check_hits(hits, labels.len())?;
            let mut correct = 0;
            for (rank, &(id, cosine)) in hits.iter().enumerate() {
                hashes[m].update((id as u64).to_le_bytes());
                hashes[m].update(cosine.to_le_bytes());
                correct += usize::from(labels[id] == y);
                retrieval[m].same_label[rank] += correct;
            }
            // Vote order is immaterial, but repeated labels matter.
            votes[m] = std::array::from_fn(|j| labels[hits[j].0]);
            votes[m].sort_unstable();
            blend(net, votes[m], &mut mixed);
            classes[m] = scores[m].push(&mixed, y, top, true, 1e-12)?;
        }
        changed_votes += usize::from(votes[0] != votes[1]);
        if classes[0] != classes[1] {
            changed_classes.push(i);
        }
        // An ID shared at ranks a and b contributes to every cutoff >= max(a,b).
        for (a, &(id, _)) in lists[0].iter().enumerate() {
            if let Some(b) = lists[1].iter().position(|&(other, _)| id == other) {
                overlap[a.max(b)] += 1;
            }
        }
    }
    for k in 1..K {
        overlap[k] += overlap[k - 1];
    }
    for (r, hash) in retrieval.iter_mut().zip(hashes) {
        r.hits_sha256 = hex::encode(hash.finalize());
    }
    Ok(Quality {
        retrieval,
        overlap,
        changed_votes,
        changed_classes,
        network: network.finish(),
        blended: scores.map(Scores::finish),
    })
}

fn fit(run: &Run<'_>, inputs: &[String], seed: u64, trace: &mut impl Write) -> Result<Fit> {
    let set = run.set;
    let (training, _) = run.fit(seed, inputs)?;
    let hash = &training.sha256;
    let model = run.dir.join(seed.to_string());
    let net = run.sample(seed, "network", "quality", 0, hash)?;
    let raw = fixtures::csv_predictions(&model.join("quality-network.csv"))?;
    let mut rows = vec![];
    for row in raw.chunks_exact(set.classes + 1) {
        ensure!(row[0] == winner(&row[1..]) as f64);
        rows.push(Row(row[1..].to_vec(), [[(0, 0.); K]; 2]));
    }
    let mut predictions = vec![];
    for (m, precision) in MODES.into_iter().enumerate() {
        let path = model.join(format!("hits-{precision}.csv"));
        run.export_hits(&model, &path, K, precision, hash)?;
        for (row, hits) in rows.iter_mut().zip(read_hits(set, &path)?) {
            row.1[m] = hits;
        }
        predictions.push(
            run.sample(seed, precision, "quality", 0, hash)?
                .predictions_sha256,
        );
    }
    let quality = score(set, &rows)?;
    ensure!(net.predictions_sha256 == quality.network.predictions_sha256);
    for (r, sha) in quality.blended.iter().zip(predictions) {
        ensure!(
            r.predictions_sha256 == sha,
            "{} seed {seed}: votes differ from CSV",
            set.name
        );
    }
    for row in rows {
        serde_json::to_writer(&mut *trace, &row)?;
        trace.write_all(b"\n")?;
    }
    Ok(Fit {
        seed,
        training,
        quality,
    })
}

fn searches(run: &Run<'_>, first: &Fit) -> Result<Vec<Search>> {
    let model = run.dir.join(first.seed.to_string());
    let mut times = vec![];
    for (round, precision) in trials::schedule(&MODES) {
        let output = model.join(format!("search-{round}-{precision}.bin"));
        let job = run.worker_job(&model, &output, "search", precision, &first.training.sha256)?;
        let hits_sha256 = digest(&output)?;
        let m = usize::from(precision == "int8");
        ensure!(
            hits_sha256 == first.quality.retrieval[m].hits_sha256,
            "top ten changed"
        );
        if round != 0 {
            let time = |key: &str| {
                job["result"][key]
                    .as_f64()
                    .with_context(|| format!("missing {key}"))
            };
            times.push(Search {
                trial: trials::Trial::new(round, precision, &job)?,
                load_seconds: time("load_seconds")?,
                index_seconds: time("index_seconds")?,
                search_seconds: time("search_seconds")?,
                hits_sha256,
            });
        }
    }
    Ok(times)
}

fn measure() -> Result<PathBuf> {
    let cli = crate::build("tabrivet", true)?;
    let worker = crate::artifact("neighbor_votes", &["--release", "--no-default-features"])?;
    let trainer_sha256 = digest(&cli)?;
    let worker_sha256 = digest(&worker)?;
    let dir = crate::output_dir("compact-index.")?;
    println!("Saving validation studies under {}", dir.display());
    let mut trace = GzEncoder::new(
        BufWriter::new(fs::File::create_new(dir.join(TRACE))?),
        Compression::default(),
    );
    let mut cases = vec![];
    for set in validation() {
        let inputs_sha256 = set.inputs()?;
        let run = Run {
            cli: &cli,
            worker: &worker,
            trees: None,
            set,
            dir: dir.join(set.name),
        };
        fs::create_dir(&run.dir)?;
        for name in ["train.csv", "validation.csv"] {
            fs::copy(set.source().join(name), run.dir.join(name))?;
        }
        let mut fits = vec![];
        for seed in SEEDS {
            fits.push(fit(&run, &inputs_sha256, seed, &mut trace)?);
        }
        let first = &fits[0];
        let digests = first
            .quality
            .blended
            .each_ref()
            .map(|r| r.predictions_sha256.as_str());
        let prediction = run.timings(&MODES, &first.training.sha256, &digests)?;
        let search = searches(&run, first)?;
        for (name, sha) in ["train.csv", "validation.csv"]
            .iter()
            .zip(&inputs_sha256[1..])
        {
            ensure!(digest(&run.dir.join(name))? == *sha);
        }
        cases.push(Case {
            dataset: set.name.into(),
            split: set.split.into(),
            queries: set.queries,
            inputs_sha256,
            index_bytes: [set.train * 393, set.train * 105],
            fits,
            prediction,
            search,
        });
    }
    trace.finish()?.flush()?;
    ensure!(digest(&cli)? == trainer_sha256 && digest(&worker)? == worker_sha256);
    let study = Study {
        trainer_sha256,
        worker_sha256,
        trace_sha256: digest(&dir.join(TRACE))?,
        cases,
    };
    save(&dir.join(FILE), &serde_json::to_value(study)?)?;
    Ok(dir)
}

pub(in crate::compare) struct ScanSummary {
    pub ms: [f64; 2],
    pub paired_ms: f64,
    pub faster: usize,
}

impl Case {
    pub fn summary(&self) -> Result<(Vec<Summary>, ScanSummary)> {
        let prediction = summarize(&self.prediction, &MODES, &NAMES, MODES[0])?;
        let trials: Vec<_> = self.search.iter().map(|s| s.trial.clone()).collect();
        trials::check(&trials, trials::schedule(&MODES))?;
        let mut times = [vec![], vec![]];
        let quality = &self.fits[0].quality;
        for s in &self.prediction {
            let m = usize::from(s.trial.mode() == "int8");
            s.check(true, &quality.blended[m].predictions_sha256)?;
        }
        for s in &self.search {
            let m = usize::from(s.trial.mode() == "int8");
            ensure!(
                s.search_seconds > 0.
                    && s.index_seconds > 0.
                    && s.load_seconds > 0.
                    && s.search_seconds + s.index_seconds + s.load_seconds
                        <= s.trial.wall_seconds()
                    && s.hits_sha256 == quality.retrieval[m].hits_sha256
            );
            times[m].push(s.search_seconds * 1e3);
        }
        let mut deltas = times[1]
            .iter()
            .zip(&times[0])
            .map(|(b, a)| b - a)
            .collect::<Vec<_>>();
        Ok((
            prediction,
            ScanSummary {
                ms: times.map(|mut v| median(&mut v)),
                paired_ms: median(&mut deltas),
                faster: deltas.iter().filter(|&&d| d < 0.).count(),
            },
        ))
    }
}

fn example(set: Dataset, i: usize, row: &Row, bytes: [usize; 2]) -> Result<Value> {
    let labels = set.labels("train")?;
    let letter = |n: usize| char::from(b'A' + n as u8);
    let modes = [0, 1].map(|m| {
        let hits = row.1[m][..4]
            .iter()
            .map(|&(id, cosine)| json!({"row":id+1, "label":letter(labels[id]), "cosine":cosine}))
            .collect::<Vec<_>>();
        json!({"name":NAMES[m], "bytes":bytes[m], "hits":hits})
    });
    Ok(
        json!({"row":i+1, "truth":letter(set.labels("validation")?[i]), "network":row.0, "modes":modes}),
    )
}

pub(in crate::compare) fn verify(dir: &Path, archived: bool) -> Result<Report> {
    let file = dir.join(FILE);
    if archived {
        ensure!(
            digest(&file)? == AUDITED,
            "compact-index record differs from audited run"
        );
    }
    let study: Study = serde_json::from_value(read_json(&file)?)?;
    let trace = dir.join(TRACE);
    ensure!(
        study.cases.len() == SETS.len()
            && valid_hash(&study.trainer_sha256)
            && valid_hash(&study.worker_sha256)
            && digest(&trace)? == study.trace_sha256
    );
    let reader = GzDecoder::new(BufReader::new(fs::File::open(trace)?));
    let mut records = serde_json::Deserializer::from_reader(reader).into_iter::<Row>();
    let mut preview = None;
    for (case, set) in study.cases.iter().zip(validation()) {
        ensure!(
            case.dataset == set.name
                && case.split == "validation"
                && case.queries == set.queries
                && case.inputs_sha256 == set.inputs()?
                && case.fits.len() == SEEDS.len()
                && case.index_bytes == [set.train * 393, set.train * 105]
        );
        for (fit, seed) in case.fits.iter().zip(SEEDS) {
            let t = &fit.training;
            ensure!(
                fit.seed == seed
                    && valid_hash(&t.sha256)
                    && (1..=40).contains(&t.epoch)
                    && t.wall_seconds > 0.
                    && t.peak_bytes != Some(0)
            );
            let rows = records
                .by_ref()
                .take(set.queries)
                .collect::<serde_json::Result<Vec<_>>>()?;
            let expected = score(set, &rows)?;
            let q = &fit.quality;
            ensure!(
                expected.network.matches(&q.network)
                    && q.overlap == expected.overlap
                    && q.changed_classes == expected.changed_classes
                    && q.changed_votes == expected.changed_votes
            );
            for m in 0..2 {
                ensure!(
                    q.blended[m].matches(&expected.blended[m])
                        && q.retrieval[m].same_label == expected.retrieval[m].same_label
                        && q.retrieval[m].hits_sha256 == expected.retrieval[m].hits_sha256,
                    "{} seed {seed}: {} replay differs",
                    set.name,
                    MODES[m]
                );
            }
            if set.name == "letters"
                && seed == SEEDS[0]
                && let Some(&i) = q.changed_classes.first()
            {
                preview = Some(example(set, i, &rows[i], case.index_bytes)?);
            }
        }
        case.summary()?;
    }
    ensure!(
        records.next().transpose()?.is_none(),
        "trailing compact predictions"
    );
    Ok(Report {
        cases: study.cases,
        example: preview,
    })
}

pub fn run(args: Args) -> Result<()> {
    let dir = if args.archive {
        "benchmarks/results".into()
    } else {
        measure()?
    };
    let report = verify(&dir, args.archive)?;
    for case in report.cases {
        let n = case.queries;
        println!(
            "{} · {n} validation rows · labeled index bytes ↓ {:?}",
            case.dataset, case.index_bytes
        );
        for fit in &case.fits {
            let q = &fit.quality;
            println!(
                "Seed {} · same first ID ↑ {}/{} · shared top ten ↑ {}/{} · changed vote counts {} · changed answers {}",
                fit.seed,
                q.overlap[0],
                n,
                q.overlap[9],
                n * K,
                q.changed_votes,
                q.changed_classes.len()
            );
            for (m, method) in NAMES.iter().enumerate() {
                let r = &q.blended[m];
                println!(
                    "  {method} · precision@10 ↑ {:.3}% · correct ↑ {} · log loss ↓ {:.6} · Brier ↓ {:.6}",
                    q.retrieval[m].same_label[9] as f64 * 100. / (K * n) as f64,
                    r.correct,
                    r.log_loss,
                    r.brier
                );
            }
        }
        let (votes, scan) = case.summary()?;
        for (s, search) in votes.iter().zip(scan.ms) {
            println!(
                "{} · search@10 {:.2} ms ↓ · votes: load {:.2}, build {:.2}, predict {:.2}, wall {:.2} ms ↓ · peak {} MiB ↓",
                s.method,
                search,
                s.load_ms,
                s.index_ms,
                s.predict_ms,
                s.wall_ms,
                trials::format_mib(s.peak_mib)
            );
        }
        println!(
            "Paired int8 − float32: search {:+.2} ms ({}/6 faster), predict {:+.2} ms ({}/6 faster)",
            scan.paired_ms, scan.faster, votes[1].paired_ms, votes[1].faster
        );
    }
    if let Some(preview) = report.example {
        println!(
            "Inspect Letters validation row {} (one-based) for a changed answer.",
            preview["row"]
        );
    }
    Ok(())
}

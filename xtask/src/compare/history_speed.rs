//! One log per process. Include setup even when it replaces work at query time.
use super::{
    digest,
    purchases::{WIDTHS, input_dir},
    read_json, save,
    trials::{self, Metric, SIDES, Trial, metric},
    valid_hash,
};
use crate::{artifact, install::sha256, output_dir, replay::timed};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-history-speed.json";
const AUDITED: &str = "edfc788724752f0ca93025a9df8f984d46476839a6b2cc5059251bbeb2631912";
const PACKED: &str = "native-history-packed.json";
const PACKED_SHA: &str = "c0a674acd85cef71b671ff6ef02d9207a458a424252063e2b334f1a3968cc21e";
const FOLLOW_UP: (&str, &str) = (
    "benchmarks/history-packed-protocol.md",
    "c568f850aacf0b8c23387d88cfa20aeda71ff6f359604d17d56280074b44e1a6",
);
// Ordered identities: the three event orders, TF-IDF, shopper gaps and
// the exact matrices for every window, independently reconstructed.
const IDENTITIES: &str = "2e25a1cdabc20d2d25190e178f5dccf57205b14ed7536fe83408f76d81f43624";
const SOURCES: [(&str, &str); 6] = [
    (
        "benchmarks/history-speed-protocol.md",
        "bae269196c3de7f1e6b38f8b550dd60582e4cc790e62be48eb6ac7171930a2b2",
    ),
    (
        "benchmarks/native/history_speed.rs",
        "4bbc0799a0efe728bc79e83fac02b78285bb73e544dc9a766d6f55450ac8c155",
    ),
    (
        "examples/retail/mod.rs",
        "c0cc326ca5dae5283bf0b21be38aef145e58226179533606bd351c19ea432dff",
    ),
    (
        "examples/retail/checksum.rs",
        "6911c16b925d86c3e55c88024aded765d6f119187afe4213e1549afb43a73b00",
    ),
    (
        "benchmarks/results/native-hybrid-age-lock.json",
        "b73767be6b196dbbb13e9eaa9f6f9fe39a7746139ca374af692e49e29b552850",
    ),
    (
        "benchmarks/results/native-hybrid-age.json",
        "0b047bf82146bce9a6b60b6fd2ca8097c05b2c622669e21b125d4e4fa5ff69d5",
    ),
];

#[derive(clap::Args)]
pub struct Args {
    /// A separate copy of the control history_speed example.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Verify published results offline, or pass a local run directory.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    previous_sha256: String,
    current_sha256: String,
    sources: Value,
    inputs: Value,
    threads: usize,
    jobs: Vec<Job>,
}

#[derive(Serialize, Deserialize)]
struct Job {
    identity: Value,
    samples: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    trial: Trial,
    identity_sha256: String,
    build_ns: u64,
    times: Vec<Window>,
}

#[derive(Serialize, Deserialize)]
struct Window {
    snapshot_ns: u64,
    label_ns: Option<u64>,
}

#[derive(Clone, Copy)]
pub(super) struct Case {
    catalog: usize,
    pub decay: bool,
    pub name: &'static str,
}

impl Case {
    pub fn products(self) -> usize {
        WIDTHS[self.catalog]
    }

    pub fn primary(self) -> bool {
        self.products() == 2877 && !self.decay && self.name == "Rolling"
    }

    pub fn rule(self) -> &'static str {
        if self.decay { "Decay" } else { "Count" }
    }
}

fn cases() -> impl Iterator<Item = Case> {
    [1, 0].into_iter().flat_map(|catalog| {
        [false, true].into_iter().flat_map(move |decay| {
            ["Rolling", "Early", "Ordered", "Late", "Serving"]
                .into_iter()
                .map(move |name| Case {
                    catalog,
                    decay,
                    name,
                })
        })
    })
}

fn fingerprint(data: impl Serialize) -> Result<String> {
    sha256(serde_json::to_vec(&data)?.as_slice())
}

fn checked_lock() -> Result<Value> {
    for (file, expected) in SOURCES.into_iter().chain([FOLLOW_UP]) {
        ensure!(digest(Path::new(file))? == expected, "changed {file}");
    }
    read_json(Path::new(SOURCES[4].0))
}

fn follow_up_sources() -> Value {
    json!(SOURCES.into_iter().chain([FOLLOW_UP]).collect::<Vec<_>>())
}

fn measure(previous: &Path) -> Result<PathBuf> {
    let inputs = checked_lock()?["inputs"].take();
    let previous = previous.canonicalize()?;
    let previous_sha256 = digest(&previous)?;
    let current = artifact("history_speed", &["--release", "--no-default-features"])?;
    let current_sha256 = digest(&current)?;
    ensure!(current_sha256 != previous_sha256, "need distinct builds");
    let check = || -> Result<()> {
        ensure!(
            digest(&previous)? == previous_sha256 && digest(&current)? == current_sha256,
            "changed worker"
        );
        for i in 0..WIDTHS.len() {
            let dir = input_dir(i)?;
            for file in ["events", "catalog"] {
                let path = dir.join(format!("{file}.csv"));
                ensure!(
                    digest(&path)? == inputs[i][format!("{file}_sha256")],
                    "changed input: {}",
                    path.display()
                );
            }
        }
        Ok(())
    };
    check()?;
    let dir = output_dir("history-speed.")?;
    println!("Saving paired histories to {}", dir.display());
    let mut jobs = Vec::new();
    for case in cases() {
        let mut identity = Value::Null;
        let mut samples = Vec::new();
        for (round, mode) in trials::schedule(&SIDES) {
            let mut cmd = Command::new(if mode == SIDES[0] {
                &previous
            } else {
                &current
            });
            cmd.env("RAYON_NUM_THREADS", "1")
                .arg(input_dir(case.catalog)?)
                .arg(case.name.to_ascii_lowercase());
            if case.decay {
                cmd.arg("--decay");
            }
            let mut job = timed(&cmd, None, 0)?;
            let trial = Trial::new(round, mode, &job)?;
            let result = &mut job["result"];
            let id = result["identity"].take();
            ensure!(id.is_object(), "missing identity");
            if samples.is_empty() {
                identity = id.clone();
            }
            ensure!(
                id == identity,
                "changed output: {} {mode} round {round}",
                case.name
            );
            samples.push(Sample {
                trial,
                identity_sha256: fingerprint(&id)?,
                build_ns: result["build_ns"]
                    .as_u64()
                    .context("missing construction time")?,
                times: serde_json::from_value(result["times"].take())?,
            });
        }
        jobs.push(Job { identity, samples });
    }
    check()?;
    let study = Study {
        previous_sha256,
        current_sha256,
        sources: follow_up_sources(),
        inputs,
        threads: 1,
        jobs,
    };
    save(&dir.join(FILE), &json!(study))?;
    Ok(dir)
}

pub(super) struct Row {
    pub case: Case,
    pub rows: u64,
    pub build: Metric,
    pub snapshot: Metric,
    pub labels: Option<Metric>,
    pub preparation: Metric,
    pub wall: Metric,
    pub peak: Option<Metric>,
}

impl Row {
    pub fn flagged(&self) -> bool {
        [&self.preparation, &self.wall]
            .iter()
            .any(|m| m.paired_delta > 0.5 && m.paired_delta > m.previous * 0.05)
            || self.peak.as_ref().is_some_and(|m| m.paired_delta > 1.)
    }

    pub fn passed(&self) -> bool {
        self.preparation.paired_delta < 0.
            && self.preparation.wins >= 5
            && self.peak.as_ref().is_some_and(|m| m.paired_delta < 0.)
    }
}

fn summarize(case: Case, job: &Job) -> Result<Row> {
    let trials: Vec<_> = job.samples.iter().map(|s| s.trial.clone()).collect();
    trials::check_order(&trials, trials::schedule(&SIDES))?;
    let hash = fingerprint(&job.identity)?;
    let windows = job.identity["windows"]
        .as_array()
        .context("missing windows")?;
    let labeled = case.name != "Serving";
    let mut pairs = [[[0.; 6]; 2]; 6];
    let mut peaks = true;
    for (s, (round, mode)) in job.samples.iter().zip(trials::schedule(&SIDES)) {
        ensure!(
            s.identity_sha256 == hash && s.times.len() == windows.len() && s.build_ns > 0,
            "invalid process record"
        );
        let mut snapshot = 0u128;
        let mut labels = 0u128;
        for w in &s.times {
            ensure!(
                w.snapshot_ns > 0 && w.label_ns.is_some() == labeled && w.label_ns != Some(0),
                "invalid stage time"
            );
            snapshot += u128::from(w.snapshot_ns);
            labels += u128::from(w.label_ns.unwrap_or(0));
        }
        let total = u128::from(s.build_ns) + snapshot + labels;
        ensure!(
            total as f64 / 1e9 <= s.trial.wall_seconds(),
            "preparation exceeds wall time"
        );
        if round == 0 {
            continue;
        }
        let peak = s.trial.peak_at_exit_bytes();
        peaks &= peak.is_some();
        pairs[round - 1][usize::from(mode == SIDES[1])] = [
            s.build_ns as f64 / 1e6,
            snapshot as f64 / 1e6,
            labels as f64 / 1e6,
            total as f64 / 1e6,
            s.trial.wall_seconds() * 1e3,
            peak.unwrap_or_default() as f64 / 1_048_576.,
        ];
    }
    let column = |i: usize| metric(pairs.map(|p| p.map(|s| s[i])), false);
    Ok(Row {
        case,
        rows: job.identity["used"]
            .as_u64()
            .context("missing input count")?,
        build: column(0),
        snapshot: column(1),
        labels: labeled.then(|| column(2)),
        preparation: column(3),
        wall: column(4),
        peak: peaks.then(|| column(5)),
    })
}

fn read(path: &Path, inputs: &Value) -> Result<Study> {
    let raw = read_json(path)?;
    let study: Study = serde_json::from_value(raw.clone())?;
    ensure!(
        json!(study) == raw
            && (study.sources == json!(SOURCES) || study.sources == follow_up_sources())
            && study.inputs == *inputs
            && study.threads == 1
            && valid_hash(&study.previous_sha256)
            && valid_hash(&study.current_sha256)
            && study.previous_sha256 != study.current_sha256,
        "invalid history comparison"
    );
    let identities: Vec<_> = study.jobs.iter().map(|j| &j.identity).collect();
    ensure!(
        study.jobs.len() == cases().count() && fingerprint(&identities)? == IDENTITIES,
        "changed inputs, windows or history scores"
    );
    Ok(study)
}

fn replay(study: Study, lock: &Value, final_run: &Value) -> Result<Vec<Row>> {
    cases()
        .zip(study.jobs)
        .map(|(case, job)| {
            let all = 2 * case.catalog;
            for w in job.identity["windows"]
                .as_array()
                .context("missing windows")?
            {
                let day = w["day"].as_u64().context("missing cutoff")?;
                let expected = match [121, 182, 243, 304]
                    .iter()
                    .position(|&d| d == day)
                    .context("invalid cutoff")?
                {
                    3 => &final_run["cases"][all]["report"],
                    i => &lock["rehearsal"][all][i],
                };
                ensure!(
                    expected["cohort"] == "all"
                        && expected["days"] == json!([day, day + 61])
                        && job.identity["text_sha256"] == expected["text_sha256"]
                        && w["history"] == expected["history"]
                        && w["history_sha256"] == expected["history_sha256"]
                        && (!case.decay
                            || (w["affinity"] == expected["affinity"]
                                && w["decay_sha256"] == expected["decay_sha256"]))
                        && (case.name == "Serving"
                            || (w["labels"] == expected["labels"]
                                && w["window_sha256"] == expected["window_sha256"])),
                    "changed reference for day {day}"
                );
            }
            summarize(case, &job)
        })
        .collect()
}

pub(super) fn published(dir: &Path) -> Result<(Vec<Row>, Vec<Row>)> {
    let lock = checked_lock()?;
    let final_run = read_json(Path::new(SOURCES[5].0))?;
    let checked = |name, hash: &str| -> Result<Study> {
        let path = dir.join(name);
        ensure!(digest(&path)? == hash, "changed published {name}");
        read(&path, &lock["inputs"])
    };
    let initial = checked(FILE, AUDITED)?;
    let packed = checked(PACKED, PACKED_SHA)?;
    ensure!(
        initial.sources == json!(SOURCES)
            && packed.sources == follow_up_sources()
            && initial.previous_sha256 == packed.previous_sha256
            && initial.current_sha256 != packed.current_sha256,
        "wrong plans or different control workers"
    );
    // Never pair across studies, even though the controls used the same executable.
    Ok((
        replay(initial, &lock, &final_run)?,
        replay(packed, &lock, &final_run)?,
    ))
}

fn print(rows: &[Row], follow_up: bool) -> Result<()> {
    println!(
        "Preparation, build, snapshots, labels and wall in ms ↓ · peak in MiB ↓ · paired Δ and lower counts"
    );
    for r in rows {
        println!(
            "{} · {} · {} · {} events{}",
            r.case.products(),
            r.case.name,
            r.case.rule(),
            r.rows,
            if r.flagged() { " · investigate" } else { "" }
        );
        for (label, m) in [
            ("Prepare", Some(&r.preparation)),
            ("Build", Some(&r.build)),
            ("Snapshots", Some(&r.snapshot)),
            ("Labels", r.labels.as_ref()),
            ("Wall", Some(&r.wall)),
            ("Peak", r.peak.as_ref()),
        ] {
            if let Some(m) = m {
                println!(
                    "  {label}: {:.3} → {:.3} ({:+.3}, {}/6)",
                    m.previous, m.current, m.paired_delta, m.wins
                );
            } else if label == "Peak" {
                println!("  Peak: unavailable");
            }
        }
    }
    let primary = rows
        .iter()
        .find(|r| r.case.primary())
        .context("missing primary job")?;
    let flagged = rows.iter().filter(|r| r.flagged()).count();
    println!(
        "Rolling · 2,877 · Count · primary criteria passed: {} · {} flagged workloads",
        primary.passed(),
        flagged
    );
    if follow_up {
        let recommended = primary.passed() && flagged == 0 && rows.iter().all(|r| r.peak.is_some());
        println!("Recommend compact records: {recommended}");
    }
    Ok(())
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => measure(&args.previous.context("missing control worker")?)?,
    };
    if dir == Path::new(RESULTS) {
        let (initial, packed) = published(&dir)?;
        println!("First comparison · eight-byte records");
        print(&initial, false)?;
        println!("Follow-up · four-byte records, fresh control pairs");
        return print(&packed, true);
    }
    let lock = checked_lock()?;
    let study = read(&dir.join(FILE), &lock["inputs"])?;
    let follow_up = study.sources == follow_up_sources();
    let rows = replay(study, &lock, &read_json(Path::new(SOURCES[5].0))?)?;
    print(&rows, follow_up)
}

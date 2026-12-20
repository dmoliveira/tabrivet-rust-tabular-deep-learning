//! Keep every attempted process. A pair is indivisible, including round
//! zero, and the two result digests must match the quality run on every arm.
use super::*;
use crate::{
    compare::{
        atlas, schedule,
        trials::{self, Metric, metric},
    },
    install::sha256,
};
use quality::Study;

const FILE: &str = "native-buyer-bm25-costs.json";
const MEASURED: &str = "acfda49576b3f898bb62b28cd9b399736f2af86e1debfa6774bee89a51b4f5d5";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    graph_seconds: f64,
    batch_seconds: f64,
    identity: Value,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    process: atlas::Timing,
    report: Report,
    binding_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    protocol_sha256: String,
    worker_sha256: String,
    study_sha256: String,
    guarded: bool,
    pairs: Vec<Vec<schedule::Attempt<Observation>>>,
}

impl Observation {
    fn binding(&self, archive: &Archive, index: usize, side: usize) -> Result<String> {
        let bytes = serde_json::to_vec(&(
            PLAN,
            &archive.worker_sha256,
            &archive.study_sha256,
            index,
            side,
            &self.process,
            &self.report,
        ))?;
        sha256(&bytes[..])
    }

    fn check(&self, case: &Value, method: &str) -> Result<()> {
        self.process.check()?;
        let r = &self.report;
        ensure!(
            r.graph_seconds > 0.
                && r.batch_seconds > 0.
                && r.graph_seconds + r.batch_seconds <= self.process.wall_seconds,
            "invalid graph, batch or wall time"
        );
        ensure!(
            r.identity
                == json!({
                    "method":method, "cutoff":FINAL, "history_sha256":case["history_sha256"],
                    "graph":case["graphs"][method],
                    "candidates_sha256":case["methods"][method]["candidates_sha256"]
                }),
            "different {method} history, graph or scores"
        );
        Ok(())
    }
}

// Warm-up AB, followed by AB, BA, AB, BA, AB, BA. Keep the global pair
// index separate from the within-catalog round recorded by the guard.
fn pairs() -> [[&'static str; 2]; 7] {
    let mut schedule = trials::schedule(&TIMED);
    std::array::from_fn(|round| {
        std::array::from_fn(|_| {
            let (r, name) = schedule.next().expect("fixed two-arm schedule");
            assert_eq!(r, round);
            name
        })
    })
}

pub(super) fn collect(dir: &Path, study: &Study) -> Result<()> {
    ensure!(cfg!(unix), "build guard requires Unix");
    let file = dir.join(FILE);
    let logs = dir.join("pairs");
    ensure!(
        !file.try_exists()? && !logs.try_exists()?,
        "existing cost schedule"
    );
    let refs = Controls::read(FINAL, OCTOBER)?;
    refs.check_files()?;
    let bin = worker()?;
    ensure!(
        digest(&bin)? == study.worker_sha256,
        "different release executable"
    );
    let mut archive = Archive {
        protocol_sha256: PLAN.into(),
        worker_sha256: study.worker_sha256.clone(),
        study_sha256: digest(&dir.join(SCORES))?,
        guarded: true,
        pairs: vec![],
    };
    fs::create_dir(&logs)?;
    for (c, width) in WIDTHS.into_iter().enumerate() {
        for (round, order) in pairs().into_iter().enumerate() {
            let log = logs.join(format!("{width}-{round}.jsonl"));
            let index = archive.pairs.len();
            let attempts = schedule::collect::<_, 2>(&log, true, round, |side| {
                ensure!(digest(&bin)? == study.worker_sha256, "changed executable");
                let (mut process, output) = atlas::worker(&command(&bin, c, "time", order[side])?)?;
                if !cfg!(any(target_os = "linux", target_os = "macos")) {
                    process.peak_rss_bytes = None;
                }
                let mut row = Observation {
                    process,
                    report: serde_json::from_value(output)?,
                    binding_sha256: String::new(),
                };
                row.binding_sha256 = row.binding(&archive, index, side)?;
                row.check(&study.cases[2 * c].report, order[side])?;
                Ok(row)
            })?;
            archive.pairs.push(attempts);
        }
    }
    save(&file, &json!(archive))?;
    ensure!(digest(&bin)? == study.worker_sha256);
    refs.check_files()
}

#[derive(Serialize)]
pub(super) struct Summary {
    products: usize,
    methods: [&'static str; 2],
    graph_bytes: [u64; 2],
    waits: usize,
    discarded_commands: usize,
    graph_ms: Metric,
    batch_ms: Metric,
    wall_ms: Metric,
    peak_bytes: Option<Metric>,
    peak_mib: Option<Metric>,
}

fn summarize(c: usize, archive: &Archive, case: &Value) -> Result<Summary> {
    let mut waits = 0usize;
    let mut discarded_commands = 0;
    let mut graph = [[0.; 2]; 6];
    let mut batch = graph;
    let mut wall = graph;
    let mut peak = graph;
    let mut complete = true;
    let rounds = pairs();
    for (round, order) in rounds.iter().enumerate() {
        let index = rounds.len() * c + round;
        let kept = schedule::audit(&archive.pairs[index], true, round, 2, |side, row| {
            ensure!(
                row.binding(archive, index, side)? == row.binding_sha256,
                "changed cost binding"
            );
            row.check(case, order[side])
        })?;
        waits = waits.checked_add(kept.waits).context("wait overflow")?;
        discarded_commands += kept.discarded_commands;
        if round == 0 {
            continue;
        }
        let i = round - 1;
        for (method, row) in order.iter().zip(kept.samples) {
            let arm = usize::from(*method == TIMED[1]);
            graph[i][arm] = row.report.graph_seconds * 1e3;
            batch[i][arm] = row.report.batch_seconds * 1e3;
            wall[i][arm] = row.process.wall_seconds * 1e3;
            if let Some(bytes) = row.process.peak_rss_bytes {
                peak[i][arm] = bytes as f64;
            } else {
                complete = false;
            }
        }
    }
    let bytes = |name: &str| {
        case["graphs"][name]["matrix"]["sparse_bytes"]
            .as_u64()
            .context("missing graph size")
    };
    Ok(Summary {
        products: WIDTHS[c],
        methods: TIMED,
        graph_bytes: [bytes(TIMED[0])?, bytes(TIMED[1])?],
        waits,
        discarded_commands,
        graph_ms: metric(graph, false),
        batch_ms: metric(batch, false),
        wall_ms: metric(wall, false),
        peak_bytes: complete.then(|| metric(peak, false)),
        peak_mib: complete.then(|| metric(peak.map(|p| p.map(|b| b / 1_048_576.)), false)),
    })
}

pub(super) fn verified(dir: &Path, study: &Study) -> Result<Vec<Summary>> {
    let file = dir.join(FILE);
    if dir.canonicalize()? == Path::new(RESULTS).canonicalize()? {
        ensure!(digest(&file)? == MEASURED, "published timings changed");
    }
    let archive: Archive = document(file)?;
    ensure!(
        archive.guarded
            && archive.protocol_sha256 == PLAN
            && archive.worker_sha256 == study.worker_sha256
            && archive.study_sha256 == digest(&dir.join(SCORES))?
            && archive.pairs.len() == WIDTHS.len() * pairs().len(),
        "different schedule, worker, protocol or scores"
    );
    (0..WIDTHS.len())
        .map(|c| summarize(c, &archive, &study.cases[2 * c].report))
        .collect()
}

pub(super) fn print(rows: &[Summary]) {
    for row in rows {
        println!(
            "{} products · All · Cosine → BM25 · {} waits, {} commands discarded",
            row.products, row.waits, row.discarded_commands
        );
        println!(
            "  Graph bytes ↓ {} → {}",
            row.graph_bytes[0], row.graph_bytes[1]
        );
        for (label, metric) in [
            ("Graph ms", Some(&row.graph_ms)),
            ("Batch ms", Some(&row.batch_ms)),
            ("Wall ms", Some(&row.wall_ms)),
            ("Peak bytes", row.peak_bytes.as_ref()),
            ("Peak MiB", row.peak_mib.as_ref()),
        ] {
            if let Some(m) = metric {
                let digits = if label == "Peak bytes" { 0 } else { 4 };
                println!(
                    "  {label} ↓ {:.digits$} → {:.digits$} · paired Δ {:+.digits$} · {}/6 lower",
                    m.previous, m.current, m.paired_delta, m.wins
                );
            } else {
                println!("  {label} ↓ unavailable");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Result<(Archive, Value)> {
        let dir = Path::new("..").join(RESULTS);
        let mut study: Study = document(dir.join(SCORES))?;
        Ok((document(dir.join(FILE))?, study.cases[0].report.take()))
    }

    // Simulate a new observation with its own valid binding. Structural
    // checks must also work on machines where exit counters are unavailable.
    fn replace(
        archive: &mut Archive,
        round: usize,
        edit: impl FnOnce(&mut Observation),
    ) -> Result<()> {
        let samples = &mut archive.pairs[round].last_mut().unwrap().samples;
        let mut row = samples[0].take().unwrap();
        edit(&mut row);
        row.binding_sha256 = row.binding(archive, round, 0)?;
        archive.pairs[round].last_mut().unwrap().samples[0] = Some(row);
        Ok(())
    }

    #[test]
    fn missing_peak_only_suppresses_comparisons_that_need_it() -> Result<()> {
        let (mut archive, case) = fixture()?;
        let original = summarize(0, &archive, &case)?;
        replace(&mut archive, 0, |r| r.process.peak_rss_bytes = None)?;
        assert_eq!(json!(summarize(0, &archive, &case)?), json!(original));
        replace(&mut archive, 2, |r| r.process.peak_rss_bytes = None)?;
        let missing = summarize(0, &archive, &case)?;
        assert!(missing.peak_mib.is_none() && missing.peak_bytes.is_none());
        assert_eq!(json!(missing.batch_ms), json!(original.batch_ms));
        replace(&mut archive, 2, |r| r.process.peak_rss_bytes = Some(0))?;
        assert!(summarize(0, &archive, &case).is_err());
        Ok(())
    }

    #[test]
    fn every_round_checks_the_actual_scores_and_combined_duration() -> Result<()> {
        let (mut archive, case) = fixture()?;
        archive.pairs.swap(2, 4);
        assert!(summarize(0, &archive, &case).is_err());
        archive.pairs.swap(2, 4);
        replace(&mut archive, 0, |r| {
            r.report.identity["candidates_sha256"] =
                case["methods"]["bm25"]["candidates_sha256"].clone();
        })?;
        assert!(summarize(0, &archive, &case).is_err());
        let (mut archive, case) = fixture()?;
        replace(&mut archive, 3, |r| {
            r.process.wall_seconds = r.report.graph_seconds.max(r.report.batch_seconds);
        })?;
        assert!(summarize(0, &archive, &case).is_err());
        Ok(())
    }
}

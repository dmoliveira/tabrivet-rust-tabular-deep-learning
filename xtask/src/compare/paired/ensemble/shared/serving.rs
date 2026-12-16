//! Guard every triple. Replay the complete attempt ledger, including partial
//! retries, before dropping warm-ups or computing paired differences.
use super::{Csvs, ORDERS, StudyCase, digest, service, sha256};
use crate::compare::{
    Worker,
    atlas::{Timing, worker},
    calls::Guard,
    paired::fit::Plan,
    report::median,
    trials::{costs, metric},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, path::Path};

pub(super) const COPIES: [usize; 2] = [1, 32];
const MODES: [&str; 3] = ["S", "I", "H"];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Workload {
    copies: usize,
    attempts: Vec<Attempt>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attempt {
    round: usize,
    histogram: bool,
    waits: usize,
    busy: Vec<String>,
    accepted: bool,
    samples: [Option<Observation>; 3],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    serial: usize,
    mode: String,
    input_sha256: String,
    csv_sha256: String,
    process: Timing,
    report: Value,
}

fn ledger(path: &Path) -> Result<Vec<Attempt>> {
    fs::read_to_string(path)?
        .lines()
        .map(|line| Ok(serde_json::from_str(line)?))
        .collect()
}

struct Reference {
    rows: usize,
    input: String,
    exports: [String; 3],
    ids: [String; 3],
    joint: String,
}

impl Reference {
    fn new(case: &StudyCase, copies: usize, csvs: &Csvs, raw: &[u8]) -> Result<Self> {
        let ex = &case.independent;
        let info = &ex.design.splits["validation"];
        ensure!(sha256(raw)? == info.csv_sha256);
        let [s, i, h] = MODES.map(|mode| service::repeated_digest(&csvs[mode], copies));
        let id = |f: &super::Fit| f.content_sha256.clone().context("missing model digest");
        Ok(Self {
            rows: copies * info.rows,
            input: service::repeated_digest(raw, copies)?,
            exports: [s?, i?, h?],
            ids: [id(&ex.fits[0])?, id(&ex.fits[1])?, id(&ex.fits[2])?],
            joint: id(&case.shared)?,
        })
    }

    fn check(&self, o: &Observation, serial: usize, mode: usize) -> Result<Sample> {
        let (elapsed, _) = costs::check_cost(&o.process, &o.report)?;
        let load = o.report["load_seconds"].as_f64().context("load seconds")?;
        let predict = o.report["predict_seconds"]
            .as_f64()
            .context("prediction seconds")?;
        let mut expected = json!({"batch_size":512, "threads":1, "rows":self.rows,
            "output":format!("{serial}.csv"), "load_seconds":load, "predict_seconds":predict});
        match mode {
            0 => expected["model_content_sha256"] = json!(self.ids[0]),
            1 => {
                expected["member_sha256"] = json!(self.ids);
                expected["stream"] = json!(false);
            }
            _ => {
                expected["model_content_sha256"] = json!(self.joint);
                expected["shared_members"] = json!(3);
            }
        }
        ensure!(
            o.serial == serial
                && o.mode == MODES[mode]
                && o.input_sha256 == self.input
                && o.csv_sha256 == self.exports[mode]
                && load > 0.
                && predict > 0.
                && load + predict <= elapsed
                && costs::without_cost(o.report.clone())? == expected,
            "invalid serving sample {serial} for {}",
            MODES[mode]
        );
        Ok(Sample {
            load_ms: load * 1000.,
            predict_ms: predict * 1000.,
            wall_ms: o.process.wall_seconds * 1000.,
            peak: o.process.peak_rss_bytes,
        })
    }
}

#[derive(Default, Clone, Copy)]
struct Sample {
    load_ms: f64,
    predict_ms: f64,
    wall_ms: f64,
    peak: Option<u64>,
}

fn compare(samples: &[[Sample; 3]; 6], before: usize, after: usize) -> Result<Value> {
    let both = samples.map(|row| [row[before], row[after]]);
    let clock = |field: fn(Sample) -> f64| metric(both.map(|pair| pair.map(field)), false);
    let load = clock(|s| s.load_ms);
    let predict = clock(|s| s.predict_ms);
    let wall = clock(|s| s.wall_ms);
    let mut changes = both.map(|[a, b]| 100. * (b.predict_ms - a.predict_ms) / a.predict_ms);
    ensure!(changes.iter().all(|x| x.is_finite()));
    let percent = median(&mut changes);
    let peaks = both.iter().flatten().all(|s| s.peak.is_some());
    let bytes = peaks.then(|| clock(|s| s.peak.unwrap() as f64));
    let mib = peaks.then(|| clock(|s| s.peak.unwrap() as f64 / 1_048_576.));
    Ok(json!({"before":MODES[before],"after":MODES[after],
        "load_ms":load, "predict_ms":predict, "wall_ms":wall, "peak_bytes":bytes,
        "peak_mib":mib, "paired_predict_percent":percent,
        "faster":percent <= -5. && predict.wins >= 5}))
}

impl Workload {
    pub(super) fn collect(
        cli: &Worker,
        root: &Path,
        case: &StudyCase,
        csvs: &Csvs,
        copies: usize,
    ) -> Result<Self> {
        let ex = &case.independent;
        let dir = root.join(ex.dataset.key());
        let log = dir.join(format!("attempts-{copies}.jsonl"));
        let tmp = tempfile::tempdir_in(&dir)?;
        let input = tmp.path().join("input.csv");
        let raw = fs::read(dir.join("validation.csv"))?;
        let reference = Reference::new(case, copies, csvs, &raw)?;
        fs::write(&input, service::repeat(&raw, copies)?)?;
        let input_sha256 = digest(&input)?;
        ensure!(input_sha256 == reference.input);
        let mut serial = 0;
        let mut guard = Guard::new(&log)?;
        for (round, order) in ORDERS.into_iter().enumerate() {
            guard.triple(round, |pos| {
                let mode = order[pos];
                let file = format!("{serial}.csv");
                let path = tmp.path().join(&file);
                let command = if mode == 2 {
                    let mut cmd = cli.command();
                    cmd.arg("predict")
                        .arg(case.shared.case.model(root))
                        .arg(&input)
                        .args(["--threads", "1", "--batch-size", "512", "-o"])
                        .arg(&path);
                    cmd
                } else {
                    service::command(cli, root, ex, ["single", "resident"][mode], &input, &path)?
                };
                let (process, mut report) = worker(&command)?;
                ensure!(report["output"] == json!(path));
                report["output"] = json!(file);
                let sample = Observation {
                    serial,
                    mode: MODES[mode].into(),
                    input_sha256: input_sha256.clone(),
                    csv_sha256: digest(&path)?,
                    process,
                    report,
                };
                reference.check(&sample, serial, mode)?;
                fs::remove_file(path)?;
                serial += 1;
                Ok(sample)
            })?;
        }
        drop(guard);
        ensure!(digest(&input)? == input_sha256);
        let workload = Self {
            copies,
            attempts: ledger(&log)?,
        };
        workload.replay(&reference)?;
        Ok(workload)
    }

    pub(super) fn verify(
        &self,
        case: &StudyCase,
        csvs: &Csvs,
        copies: usize,
        root: Option<&Path>,
    ) -> Result<Value> {
        ensure!(copies == self.copies, "wrong validation repetition");
        if let Some(root) = root {
            let log = root
                .join(case.independent.dataset.key())
                .join(format!("attempts-{copies}.jsonl"));
            ensure!(
                serde_json::to_value(ledger(&log)?)? == serde_json::to_value(&self.attempts)?,
                "changed attempt log"
            );
        }
        let raw = fs::read(case.independent.dataset.source().join("validation.csv"))?;
        self.replay(&Reference::new(case, copies, csvs, &raw)?)
    }

    fn replay(&self, reference: &Reference) -> Result<Value> {
        let mut samples = [[Sample::default(); 3]; 6];
        let (mut serial, mut round, mut waits) = (0, 0, 0usize);
        for attempt in &self.attempts {
            let order = ORDERS.get(round).context("extra timing round")?;
            ensure!(
                attempt.round == round
                    && !attempt.histogram
                    && attempt.busy.is_empty() == attempt.accepted
                    && attempt.busy.iter().all(|s| !s.is_empty()),
                "unjustified timing retry"
            );
            let n = attempt.samples.iter().take_while(|s| s.is_some()).count();
            ensure!(
                n > 0
                    && (!attempt.accepted || n == 3)
                    && attempt.samples[n..].iter().all(Option::is_none),
                "incomplete timing triple"
            );
            waits = waits
                .checked_add(attempt.waits)
                .context("wait count overflow")?;
            for (&mode, observation) in order.iter().zip(attempt.samples.iter().flatten()) {
                let sample = reference.check(observation, serial, mode)?;
                if attempt.accepted && round != 0 {
                    samples[round - 1][mode] = sample;
                }
                serial += 1;
            }
            round += usize::from(attempt.accepted);
        }
        ensure!(round == ORDERS.len(), "missing timing rounds");
        Ok(
            json!({"copies":self.copies,"rows":reference.rows,"waits":waits,
            "rejected_attempts":self.attempts.len()-round,"checked_processes":serial,
            "H_vs_I":compare(&samples,1,2)?, "H_vs_S":compare(&samples,0,2)?,
            "I_vs_S":compare(&samples,0,1)?}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_warmup_partial_retry_order_and_costs_before_summarizing() -> Result<()> {
        let (mut study, mut reader) = super::super::tests::archive()?;
        let case = &mut study.cases[0];
        let csvs = case.read_split(&mut reader, "validation", None)?;
        let input = include_bytes!("../../../../../../examples/airfoil/validation.csv");
        let reference = Reference::new(case, 32, &csvs, input)?;
        let work = &mut case.serving[1];
        let good = work.replay(&reference)?;
        assert_eq!(good["checked_processes"], 22);
        assert_eq!(good["rejected_attempts"], 1);
        // A real build overlap interrupted the first attempt at round 3.
        let invalid = |edit: fn(&mut [Attempt])| -> Result<()> {
            let mut copy: Workload = serde_json::from_value(json!(work))?;
            edit(&mut copy.attempts);
            ensure!(copy.replay(&reference).is_err(), "accepted changed ledger");
            Ok(())
        };
        invalid(|a| a[0].samples[1].as_mut().unwrap().csv_sha256.clear())?;
        invalid(|a| a[1].samples.swap(0, 1))?;
        invalid(|a| a[2].samples[0].as_mut().unwrap().report["member_sha256"][0] = json!("wrong"))?;
        invalid(|a| a[3].samples[0].as_mut().unwrap().input_sha256.clear())?;
        invalid(|a| a[3].busy.clear())?;
        invalid(|a| {
            a[3].busy.clear();
            a[3].accepted = true;
        })?;
        invalid(|a| a[4].round += 1)?;
        invalid(|a| a[5].samples[0].as_mut().unwrap().report["predict_seconds"] = json!(999.))?;
        invalid(|a| a[6].samples[2].as_mut().unwrap().process.peak_rss_bytes = Some(1))?;
        work.attempts[1].samples[0]
            .as_mut()
            .unwrap()
            .process
            .peak_rss_bytes = None;
        let partial = work.replay(&reference)?;
        assert_eq!(partial["H_vs_I"], good["H_vs_I"]);
        assert_eq!(
            partial["H_vs_S"]["predict_ms"],
            good["H_vs_S"]["predict_ms"]
        );
        assert!(partial["H_vs_S"]["peak_mib"].is_null());
        assert!(partial["I_vs_S"]["peak_bytes"].is_null());
        work.attempts.remove(3);
        assert!(work.replay(&reference).is_err());
        Ok(())
    }

    #[test]
    fn require_five_strict_wins_and_a_paired_reduction() -> Result<()> {
        let mut measurements = [[Sample::default(); 3]; 6];
        for (pair, factor) in measurements.iter_mut().zip([0.8, 0.8, 0.9, 0.9, 1., 1.]) {
            pair[1].predict_ms = 100.;
            pair[2].predict_ms = 100. * factor;
        }
        let report = compare(&measurements, 1, 2)?;
        assert!(report["peak_bytes"].is_null());
        assert_eq!(report["paired_predict_percent"], -10.);
        assert_eq!(report["faster"], false);
        measurements[4][2].predict_ms = 99.;
        assert_eq!(compare(&measurements, 1, 2)?["faster"], true);
        Ok(())
    }
}

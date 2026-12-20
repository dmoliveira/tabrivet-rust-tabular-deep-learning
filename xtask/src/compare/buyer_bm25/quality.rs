//! The final period is independent of the cost schedule. Persist each
//! shopper trace before checking or summarizing it, including on failure.
use super::*;
use crate::compare::{decay, purchases};

const HELD_OUT: &str = "0dd8322d047e3276bd7c3234ffe69ba73ba4368ee52c88c0793413e8ea7e1ef9";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Study {
    lock_sha256: String,
    pub worker_sha256: String,
    implicit_sha256: String,
    pub cases: [Case; CASES.len()],
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Case {
    pub report: Value,
    trace_sha256: String,
}

fn path(dir: &Path, i: usize, suffix: &str) -> PathBuf {
    let (c, cohort) = CASES[i];
    dir.join(format!(
        "native-buyer-bm25-{}-{}.{suffix}",
        WIDTHS[c],
        cohort.name()
    ))
}

impl Study {
    fn check(&self, refs: &Controls) -> Result<()> {
        let published = Path::new(RESULTS).join(SCORES);
        ensure!(
            digest(&published)? == HELD_OUT,
            "published October results changed"
        );
        let expected: Study = document(published)?;
        ensure!(
            self.cases == expected.cases,
            "changed shopper traces or scored matrices"
        );
        for (i, case) in self.cases.iter().enumerate() {
            refs.check_case(i, &case.report)
                .with_context(|| format!("October case {i}"))?;
        }
        Ok(())
    }
}

pub(super) fn verified(
    dir: &Path,
    visit: impl FnMut(&[Shopper], &Value, &Value) -> Result<()>,
) -> Result<(Study, Value)> {
    let lock = Lock::read(dir)?;
    let study: Study = document(dir.join(SCORES))?;
    ensure!(
        study.worker_sha256 == lock.worker_sha256
            && study.lock_sha256 == digest(&dir.join(LOCK))?
            && study.implicit_sha256 == OCTOBER,
        "changed rehearsal, worker or independent reference"
    );
    study.check(&Controls::read(FINAL, OCTOBER)?)?;
    let effects = analyze(dir, &study, visit)?;
    ensure!(
        effects == read_json(&dir.join(EFFECTS))?,
        "changed buyer effects or decision"
    );
    Ok((study, effects))
}

pub(super) fn collect(dir: &Path) -> Result<()> {
    ensure!(
        !dir.join(SCORES).try_exists()? && !dir.join(EFFECTS).try_exists()?,
        "already scored this study"
    );
    for i in 0..CASES.len() {
        for suffix in ["json.gz", "report.json"] {
            ensure!(
                !path(dir, i, suffix).try_exists()?,
                "existing output for case {i}"
            );
        }
    }
    let lock = Lock::read(dir)?;
    let lock_sha256 = digest(&dir.join(LOCK))?;
    let refs = Controls::read(FINAL, OCTOBER)?;
    let bin = worker()?;
    let check = || -> Result<()> {
        ensure!(
            digest(&bin)? == lock.worker_sha256 && digest(&dir.join(LOCK))? == lock_sha256,
            "rehearse and score with the same worker and lock"
        );
        refs.check_files()
    };
    check()?;
    let run = |i: usize| -> Result<Case> {
        let (c, cohort) = CASES[i];
        let trace = path(dir, i, "json.gz");
        let report = invoke(command(&bin, c, "holdout", cohort.name())?.arg(&trace))?;
        save(&path(dir, i, "report.json"), &report)?;
        refs.check_case(i, &report)
            .with_context(|| format!("October case {i}"))?;
        println!(
            "{} products · {} · verified graph and pool against implicit",
            WIDTHS[c],
            cohort.name()
        );
        Ok(Case {
            report,
            trace_sha256: digest(&trace)?,
        })
    };
    let cases = [run(0)?, run(1)?, run(2)?, run(3)?];
    check()?;
    let study = Study {
        lock_sha256,
        worker_sha256: lock.worker_sha256,
        implicit_sha256: OCTOBER.into(),
        cases,
    };
    save(&dir.join(SCORES), &json!(study))?;
    study.check(&refs)?;
    let effects = analyze(dir, &study, |_, _, _| Ok(()))?;
    save(&dir.join(EFFECTS), &effects)?;
    print(&effects);
    Ok(())
}

fn analyze(
    dir: &Path,
    study: &Study,
    mut visit: impl FnMut(&[Shopper], &Value, &Value) -> Result<()>,
) -> Result<Value> {
    let mut cases = vec![];
    for (c, width) in WIDTHS.into_iter().enumerate() {
        // Use an earlier trace to check the original IDs and gaps, which
        // are not recoverable from the recommendation matrix alone.
        let (_, population) = decay::population(c)?;
        for i in [2 * c, 2 * c + 1] {
            let cohort = CASES[i].1;
            let case = &study.cases[i];
            let trace = path(dir, i, "json.gz");
            ensure!(
                digest(&trace)? == case.trace_sha256,
                "changed shopper trace {i}"
            );
            let rows = purchases::read_lists(&trace, width, &case.report, METHODS)?;
            purchases::check_cohort(&rows, &population, cohort)?;
            let mut summary = purchases::analyze(
                &rows,
                width,
                &case.report,
                METHODS,
                &[[1, 0], [1, 2], [1, 3], [5, 4]],
            )?;
            summary["cohort"] = json!(cohort.name());
            visit(&rows, &case.report, &summary)?;
            cases.push(summary);
        }
    }
    let key = "bm25_minus_cosine";
    let mut checks = purchases::quality(&cases[2]["pairs"][key]["all"])?;
    checks["incoming_improves"] = json!(
        cases[3]["pairs"][key]["all"]["ndcg10"]["mean_delta"]
            .as_f64()
            .context("missing incoming result")?
            > 0.
    );
    Ok(json!({
        "study_sha256":digest(&dir.join(SCORES))?,
        "bootstrap":{"draws":DRAWS,"splitmix64_state":SEED,"unit":"buyer"},
        "primary":{"products":WIDTHS[1],"cohort":"all","contrast":key},
        "favor_bm25":purchases::passes(&checks),"checks":checks,"cases":cases,
    }))
}

pub(super) fn print(effects: &Value) {
    for i in [2, 3, 0, 1] {
        let case = &effects["cases"][i];
        let change = &case["pairs"]["bm25_minus_cosine"]["all"];
        println!(
            "{} products · {} · {} buyers / {} shoppers",
            case["products"],
            CASES[i].1.name(),
            case["buyers"],
            case["shoppers"]
        );
        for (key, name) in [("ndcg10", "NDCG@10"), ("recall50", "recall@50")] {
            let m = &change[key];
            println!(
                "  BM25 − Cosine · {name} ↑ {:+.6} · 95% [{:+.6}, {:+.6}] · {} wins / {} ties / {} losses",
                m["mean_delta"].as_f64().unwrap(),
                m["ci95"][0].as_f64().unwrap(),
                m["ci95"][1].as_f64().unwrap(),
                m["wins"],
                m["ties"],
                m["losses"]
            );
        }
        println!(
            "  First-time hit@10 ↑ · {} buyers gained / {} lost",
            change["gained_first_new"][0], change["lost_all_new"][0]
        );
    }
    println!(
        "Favor BM25: {} · {}",
        effects["favor_bm25"], effects["checks"]
    );
}

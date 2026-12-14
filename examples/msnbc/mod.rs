//! Compare next-section shortlists, with the same visitors for every method.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};
use tabrivet::{ClassificationReport, features::Transitions, metrics::ClassificationScores};

const N: usize = 17;

#[derive(Deserialize)]
struct Visit {
    lag2: usize,
    lag1: usize,
    next: usize,
}

fn visits(path: &Path) -> Result<impl Iterator<Item = Result<Visit>>> {
    Ok(csv::Reader::from_path(path)?.into_deserialize().map(|row| {
        let visit: Visit = row?;
        ensure!(
            visit.lag2 < N && visit.lag1 < N && visit.next < N,
            "unknown section"
        );
        Ok(visit)
    }))
}

// Cache log weights and stable top-three lists once per training context.
struct Rule {
    logits: [f32; N],
    top: [usize; 3],
}

impl Rule {
    fn new(counts: &[u64], prior: &[f32]) -> Self {
        let logits = std::array::from_fn(|i| (counts[i] as f64 + f64::from(prior[i])).ln() as f32);
        let mut order: [usize; N] = std::array::from_fn(|i| i);
        order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        Self {
            logits,
            top: [order[0], order[1], order[2]],
        }
    }
}

#[derive(Default, Serialize)]
struct Hits {
    rows: u64,
    top1: u64,
    top3: u64,
}

#[derive(Default, Serialize)]
struct Breakdown {
    repeat: Hits,
    switch: Hits,
}

impl Breakdown {
    fn add(&mut self, visit: &Visit, top: [usize; 3]) {
        let part = if visit.next == visit.lag1 {
            &mut self.repeat
        } else {
            &mut self.switch
        };
        part.rows += 1;
        part.top1 += u64::from(visit.next == top[0]);
        part.top3 += u64::from(top.contains(&visit.next));
    }

    fn check(&self, name: &str, report: &ClassificationReport) -> Result<()> {
        ensure!(
            self.repeat.rows + self.switch.rows == report.metrics.rows()
                && self.repeat.top1 + self.switch.top1 == report.top_k_accuracy[0].hits
                && self.repeat.top3 + self.switch.top3 == report.top_k_accuracy[2].hits,
            "shortlist and report disagree for {name}"
        );
        println!(
            "  {name:<12} log loss ↓ {:.4} · top 1 ↑ {:5.2}% · top 3 ↑ {:5.2}% · switches hit@3 {}/{}",
            report.metrics.score(),
            100. * report.top_k_accuracy[0].accuracy,
            100. * report.top_k_accuracy[2].accuracy,
            self.switch.top3,
            self.switch.rows,
        );
        Ok(())
    }
}

pub fn compare(
    train: &Path,
    input: &Path,
    run: &Path,
    network: &ClassificationReport,
) -> Result<()> {
    let mut last = Transitions::new(N)?;
    let mut pairs = vec![Transitions::new(N)?; N];
    for visit in visits(train)? {
        let v = visit?;
        last.observe(v.lag1, v.next)?;
        pairs[v.lag2].observe(v.lag1, v.next)?;
    }
    let popular = Rule::new(last.totals(), &[1.; N]);
    let mut one = Vec::new();
    let mut two = Vec::new();
    let probabilities = last.probabilities()?;
    for (i, row) in probabilities.rows().enumerate() {
        one.push(Rule::new(last.counts(i)?, &[1.; N]));
        // Smooth rare two-section contexts toward the last-section rule.
        // Give the prior N observations in total, even for unseen contexts.
        let prior = row.iter().map(|p| p * N as f32).collect::<Vec<_>>();
        for table in &pairs {
            two.push(Rule::new(table.counts(i)?, &prior));
        }
    }

    let mut lists =
        csv::Reader::from_path(run.join("shortlist.csv"))?
            .into_deserialize::<(usize, f64, usize, f64, usize, f64)>();
    let mut scores = [
        ClassificationScores::new(N)?,
        ClassificationScores::new(N)?,
        ClassificationScores::new(N)?,
    ];
    let mut groups: [Breakdown; 3] = Default::default();
    let mut model = Breakdown::default();
    for visit in visits(input)? {
        let v = visit?;
        let (a, _, b, _, c, _) = lists.next().context("short shortlist file")??;
        model.add(&v, [a, b, c]);
        let rules = [&popular, &one[v.lag1], &two[v.lag1 * N + v.lag2]];
        for ((report, group), rule) in scores.iter_mut().zip(&mut groups).zip(rules) {
            report.push_logits(v.next, &rule.logits)?;
            group.add(&v, rule.top);
        }
    }
    ensure!(lists.next().is_none(), "extra shortlist rows");
    let mut results = serde_json::Map::new();
    for ((name, scores), breakdown) in ["popularity", "last_one", "last_two"]
        .into_iter()
        .zip(scores)
        .zip(groups)
    {
        let report = scores.finish()?;
        breakdown.check(name, &report)?;
        results.insert(
            name.into(),
            serde_json::json!({"report": report, "hits": breakdown}),
        );
    }
    model.check("TabRivet", network)?;
    results.insert("network_hits".into(), serde_json::to_value(model)?);
    fs::write(
        run.join("baselines.json"),
        serde_json::to_vec_pretty(&results)?,
    )?;
    Ok(())
}

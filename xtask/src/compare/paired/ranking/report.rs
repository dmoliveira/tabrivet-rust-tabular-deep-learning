//! Report the two native modes separately regardless of validation choice.
//! The bootstrap resamples complete queries, never seeds or individual rows.
use super::{
    Experiment, Method, SEEDS, methods,
    serve::Trial,
    trace::{Query, Score, Scores},
};
use crate::compare::{atlas::Timing, report::median, resample};
use anyhow::{Context, Result, ensure};

pub(in crate::compare) struct Cost {
    pub ms: f64,
    pub peak: Option<u64>,
}

pub(super) fn peak(values: impl Iterator<Item = Option<u64>>) -> Option<u64> {
    let mut values = values.collect::<Option<Vec<_>>>()?;
    values.sort_unstable();
    Some(values[1])
}

fn cost(times: [&Timing; 3]) -> Cost {
    Cost {
        ms: median(&mut times.map(|p| 1000. * p.wall_seconds)),
        peak: peak(times.iter().map(|p| p.peak_rss_bytes)),
    }
}

pub(in crate::compare) struct Arm {
    pub method: Method,
    pub validation: Score,
    pub test: Option<Score>,
    pub reversed: Option<Score>,
    pub fit: Cost,
    pub validation_cost: Cost,
    pub test_cost: Option<Cost>,
    pub requests: Trial,
    pub rounds: [Trial; 3],
}

pub(in crate::compare) struct Difference {
    pub seed: u64,
    pub delta: f64,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
}

pub(in crate::compare) struct Comparison {
    pub pairs: Vec<Difference>,
    pub delta: f64,
    pub interval: [f64; 2],
    pub reverse_delta: f64,
    pub recommend: bool,
}

pub(in crate::compare) struct Summary {
    pub experiment: Experiment,
    pub queries: Vec<Query>,
    pub arms: Vec<Arm>,
    pub comparison: Option<Comparison>,
}

fn compare(ex: &Experiment, scores: &Scores, arms: &[Arm]) -> Result<Comparison> {
    let mut pairs = Vec::new();
    let mut paired = vec![[0.]; ex.inputs["test"].eligible];
    for seed in SEEDS {
        let query = |method| {
            scores
                .test
                .get(&ex.fit(method, seed)?.case.name())
                .context("missing test lists")
        };
        let (a, b) = (query(Method::Uniform)?, query(Method::Swap)?);
        ensure!(a.len() == paired.len() && b.len() == paired.len());
        let (mut wins, mut losses, mut sum) = (0, 0, 0.);
        for ((&before, &after), row) in a.iter().zip(b).zip(&mut paired) {
            wins += usize::from(after > before);
            losses += usize::from(after < before);
            sum += after - before;
            row[0] += after - before;
        }
        pairs.push(Difference {
            seed,
            delta: sum / a.len() as f64,
            wins,
            ties: a.len() - wins - losses,
            losses,
        });
    }
    for row in &mut paired {
        row[0] /= 3.;
    }
    let [interval] = resample::paired(&paired, 10000, 42);
    let delta = pairs.iter().map(|p| p.delta).sum::<f64>() / 3.;
    let reverse_delta = arms[1].reversed.unwrap().ndcg - arms[0].reversed.unwrap().ndcg;
    let recommend = ex.selected == Method::Swap
        && pairs.iter().all(|p| p.delta > 0.)
        && delta >= 0.005
        && interval[0] > 0.
        && reverse_delta > 0.
        && arms[1].test.unwrap().mrr >= arms[0].test.unwrap().mrr;
    Ok(Comparison {
        pairs,
        delta,
        interval,
        reverse_delta,
        recommend,
    })
}

pub(super) fn summary(
    ex: Experiment,
    scores: Scores,
    trials: &[Trial],
    trees: bool,
    test: bool,
) -> Result<Summary> {
    let mut arms = Vec::new();
    for method in methods(trees) {
        let fits = ex.paired(method)?;
        let selected: [Trial; 3] = trials
            .iter()
            .filter(|t| t.case == fits[0].case)
            .copied()
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected three serving rounds"))?;
        let middle = |f: fn(Trial) -> f64| median(&mut selected.map(f));
        arms.push(Arm {
            method,
            validation: Score::mean(fits.iter().map(|f| f.exports["validation"].stable)),
            test: test.then(|| Score::mean(fits.iter().map(|f| f.exports["test"].stable))),
            reversed: test.then(|| Score::mean(fits.iter().map(|f| f.exports["test"].reversed))),
            fit: cost(fits.map(|f| &f.process)),
            validation_cost: cost(fits.map(|f| &f.exports["validation"].process)),
            test_cost: test.then(|| cost(fits.map(|f| &f.exports["test"].process))),
            rounds: selected,
            requests: Trial {
                case: fits[0].case,
                peak: peak(selected.iter().map(|t| t.peak)),
                p50: middle(|t| t.p50),
                p95: middle(|t| t.p95),
                p99: middle(|t| t.p99),
                rate: middle(|t| t.rate),
            },
        });
    }
    let comparison = test.then(|| compare(&ex, &scores, &arms)).transpose()?;
    Ok(Summary {
        experiment: ex,
        queries: scores.queries,
        arms,
        comparison,
    })
}

impl Summary {
    pub(super) fn print(&self) {
        let mib = |bytes: Option<u64>| {
            bytes.map_or_else(|| "—".into(), |b| format!("{:.3}", b as f64 / 1048576.))
        };
        let quality = |s: Score| format!("{:.6} / {:.6} / {:.6}", s.ndcg, s.mrr, s.hit_rate);
        let timing = |c: &Cost| format!("{:.2} ms · {} MiB", c.ms, mib(c.peak));
        println!(
            "\n{} · validation selected {:?} · NDCG / MRR / hit rate @10 ↑",
            self.experiment.dataset.title(),
            self.experiment.selected
        );
        for a in &self.arms {
            println!("  {:?} · validation {}", a.method, quality(a.validation));
            if let (Some(test), Some(reversed)) = (a.test, a.reversed) {
                println!(
                    "    test {} · reversed ties {}",
                    quality(test),
                    quality(reversed)
                );
            }
            println!(
                "    fit ↓ {} · validation export ↓ {}",
                timing(&a.fit),
                timing(&a.validation_cost)
            );
            if let Some(c) = &a.test_cost {
                println!("    test export ↓ {}", timing(c));
            }
            let r = &a.requests;
            println!(
                "    query p50/p95/p99 ↓ {:.3}/{:.3}/{:.3} µs · {:.0} requests/s ↑ · {} MiB ↓",
                r.p50,
                r.p95,
                r.p99,
                r.rate,
                mib(r.peak)
            );
        }
        if let Some(c) = &self.comparison {
            for p in &c.pairs {
                println!(
                    "  Seed {} Δ {:+.6} · {} improved / {} tied / {} worse",
                    p.seed, p.delta, p.wins, p.ties, p.losses
                );
            }
            println!(
                "  Swap − Uniform {:+.6} [{:+.6}, {:+.6}] · reversed {:+.6} · recommend Swap: {}",
                c.delta, c.interval[0], c.interval[1], c.reverse_delta, c.recommend
            );
        }
    }
}

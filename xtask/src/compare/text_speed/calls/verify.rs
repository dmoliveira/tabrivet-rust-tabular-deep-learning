use super::{
    AUDITED, Allocation, DEADLINES_NS, Events, FILE, MODES, PLAN, PROTOCOL, RESULTS, Sample, Study,
    Summary, Timing, Workload, passes, workloads,
};
use crate::compare::{digest, report::median, trials, valid_hash};
use anyhow::{Context, Result, ensure};
use flate2::read::MultiGzDecoder;
use std::{fs::File, io::Read, path::Path};

// Independently parsed from the original seed-42 probability CSVs, hashing
// each f32 in little-endian row order. Check local replays too: a plausible
// but swapped digest should not pass just because it has the right length.
const OUTPUT_BITS: [&str; 6] = [
    "2200ff8716766104d9a1421cbe4cad2909aa0dc125e1269e999612fb83542ac5",
    "accf76bb8ff3bc7f56d099979996daab0bf94f04feabfcba00434cb84166df25",
    "5eeaa2426b62bb2e5196c397cbbffd72baa3145450ead6dd7e736b953d7eb5f1",
    "e6b9f3e3eaaa3603cb805e54f6b4c2ccabaa8f746c30d05071841c139219d8a5",
    "7e5055b05051e1a504040eb9a2f1c792f4e083599803d4178375cd2042e4a86e",
    "015c2c2c017afe750c6764d337647787462535a42c18211e631230a0aad854d5",
];

impl Events {
    fn check(&self, a: &Self, b: &Self) -> Result<()> {
        let values = |e: &Self| {
            [
                e.allocations,
                e.reallocations,
                e.frees,
                e.allocated_bytes,
                e.freed_bytes,
            ]
        };
        ensure!(
            [a, b, self].iter().all(|e| e.allocations == e.frees
                && e.allocated_bytes == e.freed_bytes
                && e.allocated_bytes >= e.allocations)
                && values(a)
                    .into_iter()
                    .zip(values(b))
                    .zip(values(self))
                    .all(|((a, b), n)| a.checked_add(b) == Some(n)),
            "inconsistent allocator totals"
        );
        Ok(())
    }
}

impl Allocation {
    fn check(&self, workload: &Workload) -> Result<()> {
        let (a, b, all) = (&self.ascii, &self.non_ascii, &self.all);
        ensure!(
            self.content_sha256 == workload.case.content_sha256
                && self.buffer_bytes > 0
                && all.calls == workload.case.rows
                && b.calls
                    == if workload.case.name == "news" {
                        2141
                    } else {
                        1
                    }
                && a.calls == all.calls - b.calls
                && a.session == Events::default()
                && a.owned.allocations >= a.calls as u64
                && b.owned.allocations >= b.calls as u64,
            "invalid warmed allocation counts"
        );
        all.owned.check(&a.owned, &b.owned)?;
        all.session.check(&a.session, &b.session)
    }
}

impl Timing {
    fn on_time(&self) -> [u64; DEADLINES_NS.len()] {
        let mut bins = self.bins.iter().peekable();
        let mut count = 0;
        DEADLINES_NS.map(|deadline| {
            while let Some(&[_, n]) = bins.next_if(|&&[ns, _]| ns <= deadline) {
                count += n;
            }
            count
        })
    }

    /// Nearest rank on every sample, not an average of pass percentiles.
    fn quantiles(&self) -> Result<[u64; 3]> {
        let ranks = [50, 95, 99].map(|p| (self.calls * p).div_ceil(100));
        let mut q = [0; 3];
        let mut total = 0;
        let mut ns = 0u128;
        let mut previous = None;
        for &[value, frequency] in &self.bins {
            ensure!(
                previous.replace(value).is_none_or(|v| v < value)
                    && frequency > 0
                    && frequency <= (self.calls - total) as u64,
                "invalid latency bin"
            );
            let end = total + frequency as usize;
            ns += u128::from(value) * u128::from(frequency);
            for (i, k) in ranks.iter().enumerate() {
                if total < *k && *k <= end {
                    q[i] = value;
                }
            }
            total = end;
        }
        ensure!(
            total == self.calls && ns > 0 && ns <= u128::from(self.elapsed_ns),
            "missing samples or durations exceed measurement window"
        );
        Ok(q)
    }
}

fn title(w: &Workload) -> &'static str {
    match (w.case.name.as_str(), w.method.as_str()) {
        ("words", "logistic") => "Reviews · words · logistic",
        ("words", _) => "Reviews · words · ReLU 32",
        ("triples", "logistic") => "Reviews · words + triples · logistic",
        ("triples", _) => "Reviews · words + triples · ReLU 32",
        ("news", "logistic") => "News · words · logistic",
        _ => "News · words · ReLU 32",
    }
}

impl Workload {
    fn summary(&self) -> Result<Summary> {
        let calls = self.passes * self.case.rows;
        let counters = &self.allocations;
        counters.check(self)?;
        let pair = |samples: &[Sample]| {
            trials::compare_pair(
                samples
                    .iter()
                    .map(|s| (&s.trial, s.timing.elapsed_ns as f64 * 1e-9)),
                &MODES,
                MODES,
            )
        };
        // Validate warm-ups and the pairing order for both sets of workers
        // before skipping the first pair from every statistic.
        let time = pair(&self.throughput)?;
        pair(&self.latency)?;
        let mut latencies = [vec![], vec![]];
        let mut on_time = [vec![], vec![]];
        for (histogram, samples) in [(false, &self.throughput), (true, &self.latency)] {
            for (i, s) in samples.iter().enumerate() {
                let t = &s.timing;
                let session = s.trial.mode() == "session";
                let total = [t.load_ns, t.first_ns, t.setup_ns.unwrap_or(0), t.elapsed_ns]
                    .into_iter()
                    .map(u128::from)
                    .sum::<u128>();
                ensure!(
                    t.calls == calls
                        && t.setup_ns.is_some() == session
                        && t.buffer_bytes == session.then_some(counters.buffer_bytes)
                        && total as f64 <= s.trial.wall_seconds() * 1e9 + 1.
                        && t.bins.is_empty() != histogram,
                    "changed setup, message count, window or buffer capacity"
                );
                if histogram {
                    let q = t.quantiles()?;
                    if i >= MODES.len() {
                        latencies[usize::from(session)].push(q);
                        on_time[usize::from(session)].push(t.on_time());
                    }
                }
            }
        }
        let mut p99_changes = latencies[1]
            .iter()
            .zip(&latencies[0])
            .map(|(b, a)| b[2] as f64 - a[2] as f64)
            .collect::<Vec<_>>();
        let latency_ns = latencies.map(|values| {
            [0, 1, 2].map(|i| median(&mut values.iter().map(|v| v[i] as f64).collect::<Vec<_>>()))
        });
        let samples = &self.throughput[MODES.len()..];
        let by_mode = |mode| {
            samples
                .iter()
                .filter(move |s| s.trial.mode() == mode)
                .map(|s| &s.timing)
        };
        let cold = |mode, select: fn(&Timing) -> u64| {
            median(&mut by_mode(mode).map(|t| select(t) as f64).collect::<Vec<_>>())
        };
        let calls_per_second = MODES.map(|mode| {
            median(
                &mut by_mode(mode)
                    .map(|t| calls as f64 * 1e9 / t.elapsed_ns as f64)
                    .collect::<Vec<_>>(),
            )
        });
        let mut changes: Vec<_> = by_mode("owned")
            .zip(by_mode("session"))
            .map(|(a, b)| (b.elapsed_ns as f64 - a.elapsed_ns as f64) / calls as f64)
            .collect();
        changes.sort_unstable_by(f64::total_cmp);
        Ok(Summary {
            title: title(self),
            rows: self.case.rows,
            calls,
            time,
            calls_per_second,
            range_ns: [changes[0], changes[5]],
            latency_ns,
            p99_delta_ns: median(&mut p99_changes),
            p99_faster: p99_changes.iter().filter(|&&n| n < 0.).count(),
            on_time,
            load_us: MODES.map(|m| cold(m, |t| t.load_ns) / 1e3),
            first_ns: MODES.map(|m| cold(m, |t| t.first_ns)),
            setup_ns: cold("session", |t| t.setup_ns.unwrap()),
            buffers: counters.buffer_bytes,
            non_ascii: counters.non_ascii.calls,
            allocations: [
                counters.all.owned.allocations,
                counters.all.session.allocations,
            ],
            resizes: [
                counters.all.owned.reallocations,
                counters.all.session.reallocations,
            ],
            allocated_bytes: [
                counters.all.owned.allocated_bytes,
                counters.all.session.allocated_bytes,
            ],
        })
    }
}

pub(in crate::compare) fn summaries(dir: &Path) -> Result<Vec<Summary>> {
    let path = dir.join(FILE);
    if dir == Path::new(RESULTS) {
        ensure!(digest(&path)? == AUDITED, "changed single-message archive");
    }
    let mut reader = MultiGzDecoder::new(File::open(path)?).take(16 << 20);
    let study: Study = serde_json::from_reader(&mut reader)?;
    let cases = workloads()?;
    ensure!(
        reader.limit() > 0
            && study.protocol_sha256 == PLAN
            && digest(Path::new(PROTOCOL))? == PLAN
            && valid_hash(&study.worker_sha256)
            && valid_hash(&study.allocation_worker_sha256)
            && study.worker_sha256 != study.allocation_worker_sha256
            && cases.len() == OUTPUT_BITS.len()
            && study.workloads.len() == cases.len(),
        "invalid single-message study"
    );
    study
        .workloads
        .iter()
        .zip(cases.into_iter().zip(OUTPUT_BITS))
        .map(|(w, ((method, case), bits))| {
            ensure!(
                w.case == case
                    && w.method == method
                    && w.passes == passes(&case)
                    && valid_hash(&w.model_file_sha256)
                    && w.bits_sha256 == bits,
                "different frozen model, workload or probability bits: {} · {method}",
                case.name
            );
            w.summary().with_context(|| title(w))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_ranks_span_ties_and_preserve_the_slow_tail() -> Result<()> {
        let mut t = Timing {
            load_ns: 0,
            setup_ns: None,
            first_ns: 0,
            buffer_bytes: None,
            calls: 101,
            elapsed_ns: 5000,
            bins: vec![[1, 50], [8, 45], [42, 4], [73, 1], [2000, 1]],
        };
        assert_eq!(t.quantiles()?, [8, 42, 73]);
        assert_eq!(t.on_time(), [100, 100, 100, 100, 100, 101, 101, 101, 101]);
        t.elapsed_ns = 2400;
        assert!(t.quantiles().is_err());
        t.elapsed_ns = 5000;
        t.bins.pop();
        assert!(t.quantiles().is_err());
        t.bins.push([73, 1]);
        assert!(t.quantiles().is_err());
        Ok(())
    }
}

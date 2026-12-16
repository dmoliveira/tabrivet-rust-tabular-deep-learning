use super::{
    AUDITED, Allocation, DEADLINES_NS, Events, FILE, MODES, PLAN, PROTOCOL, RESULTS, Study,
    Summary, Workload, passes, workloads,
};
use crate::compare::{
    calls::{Timing, analyze},
    digest, valid_hash,
};
use anyhow::{Context, Result, ensure};
use flate2::read::MultiGzDecoder;
use std::{fs::File, io::Read, path::Path};

// Independently parsed from the original seed-42 probability CSVs, hashing
// each f32 in little-endian row order. Check local replays too: a plausible
// but swapped digest should not pass just because it has the right length.
pub(super) const OUTPUT_BITS: [&str; 6] = [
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
                && a.calls.checked_add(b.calls) == Some(all.calls)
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
        let calls = self
            .passes
            .checked_mul(self.case.rows)
            .context("call count overflow")?;
        let counters = &self.allocations;
        counters.check(self)?;
        let buffers = counters.buffer_bytes;
        let stats = analyze(
            &self.throughput,
            &self.latency,
            &MODES,
            calls,
            [None, Some(buffers)],
        )?;
        let on_time = MODES.map(|mode| {
            self.latency
                .iter()
                .skip(MODES.len())
                .filter(|s| s.trial.mode() == mode)
                .map(|s| s.timing.on_time())
                .collect()
        });
        Ok(Summary {
            title: title(self),
            rows: self.case.rows,
            stats,
            on_time,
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
    fn deadlines_include_equal_times() {
        let t = Timing {
            load_ns: 0,
            setup_ns: None,
            first_ns: 0,
            buffer_bytes: None,
            calls: 101,
            elapsed_ns: 5000,
            bins: vec![[1, 50], [8, 45], [42, 4], [73, 1], [2000, 1]],
        };
        assert_eq!(t.on_time(), [100, 100, 100, 100, 100, 101, 101, 101, 101]);
    }
}

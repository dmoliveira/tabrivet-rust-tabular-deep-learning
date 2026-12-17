//! One fixed inference API, two binaries, separate allocator probes.
use super::{Sample, Summary, Timing, criteria};
use crate::{
    artifact,
    compare::{
        digest,
        trials::{SIDES, Trial},
        valid_hash,
    },
};
use anyhow::{Result, ensure};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::{
    collections::BTreeSet,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Workers<T> {
    pub calls: [T; 2],
    pub alloc: [T; 2],
}

impl Workers<String> {
    // Several formats share the same lengths and predictions. Bind each
    // observation (including warm-ups) to the verified request, not just
    // its position in the file.
    fn identity(&self, model: &str, output: &Value) -> Result<String> {
        let key = (&self.calls, &self.alloc, model, output);
        crate::install::sha256(serde_json::to_vec(&key)?.as_slice())
    }

    pub fn check(&self) -> Result<()> {
        let hashes: BTreeSet<_> = self
            .calls
            .iter()
            .chain(&self.alloc)
            .map(|h| h.to_ascii_lowercase())
            .collect();
        ensure!(
            hashes.len() == 4 && hashes.iter().all(|hash| valid_hash(hash)),
            "expected four distinct worker digests"
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    trial: Trial,
    timing: Timing,
    request_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Workload<P> {
    pub probes: [P; 2],
    throughput: Vec<Observation>,
    latency: Vec<Observation>,
}

impl<P> Workload<P> {
    pub fn new(
        probes: [P; 2],
        clocks: [Vec<Sample>; 2],
        workers: &Workers<String>,
        model: &str,
        output: &Value,
    ) -> Result<Self> {
        let id = workers.identity(model, output)?;
        let [throughput, latency] = clocks.map(|samples| {
            samples
                .into_iter()
                .map(|s| Observation {
                    trial: s.trial,
                    timing: s.timing,
                    request_sha256: id.clone(),
                })
                .collect()
        });
        Ok(Self {
            probes,
            throughput,
            latency,
        })
    }

    pub fn analyze(
        self,
        workers: &Workers<String>,
        model: &str,
        output: &Value,
        calls: usize,
        capacities: [Option<usize>; 2],
    ) -> Result<Summary> {
        let id = workers.identity(model, output)?;
        let checked = |observations: Vec<Observation>| -> Result<Vec<Sample>> {
            observations
                .into_iter()
                .map(|s| {
                    ensure!(s.request_sha256 == id, "mismatched timing request");
                    Ok(Sample {
                        trial: s.trial,
                        timing: s.timing,
                        output: None,
                    })
                })
                .collect()
        };
        super::analyze(
            &checked(self.throughput)?,
            &checked(self.latency)?,
            &SIDES,
            calls,
            capacities,
        )
    }
}

impl Workers<PathBuf> {
    pub fn prepare(previous: &Path, names: [&str; 2]) -> Result<(Self, Workers<String>)> {
        let [calls, alloc] = names.map(|name| {
            previous
                .join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
                .canonicalize()
        });
        let (calls, alloc) = (calls?, alloc?);
        let before = [digest(&calls)?, digest(&alloc)?];
        let flags = ["--release", "--no-default-features"];
        let programs = Self {
            calls: [calls, artifact(names[0], &flags)?],
            alloc: [alloc, artifact(names[1], &flags)?],
        };
        let workers = programs.hashes()?;
        workers.check()?;
        ensure!(
            [&workers.calls[0], &workers.alloc[0]] == before.each_ref(),
            "previous build overwritten"
        );
        Ok((programs, workers))
    }

    pub fn hashes(&self) -> Result<Workers<String>> {
        let pair = |p: &[PathBuf; 2]| -> Result<_> { Ok([digest(&p[0])?, digest(&p[1])?]) };
        Ok(Workers {
            calls: pair(&self.calls)?,
            alloc: pair(&self.alloc)?,
        })
    }
}

pub(in crate::compare) fn save(path: &Path, study: &impl Serialize) -> Result<()> {
    let file = BufWriter::new(File::create_new(path)?);
    let mut archive = GzEncoder::new(file, Compression::default());
    serde_json::to_writer(&mut archive, study)?;
    archive.finish()?.flush()?;
    Ok(())
}

pub(in crate::compare) fn read<T: DeserializeOwned>(
    dir: &Path,
    name: &str,
    audited: &str,
) -> Result<T> {
    read_bounded(dir, name, audited, 32 << 20)
}

pub(in crate::compare) fn read_bounded<T: DeserializeOwned>(
    dir: &Path,
    name: &str,
    audited: &str,
    limit: u64,
) -> Result<T> {
    let file = dir.join(name);
    if dir == Path::new("benchmarks/results") {
        ensure!(digest(&file)? == audited, "changed {name}");
    }
    let mut compressed = BufReader::new(File::open(file)?);
    let mut reader = BufReader::new(GzDecoder::new(&mut compressed)).take(limit);
    let study = serde_json::from_reader(&mut reader)?;
    ensure!(reader.limit() > 0, "oversized {name}");
    ensure!(compressed.fill_buf()?.is_empty(), "trailing data in {name}");
    Ok(study)
}

#[derive(Serialize)]
pub(in crate::compare) struct Decision {
    #[serde(rename = "primary_passed")]
    pub primary: bool,
    pub improved: usize,
    pub regressions: usize,
    pub peak_misses: usize,
    pub tail_misses: usize,
    pub heap_misses: usize,
    #[serde(rename = "affected")]
    projected: usize,
    #[serde(rename = "required_improvements")]
    required: usize,
}

impl Decision {
    /// Exclude negative controls before counting affected workloads.
    pub fn assess<'a>(
        required: usize,
        projected: impl Iterator<Item = (bool, &'a Summary)>,
    ) -> Self {
        let mut d = Self {
            primary: false,
            improved: 0,
            regressions: 0,
            peak_misses: 0,
            tail_misses: 0,
            heap_misses: 0,
            projected: 0,
            required,
        };
        for (primary, stats) in projected {
            let c = criteria(&stats.rounds, 5);
            if primary {
                d.primary = c.met();
            }
            d.projected += 1;
            d.improved += usize::from(c.faster);
            d.regressions += usize::from(c.regression);
            d.peak_misses += usize::from(!c.peak_ok);
            d.tail_misses += usize::from(!c.tail_ok);
        }
        d
    }

    pub fn adopt(&self) -> bool {
        self.primary
            && self.improved >= self.required
            && self.regressions == 0
            && self.peak_misses == 0
            && self.heap_misses == 0
    }

    pub fn print(&self) {
        println!(
            "Affected workloads: {}/{} improved · {} warm regressions · {} p99 flags · {} peak misses · {} heap misses (including controls) · primary {} · {}",
            self.improved,
            self.projected,
            self.regressions,
            self.tail_misses,
            self.peak_misses,
            self.heap_misses,
            if self.primary { "passed" } else { "missed" },
            if self.adopt() {
                "adopt"
            } else {
                "keep previous"
            }
        );
    }
}

pub(in crate::compare) fn role(stats: &Summary, primary: bool, control: bool) -> String {
    let c = criteria(&stats.rounds, 5);
    let role = if primary {
        "primary"
    } else if control {
        "control"
    } else {
        "replication"
    };
    format!(
        "{role}{}{}{}",
        if c.regression { " · warm > +2%" } else { "" },
        if !c.tail_ok { " · p99 > +5%" } else { "" },
        if !c.peak_ok {
            " · peak unavailable or > +1 MiB"
        } else {
            ""
        },
    )
}

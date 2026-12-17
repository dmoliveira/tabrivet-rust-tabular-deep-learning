//! A round can be one pair or an entire sequence of commands. Keep the
//! first uninterrupted attempt. Validate rejected prefixes as strictly as
//! retained commands; a replay never makes a decision based on their times.
use crate::compare::{atlas::Timing, calls::Guard, report::median, trials::costs::check_cost};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::{fs, path::Path};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Attempt<T> {
    round: usize,
    histogram: bool,
    waits: usize,
    busy: Vec<String>,
    accepted: bool,
    pub samples: Vec<Option<T>>,
}

pub(super) fn collect<T: Serialize + DeserializeOwned, const N: usize>(
    log: &Path,
    guarded: bool,
    round: usize,
    mut next: impl FnMut(usize) -> Result<T>,
) -> Result<Vec<Attempt<T>>> {
    if !guarded {
        return Ok(vec![Attempt {
            round,
            histogram: false,
            waits: 0,
            busy: vec![],
            accepted: true,
            samples: (0..N).map(|i| next(i).map(Some)).collect::<Result<_>>()?,
        }]);
    }
    let kept = Guard::new(log)?.schedule::<_, N>(round, next)?;
    let attempts = fs::read_to_string(log)?
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<Vec<Attempt<T>>>>()?;
    let last = attempts.last().context("missing guard log")?;
    ensure!(serde_json::to_value(&last.samples)? == serde_json::to_value(kept.as_slice())?);
    Ok(attempts)
}

pub(super) struct Kept<'a, T> {
    pub waits: usize,
    pub discarded_commands: usize,
    pub samples: Vec<&'a T>,
}

pub(super) fn audit<T>(
    attempts: &[Attempt<T>],
    guarded: bool,
    round: usize,
    commands: usize,
    mut check: impl FnMut(usize, &T) -> Result<()>,
) -> Result<Kept<'_, T>> {
    let mut waits = 0usize;
    let mut discarded_commands = 0;
    for (i, attempt) in attempts.iter().enumerate() {
        let count = attempt.samples.iter().take_while(|x| x.is_some()).count();
        ensure!(
            attempt.round == round
                && !attempt.histogram
                && attempt.accepted == (i + 1 == attempts.len())
                && attempt.accepted == attempt.busy.is_empty()
                && attempt.busy.iter().all(|name| Guard::detects(name))
                && (guarded || (attempt.accepted && attempt.waits == 0))
                && attempt.samples.len() == commands
                && count > 0
                && attempt.samples[count..].iter().all(Option::is_none)
                && (!attempt.accepted || count == commands),
            "incomplete command sequence or unjustified retry"
        );
        waits = waits.checked_add(attempt.waits).context("wait overflow")?;
        ensure!(waits < Guard::SLOT_SECONDS, "retry exceeded guard timeout");
        for (j, sample) in attempt.samples.iter().flatten().enumerate() {
            check(j, sample)?;
        }
        if !attempt.accepted {
            discarded_commands += count;
        }
    }
    let kept = attempts.last().context("missing schedule")?;
    Ok(Kept {
        waits,
        discarded_commands,
        samples: kept.samples.iter().flatten().collect(),
    })
}

#[derive(Serialize)]
pub(in crate::compare) struct Medians {
    pub wall_seconds: f64,
    pub peak_rss_bytes: Option<u64>,
    pub peak_rss_mib: Option<f64>,
    pub elapsed_seconds: f64,
    pub pre_report_peak_bytes: Option<u64>,
    pub pre_report_peak_mib: Option<f64>,
}

fn middle(peaks: [Option<u64>; 3]) -> Option<u64> {
    let [a, b, c] = peaks;
    let mut bytes = [a?, b?, c?];
    bytes.sort_unstable();
    Some(bytes[1])
}

/// One command per seed. A missing counter suppresses only its own median.
pub(super) fn medians<'a>(
    mut rows: impl Iterator<Item = (&'a Timing, &'a Value)>,
) -> Result<Medians> {
    let mut wall = [0.; 3];
    let mut elapsed = [0.; 3];
    let mut peaks = [None; 3];
    let mut internal = [None; 3];
    for i in 0..3 {
        let (process, report) = rows.next().context("missing command")?;
        (elapsed[i], internal[i]) = check_cost(process, report)?;
        wall[i] = process.wall_seconds;
        peaks[i] = process.peak_rss_bytes;
    }
    ensure!(rows.next().is_none(), "extra command");
    let peak_rss_bytes = middle(peaks);
    let pre_report_peak_bytes = middle(internal);
    let mib = |bytes: u64| bytes as f64 / 1_048_576.;
    Ok(Medians {
        wall_seconds: median(&mut wall),
        peak_rss_bytes,
        peak_rss_mib: peak_rss_bytes.map(mib),
        elapsed_seconds: median(&mut elapsed),
        pre_report_peak_bytes,
        pre_report_peak_mib: pre_report_peak_bytes.map(mib),
    })
}

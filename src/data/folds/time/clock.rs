//! Check clock order in constant space. When origins are available, a
//! second scan checks just the boundaries, even for irregular time steps.
use super::TimeWindow;
use crate::data::{Dataset, Decoder, csv::Fields};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{cmp::Ordering, path::Path};

/// Comparison rule for both time columns. No date parsing or conversion
/// of local times. Convert timestamps to the same time zone beforehand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum TimeOrder {
    /// Equal byte width in ascending UTF-8 byte order, e.g. `YYYY-MM-DD`.
    #[default]
    Text,
    /// Signed 64-bit integers, e.g. Unix timestamps or sample counters.
    Integer,
}

impl TimeOrder {
    fn compare(self, a: &str, b: &str) -> Result<Ordering> {
        match self {
            Self::Text => {
                ensure!(a.len() == b.len(), "expected fixed-width time keys");
                Ok(a.cmp(b))
            }
            Self::Integer => Ok(a
                .parse::<i64>()
                .context("expected integer time")?
                .cmp(&b.parse::<i64>().context("expected integer time")?)),
        }
    }
}

/// Audit columns for [`super::CsvTimeFolds`]. Use one row per target
/// time. Keys must be trimmed, nonempty and at most 256 bytes.
#[derive(Clone, Debug, Serialize)]
pub struct TimeAxis {
    /// Strictly increasing target times.
    pub time: String,
    /// Optional nondecreasing prediction times, no later than their target.
    pub origin: Option<String>,
    /// How to compare every key.
    pub order: TimeOrder,
}

impl TimeAxis {
    /// Start with a single fixed-width, lexicographically ordered key.
    pub fn new(time: impl Into<String>) -> Self {
        Self {
            time: time.into(),
            origin: None,
            order: TimeOrder::Text,
        }
    }

    /// Check label availability across every gap. Equality is allowed:
    /// a reading can be used as soon as it arrives.
    pub fn with_origin(mut self, origin: impl Into<String>) -> Self {
        self.origin = Some(origin.into());
        self
    }

    pub(super) fn inspect(&self, path: &Path) -> Result<Dataset> {
        let mut last_time = String::new();
        let mut last_origin = String::new();
        Source::open(path, self)?.scan(|i, _, time, origin| {
            for key in std::iter::once(time).chain(origin) {
                ensure!(
                    !key.is_empty()
                        && key.len() <= 256
                        && key.trim() == key
                        && !key.contains(char::is_control),
                    "invalid time key"
                );
            }
            if i == 0 {
                self.order.compare(time, time)?;
            } else {
                ensure!(
                    self.order.compare(&last_time, time)?.is_lt(),
                    "target times must strictly increase"
                );
            }
            time.clone_into(&mut last_time);
            if let Some(origin) = origin {
                ensure!(
                    !self.order.compare(origin, time)?.is_gt(),
                    "origin is later than target time"
                );
                ensure!(
                    i == 0 || !self.order.compare(&last_origin, origin)?.is_gt(),
                    "origins must not go backwards"
                );
                origin.clone_into(&mut last_origin);
            }
            Ok(())
        })
    }

    pub(super) fn check_boundaries(
        &self,
        path: &Path,
        input: &Dataset,
        windows: &[TimeWindow],
    ) -> Result<()> {
        // For each transition save one label and compare it with just
        // the first origin on the right. Monotonicity covers all others.
        // Sorting the events also handles gaps wider than a test window.
        // If selection is one row, check its origin against training
        // before saving its own label for the next transition.
        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        enum Event {
            CheckOrigin,
            SaveLabel,
        }
        let mut events = Vec::new();
        for (id, w) in windows.iter().enumerate() {
            let mut cut = |end: u64, start: u64, part| {
                events.push((end - 1, Event::SaveLabel, id, part));
                events.push((start, Event::CheckOrigin, id, part));
            };
            if let Some(s) = &w.selection {
                cut(w.train.end, s.start, "selection");
                cut(s.end, w.test.start, "test");
            } else {
                cut(w.train.end, w.test.start, "test");
            }
        }
        events.sort_unstable();
        let mut events = events.into_iter().peekable();
        let mut labels = vec![String::new(); windows.len()];
        let current = Source::open(path, self)?.scan(|i, _, time, origin| {
            while let Some((_, event, id, part)) = events.next_if(|e| e.0 == i) {
                if event == Event::CheckOrigin {
                    let origin = origin.context("missing origin")?;
                    ensure!(!self.order.compare(&labels[id], origin)?.is_gt(),
                        "fold {id}: preceding label arrives after the first {part} origin; increase the gap");
                } else {
                    ensure!(time.len() <= 256, "time key changed");
                    time.clone_into(&mut labels[id]);
                }
            }
            Ok(())
        })?;
        ensure!(
            &current == input && events.peek().is_none(),
            "CSV changed while checking time folds"
        );
        Ok(())
    }
}

pub(super) struct Source {
    decoder: Decoder,
    width: usize,
    time: usize,
    origin: Option<usize>,
}

impl Source {
    pub(super) fn open(path: &Path, axis: &TimeAxis) -> Result<Self> {
        let (decoder, columns) = Decoder::open_strict(path, true)?;
        let lookup = |key: &String| {
            columns
                .get(key)
                .copied()
                .with_context(|| format!("missing CSV time column {key}"))
        };
        let time = lookup(&axis.time)?;
        let origin = axis.origin.as_ref().map(lookup).transpose()?;
        ensure!(origin != Some(time), "use separate time and origin columns");
        Ok(Self {
            decoder,
            width: columns.len(),
            time,
            origin,
        })
    }

    pub(super) fn header(&self) -> Result<Fields<'_>> {
        self.decoder.replay(self.width)
    }

    pub(super) fn scan(
        mut self,
        mut visit: impl FnMut(u64, Fields<'_>, &str, Option<&str>) -> Result<()>,
    ) -> Result<Dataset> {
        let mut rows = 0u64;
        while let Some(fields) = self.decoder.read()? {
            let i = rows;
            rows = rows.checked_add(1).context("CSV row count overflow")?;
            ensure!(
                fields.len() == self.width,
                "data row {rows}: expected {} columns, got {}",
                self.width,
                fields.len()
            );
            let time = fields.raw_field(self.time);
            let origin = self.origin.map(|c| fields.raw_field(c));
            visit(i, fields, time, origin).with_context(|| format!("data row {rows}"))?;
        }
        Ok(Dataset {
            rows,
            groups: None,
            sha256: self.decoder.into_sha256()?,
        })
    }
}

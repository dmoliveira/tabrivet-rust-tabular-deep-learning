//! Stateless projection shared by the streaming dataset preparer and live scoring.
use anyhow::{Context, Result};

/// Behavior counts for a nonempty, oldest-first prefix of up to 256
/// different event types. The event IDs have no numeric ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct History {
    /// Number of unique event IDs in the prefix.
    pub distinct: usize,
    /// Number of changes between consecutive events.
    pub switches: usize,
    /// Length of the uninterrupted run at the end, including the last event.
    pub streak: usize,
    /// Total occurrences of the last event, including earlier runs.
    pub last_count: usize,
}

impl History {
    /// Count only the events supplied. Pass the slice **before** the prediction
    /// point. Uses a fixed 256-bit set and no heap allocations.
    ///
    /// ```
    /// use tabrivet::features::History;
    /// let events = [1, 2, 0, 2, 2, 0];
    /// let history = History::from_events(&events[..5])?;
    /// assert_eq!(history.distinct, 3);
    /// assert_eq!(history.switches, 3);
    /// assert_eq!(history.streak, 2);
    /// assert_eq!(history.last_count, 3);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn from_events(events: &[u8]) -> Result<Self> {
        let &last = events.last().context("empty event history")?;
        let mut seen = [0_u64; 4];
        let mut previous = events[0];
        let (mut switches, mut streak, mut last_count) = (0, 0, 0);
        for &event in events {
            seen[usize::from(event / 64)] |= 1 << (event % 64);
            last_count += usize::from(event == last);
            if event != previous {
                switches += 1;
                streak = 0;
                previous = event;
            }
            streak += 1;
        }
        Ok(Self {
            distinct: seen.iter().map(|w| w.count_ones() as usize).sum(),
            switches,
            streak,
            last_count,
        })
    }
}

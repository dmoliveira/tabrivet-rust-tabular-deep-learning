//! Point-in-time summaries for ordered event streams.
use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, hash_map::Entry},
    hash::Hash,
};

/// Observations of one key strictly before the requested timestamp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriorSummary {
    /// Number of earlier observations, including repeated values.
    pub count: u64,
    /// Time since the most recent earlier observation, in the caller's ticks.
    pub elapsed: u64,
    /// Arithmetic mean of the earlier values, accumulated in `f64`.
    pub mean: f64,
}

#[derive(Clone, Copy, Debug)]
struct State {
    last: u64,
    count: u64,
    sum: f64,
    // Frozen when a key enters a new timestamp. Interleaved keys and
    // arbitrary batch boundaries must not expose a peer from the same tick.
    before_tick: Option<PriorSummary>,
}

impl State {
    fn before(&self, at: u64) -> Option<PriorSummary> {
        if at == self.last {
            self.before_tick
        } else {
            Some(PriorSummary {
                count: self.count,
                elapsed: at - self.last,
                mean: self.sum / self.count as f64,
            })
        }
    }
}

/// One-pass, per-key features for a stream in nondecreasing timestamp order.
///
/// [`observe`](Self::observe) returns features for the **incoming** event,
/// then records its value. Neither the current event nor other events at that
/// timestamp contribute to the result. Use values known at arrival, not
/// delayed outcomes. Compute features before shuffling any training rows.
///
/// ```
/// use tabrivet::features::PriorEvents;
/// let mut purchases = PriorEvents::new(1_000);
/// assert_eq!(purchases.observe("a", 10, 12.)?, None);
/// assert_eq!(purchases.observe("a", 10, 18.)?, None);
/// let prior = purchases.observe("a", 14, 99.)?.unwrap();
/// assert_eq!((prior.count, prior.elapsed, prior.mean), (2, 4, 15.));
/// assert_eq!(purchases.before(&"a", 14)?, Some(prior));
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct PriorEvents<K> {
    states: HashMap<K, State>,
    limit: usize,
    latest: u64,
}

impl<K: Eq + Hash> PriorEvents<K> {
    /// Store at most `max_keys` distinct keys. No up-front allocation or
    /// eviction. Each key takes one fixed-size summary plus its own storage
    /// and hash table overhead. This is a key limit, not a byte limit.
    pub fn new(max_keys: usize) -> Self {
        Self {
            states: HashMap::new(),
            limit: max_keys,
            latest: 0,
        }
    }

    /// Number of keys with at least one observation.
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// Whether no events have been recorded.
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Look up a key without recording a value or advancing the stream.
    /// Returns `None` for no earlier history. Times before the latest
    /// recorded event (across **all** keys) are rejected.
    pub fn before(&self, key: &K, at: u64) -> Result<Option<PriorSummary>> {
        ensure!(at >= self.latest, "event time moved backwards");
        Ok(self.states.get(key).and_then(|state| state.before(at)))
    }

    /// Read strictly earlier statistics and record a finite value.
    /// A backward time, new key beyond the limit, or numeric error leaves
    /// both the stored summaries and the clock unchanged.
    pub fn observe(&mut self, key: K, at: u64, value: f64) -> Result<Option<PriorSummary>> {
        ensure!(at >= self.latest, "event time moved backwards");
        ensure!(value.is_finite(), "non-finite event value");
        let full = self.len() >= self.limit;
        let prior = match self.states.entry(key) {
            Entry::Vacant(entry) => {
                ensure!(!full, "event history exceeds {} keys", self.limit);
                entry.insert(State {
                    last: at,
                    count: 1,
                    sum: value,
                    before_tick: None,
                });
                None
            }
            Entry::Occupied(mut entry) => {
                let state = entry.get_mut();
                let sum = state.sum + value;
                ensure!(sum.is_finite(), "event sum overflow");
                let count = state.count.checked_add(1).context("event count overflow")?;
                let before_tick = state.before(at);
                *state = State {
                    last: at,
                    count,
                    sum,
                    before_tick,
                };
                before_tick
            }
        };
        self.latest = at;
        Ok(prior)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_ties_match_strict_prefixes() -> Result<()> {
        let mut stream = PriorEvents::new(5);
        let mut log = Vec::new();
        for i in 0..300_u64 {
            let (key, at, value) = ((i * i + i / 7) % 5, i / 11, i as f64 - 150.);
            let earlier = log
                .iter()
                .copied()
                .filter(|&(k, time, _)| k == key && time < at)
                .collect::<Vec<_>>();
            let expected = earlier.last().map(|&(_, last, _)| PriorSummary {
                count: earlier.len() as u64,
                elapsed: at - last,
                mean: earlier.iter().map(|&(_, _, x)| x).sum::<f64>() / earlier.len() as f64,
            });
            assert_eq!(stream.before(&key, at)?, expected);
            assert_eq!(stream.observe(key, at, value)?, expected);
            assert_eq!(stream.before(&key, at)?, expected);
            log.push((key, at, value));
        }
        assert_eq!(stream.len(), 5);
        Ok(())
    }

    #[test]
    fn rejected_events_and_lookahead_do_not_move_the_clock() -> Result<()> {
        let mut stream = PriorEvents::new(1);
        assert!(stream.is_empty());
        assert_eq!(stream.observe(1, 7, f64::MAX)?, None);
        assert!(stream.before(&2, 6).is_err());
        assert!(stream.observe(1, 6, 0.).is_err());
        assert!(stream.observe(2, 30, 0.).is_err());
        assert!(stream.observe(1, 30, f64::NAN).is_err());
        assert!(stream.observe(1, 30, f64::MAX).is_err());
        assert_eq!(stream.before(&2, 30)?, None);
        let prior = stream.observe(1, 8, -f64::MAX)?.unwrap();
        assert_eq!((prior.count, prior.elapsed, prior.mean), (1, 1, f64::MAX));
        assert_eq!(stream.before(&1, u64::MAX)?.unwrap().mean, 0.);
        Ok(())
    }
}

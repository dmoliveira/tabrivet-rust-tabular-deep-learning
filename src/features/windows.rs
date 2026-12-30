//! Gap-aware, bounded windows over ordered event streams.
use anyhow::{Context, Result, ensure};
use std::{
    collections::{VecDeque, vec_deque},
    iter::FusedIterator,
};

/// A borrowed, exact-length view of one completed event window.
///
/// The view is valid only during the callback that receives it. Values are
/// yielded oldest first. It does not allocate or clone the carried values.
#[derive(Clone, Debug)]
pub struct GapWindow<'a, V> {
    prior: vec_deque::Iter<'a, V>,
    current: Option<&'a V>,
}

impl<'a, V> Iterator for GapWindow<'a, V> {
    type Item = &'a V;

    fn next(&mut self) -> Option<Self::Item> {
        self.prior.next().or_else(|| self.current.take())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let size = self.prior.len() + usize::from(self.current.is_some());
        (size, Some(size))
    }
}

impl<V> DoubleEndedIterator for GapWindow<'_, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.current.take().or_else(|| self.prior.next_back())
    }
}

impl<V> ExactSizeIterator for GapWindow<'_, V> {}
impl<V> FusedIterator for GapWindow<'_, V> {}

// Both adapters validate the same ordered-session boundary.
fn boundary<K: Ord>(previous: Option<(&K, u64)>, session: &K, tick: u64) -> Result<bool> {
    let Some((last_session, last_tick)) = previous else {
        return Ok(false);
    };
    let ordering = session.cmp(last_session);
    ensure!(
        ordering.is_gt() || (ordering.is_eq() && tick > last_tick),
        "event keys must increase"
    );
    Ok(ordering.is_eq() && last_tick.checked_add(1) == Some(tick))
}

/// Gap-aware windows for one ordered stream across arbitrary chunk boundaries.
///
/// Session IDs must be nondecreasing; ticks must increase strictly within
/// each session. A gap, missing value or new session breaks continuity.
/// Call [`Self::reset`] between unrelated streams or data splits, even if
/// their keys coincide.
///
/// The stream keeps at most `width - 1` preceding values. Its byte budget
/// counts the logical value buffer, excluding caller data, inline state,
/// allocator overhead, spare capacity, stack and any heap owned by session
/// keys or values. No lookahead or input cloning is performed.
///
/// ```
/// use tabrivet::features::GapWindows;
/// let mut windows = GapWindows::new(2, size_of::<u8>())?;
/// let mut pairs = Vec::new();
/// windows.extend([(1_u64, 1, Some(2_u8)), (1, 2, Some(8))], |pair| {
///     pairs.push(pair.copied().collect::<Vec<_>>());
///     Ok(())
/// })?;
/// assert_eq!(pairs, [vec![2, 8]]);
/// windows.reset(); // Before a new split.
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug)]
pub struct GapWindows<K, V> {
    width: usize,
    prior: VecDeque<V>,
    previous: Option<(K, u64)>,
    failed: bool,
}

impl<K: Ord, V> GapWindows<K, V> {
    /// Logical bytes for at most `width - 1` carried values.
    pub fn bytes(width: usize) -> Result<usize> {
        ensure!(width > 0, "window width must be positive");
        (width - 1)
            .checked_mul(size_of::<V>())
            .context("window buffer size overflow")
    }

    /// Create a stream with an explicit logical byte limit.
    pub fn new(width: usize, max_bytes: usize) -> Result<Self> {
        let bytes = Self::bytes(width)?;
        ensure!(bytes <= max_bytes, "window buffer exceeds budget");
        let mut prior = VecDeque::new();
        prior.try_reserve_exact(width - 1)?;
        Ok(Self {
            width,
            prior,
            previous: None,
            failed: false,
        })
    }

    /// Forget carry, ordering and any failure before starting a new split.
    pub fn reset(&mut self) {
        self.prior.clear();
        self.previous = None;
        self.failed = false;
    }

    /// Observe one row and invoke `emit` only for a completed window.
    ///
    /// A missing value advances validation but clears carry. An out-of-order
    /// row, callback error or callback panic poisons the stream: reset it
    /// before supplying another row. Earlier callback effects are not undone.
    /// Returns whether a window was emitted.
    pub fn push<F>(&mut self, session: K, tick: u64, value: Option<V>, emit: F) -> Result<bool>
    where
        F: for<'a> FnOnce(GapWindow<'a, V>) -> Result<()>,
    {
        ensure!(!self.failed, "window stream requires reset");
        let previous = self.previous.as_ref().map(|(key, tick)| (key, *tick));
        let contiguous = match boundary(previous, &session, tick) {
            Ok(contiguous) => contiguous,
            Err(error) => {
                self.failed = true;
                self.prior.clear();
                return Err(error.context("invalid event order; reset the window stream"));
            }
        };
        if !contiguous {
            self.prior.clear();
        }
        self.previous = Some((session, tick));
        let Some(value) = value else {
            self.prior.clear();
            return Ok(false);
        };
        let complete = self.prior.len() == self.width - 1;
        if complete {
            // If the callback fails or unwinds, stale carry cannot be reused.
            self.failed = true;
            let window = GapWindow {
                prior: self.prior.iter(),
                current: Some(&value),
            };
            if let Err(error) = emit(window) {
                self.prior.clear();
                return Err(error.context("window callback failed; reset the stream"));
            }
            self.failed = false;
        }
        if self.width > 1 {
            if self.prior.len() == self.width - 1 {
                self.prior.pop_front();
            }
            self.prior.push_back(value);
        }
        Ok(complete)
    }

    /// Visit a chunk. Empty chunks are no-ops; earlier emissions remain
    /// visible if a later row or callback fails.
    pub fn extend<I, F>(&mut self, rows: I, mut emit: F) -> Result<()>
    where
        I: IntoIterator<Item = (K, u64, Option<V>)>,
        F: for<'a> FnMut(GapWindow<'a, V>) -> Result<()>,
    {
        for (session, tick, value) in rows {
            self.push(session, tick, value, &mut emit)?;
        }
        Ok(())
    }
}

/// Lazily yield zero-based ending indices of valid windows in a borrowed slice.
///
/// Consume the iterator to validate the complete slice. After an invalid
/// ordering it yields one error and then stops. Create a new iterator for
/// a new split. This iterator does not allocate or copy input values.
///
/// ```
/// use tabrivet::features::gap_window_ends;
/// let rows = [("a", 1, Some(3)), ("a", 2, Some(5)), ("a", 4, Some(8))];
/// assert_eq!(gap_window_ends(&rows, 2)?.collect::<anyhow::Result<Vec<_>>>()?, [1]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn gap_window_ends<K: Ord, V>(
    rows: &[(K, u64, Option<V>)],
    width: usize,
) -> Result<GapWindowEnds<'_, K, V>> {
    ensure!(width > 0, "window width must be positive");
    Ok(GapWindowEnds {
        rows,
        width,
        index: 0,
        previous: None,
        run: 0,
        failed: false,
    })
}

/// Iterator returned by [`gap_window_ends`].
pub struct GapWindowEnds<'a, K, V> {
    rows: &'a [(K, u64, Option<V>)],
    width: usize,
    index: usize,
    previous: Option<usize>,
    run: usize,
    failed: bool,
}

impl<K: Ord, V> Iterator for GapWindowEnds<'_, K, V> {
    type Item = Result<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        while let Some((session, tick, value)) = self.rows.get(self.index) {
            let row = self.index;
            self.index += 1;
            let previous = self.previous.map(|index| {
                let (key, tick, _) = &self.rows[index];
                (key, *tick)
            });
            let contiguous = match boundary(previous, session, *tick) {
                Ok(contiguous) => contiguous,
                Err(error) => {
                    self.failed = true;
                    return Some(Err(error));
                }
            };
            self.previous = Some(row);
            if value.is_none() {
                self.run = 0;
                continue;
            }
            if !contiguous {
                self.run = 0;
            }
            if self.run < self.width {
                self.run += 1;
            }
            if self.run == self.width {
                return Some(Ok(row));
            }
        }
        None
    }
}

impl<K: Ord, V> FusedIterator for GapWindowEnds<'_, K, V> {}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;

    type Row = (u64, u64, Option<usize>);

    fn fixture() -> Vec<Row> {
        let rows = [
            (1, 1, true),
            (1, 2, true),
            (1, 3, true),
            (1, 4, true),
            (1, 6, true),
            (1, 7, false),
            (1, 8, true),
            (4, 1, true),
            (4, 2, true),
            (4, 3, true),
            (4, 4, true),
        ];
        rows.into_iter()
            .enumerate()
            .map(|(i, (session, tick, valid))| (session, tick, valid.then_some(i)))
            .collect()
    }

    // Enumerate physical windows directly rather than carrying stream state.
    fn eager(rows: &[Row], width: usize) -> Vec<Vec<usize>> {
        rows.windows(width)
            .filter(|window| {
                window
                    .iter()
                    .all(|row| row.2.is_some() && row.0 == window[0].0)
                    && window
                        .windows(2)
                        .all(|pair| pair[0].1.checked_add(1) == Some(pair[1].1))
            })
            .map(|window| window.iter().map(|row| row.2.unwrap()).collect())
            .collect()
    }

    fn partitioned(rows: &[Row], width: usize, cuts: &[usize]) -> Result<Vec<Vec<usize>>> {
        let budget = GapWindows::<u64, usize>::bytes(width)?;
        let mut stream = GapWindows::new(width, budget)?;
        let mut actual = Vec::new();
        for pair in cuts.windows(2) {
            stream.extend(rows[pair[0]..pair[1]].iter().copied(), |window| {
                actual.push(window.copied().collect());
                Ok(())
            })?;
            assert!(stream.prior.len() < width);
        }
        Ok(actual)
    }

    #[test]
    fn every_cut_missing_values_and_independent_slice_oracle() -> Result<()> {
        let rows = fixture();
        let expected = vec![vec![0, 1, 2], vec![1, 2, 3], vec![7, 8, 9], vec![8, 9, 10]];
        assert_eq!(eager(&rows, 3), expected);
        for cut in 0..=rows.len() {
            assert_eq!(partitioned(&rows, 3, &[0, cut, rows.len()])?, expected);
        }
        let singleton_cuts: Vec<_> = (0..=rows.len()).collect();
        assert_eq!(partitioned(&rows, 3, &singleton_cuts)?, expected);
        assert_eq!(partitioned(&rows, 3, &[0, 0, 2, 2, 11, 11])?, expected);
        assert_eq!(
            gap_window_ends(&rows, 3)?.collect::<Result<Vec<_>>>()?,
            [2, 3, 9, 10]
        );
        assert!(partitioned(&rows, 12, &[0, rows.len()])?.is_empty());
        assert!(gap_window_ends(&rows, 12)?.next().is_none());
        Ok(())
    }

    #[test]
    fn width_one_budget_and_noncopy_values() -> Result<()> {
        assert!(GapWindows::<u64, String>::bytes(0).is_err());
        assert!(GapWindows::<u64, u64>::bytes(usize::MAX).is_err());
        assert_eq!(GapWindows::<u64, String>::bytes(1)?, 0);
        let bytes = GapWindows::<u64, String>::bytes(3)?;
        assert_eq!(bytes, 2 * size_of::<String>());
        assert!(GapWindows::<u64, String>::new(3, bytes - 1).is_err());
        assert!(GapWindows::<u64, String>::new(3, bytes).is_ok());
        let mut stream = GapWindows::new(1, 0)?;
        let mut found = Vec::new();
        for (tick, value) in [(1, Some("a")), (2, None), (3, Some("b"))] {
            stream.push(8_u64, tick, value.map(str::to_owned), |mut window| {
                assert_eq!(window.len(), 1);
                found.push(window.next().unwrap().clone());
                assert_eq!(window.len(), 0);
                Ok(())
            })?;
            assert!(stream.prior.is_empty());
        }
        assert_eq!(found, ["a", "b"]);
        Ok(())
    }

    #[test]
    fn mixed_ended_iteration_and_callback_failure_poison() -> Result<()> {
        let mut stream = GapWindows::<u64, i32>::new(3, 2 * size_of::<i32>())?;
        assert!(!stream.push(1, 1, Some(2), |_| unreachable!())?);
        assert!(!stream.push(1, 2, Some(8), |_| unreachable!())?);
        assert!(stream.push(1, 3, Some(9), |mut window| {
            assert_eq!(window.len(), 3);
            assert_eq!(window.next(), Some(&2));
            assert_eq!(window.next_back(), Some(&9));
            assert_eq!(window.len(), 1);
            assert_eq!(window.next_back(), Some(&8));
            assert_eq!(window.next(), None);
            Ok(())
        })?);
        assert!(
            stream
                .push(1, 4, Some(10), |_| bail!("reducer failed"))
                .is_err()
        );
        assert!(stream.push(1, 5, Some(11), |_| Ok(())).is_err());
        stream.extend(std::iter::empty(), |_| Ok(()))?;
        stream.reset();
        assert!(!stream.push(1, 4, Some(10), |_| unreachable!())?);
        Ok(())
    }

    #[test]
    fn callback_panic_requires_an_explicit_reset() -> Result<()> {
        let mut stream = GapWindows::<u64, i32>::new(1, 0)?;
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = stream.push(1, 1, Some(3), |_| panic!("reducer panic"));
        }));
        assert!(failed.is_err());
        assert!(stream.push(1, 2, Some(4), |_| Ok(())).is_err());
        stream.reset();
        assert!(stream.push(1, 1, Some(5), |window| {
            assert_eq!(window.copied().collect::<Vec<_>>(), [5]);
            Ok(())
        })?);
        Ok(())
    }

    #[test]
    fn duplicate_backwards_max_tick_and_reset() -> Result<()> {
        let mut stream = GapWindows::<u64, usize>::new(2, size_of::<usize>())?;
        assert!(!stream.push(1, u64::MAX - 1, Some(0), |_| unreachable!())?);
        assert!(stream.push(1, u64::MAX, Some(1), |window| {
            assert_eq!(window.copied().collect::<Vec<_>>(), [0, 1]);
            Ok(())
        })?);
        assert!(!stream.push(4, 0, Some(2), |_| unreachable!())?);
        let error = stream
            .push(4, 0, Some(3), |_| unreachable!())
            .unwrap_err()
            .to_string();
        assert!(error.contains("event order") && error.contains("reset"));
        assert!(stream.push(4, 1, Some(4), |_| unreachable!()).is_err());
        stream.reset();
        assert!(!stream.push(4, 0, Some(5), |_| unreachable!())?);
        assert!(stream.push(3, 99, Some(6), |_| unreachable!()).is_err());
        stream.reset();
        assert!(!stream.push(4, 0, Some(7), |_| unreachable!())?);
        assert!(stream.push(4, 1, Some(8), |window| {
            assert_eq!(window.copied().collect::<Vec<_>>(), [7, 8]);
            Ok(())
        })?);
        let bad = [
            (1_u64, 0, Some(0)),
            (1, 1, Some(1)),
            (1, 1, Some(2)),
            (2, 0, Some(3)),
        ];
        let mut ends = gap_window_ends(&bad, 2)?;
        assert_eq!(ends.next().unwrap()?, 1);
        assert!(
            ends.next()
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("event keys must increase")
        );
        assert!(ends.next().is_none());
        assert!(ends.next().is_none());
        Ok(())
    }

    #[test]
    fn matches_independent_eager_oracle_for_seeded_partitions() -> Result<()> {
        let mut cases = 0;
        for seed in 0..256_u64 {
            let mut state = seed + 1;
            let mut next = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                state >> 32
            };
            let mut rows = Vec::new();
            for session in 0..(1 + next() % 7) {
                let mut tick = next() % 8;
                for _ in 0..(next() % 25) {
                    tick += [1, 1, 1, 2, 5][(next() % 5) as usize];
                    let valid = !next().is_multiple_of(6);
                    rows.push((session * 1_000_003, tick, valid.then_some(rows.len())));
                }
            }
            for width in 1..=8 {
                let mut cuts = vec![0, rows.len()];
                for _ in 0..8 {
                    cuts.push((next() as usize) % (rows.len() + 1));
                }
                cuts.sort_unstable();
                let expected = eager(&rows, width);
                assert_eq!(
                    partitioned(&rows, width, &cuts)?,
                    expected,
                    "seed {seed}, width {width}"
                );
                let endings = gap_window_ends(&rows, width)?.collect::<Result<Vec<_>>>()?;
                assert_eq!(
                    endings,
                    expected
                        .iter()
                        .map(|window| *window.last().unwrap())
                        .collect::<Vec<_>>(),
                    "seed {seed}, width {width}"
                );
                cases += 1;
            }
        }
        assert_eq!(cases, 2048);
        Ok(())
    }
}

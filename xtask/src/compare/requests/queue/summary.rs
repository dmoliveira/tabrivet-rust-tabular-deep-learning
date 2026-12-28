//! Overlapping calls can sum to more than wall time. The denominator
//! includes the full offered window and any drain after the final slot.
use super::trace::{Outcome, Trace};
use anyhow::{Result, ensure};
use std::fmt;

#[derive(Debug, PartialEq)]
pub(super) struct Summary {
    offered_per_s: f64,
    completed_per_s: f64,
    done: usize,
    dropped: usize,
    late: usize,
    submission_p99: u64,
    // Queue, total wait and service p99, then end-to-end p50, p95 and p99.
    times: Option<[u64; 6]>,
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:.1} {:.1} {} {} {} {}/{} {:.3}",
            self.offered_per_s,
            self.completed_per_s,
            self.done,
            self.dropped,
            self.late,
            self.late + self.dropped,
            self.done + self.dropped,
            self.submission_p99 as f64 / 1000.
        )?;
        if let Some(times) = self.times {
            for ns in times {
                write!(f, " {:.3}", ns as f64 / 1000.)?;
            }
            Ok(())
        } else {
            write!(f, " n/a n/a n/a n/a n/a n/a")
        }
    }
}

fn rank(sorted: &[u64], percentile: usize) -> u64 {
    sorted[(sorted.len() * percentile).div_ceil(100) - 1]
}

pub(super) fn summarize(trace: &Trace, deadline_us: u32) -> Result<Summary> {
    let count = trace.calls.len();
    ensure!((1..=1_000_000).contains(&count) && trace.interval_us > 0 && deadline_us > 0);
    let interval = u64::from(trace.interval_us) * 1000;
    let mut stop = interval * count as u64;
    let mut last = 0;
    let mut late = 0;
    let mut submission = Vec::new();
    let mut queue = Vec::new();
    let mut wait = Vec::new();
    let mut service = Vec::new();
    let mut end = Vec::new();
    let mut spans = Vec::new();
    for (i, call) in trace.calls.iter().enumerate() {
        let arrival = i as u64 * interval;
        let submitted = call.submitted_ns;
        ensure!(
            call.scheduled_ns == arrival && submitted >= arrival.max(last),
            "invalid scheduled or actual arrival {i}"
        );
        last = submitted;
        stop = stop.max(submitted);
        submission.push(submitted - arrival);
        if let Outcome::Completed {
            dispatch_ns,
            finish_ns,
        } = call.outcome
        {
            ensure!(
                submitted <= dispatch_ns && dispatch_ns <= finish_ns,
                "invalid service times {i}"
            );
            spans.push((dispatch_ns, finish_ns));
            stop = stop.max(finish_ns);
            queue.push(dispatch_ns - submitted);
            wait.push(dispatch_ns - arrival);
            service.push(finish_ns - dispatch_ns);
            end.push(finish_ns - arrival);
            late += usize::from(finish_ns - arrival > u64::from(deadline_us) * 1000);
        }
    }
    // Completions can arrive out of order. Count overlapping [start, end)
    // intervals, allowing ties from a coarse clock.
    spans.sort_unstable();
    let mut active = Vec::new();
    for (dispatch, finish) in spans {
        active.retain(|&until| until > dispatch);
        if dispatch < finish {
            active.push(finish);
            ensure!(
                active.len() <= trace.callers,
                "more active searches than callers"
            );
        }
    }
    let done = end.len();
    submission.sort_unstable();
    queue.sort_unstable();
    wait.sort_unstable();
    service.sort_unstable();
    end.sort_unstable();
    Ok(Summary {
        offered_per_s: 1e9 / interval as f64,
        completed_per_s: done as f64 * 1e9 / stop as f64,
        done,
        dropped: count - done,
        late,
        submission_p99: rank(&submission, 99),
        times: (done > 0).then(|| {
            [
                rank(&queue, 99),
                rank(&wait, 99),
                rank(&service, 99),
                rank(&end, 50),
                rank(&end, 95),
                rank(&end, 99),
            ]
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::requests::queue::trace::Call;

    fn fixture() -> Trace {
        let finished = |dispatch_ns, finish_ns| Outcome::Completed {
            dispatch_ns,
            finish_ns,
        };
        let calls = [
            (1_000, finished(2_000, 20_000)),   // finishes exactly at deadline
            (10_000, finished(11_000, 15_000)), // completes first
            (24_000, Outcome::Dropped),
            (33_000, finished(43_000, 60_000)), // service fits; queue pushes it over
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (submitted_ns, outcome))| Call {
            scheduled_ns: i as u64 * 10_000,
            submitted_ns,
            outcome,
        })
        .collect();
        Trace {
            callers: 4,
            threads_per_call: 1,
            interval_us: 10,
            capacity: 1,
            calls,
        }
    }

    #[test]
    fn count_all_arrivals_and_include_drain_in_throughput() -> Result<()> {
        let mut trace = fixture();
        let s = summarize(&trace, 20)?;
        assert_eq!(
            s,
            Summary {
                offered_per_s: 100_000.,
                completed_per_s: 50_000.,
                done: 3,
                dropped: 1,
                late: 1,
                submission_p99: 4_000,
                times: Some([10_000, 13_000, 18_000, 20_000, 30_000, 30_000]),
            }
        );
        assert!(s.to_string().contains(" 2/4 "));
        assert_eq!(summarize(&trace, 30)?.late, 0);
        for call in &mut trace.calls {
            call.outcome = Outcome::Dropped;
        }
        let dropped = summarize(&trace, 20)?;
        assert_eq!(
            (dropped.dropped, dropped.completed_per_s, dropped.times),
            (4, 0., None)
        );
        Ok(())
    }

    #[test]
    fn reject_misordered_times_and_impossible_overlap() {
        let mut t = fixture();
        t.callers = 1;
        assert!(summarize(&t, 20).is_err());
        t.callers = 4;
        t.calls[0].submitted_ns = 2_001;
        assert!(summarize(&t, 20).is_err());
        t.calls[0].submitted_ns = 1_000;
        t.calls.swap(1, 2);
        assert!(summarize(&t, 20).is_err());
    }
}

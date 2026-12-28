//! One nonblocking producer, a bounded FIFO and four search threads.
//! Only the receiving end is locked. Searches share the read-only index.
#[path = "trace.rs"]
mod trace;
use super::{BYTES, CsrMatrix, Hit, HybridIndex, K, PASSES};
use anyhow::{Result, bail, ensure};
use std::{
    sync::{
        Barrier, Mutex,
        mpsc::{self, TrySendError},
    },
    thread,
    time::{Duration, Instant},
};
pub(super) use trace::Trace;
use trace::{Call, Outcome};

const BATCH: usize = 4;
type Answers = [Vec<Hit>; BATCH];

fn buffers() -> Answers {
    std::array::from_fn(|_| Vec::with_capacity(K))
}

fn search(index: &HybridIndex, input: &CsrMatrix, answers: &mut Answers) -> Result<()> {
    let mut count = 0;
    index.search_each(input, K, |i, list| {
        ensure!(i == count && i < BATCH, "wrong response order");
        answers[i].clear();
        answers[i].extend_from_slice(list);
        count += 1;
        Ok(())
    })?;
    ensure!(count == BATCH, "missing shopper");
    Ok(())
}

fn verify(id: usize, answers: &Answers, expected: &[Vec<Hit>]) -> Result<()> {
    for (i, hits) in answers.iter().enumerate() {
        let shopper = (id * BATCH + i) % expected.len();
        ensure!(
            *hits == expected[shopper],
            "wrong top 50 at request {id}, shopper {shopper}"
        );
    }
    Ok(())
}

fn ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

pub(super) fn measure(
    index: HybridIndex,
    history: &CsrMatrix,
    expected: &[Vec<Hit>],
    threads: usize,
    interval_us: u32,
    capacity: u32,
) -> Result<Trace> {
    let rows = history.shape().0;
    ensure!(
        (1..=31_250).contains(&rows) && rows == expected.len(),
        "invalid shopper count"
    );
    let count = rows * PASSES / BATCH;
    let callers = 4 / threads;
    // Cache only the distinct four-row inputs. Check a complete serial
    // sweep against the independent matrix products, including wraparound.
    // First request that returns to shopper zero.
    let period = (1..=rows)
        .find(|n| (n * BATCH).is_multiple_of(rows))
        .unwrap();
    let mut inputs = Vec::with_capacity(period);
    let mut answers = buffers();
    for id in 0..period {
        let ids: [_; BATCH] = std::array::from_fn(|i| (id * BATCH + i) % rows);
        let batch = history.select_rows(&ids, BYTES)?;
        search(&index, &batch, &mut answers)?;
        verify(id, &answers, expected)?;
        inputs.push(batch);
    }
    let index = index.with_threads(threads)?;
    for (id, batch) in inputs.iter().enumerate() {
        search(&index, batch, &mut answers)?;
        verify(id, &answers, expected)?;
    }

    let ready = Barrier::new(callers + 1);
    let (send, receive) = mpsc::sync_channel::<(usize, Instant)>(capacity as usize);
    let queue = Mutex::new(receive);
    let mut calls = Vec::with_capacity(count);
    let mut admitted = vec![false; count];
    thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::new();
        for _ in 0..callers {
            workers.push(scope.spawn(|| -> Result<_> {
                let mut answers = buffers();
                let mut times = Vec::with_capacity(count / callers);
                ready.wait();
                loop {
                    let job = queue.lock().expect("queue lock").recv();
                    let Ok((id, start)) = job else { break };
                    let dispatch_ns = ns(start);
                    search(&index, &inputs[id % period], &mut answers)?;
                    let finish_ns = ns(start);
                    verify(id, &answers, expected)?;
                    times.push((
                        id,
                        Outcome::Completed {
                            dispatch_ns,
                            finish_ns,
                        },
                    ));
                }
                Ok(times)
            }));
        }
        ready.wait();
        let start = Instant::now();
        for (id, accepted) in admitted.iter_mut().enumerate() {
            let scheduled_ns = id as u64 * u64::from(interval_us) * 1000;
            let target = Duration::from_nanos(scheduled_ns);
            // Never advance the next arrival based on a late submission.
            while start.elapsed() < target {
                std::hint::spin_loop();
            }
            let submitted_ns = ns(start);
            match send.try_send((id, start)) {
                Ok(()) => *accepted = true,
                Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => bail!("queue disconnected"),
            }
            calls.push(Call {
                scheduled_ns,
                submitted_ns,
                outcome: Outcome::Dropped,
            });
        }
        drop(send);
        for worker in workers {
            for (id, outcome) in worker
                .join()
                .map_err(|_| anyhow::anyhow!("caller failed"))??
            {
                ensure!(std::mem::take(&mut admitted[id]), "unexpected completion");
                calls[id].outcome = outcome;
            }
        }
        ensure!(!admitted.contains(&true), "missing admitted request");
        Ok(())
    })?;
    Ok(Trace {
        callers,
        threads_per_call: threads,
        interval_us,
        capacity,
        calls,
    })
}

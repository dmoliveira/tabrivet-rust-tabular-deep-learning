//! Retained class lists, not a latency worker. See benchmarks/row-groups-protocol.md.
#[path = "../benchmarks/native/allocations.rs"]
mod allocations;
#[path = "../benchmarks/native/class_session/inputs.rs"]
#[allow(dead_code)] // Reuse the pinned Mean loader, not its borrowed-session routes.
mod inputs;

use allocations::{ALLOCATOR, controls, events};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use inputs::{Args, Fixture, Service, digest};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use stats_alloc::Stats;
use std::{env, fs, hint::black_box};
use tabrivet::{
    ClassScore, Ensemble, ProcessMemory,
    matrix::{CsrMatrix, DenseMatrix, GroupedRows, RowGroups},
};

const PLAN: &str = include_str!("../benchmarks/row-groups-protocol.md");
const BUDGET: usize = 32 << 20;

struct Batch {
    dense: DenseMatrix,
    csr: CsrMatrix,
}

// Hash identity maps too, even when the result omits both arrays.
fn record(map: Option<&RowGroups>, n: usize, hash: &mut Sha256) {
    let mut word = |v: usize| hash.update((v as u64).to_le_bytes());
    word(n);
    if let Some(g) = map {
        word(g.representatives().len());
        g.representatives()
            .iter()
            .chain(g.inverse())
            .copied()
            .for_each(word);
    } else {
        word(n);
        (0..n).chain(0..n).for_each(word);
    }
}

impl Batch {
    // Verify the entire fitted matrix and each reconstruction outside the
    // counters. Never pass the reference map into either method.
    fn verify(&self, matrix: &mut Sha256, mapping: &mut Sha256) -> Result<RowGroups> {
        let g = self.dense.row_groups(BUDGET)?;
        ensure!(self.csr.shape() == self.dense.shape() && self.csr.row_groups(BUDGET)? == g);
        let n = self.dense.shape().0;
        ensure!(g.inverse().len() == n);
        record(Some(&g), n, mapping);
        for (i, row) in self.dense.rows().enumerate() {
            let r = g.representatives()[g.inverse()[i]];
            let bits = |x: &f32| x.to_bits();
            ensure!(r <= i && row.iter().map(bits).eq(self.dense.row(r)?.iter().map(bits)));
            let pairs = self.csr.row(i)?;
            ensure!(pairs == self.csr.row(r)?);
            let mut entries = pairs.iter();
            for (j, &x) in row.iter().enumerate() {
                if x != 0. {
                    ensure!(entries.next() == Some(&(j as u32, x)));
                }
                matrix.update(if x == 0. { 0.0f32 } else { x }.to_le_bytes());
            }
            ensure!(entries.next().is_none());
        }
        Ok(g)
    }
}

#[derive(Clone, Copy)]
enum Input<'a> {
    Dense(&'a DenseMatrix),
    Csr(&'a CsrMatrix),
}

type List = Vec<ClassScore>;

enum Answer {
    All(Vec<List>),
    Grouped(GroupedRows<List>),
}

impl Input<'_> {
    fn score(self, model: &Ensemble, k: usize, bytes: &mut usize) -> Result<Vec<List>> {
        match self {
            Self::Dense(m) => {
                *bytes = size_of_val(m.as_flat());
                model.top_classes_transformed(m, k)
            }
            Self::Csr(m) => {
                *bytes = m.summary().sparse_bytes;
                model.top_classes_sparse(m, k)
            }
        }
    }

    fn grouped(self, model: &Ensemble, k: usize, bytes: &mut usize) -> Result<GroupedRows<List>> {
        match self {
            Self::Dense(m) => m.map_unique_rows(BUDGET, |x| Input::Dense(x).score(model, k, bytes)),
            Self::Csr(m) => m.map_unique_rows(BUDGET, |x| Input::Csr(x).score(model, k, bytes)),
        }
    }
}

struct Call {
    scored: usize,
    input_bytes: usize,
    retained_bytes: usize,
    total: Stats,
}

// Delay JSON allocation until after sampling process memory.
impl Serialize for Call {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        json!({"scored":self.scored,"input_bytes":self.input_bytes,
            "retained_bytes":self.retained_bytes,"events":events(self.total)})
        .serialize(serializer)
    }
}

fn pass(
    model: &Ensemble,
    data: &Fixture<'_>,
    batches: &[Batch],
    sparse: bool,
    grouped: bool,
    mapping: &str,
) -> Result<Vec<Call>> {
    let mut calls = Vec::with_capacity(batches.len());
    let mut hash = Sha256::new();
    let mut delivered = 0;
    for b in batches {
        let n = b.dense.shape().0;
        let input = black_box(if sparse {
            Input::Csr(&b.csr)
        } else {
            Input::Dense(&b.dense)
        });
        let mut bytes = 0;
        let before = ALLOCATOR.stats();
        let answer = if grouped {
            Answer::Grouped(input.grouped(model, data.k, &mut bytes)?)
        } else {
            Answer::All(input.score(model, data.k, &mut bytes)?)
        };
        let ready = ALLOCATOR.stats();
        let end = delivered + n;
        let check = |list: &List| -> Result<()> {
            let start = delivered * data.k;
            let reference = data
                .expected
                .get(start..start + data.k)
                .context("extra answer")?;
            ensure!(
                list.len() == data.k
                    && black_box(list)
                        .iter()
                        .zip(reference)
                        .all(|(a, b)| a.class == b.class
                            && a.probability.to_bits() == b.probability.to_bits()),
                "wrong answer on row {delivered}"
            );
            delivered += 1;
            Ok(())
        };
        let scored = match &answer {
            Answer::All(lists) => {
                lists.iter().try_for_each(check)?;
                lists.len()
            }
            Answer::Grouped(lists) => {
                lists.iter().try_for_each(check)?;
                lists.unique().len()
            }
        };
        ensure!(
            delivered == end && ready == ALLOCATOR.stats(),
            "consumer changed"
        );
        if let Answer::Grouped(lists) = &answer {
            ensure!(lists.groups().is_some() == (scored < n));
            record(lists.groups(), n, &mut hash);
        }
        let release = ALLOCATOR.stats();
        ensure!(ready == release, "mapping check allocated");
        drop(black_box(answer));
        let after = ALLOCATOR.stats();
        let total = after - before;
        let freed = after - release;
        ensure!(
            total.allocations == total.deallocations
                && total.bytes_allocated == total.bytes_deallocated
                && freed.allocations == 0
                && freed.reallocations == 0
                && freed.bytes_deallocated > 0,
            "unbalanced batch or unexpected work during drop"
        );
        calls.push(Call {
            scored,
            input_bytes: bytes,
            retained_bytes: freed.bytes_deallocated,
            total,
        });
    }
    ensure!(delivered == data.rows.len());
    ensure!(
        !grouped || hex::encode(hash.finalize()) == mapping,
        "changed map while scoring"
    );
    Ok(calls)
}

#[derive(Serialize)]
struct Case {
    batch: usize,
    route: &'static str,
    mapping_sha256: String,
    all: Vec<Vec<Call>>,
    grouped: Vec<Vec<Call>>,
}

fn run(data: Fixture<'_>, args: &Args) -> Result<Value> {
    let Service::Mean(model) = data.service else {
        anyhow::bail!("expected three resident models");
    };
    controls(&data.rows)?;
    let name = data.identity["dataset"].as_str().context("dataset")?;
    let mut cases = Vec::new();
    let mut distinct = Vec::new();
    let mut fitted = String::new();
    for batch in [32, 512, data.rows.len()] {
        let mut matrix = Sha256::new();
        let mut mapping = Sha256::new();
        let mut batches = Vec::new();
        for rows in data.rows.chunks(batch) {
            let b = Batch {
                dense: data.encoder.transform_batch(rows)?,
                csr: data.encoder.transform_sparse(rows, BUDGET)?,
            };
            let groups = b.verify(&mut matrix, &mut mapping)?;
            if batch == data.rows.len() {
                // Keep one reference list per whole-file key for label replay.
                for &i in groups.representatives() {
                    let list = &data.expected[i * data.k..(i + 1) * data.k];
                    distinct.push(
                        list.iter()
                            .map(|s| (s.class, s.probability))
                            .collect::<Vec<_>>(),
                    );
                }
            }
            batches.push(b);
        }
        let hash = hex::encode(matrix.finalize());
        ensure!(
            PLAN.contains(&hash) && (fitted.is_empty() || fitted == hash),
            "wrong fitted inputs"
        );
        fitted = hash;
        let map = hex::encode(mapping.finalize());
        let line = format!("{map}  {name}/{batch}");
        ensure!(PLAN.lines().any(|s| s == line), "unverified map: {line}");
        for route in ["dense", "csr"] {
            let measure = |grouped| {
                (0..if args.verify_only { 1 } else { 2 })
                    .map(|_| pass(model, &data, &batches, route == "csr", grouped, &map))
                    .collect::<Result<Vec<_>>>()
            };
            cases.push(Case {
                batch,
                route,
                mapping_sha256: map.clone(),
                all: measure(false)?,
                grouped: measure(true)?,
            });
        }
    }
    let peak = ProcessMemory::capture().peak_rss_bytes;
    if args.verify_only {
        return Ok(json!({"verified":data.identity,"distinct":distinct.len(),"cases":cases.len()}));
    }
    Ok(json!({
        "worker_sha256":digest(&fs::read(env::current_exe()?)?),
        "plan_sha256":digest(PLAN.as_bytes()),"pinned":args.pinned,
        "input":data.identity,"fitted_sha256":fitted,"distinct":distinct,
        "cases":cases,"peak_rss_bytes":peak
    }))
}

fn main() -> Result<()> {
    ensure!(
        !cfg!(feature = "train") && usize::BITS == 64,
        "use a 64-bit inference build"
    );
    ensure!(
        env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"),
        "set RAYON_NUM_THREADS=1"
    );
    let args = Args::parse();
    let output = args.with_fixture(true, |fixture| run(fixture, &args))?;
    println!("{output}");
    Ok(())
}

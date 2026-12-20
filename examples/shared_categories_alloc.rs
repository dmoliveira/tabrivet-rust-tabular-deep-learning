//! One native process per bucket count. See benchmarks/shared-categories-protocol.md.
#[cfg(feature = "torch")]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("run this native CPU example without the torch feature")
}

#[cfg(not(feature = "torch"))]
#[path = "../benchmarks/native/allocations.rs"]
mod allocations;
#[cfg(not(feature = "torch"))]
#[path = "shared_categories_alloc/fixture.rs"]
mod fixture;

#[cfg(not(feature = "torch"))]
fn main() -> anyhow::Result<()> {
    native::run()
}

#[cfg(not(feature = "torch"))]
mod native {
    use super::{
        allocations::{ALLOCATOR, controls, events},
        fixture::{Fixture, digest},
    };
    use anyhow::{Context, Result, ensure};
    use clap::Parser;
    use serde_json::json;
    use stats_alloc::Stats;
    use std::{env, fs, hint::black_box, path::PathBuf};
    use tabrivet::{Prediction, ProcessMemory, Row};

    #[derive(Parser)]
    struct Args {
        root: PathBuf,
        /// One of 128, 256, 4096.
        buckets: usize,
        /// Check every route once, without collecting allocation events.
        #[arg(long)]
        verify_only: bool,
    }

    #[derive(Default)]
    struct Pass {
        measure: bool,
        calls: usize,
        total: Stats,
        max_answer_bytes: usize,
    }

    impl Pass {
        fn call<T>(
            &mut self,
            score: impl FnOnce() -> Result<T>,
            check: impl FnOnce(&T) -> bool,
        ) -> Result<()> {
            self.calls += 1;
            if !self.measure {
                ensure!(check(&score()?), "answer mismatch");
                return Ok(());
            }

            let before = ALLOCATOR.stats();
            let answer = black_box(score()?);
            let built = ALLOCATOR.stats();
            ensure!(check(&answer), "answer mismatch");
            ensure!(ALLOCATOR.stats() == built, "verification changed counters");
            drop(black_box(answer));
            let end = ALLOCATOR.stats();
            let released = end - built;
            let all = end - before;
            ensure!(
                released.allocations == 0
                    && released.reallocations == 0
                    && released.bytes_deallocated > 0
                    && all.allocations == all.deallocations
                    && all.bytes_allocated == all.bytes_deallocated,
                "unbalanced call or allocating drop"
            );
            // Sum individual intervals: fitted input preparation and release
            // between calls are deliberately outside the counters.
            self.total.allocations += all.allocations;
            self.total.deallocations += all.deallocations;
            self.total.reallocations += all.reallocations;
            self.total.bytes_allocated += all.bytes_allocated;
            self.total.bytes_deallocated += all.bytes_deallocated;
            self.total.bytes_reallocated += all.bytes_reallocated;
            self.max_answer_bytes = self.max_answer_bytes.max(released.bytes_deallocated);
            Ok(())
        }
    }

    fn pass(
        data: &Fixture,
        rows: &[Row<'_>],
        route: &str,
        batch: usize,
        output: &str,
        measure: bool,
    ) -> Result<Pass> {
        let model = &data.model;
        let expected = if output == "member" {
            &data.member
        } else {
            &data.mean
        };
        let mut pass = Pass {
            measure,
            ..Pass::default()
        };
        for (i, chunk) in rows.chunks(batch).enumerate() {
            let input = black_box(chunk);
            let start = i * batch;
            let want = &expected[start..start + input.len()];
            let full = |answers: &Vec<Prediction>| {
                answers.len() == want.len() && want.iter().zip(answers).all(|(w, a)| w.full(a))
            };
            match (route, output) {
                ("row", "mean") => pass.call(
                    || model.predict_mixed(input[0].numeric, input[0].categorical),
                    |a| want[0].full(a),
                ),
                ("row", "top") => pass.call(|| model.top_classes(input[0], 1), |a| want[0].top(a)),
                ("rows", "mean") => pass.call(|| model.predict_mixed_batch(input), full),
                ("rows", "top") => pass.call(
                    || model.top_classes_batch(input, 1),
                    |lists| {
                        lists.len() == want.len() && want.iter().zip(lists).all(|(w, a)| w.top(a))
                    },
                ),
                ("rows", "member") => pass.call(|| model.predict_member_batch(1, input), full),
                ("dense", "mean") => {
                    let dense = model.transform_batch(input)?;
                    pass.call(|| model.predict_transformed(&dense), full)
                }
                ("csr", "mean") => {
                    let csr = model.transform_sparse(input, 1 << 20)?;
                    pass.call(|| model.predict_sparse(&csr), full)
                }
                _ => unreachable!(),
            }
            .with_context(|| format!("{route} {batch} {output} at row {start}"))?;
        }
        ensure!(pass.calls == rows.len().div_ceil(batch));
        Ok(pass)
    }

    pub fn run() -> Result<()> {
        let args = Args::parse();
        ensure!(usize::BITS == 64, "use a 64-bit native build");
        ensure!(
            env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"),
            "set RAYON_NUM_THREADS=1"
        );
        let data = Fixture::open(&args.root, args.buckets)?;
        let inputs = data.inputs();
        let rows: Vec<_> = inputs.iter().map(|input| input.row()).collect();
        if !args.verify_only {
            controls(&rows)?;
        }
        let mut cases = Vec::new();
        let mut case = |route: &str, batch, output: &str| -> Result<()> {
            pass(&data, &rows, route, batch, output, false)?;
            if !args.verify_only {
                let p = pass(&data, &rows, route, batch, output, true)?;
                cases.push(json!({
                    "route":route, "batch":batch, "output":output, "calls":p.calls,
                    "events":events(p.total), "max_answer_bytes":p.max_answer_bytes,
                }));
            }
            Ok(())
        };
        for output in ["mean", "top", "member"] {
            if output != "member" {
                case("row", 1, output)?;
            }
            for batch in [1, 32, 512] {
                case("rows", batch, output)?;
            }
        }
        case("dense", 32, "mean")?;
        case("csr", 32, "mean")?;

        let peak = if args.verify_only {
            None
        } else {
            ProcessMemory::capture().peak_rss_bytes
        };
        let report = json!({
            "plan_sha256":digest(include_bytes!("../benchmarks/shared-categories-protocol.md")),
            "worker_sha256":digest(&fs::read(env::current_exe()?)?),
            "model_sha256":data.model_sha256, "content_sha256":data.model.content_sha256(),
            "validation_sha256":data.validation_sha256, "csv_sha256":data.csv_sha256,
            "buckets":args.buckets, "columns":data.model.profile().inputs(), "rows":rows.len(),
            "quality":data.quality, "peak_rss_bytes":peak, "cases":cases,
        });
        println!("{report}");
        Ok(())
    }
}

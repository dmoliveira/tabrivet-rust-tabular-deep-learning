//! Whole-movie holdouts. Fit receives no test labels or held-out item tags.
use super::{Args, BUDGET, Config, Model, SHAPE, pair, ratings, serve};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::time::Instant;
use tabrivet::ranking::ratings::ColdItems;

const TAGS: usize = 19;
const PRIOR: f64 = 10.;
const GENRE_BUDGET: usize = 512 * 1024;
// Fit, validation, test and distinct fit movies, in protocol order.
const BLOCKS: [[usize; 4]; 6] = [
    [54_369, 9551, 3916, 1300],
    [54_316, 9645, 3930, 1296],
    [54_660, 9656, 4013, 1300],
    [53_460, 9366, 4318, 1299],
    [55_195, 9782, 3823, 1293],
    [68_000, 12_000, 20_000, 1622],
];

fn tags(mask: u32) -> Result<Vec<u32>> {
    ensure!(mask >> TAGS == 0 && (1..=6).contains(&mask.count_ones()));
    Ok((0..TAGS as u32).filter(|&j| mask & (1 << j) != 0).collect())
}

fn fit(args: &Args, [n, v, _, items]: [usize; 4]) -> Result<()> {
    let train = ratings(&args.data.join("fit.bin"), n)?;
    let valid = ratings(&args.data.join("valid.bin"), v)?;
    let bytes = fs::read(args.data.join("tags.bin"))?;
    let (masks, tail) = bytes.as_chunks::<4>();
    ensure!(tail.is_empty() && masks.len() == items);
    let catalogue = masks
        .iter()
        .map(|&m| tags(u32::from_le_bytes(m)))
        .collect::<Result<Vec<_>>>()?;
    let rows: Vec<_> = catalogue.iter().map(Vec::as_slice).collect();
    let config = Config::new(args.factors, args.seed);
    let shape = (SHAPE.0, items);
    let start = Instant::now();
    let result = config.fit(shape, &train, &valid, BUDGET)?;
    let solver = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let cold = ColdItems::fit(&result.model, &train, &rows, TAGS, PRIOR, GENRE_BUDGET)?;
    let build = start.elapsed().as_secs_f64();
    let mut model = BufWriter::new(File::create_new(args.run.join("model.json"))?);
    serde_json::to_writer(&mut model, &result.model.parameters())?;
    model.flush()?;
    let mut table = BufWriter::new(File::create_new(args.run.join("tags.json"))?);
    serde_json::to_writer(&mut table, &cold.parameters())?;
    table.flush()?;
    println!(
        "{}",
        json!({
            "curve":result.validation_rmse, "selected":result.best_epoch, "solver_s":solver,
            "tags_s":build, "seed":config.seed, "factors":config.factors, "rate":config.learning_rate,
            "decay":config.decay, "penalty":config.regularization, "prior":PRIOR,
            "workspace":config.fit_bytes(shape, n)?, "tag_workspace":ColdItems::fit_bytes(shape.0, TAGS)?,
            "peak":proc_memstat::snapshot().peak_rss
        })
    );
    Ok(())
}

fn load_model(args: &Args, items: usize) -> Result<Model> {
    let (mean, k, users, movies): (f64, usize, Vec<f64>, Vec<f64>) =
        serde_json::from_slice(&fs::read(args.run.join("model.json"))?)?;
    ensure!(k == 24 && users.len() == SHAPE.0 * (k + 1) && movies.len() == items * (k + 1));
    Model::from_parameters(mean, k, users, movies)
}

fn load_table(args: &Args) -> Result<ColdItems> {
    let (tags, values): (usize, Vec<f64>) =
        serde_json::from_slice(&fs::read(args.run.join("tags.json"))?)?;
    ensure!(tags == TAGS && values.len() == (SHAPE.0 + 1) * (tags + 1));
    ColdItems::from_parameters(tags, values)
}

pub(super) fn run(args: &Args, block: usize) -> Result<()> {
    let shape = *BLOCKS.get(block).context("invalid cold block")?;
    let [_, valid, test, items] = shape;
    ensure!(args.factors == 24);
    if args.action == "fit" {
        return fit(args, shape);
    }
    let bytes = fs::read(args.data.join("queries.bin"))?;
    let (queries, tail) = bytes.as_chunks::<12>();
    ensure!(tail.is_empty() && queries.len() == valid + test);
    let mut out = BufWriter::new(File::create_new(
        args.run.join(format!("{}.bin", args.action)),
    )?);
    let parse = |row: &[u8; 12]| -> Result<_> {
        let (u, i) = pair(row);
        ensure!((u as usize) < SHAPE.0 && ((i as usize) < items || i == u32::MAX));
        let mask = u32::from_le_bytes(row[8..].try_into()?);
        Ok((u, i, tags(mask)?))
    };
    if args.action == "score" {
        let model = load_model(args, items)?;
        let cold = load_table(args)?;
        for row in &queries[..valid] {
            let (u, i) = pair(row);
            out.write_all(&model.predict(u, i)?.to_le_bytes())?;
        }
        let mut unknown = 0;
        for row in &queries[valid..] {
            let (u, i, tags) = parse(row)?;
            let base = model.predict(u, i)?;
            let scores = if i == u32::MAX {
                unknown += 1;
                [
                    base,
                    cold.predict_global(u, &tags)?,
                    cold.predict(u, &tags)?,
                ]
            } else {
                [base; 3]
            };
            for value in scores {
                out.write_all(&value.to_le_bytes())?;
            }
        }
        ensure!(unknown == if block == 5 { 36 } else { test });
        println!("{}", json!({"rows":valid+test, "unknown":unknown}));
    } else {
        ensure!(block < 5);
        let probe = queries[valid..valid + 64]
            .iter()
            .map(parse)
            .collect::<Result<Vec<_>>>()?;
        ensure!(probe.iter().all(|q| q.1 == u32::MAX));
        let start = Instant::now();
        if args.action == "serve-tags" {
            let model = load_table(args)?;
            let ns = start.elapsed().as_nanos();
            let q: Vec<_> = probe.iter().map(|(u, _, t)| (*u, t.as_slice())).collect();
            serve(&q, |(u, t)| model.predict(u, t), ns, &mut out)?;
        } else {
            let model = load_model(args, items)?;
            let ns = start.elapsed().as_nanos();
            let q: Vec<_> = probe.iter().map(|&(u, i, _)| (u, i)).collect();
            serve(&q, |(u, i)| model.predict(u, i), ns, &mut out)?;
        }
    }
    out.flush()?;
    Ok(())
}

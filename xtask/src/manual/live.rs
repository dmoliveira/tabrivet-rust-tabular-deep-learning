//! Replay the interactive lists from the example's CSV, including empty
//! requests. Derive the eligible sets independently from the raw events.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    process::Command,
};

const PREFIX: &str = "cargo run --quiet --locked --no-default-features --example live_shoppers -- ";
const IDS: [u64; 3] = [0, 3976, 0];

pub(super) fn command() -> Result<&'static str> {
    super::example_command(PREFIX)
}

pub(super) fn positive_command() -> Result<&'static str> {
    super::example_command(&format!("{PREFIX}--shopper 9,598,3976 "))
}

pub(super) fn tiled_command() -> Result<&'static str> {
    super::example_command(&format!("{PREFIX}--inverted --tile-products "))
}

fn tiled_example(bin: &Path) -> Result<()> {
    let args = tiled_command()?[PREFIX.len()..].split_ascii_whitespace();
    let baseline = Command::new(bin)
        .args(["--shopper", "9", "--top-k", "50"])
        .output()?;
    let tiled = Command::new(bin).args(args.clone()).output()?;
    ensure!(
        baseline.status.success()
            && tiled.status.success()
            && baseline.stdout == tiled.stdout
            && String::from_utf8_lossy(&tiled.stderr).contains("6664 caller bytes")
            && String::from_utf8_lossy(&tiled.stdout)
                .contains("0,9,ok,37,0,0.0,DOORMAT RED RETROSPOT"),
        "changed tiled shopper 9 example"
    );
    let missing = Command::new(bin)
        .args(args.filter(|&arg| arg != "--inverted"))
        .output()?;
    let zero = Command::new(bin)
        .args(["--inverted", "--tile-products", "0"])
        .output()?;
    for rejected in [missing, zero] {
        ensure!(
            !rejected.status.success() && rejected.stdout.is_empty(),
            "invalid product tile accepted"
        );
    }
    Ok(())
}

// Compare the live result with the complete, independently checked posting
// trace. Preserve two distinct reasons for an empty row in the same request.
fn positive_example(bin: &Path) -> Result<()> {
    let args = positive_command()?[PREFIX.len()..].split_ascii_whitespace();
    let trace: Value = serde_json::from_slice(&fs::read("design/posting-lists.json")?)?;
    for precision in ["f32", "int8"] {
        let hits: Vec<Hit> = serde_json::from_value(trace[precision].clone())?;
        let mut expected = csv::Writer::from_writer(Vec::new());
        expected.write_record([
            "row",
            "shopper",
            "status",
            "rank",
            "item",
            "cosine",
            "description",
        ])?;
        let prefix = hits.partition_point(|h| h.1 > 0.);
        ensure!(prefix == 36 && hits[prefix] == (0, 0.));
        for (i, &(id, score)) in hits[..prefix].iter().enumerate() {
            let name = trace["names"][id].as_str().context("missing product")?;
            expected.serialize((0, 9, "ok", i + 1, id, score, name))?;
        }
        expected.serialize((1, 598, "no_positive", "", "", "", ""))?;
        expected.serialize((2, 3976, "no_profile", "", "", "", ""))?;
        let bytes = expected.into_inner()?;
        for inverted in [false, true] {
            let out = Command::new(bin)
                .args(args.clone())
                .args(["--precision", precision])
                .args(inverted.then_some("--inverted"))
                .output()?;
            ensure!(
                out.status.success() && out.stdout == bytes,
                "changed {precision} positive prefix or empty results"
            );
        }
    }
    println!(
        "positive only: checked 36 suggestions, no_positive and no_profile for both indexes and precisions"
    );
    Ok(())
}

type Hit = (usize, f64);

fn lists(
    bytes: &[u8],
    k: usize,
    history: &[BTreeSet<usize>; 2],
    active: &BTreeSet<usize>,
    names: &mut BTreeMap<usize, String>,
) -> Result<[Vec<Hit>; 2]> {
    let mut input = csv::Reader::from_reader(bytes);
    ensure!(input.headers()?.iter().eq([
        "row",
        "shopper",
        "status",
        "rank",
        "item",
        "cosine",
        "description"
    ]));
    let mut records = input.deserialize::<(usize, u64, String, String, String, String, String)>();
    let mut rows = [vec![], vec![], vec![]];
    for (i, &id) in IDS.iter().enumerate() {
        let seen = &history[i % 2];
        let mut available = active.difference(seen).copied().collect::<BTreeSet<_>>();
        let expected = if seen.is_empty() {
            0
        } else {
            k.min(available.len())
        };
        for n in 1..=expected.max(1) {
            let (row, shopper, status, rank, product, score, name) =
                records.next().context("missing live request")??;
            ensure!((row, shopper) == (i, id), "changed live request order");
            if expected == 0 {
                let reason = if seen.is_empty() {
                    "no_profile"
                } else {
                    "no_candidates"
                };
                ensure!(
                    status == reason && [rank, product, score, name].iter().all(String::is_empty),
                    "wrong empty request: {i}"
                );
            } else {
                let item = product.parse()?;
                let cosine: f64 = score.parse()?;
                ensure!(
                    status == "ok"
                        && rank.parse::<usize>()? == n
                        && available.remove(&item)
                        && cosine.is_finite()
                        && !name.is_empty(),
                    "invalid live result: {i} rank {n}"
                );
                ensure!(names.entry(item).or_insert_with(|| name.clone()) == &name);
                rows[i].push((item, cosine));
            }
        }
    }
    let [first, middle, last] = rows;
    ensure!(
        records.next().is_none() && first == last,
        "changed repeated live request"
    );
    Ok([first, middle])
}

pub(super) fn example(dir: &Path) -> Result<()> {
    let bin = crate::artifact("live_shoppers", &["--no-default-features"])?;
    positive_example(&bin)?;
    tiled_example(&bin)?;
    let mut csv = csv::Reader::from_path("examples/retail/events.csv")?;
    let events = csv
        .deserialize::<(u32, u64, usize)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let mut names = BTreeMap::new();
    let mut days = vec![];
    for day in [304, 364, 365, 371, 372] {
        let mut active = BTreeSet::new();
        let mut history = [BTreeSet::new(), BTreeSet::new()];
        for &(d, id, item) in &events {
            if d < day {
                if day - d <= 7 {
                    active.insert(item);
                }
                if let Some(i) = IDS[..2].iter().position(|&shopper| shopper == id) {
                    history[i].insert(item);
                }
            }
        }
        let mut window = json!({
            "day":day, "active":active.len(), "seen":history.each_ref().map(BTreeSet::len),
            "eligible":history.each_ref().map(|seen| active.difference(seen).count())
        });
        for (precision, size, sum) in [("f32", 4, 8), ("int8", 1, 4)] {
            // Both layouts use the same history, profile, eligible IDs
            // and top-10 slots. Only the scratch space changes.
            let base = 128 * 12 + 233 * 8 + active.len() * 8 + 10 * 40;
            let request = |bytes: usize, inverted: bool, extra: &[&str]| {
                Command::new(&bin)
                    .args([
                        "--before",
                        &day.to_string(),
                        "--shopper",
                        "0,3976,0",
                        "--precision",
                        precision,
                        "--top-k",
                        "10",
                        "--max-bytes",
                        &bytes.to_string(),
                    ])
                    .args(inverted.then_some("--inverted"))
                    .args(extra)
                    .output()
            };
            let out = request(base + 233 * size, false, &[])?;
            ensure!(
                out.status.success(),
                "live_shoppers: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let bytes = base + 128 * sum;
            let words = request(bytes, true, &[])?;
            let short = request(bytes - 1, true, &[])?;
            ensure!(
                words.status.success()
                    && words.stdout == out.stdout
                    && !short.status.success()
                    && short.stdout.is_empty()
                    && String::from_utf8_lossy(&short.stderr)
                        .contains(&format!("caller needs {bytes} bytes")),
                "posting list ranking or caller budget changed on day {day} ({precision})"
            );
            if day == 304 {
                for width in [1, 32, 129] {
                    let extra = ["--tile-products", &width.to_string()];
                    let limit = base + width.min(128) * sum;
                    let tiled = request(limit, true, &extra)?;
                    let short = request(limit - 1, true, &extra)?;
                    ensure!(
                        tiled.status.success()
                            && tiled.stdout == out.stdout
                            && !short.status.success()
                            && short.stdout.is_empty()
                            && String::from_utf8_lossy(&short.stderr)
                                .contains(&format!("caller needs {limit} bytes")),
                        "changed {precision} product tile search or budget at width {width}"
                    );
                }
                let import = request(bytes, true, &["--max-events", "79150"])?;
                let rejected = request(bytes, true, &["--max-events", "79149"])?;
                ensure!(
                    import.status.success()
                        && import.stdout == out.stdout
                        && import.stderr == words.stderr
                        && !rejected.status.success()
                        && rejected.stdout.is_empty()
                        && String::from_utf8_lossy(&rejected.stderr).contains("purchase row 79150"),
                    "streamed live ranking or event limit changed ({precision})"
                );
            }
            let top = lists(&out.stdout, 10, &history, &active, &mut names)?;
            if day == 304 && precision == "f32" {
                let args = command()?[PREFIX.len()..].split_ascii_whitespace();
                let starter = Command::new(&bin).args(args.clone()).output()?;
                ensure!(starter.status.success());
                let short = Command::new(&bin)
                    .args(args.take_while(|&arg| arg != "--max-bytes"))
                    .args(["--max-bytes", "5539"])
                    .output()?;
                ensure!(
                    !short.status.success()
                        && short.stdout.is_empty()
                        && String::from_utf8_lossy(&short.stderr)
                            .contains("caller needs 5540 bytes")
                );
                let rows = lists(&starter.stdout, 5, &history, &active, &mut names)?;
                ensure!(top[0].get(..5) == Some(rows[0].as_slice()) && rows[1].is_empty());
                fs::write(dir.join("live-shoppers.csv"), starter.stdout)?;
            }
            window[precision] = json!(top);
        }
        days.push(window);
    }
    let data = json!({"days":days,"names":names});
    println!(
        "tiled search: checked rank 37, invalid options and both precisions at three exact and one-byte-short limits"
    );
    fs::write(dir.join("live-shoppers.json"), format!("{data}\n"))?;
    ensure!(
        data == serde_json::from_slice::<Value>(&fs::read("design/live-shoppers.json")?)?,
        "live shopper lists differ from guide output"
    );
    println!(
        "live-shoppers.csv: checked both layouts and precisions, five cutoffs, exact and short budgets, repeated IDs and empty requests"
    );
    Ok(())
}

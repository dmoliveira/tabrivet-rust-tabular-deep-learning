//! Rebuild shopper 9's word lists directly from the bundled names and
//! events. Both encodings retain every coordinate in this example.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    process::Command,
};

const PREFIX: &str =
    "cargo run --quiet --locked --no-default-features --example active_products -- ";

pub(super) fn command() -> Result<&'static str> {
    super::example_command(PREFIX)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trace {
    shopper: u64,
    precision: String,
    names: Vec<String>,
    eligible: Vec<usize>,
    lists: Vec<(usize, String, Vec<usize>)>,
    hits: Vec<(usize, f64)>,
}

pub(super) fn example(dir: &Path) -> Result<()> {
    let bin = crate::artifact("active_products", &["--no-default-features"])?;
    let args = command()?[PREFIX.len()..].split_ascii_whitespace();
    let conflict = Command::new(&bin)
        .args(["--sparse", "--trace-json"])
        .output()?;
    ensure!(
        !conflict.status.success() && conflict.stdout.is_empty(),
        "expected a layout conflict"
    );
    let starter = Command::new(&bin).args(args.clone()).output()?;
    ensure!(starter.status.success(), "failed posting list example");
    let stdout = String::from_utf8(starter.stdout)?;
    ensure!(
        stdout.starts_with("26 query features · 101 posting visits")
            && stdout.contains("37. both    0.00000  0 · DOORMAT RED RETROSPOT")
            && stdout.contains("Shared words for 0 · signed contributions\nCosine ↑ 0.00000000"),
        "unexpected rank or explanation for the doormat"
    );

    let mut active = BTreeSet::new();
    let mut seen = BTreeSet::new();
    for event in csv::Reader::from_path("examples/retail/events.csv")?.deserialize() {
        let (day, shopper, item): (u32, u64, usize) = event?;
        if (297..304).contains(&day) {
            active.insert(item);
        }
        if shopper == 9 && day < 304 {
            seen.insert(item);
        }
    }
    let eligible = active.difference(&seen).copied().collect::<Vec<_>>();
    let mut names = vec![];
    let mut words = BTreeMap::<String, BTreeSet<usize>>::new();
    for row in csv::Reader::from_path("examples/retail/catalog.csv")?.deserialize() {
        let (id, name): (usize, String) = row?;
        ensure!(id == names.len());
        for word in name.split(|c: char| !c.is_alphanumeric()) {
            if !word.is_empty() {
                words.entry(word.to_lowercase()).or_default().insert(id);
            }
        }
        names.push(name);
    }
    let mut touched = BTreeSet::new();
    let mut lists = vec![];
    for (j, (word, ids)) in words.into_iter().enumerate() {
        if !seen.is_disjoint(&ids) {
            touched.extend(ids.iter().copied());
            lists.push((j, word, ids.into_iter().collect::<Vec<_>>()));
        }
    }
    let shared = eligible.iter().filter(|id| touched.contains(id)).count();
    let visits = lists.iter().map(|l| l.2.len()).sum::<usize>();
    ensure!((lists.len(), visits, touched.len(), shared) == (26, 101, 42, 36));
    let mut viewer = json!({"names":names, "eligible":eligible, "lists":lists});
    for precision in ["f32", "int8"] {
        let output = Command::new(&bin)
            .args(args.clone().take_while(|&arg| arg != "--explain"))
            .args(["--trace-json", "--precision", precision])
            .output()?;
        ensure!(output.status.success(), "failed to trace {precision} lists");
        let t: Trace = serde_json::from_slice(&output.stdout)?;
        ensure!(
            t.shopper == 9
                && t.precision == precision
                && t.names == names
                && t.lists == lists
                && t.eligible == eligible
                && t.hits.len() == 50,
            "different {precision} posting lists or candidates"
        );
        let mut remaining = eligible.iter().copied().collect::<BTreeSet<_>>();
        let mut last = f64::INFINITY;
        for &(id, score) in &t.hits[..shared] {
            ensure!(score > 0. && score <= last && touched.contains(&id) && remaining.remove(&id));
            last = score;
        }
        ensure!(
            t.hits[shared..]
                .iter()
                .copied()
                .eq(remaining.into_iter().take(50 - shared).map(|id| (id, 0.))),
            "changed zero-score tie order"
        );
        viewer[precision] = json!(t.hits);
    }
    let data = format!("{viewer}\n");
    fs::write(dir.join("posting-lists.json"), &data)?;
    ensure!(
        data == fs::read_to_string("design/posting-lists.json").context("missing posting lists")?,
        "posting lists or ranked suggestions differ from the manual"
    );
    println!("posting-lists.json: checked 26 lists, 101 visits and both top 50s");
    Ok(())
}

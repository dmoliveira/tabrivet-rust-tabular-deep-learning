//! Pre-visit restaurant features: fitted-input collisions and validation ranking.
use super::{
    atlas::{Timing, worker},
    digest, fit_trials, fixtures, invoke, read_json, save, seeded_recipe, valid_hash,
};
use crate::{build, datasets, install::sha256, output_dir};
use anyhow::{Context, Result, ensure};
use csv::{Reader, StringRecord, Writer};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// Verify and summarize the published validation study offline.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-dining.json";
const AUDITED: &str = "3b1c6a18f9e03f7c62c9a6a8fcc36f6ca95df08565eb9bc7d372c7b6d3144190";
const SOURCE: &str = "examples/restaurants";
pub(super) const SEEDS: [u64; 3] = [42, 7, 123];
pub(super) const DESIGNS: [(&str, &[&str]); 4] = [
    ("base", &[]),
    ("distance", &["log_km"]),
    ("cuisine", &["match_tag"]),
    ("both", &["log_km", "match_tag"]),
];

#[derive(Serialize, Deserialize)]
pub(super) struct Study {
    cli_sha256: String,
    archive_sha256: String,
    pub splits: BTreeMap<String, Split>,
    pub validation: Vec<Visit>,
    /// Zero-based validation rows, higher grade first, identical fitted baseline inputs.
    pub pairs: Vec<[usize; 2]>,
    pub fits: Vec<Fit>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Visit {
    pub km: f64,
    /// Missing tags and a known mismatch both encode to zero, but tell different stories.
    pub overlap: Option<bool>,
}

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Split {
    pub rows: usize,
    pub diners: usize,
    pub venues: usize,
    pub untagged_diners: usize,
    pub untagged_venues: usize,
    pub unknown_rows: usize,
    pub matches: usize,
    pub median_km: f64,
    pub max_km: f64,
    pub over_100_km: usize,
    pub over_1000_km: usize,
    pub example: BTreeMap<String, Value>,
    pub unequal_pairs: usize,
    pub collisions: BTreeMap<String, usize>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Fit {
    pub seed: u64,
    pub design: String,
    pub ndcg_at_10: f64,
    pub mrr_at_10: f64,
    pub process: Timing,
    pub validation_scores: Vec<f64>,
    pub best_epoch: u64,
    pub completed_epochs: u64,
    recipe_sha256: String,
    settings: Value,
    inputs: Value,
    identity: fit_trials::Identity,
}

#[derive(Default)]
struct Profile {
    point: Option<(f64, f64)>,
    tags: BTreeSet<String>,
}
type Profiles = BTreeMap<String, Profile>;

fn join(
    zip: &mut zip::ZipArchive<fs::File>,
    keys: &mut Profiles,
    [id, geo, cuisine]: [&str; 3],
) -> Result<()> {
    for name in [geo, cuisine] {
        let mut csv = Reader::from_reader(zip.by_name(name)?);
        let h = csv.headers()?;
        ensure!(h.get(0) == Some(id), "unexpected key in {name}");
        if name == geo {
            ensure!(h.get(1) == Some("latitude") && h.get(2) == Some("longitude"));
        } else {
            ensure!(h.get(1) == Some("Rcuisine"));
        }
        // Unused venue text is not necessarily UTF-8.
        for row in csv.byte_records() {
            let row = row?;
            let field = |i: usize| std::str::from_utf8(&row[i]).map(str::trim);
            let Some(p) = keys.get_mut(field(0)?) else {
                continue;
            };
            if name == geo {
                let (a, b) = (field(1)?.parse::<f64>()?, field(2)?.parse::<f64>()?);
                ensure!(a.abs() <= 90. && b.abs() <= 180., "invalid point in {geo}");
                ensure!(p.point.is_none(), "duplicate key in {geo}");
                p.point = Some((a.to_radians(), b.to_radians()));
            } else if !matches!(field(1)?, "" | "?") {
                p.tags.insert(field(1)?.into());
            }
        }
    }
    ensure!(
        keys.values().all(|p| p.point.is_some()),
        "missing point in {geo}"
    );
    Ok(())
}

fn distance(u: &Profile, v: &Profile) -> f64 {
    let (a, b) = u.point.expect("checked by join");
    let (c, d) = v.point.expect("checked by join");
    let hav = |x: f64| (x / 2.).sin().powi(2);
    let h = hav(c - a) + a.cos() * c.cos() * hav(d - b);
    12742. * h.clamp(0., 1.).sqrt().asin()
}

fn prepare(out: &Path) -> Result<(BTreeMap<String, Split>, Vec<Visit>)> {
    let mut zip = datasets::restaurant_archive(out)?;
    let mut seen = BTreeSet::new();
    let mut splits = BTreeMap::new();
    let mut validation = Vec::new();
    for (design, _) in DESIGNS {
        fs::create_dir(out.join(design))?;
    }
    for split in ["train", "validation"] {
        let file = format!("{split}.csv");
        let mut csv = Reader::from_path(Path::new(SOURCE).join(&file))?;
        let header = csv.headers()?.clone();
        ensure!(header.iter().take(3).eq(["diner", "venue", "rating"]));
        let rows = csv.records().collect::<csv::Result<Vec<_>>>()?;
        let keys = |i: usize| {
            rows.iter()
                .map(|r| (r[i].to_owned(), Profile::default()))
                .collect::<Profiles>()
        };
        let (mut users, mut places) = (keys(0), keys(1));
        ensure!(
            !rows.is_empty() && users.keys().all(|k| seen.insert(k.clone())),
            "empty or overlapping splits"
        );
        let diner = ["userID", "userprofile.csv", "usercuisine.csv"];
        let venue = ["placeID", "geoplaces2.csv", "chefmozcuisine.csv"];
        join(&mut zip, &mut users, diner)?;
        join(&mut zip, &mut places, venue)?;
        let mut audit = Split {
            rows: rows.len(),
            diners: users.len(),
            venues: places.len(),
            untagged_diners: users.values().filter(|p| p.tags.is_empty()).count(),
            untagged_venues: places.values().filter(|p| p.tags.is_empty()).count(),
            ..Split::default()
        };
        let mut km = vec![];
        let mut extra = vec![];
        for r in &rows {
            let (u, v) = (&users[&r[0]], &places[&r[1]]);
            let d = distance(u, v);
            let m = u8::from(!u.tags.is_disjoint(&v.tags));
            let unknown = u.tags.is_empty() || v.tags.is_empty();
            if split == "validation" {
                validation.push(Visit {
                    km: d,
                    overlap: (!unknown).then_some(m == 1),
                });
            }
            audit.unknown_rows += usize::from(unknown);
            audit.matches += usize::from(m);
            audit.over_100_km += usize::from(d > 100.);
            audit.over_1000_km += usize::from(d > 1000.);
            km.push(d);
            extra.push([d.ln_1p().to_string(), m.to_string()]);
            if &r[0] == "U1010" && matches!(&r[1], "135047" | "135064") {
                audit.example.insert(
                    r[1].to_owned(),
                    json!({
                        "diner":"U1010", "grade":r[2].parse::<u8>()?, "km":d,
                        "log_km":d.ln_1p(), "match_tag":m, "venue_tags":v.tags.len()
                    }),
                );
            }
        }
        km.sort_by(f64::total_cmp);
        audit.median_km = km[(km.len() - 1) / 2];
        audit.max_km = km[km.len() - 1];
        for (design, features) in DESIGNS {
            let mut w = Writer::from_path(out.join(design).join(&file))?;
            w.write_record(header.iter().chain(features.iter().copied()))?;
            for (r, x) in rows.iter().zip(&extra) {
                let added = features
                    .iter()
                    .map(|&f| x[usize::from(f == "match_tag")].as_str());
                w.write_record(r.iter().chain(added))?;
            }
            w.flush()?;
        }
        splits.insert(split.into(), audit);
    }
    Ok((splits, validation))
}

fn records(path: &Path) -> Result<Vec<StringRecord>> {
    Ok(Reader::from_path(path)?
        .records()
        .collect::<csv::Result<_>>()?)
}

// Compare fitted vectors, not raw cells or predicted scores.
fn collisions(
    cli: &Path,
    model: &Path,
    input: &Path,
    table: &Path,
) -> Result<(usize, Vec<[usize; 2]>)> {
    invoke(
        Command::new(cli)
            .arg("transform")
            .arg(model)
            .arg(input)
            .arg("-o")
            .arg(table),
    )?;
    let rows = records(input)?;
    let x = records(table)?;
    ensure!(rows.len() == x.len(), "transform changed row count");
    let (mut pairs, mut tied) = (0, Vec::new());
    let grades = rows
        .iter()
        .map(|r| r[2].parse::<u8>())
        .collect::<Result<Vec<_>, _>>()?;
    let mut start = 0;
    for group in rows.chunk_by(|a, b| a[0] == b[0]) {
        let range = start..start + group.len();
        for i in range.clone() {
            for j in range.clone() {
                if grades[i] > grades[j] {
                    pairs += 1;
                    if x[i] == x[j] {
                        tied.push([i, j]);
                    }
                }
            }
        }
        start += group.len();
    }
    Ok((pairs, tied))
}

fn recipe(seed: u64, features: &[&str]) -> Result<String> {
    let mut text = seeded_recipe(&Path::new(SOURCE).join("ranking.yaml"), seed)?;
    ensure!(text.matches("  categorical:").count() == 1);
    if !features.is_empty() {
        let fields = format!("  features: [{}]\n  categorical:", features.join(", "));
        text = text.replace("  categorical:", &fields);
    }
    Ok(text)
}

fn collect(cli: &Path, out: &Path) -> Result<Study> {
    let cli_sha256 = digest(cli)?;
    let (mut splits, validation) = prepare(out)?;
    let mut pairs = vec![];
    let mut fits = vec![];
    for seed in SEEDS {
        for (design, features) in DESIGNS {
            let input = out.join(design);
            let config = input.join(format!("{seed}.yaml"));
            let run = out.join(format!("{seed}-{design}"));
            fs::write(&config, recipe(seed, features)?)?;
            let mut cmd = Command::new(cli);
            cmd.arg("train")
                .arg(&config)
                .args(["--quiet", "--run"])
                .arg(&run);
            let (process, fit) = worker(&cmd)?;
            let checked = fit_trials::inspect(cli, &run, &input, &fit)?;
            let model = run.join("best.safetensors");
            let metrics = invoke(
                Command::new(cli)
                    .arg("evaluate")
                    .arg(&model)
                    .arg(input.join("validation.csv")),
            )?;
            ensure!(metrics == fit["best"]["metrics"] && metrics["skipped_zero_gain"] == 5);
            for (name, split) in &mut splits {
                let csv = input.join(format!("{name}.csv"));
                ensure!(fit["inputs"][name.as_str()]["sha256"] == digest(&csv)?);
                if seed == SEEDS[0] {
                    let table = run.join(format!("{name}-x.csv"));
                    let (count, tied) = collisions(cli, &model, &csv, &table)?;
                    ensure!(design == "base" || count == split.unequal_pairs);
                    split.unequal_pairs = count;
                    split.collisions.insert(design.into(), tied.len());
                    if name == "validation" && design == "base" {
                        pairs = tied;
                    }
                }
            }
            fits.push(Fit {
                seed,
                design: design.into(),
                ndcg_at_10: metrics["ndcg_at_10"].as_f64().context("missing NDCG")?,
                mrr_at_10: metrics["mrr_at_10"].as_f64().context("missing MRR")?,
                process,
                validation_scores: fixtures::csv_predictions(&run.join("validation.csv"))?,
                best_epoch: fit["best"]["epoch"]
                    .as_u64()
                    .context("missing best epoch")?,
                completed_epochs: fit["completed_epochs"].as_u64().context("missing epochs")?,
                recipe_sha256: digest(&config)?,
                settings: checked.settings,
                inputs: fit["inputs"].clone(),
                identity: checked.identity,
            });
        }
    }
    ensure!(digest(cli)? == cli_sha256, "training binary changed");
    Ok(Study {
        cli_sha256,
        archive_sha256: datasets::RESTAURANTS_SHA256.into(),
        splits,
        validation,
        pairs,
        fits,
    })
}

fn check(s: &Study) -> Result<()> {
    ensure!(valid_hash(&s.cli_sha256) && s.archive_sha256 == datasets::RESTAURANTS_SHA256);
    ensure!(s.splits.len() == 2 && s.fits.len() == SEEDS.len() * DESIGNS.len());
    let validation = records(&Path::new(SOURCE).join("validation.csv"))?;
    ensure!(
        s.validation.len() == validation.len() && validation.len() == 238 && s.pairs.len() == 69
    );
    ensure!(s.pairs.is_sorted() && s.pairs.windows(2).all(|w| w[0] != w[1]));
    for &[i, j] in &s.pairs {
        ensure!(
            i < validation.len()
                && j < validation.len()
                && validation[i][0] == validation[j][0]
                && validation[i][2].parse::<u8>()? > validation[j][2].parse::<u8>()?
        );
    }
    for (name, rows, diners, pairs, tied) in [
        ("train", 610, 72, 1261, 369),
        ("validation", 238, 28, 381, 69),
    ] {
        let a = s.splits.get(name).context("missing split")?;
        ensure!((a.rows, a.diners, a.unequal_pairs) == (rows, diners, pairs));
        ensure!(a.collisions.get("base") == Some(&tied) && a.collisions.len() == DESIGNS.len());
        ensure!(a.unknown_rows + a.matches <= rows && a.untagged_diners == 0);
        ensure!(a.median_km >= 0. && a.median_km <= a.max_km && a.max_km < 21_000.);
        ensure!(
            s.fits[0].inputs[name]["sha256"]
                == digest(&Path::new(SOURCE).join(format!("{name}.csv")))?
        );
        for (i, (design, _)) in DESIGNS.iter().enumerate() {
            let input = &s.fits[i].inputs[name];
            ensure!(
                input["rows"] == rows
                    && input["groups"] == diners
                    && input["sha256"].as_str().is_some_and(valid_hash)
            );
            ensure!(a.collisions.get(*design).is_some_and(|&n| n <= tied));
        }
    }
    let split = &s.splits["validation"];
    let overlaps = s
        .pairs
        .iter()
        .map(|&[a, b]| (s.validation[a].overlap, s.validation[b].overlap));
    ensure!(
        overlaps.clone().filter(|(a, b)| a == b).count() == 32
            && overlaps
                .filter(|(a, b)| a.unwrap_or(false) == b.unwrap_or(false))
                .count()
                == split.collisions["cuisine"],
        "unexpected missing-tag effect"
    );
    ensure!(
        s.validation
            .iter()
            .all(|v| (0.0..=split.max_km).contains(&v.km))
            && s.validation.iter().filter(|v| v.km > 100.).count() == split.over_100_km
            && s.validation.iter().filter(|v| v.overlap.is_none()).count() == split.unknown_rows
            && s.validation
                .iter()
                .filter(|v| v.overlap == Some(true))
                .count()
                == split.matches
    );
    for (i, f) in s.fits.iter().enumerate() {
        let (design, fields) = DESIGNS[i % DESIGNS.len()];
        f.process.check()?;
        f.identity.check()?;
        ensure!(
            f.seed == SEEDS[i / DESIGNS.len()]
                && f.design == design
                && f.inputs == s.fits[i % DESIGNS.len()].inputs
                && f.settings["seed"] == f.seed
                && f.settings["threads"] == 1
                && f.recipe_sha256 == sha256(recipe(f.seed, fields)?.as_bytes())?
                && f.validation_scores.len() == validation.len()
                && f.validation_scores.iter().all(|v| v.is_finite())
                && (design != "base"
                    || s.pairs
                        .iter()
                        .all(|&[a, b]| f.validation_scores[a] == f.validation_scores[b]))
                && (1..=f.completed_epochs).contains(&f.best_epoch)
                && f.completed_epochs <= 25
                && (0.0..=1.).contains(&f.ndcg_at_10)
                && (0.0..=1.).contains(&f.mrr_at_10),
            "invalid dining fit {i}"
        );
    }
    Ok(())
}

pub(super) fn archived(dir: &Path) -> Result<Study> {
    let path = dir.join(FILE);
    ensure!(digest(&path)? == AUDITED, "changed dining archive: {FILE}");
    let study = serde_json::from_value(read_json(&path)?)?;
    check(&study)?;
    Ok(study)
}

pub fn run(args: Args) -> Result<()> {
    let study = if args.archive {
        archived(Path::new("benchmarks/results"))?
    } else {
        let cli = build("tabrivet", true)?;
        let dir = output_dir("dining.")?;
        let study = collect(&cli, &dir)?;
        check(&study)?;
        let path = dir.join(FILE);
        save(&path, &serde_json::to_value(&study)?)?;
        println!("{}  {}", digest(&path)?, path.display());
        study
    };
    println!("UCI Restaurants · validation only · 23 of 28 diners with positive grades");
    for (name, data) in &study.splits {
        println!(
            "{name} · {} rows, {} diners, {} venues · identical inputs among {} preferences",
            data.rows, data.diners, data.venues, data.unequal_pairs
        );
        for (design, _) in DESIGNS {
            println!("  {design} · {}", data.collisions[design]);
        }
    }
    println!("NDCG@10 ↑ and MRR@10 ↑ · mean over three seeds · wall and peak RAM ↓");
    for (i, (design, _)) in DESIGNS.iter().enumerate() {
        let summary = study.summary(i);
        println!(
            "{design} · NDCG {:.6} · MRR {:.6} · Δ NDCG {:+.6?} · {:.2} ms · {}",
            summary.ndcg,
            summary.mrr,
            summary.changes,
            summary.ms,
            summary
                .mib
                .map_or_else(|| "—".into(), |v| format!("{v:.2} MiB"))
        );
    }
    Ok(())
}

pub(super) struct Summary {
    pub ndcg: f64,
    pub mrr: f64,
    pub changes: [f64; 3],
    pub ms: f64,
    pub mib: Option<f64>,
}

impl Study {
    pub fn summary(&self, i: usize) -> Summary {
        let fits: [_; SEEDS.len()] = std::array::from_fn(|s| &self.fits[s * DESIGNS.len() + i]);
        let mean = |value: fn(&Fit) -> f64| fits.into_iter().map(value).sum::<f64>() / 3.;
        let bytes: Option<u64> = fits.iter().map(|f| f.process.peak_rss_bytes).sum();
        Summary {
            ndcg: mean(|f| f.ndcg_at_10),
            mrr: mean(|f| f.mrr_at_10),
            changes: std::array::from_fn(|s| {
                fits[s].ndcg_at_10 - self.fits[s * DESIGNS.len()].ndcg_at_10
            }),
            ms: mean(|f| f.process.wall_seconds) * 1000.,
            mib: bytes.map(|n| n as f64 / (3. * 1_048_576.)),
        }
    }
}

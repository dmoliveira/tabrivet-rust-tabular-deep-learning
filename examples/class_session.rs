//! Train: `cargo tabrivet tune examples/msnbc/next.yaml --grid examples/ensemble.yaml --run runs/newsstand`
//! Replay: `cargo run --locked --release --no-default-features --example class_session -- runs/newsstand/trial-001 13`
use anyhow::{Context, Result, ensure};
use std::path::Path;
use tabrivet::{ClassScore, Ensemble, Row, Task};

fn count(hits: &mut [usize; 2], guesses: &[ClassScore], actual: usize) {
    hits[0] += usize::from(guesses[0].class == actual);
    hits[1] += usize::from(guesses.iter().any(|g| g.class == actual));
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let trial = args.next().context("pass the MSNBC trial directory")?;
    let reader = args
        .next()
        .map(|v| v.to_string_lossy().parse::<usize>())
        .transpose()?
        .unwrap_or(13);
    ensure!(
        reader > 0 && args.next().is_none(),
        "expected TRIAL [VISITOR], counting from 1"
    );
    let paths = [42, 7, 123].map(|s| Path::new(&trial).join(format!("seed-{s}/best.safetensors")));
    let models = Ensemble::load(&paths)?;
    let schema = &models.profile().schema;
    let mut file = csv::Reader::from_path("examples/msnbc/validation.csv")?;
    let inputs = [
        "lag5",
        "lag4",
        "lag3",
        "lag2",
        "lag1",
        "distinct",
        "switches",
        "streak",
        "last_count",
    ];
    ensure!(
        schema.task == Task::Multiclass
            && schema.classes == Some(17)
            && schema.target == "next"
            && schema.categorical == inputs[..5]
            && schema.features == inputs[5..]
            && file
                .headers()?
                .iter()
                .eq(inputs.into_iter().chain(["next"])),
        "expected the MSNBC next-section recipe and validation columns"
    );
    let mut names = Vec::new();
    for record in csv::Reader::from_path("examples/msnbc/sections.csv")?.deserialize() {
        let (id, name): (usize, String) = record?;
        ensure!(id == names.len());
        names.push(name);
    }
    ensure!(names.len() == 17);

    let members = models.resident_members().context("need resident models")?;
    let mut solo = members[0].class_session(3)?;
    let mut hits = [[0; 2]; 2];
    let mut visitors = 0;
    let mut line = csv::StringRecord::new();
    let mut mean = models.class_session(3)?;
    while file.read_record(&mut line)? {
        // ANCHOR: session
        // Counts first in Row, even though the CSV puts the five IDs first.
        let mut numbers = [None; 4];
        for (j, value) in numbers.iter_mut().enumerate() {
            *value = Some(line[5 + j].parse::<f32>()?);
        }
        let pages = [0, 1, 2, 3, 4].map(|i| Some(&line[i]));
        let row = Row::new(&numbers, &pages);
        let guesses = mean.top_classes(row)?;
        // ANCHOR_END: session
        let first = solo.top_classes(row)?;
        let actual = line[9].parse::<usize>()?;
        ensure!(actual < names.len(), "unknown section");
        count(&mut hits[0], first, actual);
        count(&mut hits[1], guesses, actual);
        visitors += 1;
        if visitors == reader {
            println!("Validation visitor {reader} · next: {}", names[actual]);
            let show = |label: &str, top: &[ClassScore]| {
                print!("{label}:");
                for s in top {
                    print!(" {} {:.3}%", names[s.class], 100. * s.probability);
                }
                println!();
            };
            show("Seed 42", first);
            for (member, label) in members[1..].iter().zip(["Seed 7", "Seed 123"]) {
                show(label, &member.top_classes(row, 3)?);
            }
            show("Mean", guesses);
        }
    }
    ensure!(reader <= visitors, "visitor out of range (1..={visitors})");
    for (method, [one, three]) in ["Solo", "Mean"].into_iter().zip(hits) {
        println!("{method} · top 1 ↑ {one}/{visitors} · top 3 ↑ {three}/{visitors}");
    }
    println!(
        "Mean · {} heap bytes for reusable buffers",
        mean.buffer_bytes()
    );
    Ok(())
}

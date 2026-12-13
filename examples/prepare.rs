//! Rebuild the three small UCI examples from their original, verified tables.
//! See examples/README.md for attribution, sources and split definitions.
use anyhow::{Result, ensure};
use clap::Parser;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    /// Directory containing the three unmodified .data files.
    source: PathBuf,
    /// Parent of the wine, cars and mpg directories. No CSV will be overwritten.
    destination: PathBuf,
}

fn read(dir: &Path, file: &str, expected: &str) -> Result<String> {
    let path = dir.join(file);
    ensure!(
        fs::metadata(&path)?.len() < 100_000,
        "unexpected size: {file}"
    );
    let bytes = fs::read(path)?;
    ensure!(
        hex::encode(Sha256::digest(&bytes)) == expected,
        "unexpected digest: {file}"
    );
    Ok(String::from_utf8(bytes)?)
}

fn save(dir: PathBuf, header: &str, splits: [Vec<String>; 3]) -> Result<()> {
    use std::io::Write;
    fs::create_dir_all(&dir)?;
    for (name, rows) in ["train", "validation", "test"].into_iter().zip(splits) {
        let path = dir.join(format!("{name}.csv"));
        let mut file = fs::File::create_new(&path)?;
        writeln!(file, "{header}")?;
        for row in &rows {
            writeln!(file, "{row}")?;
        }
        println!("{}: {} rows", path.display(), rows.len());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let source = &args.source;
    let dest = &args.destination;
    let wine = read(
        source,
        "wine.data",
        "6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659",
    )?;
    let cars = read(
        source,
        "car.data",
        "b703a9ac69f11e64ce8c223c0a40de4d2e9d769f7fb20be5f8f2e8a619893d83",
    )?;
    let mpg = read(
        source,
        "auto-mpg.data",
        "48b830e11feee5572525f8f1691ddb9d38d3d7b7063edcd8fca672c2a5e17d8d",
    )?;

    let mut splits: [Vec<String>; 3] = Default::default();
    let mut wines: Vec<_> = wine.lines().filter(|s| !s.is_empty()).collect();
    wines.sort_by_cached_key(|line| Sha256::digest(line.as_bytes()));
    let mut counts = [0; 3];
    for line in wines {
        let (label, values) = line.split_once(',').unwrap();
        let id = label.parse::<usize>()? - 1;
        let split = match counts[id] % 5 {
            3 => 1,
            4 => 2,
            _ => 0,
        };
        counts[id] += 1;
        splits[split].push(format!("{id},{values}"));
    }
    save(
        dest.join("wine"),
        "cultivar,alcohol,malic_acid,ash,alkalinity,magnesium,phenols,flavanoids,nonflavanoid_phenols,proanthocyanins,color,hue,od_ratio,proline",
        splits,
    )?;

    let mut groups = BTreeMap::<String, Vec<String>>::new();
    for line in cars.lines().filter(|s| !s.is_empty()) {
        let fields: Vec<_> = line.split(',').collect();
        let [price, maint, doors, seats, boot, safety, class] = fields[..] else {
            anyhow::bail!("unexpected car row");
        };
        let grade = ["unacc", "acc", "good", "vgood"]
            .iter()
            .position(|&v| v == class)
            .unwrap();
        let query = format!("{price}-{doors}-{boot}");
        let item = format!("{maint}-{seats}-{safety}");
        groups.entry(query.clone()).or_default().push(format!(
            "{query},{item},{price},{maint},{doors},{seats},{boot},{safety},{grade}"
        ));
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_cached_key(|(key, _)| Sha256::digest(key.as_bytes()));
    let mut splits: [Vec<String>; 3] = Default::default();
    for (i, (_, rows)) in groups.into_iter().enumerate() {
        splits[match i {
            0..32 => 0,
            32..40 => 1,
            _ => 2,
        }]
        .extend(rows);
    }
    for split in &mut splits {
        split.sort();
    }
    save(
        dest.join("cars"),
        "query,option,price,maintenance,doors,seats,boot,safety,grade",
        splits,
    )?;

    let mut splits: [Vec<String>; 3] = Default::default();
    for line in mpg.lines() {
        let mut fields: Vec<_> = line.split_ascii_whitespace().take(8).collect();
        if fields[3] == "?" {
            fields[3] = "";
        }
        let split = match fields[6].parse::<u8>()? {
            ..=78 => 0,
            79..=80 => 1,
            _ => 2,
        };
        splits[split].push(fields.join(","));
    }
    save(
        dest.join("mpg"),
        "mpg,cylinders,displacement,horsepower,weight,acceleration,year,origin",
        splits,
    )
}

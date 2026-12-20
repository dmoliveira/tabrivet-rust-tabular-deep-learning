//! Rebuild compact examples from verified UCI tables.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

#[path = "../../src/config/dataset.rs"]
mod dataset;
pub(crate) use dataset::dataset_path;

pub(crate) fn root() -> Result<PathBuf> {
    Ok(dataset::configured_root()?.unwrap_or_else(|| "data".into()))
}

/// Only implicit data directories move. Keep explicit paths, bundled
/// examples and the logical filenames used by published manifests intact.
pub(crate) fn directory(explicit: Option<PathBuf>, name: &str) -> Result<PathBuf> {
    if let Some(path) = explicit {
        return dataset_path(path);
    }
    Ok(root()?.join(name))
}

// A large download or nested workbook belongs on the destination
// filesystem, including when the user supplied a one-off override.
pub(crate) fn scratch(root: &Path) -> Result<fs::File> {
    fs::create_dir_all(root)?;
    Ok(tempfile::tempfile_in(root)?)
}

pub(crate) fn input_path() -> impl clap::builder::TypedValueParser<Value = PathBuf> {
    use clap::builder::{PathBufValueParser, TypedValueParser};
    PathBufValueParser::new().try_map(dataset_path)
}

// A removable drive may support exclusive rename but not hard links.
// Only publish complete, staged splits, never overwrite a concurrent writer.
fn add_split(stage: &Path, dest: &Path, csv: &str) -> Result<()> {
    tempfile::TempPath::try_from_path(stage.join(csv))?.persist_noclobber(dest.join(csv))?;
    Ok(())
}

mod airfoil;
mod bank;
mod digits;
mod energy;
mod motion;
mod msnbc;
mod msweb;
pub(crate) mod news;
mod retail;
pub(crate) mod sentences;
mod spam;
pub use airfoil::airfoil;
pub use bank::bank;
pub use digits::digits;
pub use energy::energy;
pub use motion::motion;
pub use msnbc::msnbc;
pub use msweb::msweb;
pub use retail::retail;
pub use spam::spam;

struct Source {
    name: &'static str,
    archive: &'static str,
    sha256: &'static str,
    member: &'static str,
    header: &'static str,
    rows: usize,
}

const TABLES: [Source; 2] = [
    Source {
        name: "abalone",
        archive: "1/abalone.zip",
        sha256: "755a6a67c5b266961a3f149ea13be2cfb6e6c727e48cee3c83bc0b4526210ee4",
        member: "abalone.data",
        header: "sex,length,diameter,height,whole,shucked,viscera,shell,rings",
        rows: 4177,
    },
    Source {
        name: "banknote",
        archive: "267/banknote+authentication.zip",
        sha256: "1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227",
        member: "data_banknote_authentication.txt",
        header: "variance,skewness,kurtosis,entropy,class",
        rows: 1372,
    },
];

pub fn prepare(root: &Path) -> Result<()> {
    fs::create_dir_all(root)?;
    for table in TABLES {
        let url = format!(
            "https://archive.ics.uci.edu/static/public/{}",
            table.archive
        );
        let variable = format!("{}_ARCHIVE", table.name.to_ascii_uppercase());
        let file = super::install::archive(root, &url, &variable, table.sha256)?;
        let mut zip = zip::ZipArchive::new(file)?;
        let mut data = String::new();
        zip.by_name(table.member)?.read_to_string(&mut data)?;
        let mut rows = Vec::with_capacity(table.rows);
        for line in data.lines().map(str::trim).filter(|s| !s.is_empty()) {
            let (features, _) = line.rsplit_once(',').context("missing label")?;
            // Hash only canonical feature values. Equal inputs, even with
            // different labels or decimal formatting, stay in one partition.
            let mut hash = Sha256::new();
            for field in features.split(',') {
                match field {
                    "M" | "F" | "I" => hash.update(field),
                    _ => {
                        let x: f32 = field.parse()?;
                        ensure!(x.is_finite(), "invalid numeric feature");
                        hash.update(if x == 0. { 0_f32 } else { x }.to_le_bytes());
                    }
                }
            }
            rows.push((<[u8; 32]>::from(hash.finalize()), line));
        }
        ensure!(
            rows.len() == table.rows,
            "unexpected {} row count",
            table.name
        );
        four_splits(root, table.name, table.header, rows)?;
    }
    Ok(())
}

pub fn letters(root: &Path) -> Result<()> {
    let file = super::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/59/letter+recognition.zip",
        "LETTERS_ARCHIVE",
        "3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f",
    )?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut data = String::new();
    zip.by_name("letter-recognition.data")?
        .read_to_string(&mut data)?;
    let mut rows = Vec::with_capacity(20_000);
    for line in data.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let (letter, values) = line.split_once(',').context("missing letter")?;
        let [label] = letter.as_bytes() else {
            anyhow::bail!("invalid letter")
        };
        ensure!(label.is_ascii_uppercase(), "invalid label");
        // Canonical 16-byte vector: keep identical shape features together,
        // including any collisions between different printed letters.
        let mut features = [0_u8; 16];
        let mut fields = values.split(',');
        for x in &mut features {
            *x = fields.next().context("missing shape feature")?.parse()?;
            ensure!(*x <= 15, "invalid shape feature");
        }
        ensure!(fields.next().is_none(), "extra shape feature");
        rows.push((
            Sha256::digest(features).into(),
            format!("{},{values}", label - b'A'),
        ));
    }
    ensure!(rows.len() == 20_000, "unexpected letter count");
    fs::create_dir_all(root)?;
    four_splits(
        root,
        "letters",
        "class,x_box,y_box,width,height,on_pixels,x_mean,y_mean,x_var,y_var,xy,xxy,xyy,x_edge,x_edge_y,y_edge,y_edge_x",
        rows,
    )
}

fn four_splits(
    root: &Path,
    table: &str,
    header: &str,
    mut rows: Vec<([u8; 32], impl AsRef<str>)>,
) -> Result<()> {
    rows.sort_by_key(|r| r.0);
    let mut splits: [String; 4] = std::array::from_fn(|_| format!("{header}\n"));
    for (key, line) in rows {
        let split = match u64::from_be_bytes(key[..8].try_into()?) % 100 {
            0..60 => 0,
            60..70 => 1,
            70..85 => 2,
            _ => 3,
        };
        splits[split].push_str(line.as_ref());
        splits[split].push('\n');
    }
    save(
        root,
        table,
        ["train", "validation", "calibration", "test"],
        splits,
    )
}

fn save<const N: usize>(
    root: &Path,
    table: &str,
    names: [&str; N],
    splits: [String; N],
) -> Result<()> {
    let dest = root.join(table);
    let verify = dest.try_exists()?;
    let staging = tempfile::tempdir_in(root)?;
    for (name, data) in names.into_iter().zip(splits) {
        let filename = format!("{name}.csv");
        if verify {
            ensure!(
                fs::read(dest.join(&filename))? == data.as_bytes(),
                "modified {table}: {filename}"
            );
        } else {
            fs::write(staging.path().join(&filename), &data)?;
        }
        println!("{table} {name}: {} rows", data.lines().count() - 1);
    }
    if !verify {
        fs::rename(staging.path(), dest)?;
    }
    Ok(())
}

pub fn daily_bikes(root: &Path) -> Result<()> {
    fs::create_dir_all(root)?;
    let mut zip = super::install::bike_archive(root)?;
    let mut csv = csv::Reader::from_reader(zip.by_name("day.csv")?);
    let header = csv.headers()?.clone();
    // casual + registered is the target. Drop both before inference or training.
    let columns = header
        .iter()
        .enumerate()
        .filter_map(|(i, name)| (!matches!(name, "instant" | "casual" | "registered")).then_some(i))
        .collect::<Vec<_>>();
    let project = |row: &csv::StringRecord| {
        columns
            .iter()
            .map(|&i| &row[i])
            .collect::<Vec<_>>()
            .join(",")
            + "\n"
    };
    let date = header
        .iter()
        .position(|s| s == "dteday")
        .context("missing date")?;
    let mut splits = std::array::from_fn(|_| project(&header));
    let mut previous = String::new();
    for row in csv.records() {
        let row = row?;
        let day = &row[date];
        ensure!(day > previous.as_str(), "daily rows out of order");
        let index = if day < "2012-07-01" {
            0
        } else if day < "2012-10-01" {
            1
        } else {
            2
        };
        splits[index].push_str(&project(&row));
        previous = day.to_string();
    }
    ensure!(
        splits.each_ref().map(|s| s.lines().count() - 1) == [547, 92, 92],
        "unexpected daily split"
    );
    save(root, "bikes", ["train", "validation", "test"], splits)
}

pub fn maintenance(root: &Path) -> Result<()> {
    let file = super::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip",
        "AI4I_ARCHIVE",
        "f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252",
    )?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut csv = csv::Reader::from_reader(zip.by_name("ai4i2020.csv")?);
    let columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
    ];
    ensure!(
        csv.headers()?.iter().skip(2).take(7).eq(columns),
        "unexpected AI4I header"
    );
    // Adjacent temperatures come from the same random walk. Split by source
    // position before examining labels. Never expose IDs or failure flags.
    let mut splits = std::array::from_fn(|_| {
        String::from("type,air_k,process_k,rpm,torque_nm,wear_min,failure\n")
    });
    let mut positives = [0; 4];
    for (i, row) in csv.records().enumerate() {
        let row = row?;
        ensure!(row[0].parse::<usize>()? == i + 1, "unexpected AI4I order");
        let split = match i {
            0..6000 => 0,
            6000..7500 => 1,
            7500..8750 => 2,
            _ => 3,
        };
        ensure!(matches!(&row[8], "0" | "1"), "invalid failure label");
        positives[split] += usize::from(&row[8] == "1");
        splits[split].push_str(&row.iter().skip(2).take(7).collect::<Vec<_>>().join(","));
        splits[split].push('\n');
    }
    ensure!(
        splits.each_ref().map(|s| s.lines().count() - 1) == [6000, 1500, 1250, 1250],
        "unexpected AI4I size"
    );
    println!("Positive labels in split order: {positives:?}");
    fs::create_dir_all(root)?;
    save(
        root,
        "maintenance",
        ["train", "validation", "decision", "test"],
        splits,
    )
}

pub(crate) const RESTAURANTS_SHA256: &str =
    "dc61ec3779db8d3bd2cde8d65abf87dc07e9b22ae94f9b9ad6375d57f627e333";

pub(crate) fn restaurant_archive(root: &Path) -> Result<zip::ZipArchive<fs::File>> {
    let file = super::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/232/restaurant+consumer+data.zip",
        "RESTAURANTS_ARCHIVE",
        RESTAURANTS_SHA256,
    )?;
    Ok(zip::ZipArchive::new(file)?)
}

pub fn restaurants(root: &Path) -> Result<()> {
    use std::collections::BTreeMap;
    let mut zip = restaurant_archive(root)?;
    // The venue table contains non-UTF-8 names. Decode only selected fields.
    let mut project = |name: &str, columns: &[&str]| -> Result<BTreeMap<String, Vec<String>>> {
        let mut csv = csv::Reader::from_reader(zip.by_name(name)?);
        let header = csv.headers()?;
        let indices = columns
            .iter()
            .map(|col| {
                header
                    .iter()
                    .position(|s| s == *col)
                    .with_context(|| format!("missing {col}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut rows = BTreeMap::new();
        for record in csv.byte_records() {
            let record = record?;
            let key = std::str::from_utf8(&record[0])?.to_owned();
            let mut values = Vec::new();
            for &index in &indices {
                let s = std::str::from_utf8(&record[index])?.trim();
                values.push(if s == "?" {
                    String::new()
                } else {
                    s.to_owned()
                });
            }
            ensure!(
                rows.insert(key, values).is_none(),
                "duplicate key in {name}"
            );
        }
        Ok(rows)
    };
    let users = project(
        "userprofile.csv",
        &["budget", "ambience", "dress_preference"],
    )?;
    let places = project(
        "geoplaces2.csv",
        &["price", "Rambience", "dress_code", "franchise", "area"],
    )?;
    let mut ratings = BTreeMap::<String, BTreeMap<String, u8>>::new();
    let mut csv = csv::Reader::from_reader(zip.by_name("rating_final.csv")?);
    for row in csv.records() {
        let row = row?;
        let grade = row[2].parse::<u8>()?;
        let items = ratings.entry(row[0].to_owned()).or_default();
        ensure!(
            grade <= 2 && items.insert(row[1].to_owned(), grade).is_none(),
            "bad rating"
        );
    }
    ensure!(
        ratings.len() == 138 && ratings.values().map(BTreeMap::len).sum::<usize>() == 1161,
        "unexpected ratings"
    );
    // Split by diner before inspecting relevance. A training group with
    // constant grades has no pairwise signal. Keep every evaluation group.
    let mut diners = ratings.keys().collect::<Vec<_>>();
    diners.sort_by_key(|key| Sha256::digest(key.as_bytes()));
    let partitions: BTreeMap<_, _> = diners
        .into_iter()
        .enumerate()
        .map(|(i, key)| {
            (
                key,
                match i {
                    0..82 => 0,
                    82..110 => 1,
                    _ => 2,
                },
            )
        })
        .collect();
    let mut writers: [_; 3] = std::array::from_fn(|_| csv::Writer::from_writer(Vec::new()));
    for writer in &mut writers {
        writer.write_record([
            "diner",
            "venue",
            "rating",
            "budget",
            "company",
            "preferred_dress",
            "price",
            "ambience",
            "dress_code",
            "franchise",
            "area",
        ])?;
    }
    let mut counts = [0; 3];
    for (diner, items) in &ratings {
        let split = partitions[diner];
        if split == 0 && items.values().min() == items.values().max() {
            continue;
        }
        counts[split] += 1;
        let user = users.get(diner).context("unknown diner")?;
        for (venue, grade) in items {
            let place = places.get(venue).context("unknown venue")?;
            writers[split].serialize((diner, venue, grade, user, place))?;
        }
    }
    println!("Restaurant queries: {counts:?}");
    fs::create_dir_all(root)?;
    let [train, valid, test] =
        writers.map(|w| -> Result<String> { Ok(String::from_utf8(w.into_inner()?)?) });
    save(
        root,
        "restaurants",
        ["train", "validation", "test"],
        [train?, valid?, test?],
    )
}

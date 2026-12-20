//! Recover one hidden area of an unordered visit set. Keep UCI's test file separate.
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write, fs, path::Path};

fn bucket(key: &str, n: usize) -> usize {
    let bytes = Sha256::digest(key);
    (u64::from_be_bytes(bytes[..8].try_into().unwrap()) % n as u64) as usize
}

fn project(splits: &mut [String; 4], test: bool, id: usize, areas: &mut Vec<usize>) -> Result<()> {
    ensure!(!areas.is_empty(), "visitor without visits");
    areas.sort_unstable();
    ensure!(areas.windows(2).all(|w| w[0] != w[1]), "duplicate visit");
    // The two files reuse numbers starting at 10001. Namespacing also
    // gives distinct hide keys when the numeric visitor IDs coincide.
    let visitor = format!("{}{id}", if test { 't' } else { 'd' });
    let split = if test {
        3
    } else {
        match bucket(&format!("split:{id}"), 100) {
            0..60 => 0, // independent reference visitors, including singletons
            60..85 => 1,
            _ => 2,
        }
    };
    let hidden = if split == 0 {
        None
    } else if areas.len() == 1 {
        return Ok(());
    } else {
        let slot = bucket(&format!("hide:{visitor}"), areas.len());
        Some(areas.remove(slot))
    };
    let out = &mut splits[split];
    write!(out, "{visitor},{}", areas[0])?;
    for area in &areas[1..] {
        write!(out, " {area}")?;
    }
    if let Some(target) = hidden {
        write!(out, ",{target}")?;
    }
    out.push('\n');
    Ok(())
}

pub fn msweb(root: &Path) -> Result<()> {
    let archive = crate::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/4/anonymous+microsoft+web+data.zip",
        "MSWEB_ARCHIVE",
        "e91b27d314c2e553cd1600af0a370d41c88f855fbb4fef46eac162298d798fb8",
    )?;
    let mut zip = zip::ZipArchive::new(archive)?;
    let cases = "visitor,seen,hidden\n".to_string();
    let mut splits = ["visitor,seen\n".into(), cases.clone(), cases.clone(), cases];
    let mut catalog = BTreeMap::new();
    let mut columns = BTreeMap::new();
    for (file, users, visits) in [("data", 32_711, 98_654), ("test", 5_000, 15_191)] {
        let test = file == "test";
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .from_reader(zip.by_name(&format!("anonymous-msweb.{file}"))?);
        let mut metadata = BTreeMap::new();
        let mut areas = Vec::new();
        let (mut count, mut total) = (0, 0);
        let mut r = csv::StringRecord::new();
        while reader.read_record(&mut r)? {
            match r.get(0) {
                Some("I" | "T" | "N") if count == 0 => {}
                Some("A") if count == 0 && r.len() == 5 && &r[2] == "1" => {
                    let vroot: u16 = r[1].parse()?;
                    let item = (r[3].to_owned(), r[4].to_owned());
                    ensure!(metadata.insert(vroot, item).is_none(), "duplicate Vroot");
                }
                Some("C") if r.len() == 3 && r[1] == r[2] => {
                    if count == 0 {
                        ensure!(metadata.len() == 294, "unexpected catalog size");
                        if test {
                            ensure!(metadata == catalog, "test metadata differs");
                        } else {
                            catalog = std::mem::take(&mut metadata);
                            for (col, &vroot) in catalog.keys().enumerate() {
                                columns.insert(vroot, col);
                            }
                        }
                    } else {
                        project(&mut splits, test, 10_000 + count, &mut areas)?;
                        areas.clear();
                    }
                    count += 1;
                    ensure!(r[2].parse::<usize>()? == 10_000 + count, "visitor ID gap");
                }
                Some("V") if count > 0 && r.len() == 3 && &r[2] == "1" => {
                    let id: u16 = r[1].parse()?;
                    areas.push(*columns.get(&id).context("unknown Vroot")?);
                    total += 1;
                }
                _ => bail!("unexpected Microsoft Web record: {r:?}"),
            }
        }
        ensure!(
            (count, total) == (users, visits),
            "unexpected {file} totals"
        );
        project(&mut splits, test, 10_000 + count, &mut areas)?;
        println!("{file}: {users} visitors · {visits} area visits");
    }
    let mut csv = csv::Writer::from_writer(Vec::new());
    csv.write_record(["area", "vroot", "title", "path"])?;
    for (id, (vroot, (title, path))) in catalog.into_iter().enumerate() {
        csv.serialize((id, vroot, title, path))?;
    }
    let [reference, train, validation, test] = splits;
    let areas = String::from_utf8(csv.into_inner()?)?;
    fs::create_dir_all(root)?;
    super::save(
        root,
        "msweb",
        ["areas", "reference", "train", "validation", "test"],
        [areas, reference, train, validation, test],
    )
}

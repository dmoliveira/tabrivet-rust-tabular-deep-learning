//! Rebuild the compact calibration examples without any external data tools.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path};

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
        let file = super::install::archive(&url, &variable, table.sha256)?;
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
        rows.sort_by_key(|r| r.0);
        let mut splits: [String; 4] = std::array::from_fn(|_| format!("{}\n", table.header));
        for (key, line) in rows {
            let split = match u64::from_be_bytes(key[..8].try_into()?) % 100 {
                0..60 => 0,
                60..70 => 1,
                70..85 => 2,
                _ => 3,
            };
            splits[split].push_str(line);
            splits[split].push('\n');
        }
        let dest = root.join(table.name);
        let verify = dest.try_exists()?;
        let staging = tempfile::tempdir_in(root)?;
        for (name, data) in ["train", "validation", "calibration", "test"]
            .into_iter()
            .zip(splits)
        {
            let filename = format!("{name}.csv");
            if verify {
                ensure!(
                    fs::read(dest.join(&filename))? == data.as_bytes(),
                    "modified {}: {filename}",
                    table.name
                );
            } else {
                fs::write(staging.path().join(&filename), &data)?;
            }
            println!("{} {name}: {} rows", table.name, data.lines().count() - 1);
        }
        if !verify {
            fs::rename(staging.path(), dest)?;
        }
    }
    Ok(())
}

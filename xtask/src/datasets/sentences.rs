//! Kotzias, UCI Sentiment Labelled Sentences (331, doi:10.24432/C57604, CC BY 4.0).
//! Hash whole source bags; exclude source overlap only from the target domain.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, Read, Seek},
    path::Path,
    str,
};

const URL: &str = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip";
pub(crate) const SHA256: &str = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343";
pub(crate) const NAMES: [&str; 4] = ["train", "validation", "source_test", "target_test"];
const MEMBERS: [(&str, &str); 3] = [
    (
        "amazon",
        "sentiment labelled sentences/amazon_cells_labelled.txt",
    ),
    ("imdb", "sentiment labelled sentences/imdb_labelled.txt"),
    ("yelp", "sentiment labelled sentences/yelp_labelled.txt"),
];

pub(crate) fn archive(root: &Path) -> Result<File> {
    crate::install::archive(root, URL, "SENTENCES_ARCHIVE", SHA256)
}

pub(crate) fn prepare(root: &Path, include_test: bool) -> Result<Value> {
    let mut zip = zip::ZipArchive::new(archive(root)?)?;
    fs::create_dir_all(root)?;
    let stage = tempfile::tempdir_in(root)?;
    let summary = write_splits(&mut zip, stage.path(), include_test, 1000)?;
    publish(stage.path(), &root.join("sentences"), &summary)?;
    Ok(summary)
}

fn publish(stage: &Path, dest: &Path, summary: &Value) -> Result<()> {
    if dest.try_exists()? {
        let mut missing = Vec::new();
        for (i, name) in NAMES.iter().enumerate() {
            let Some(stats) = summary["splits"].get(*name) else {
                continue;
            };
            let csv = format!("{name}.csv");
            let existing = dest.join(&csv);
            if i >= 2 && !existing.try_exists()? {
                missing.push(csv);
                continue;
            }
            let file = File::open(&existing).with_context(|| existing.display().to_string())?;
            ensure!(
                stats["sha256"] == crate::install::sha256(file)?,
                "modified sentences: {csv}"
            );
        }
        // Verify every existing split before adding either opt-in file.
        for csv in missing {
            fs::hard_link(stage.join(&csv), dest.join(csv))?;
        }
    } else {
        fs::rename(stage, dest)?;
    }
    Ok(())
}

fn bag(text: &str) -> String {
    let lower = text.to_lowercase();
    let mut words: Vec<_> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect();
    words.sort_unstable();
    words.dedup();
    words.join(" ")
}

fn route(key: &str) -> usize {
    let digest = Sha256::digest(key.as_bytes());
    match u64::from_be_bytes(digest[..8].try_into().unwrap()) % 5 {
        0 => 1,
        1 => 2,
        _ => 0,
    }
}

#[derive(Default)]
struct Counts {
    raw: usize,
    labels: [usize; 2],
    bags: HashSet<String>,
}

impl Counts {
    fn record(&mut self, key: &str, label: usize) {
        self.labels[label] += 1;
        self.bags.insert(key.to_owned());
    }

    fn summary(&self) -> Value {
        let [negative, positive] = self.labels;
        let rows = negative + positive;
        json!({
            "raw_rows": self.raw, "blocked": self.raw - rows, "rows": rows,
            "distinct_bags": self.bags.len(), "negative": negative, "positive": positive
        })
    }
}

struct Split {
    out: csv::Writer<File>,
    total: Counts,
    domains: BTreeMap<&'static str, Counts>,
}

fn write_splits(
    zip: &mut zip::ZipArchive<impl Read + Seek>,
    dir: &Path,
    include_test: bool,
    member_rows: usize,
) -> Result<Value> {
    let mut splits = Vec::new();
    for name in NAMES.iter().take(if include_test { 4 } else { 2 }) {
        let mut out = csv::Writer::from_writer(File::create_new(dir.join(format!("{name}.csv")))?);
        out.write_record(["domain", "label", "text"])?;
        splits.push(Split {
            out,
            total: Counts::default(),
            domains: BTreeMap::new(),
        });
    }
    let mut summary = json!({"source_sha256": SHA256, "raw_rows": {}, "splits": {}});
    for &(domain, path) in MEMBERS.iter().take(if include_test { 3 } else { 2 }) {
        let input = BufReader::new(zip.by_name(path)?);
        let target = domain == "yelp";
        let mut raw = 0;
        for line in input.split(b'\n') {
            raw += 1;
            let bytes = line?;
            let tab = bytes
                .iter()
                .rposition(|&b| b == b'\t')
                .with_context(|| format!("missing tab at {domain}:{raw}"))?;
            let text = str::from_utf8(&bytes[..tab])?;
            let key = bag(text);
            let i = if target { 3 } else { route(&key) };
            // Only the first three sets are sources. Never block a target copy
            // merely because an earlier target row had the same bag.
            let blocked = target && splits.iter().take(3).any(|s| s.total.bags.contains(&key));
            // No source_test writer during validation: stop before label parsing.
            let Some(split) = splits.get_mut(i) else {
                continue;
            };
            let counts = split.domains.entry(domain).or_default();
            split.total.raw += 1;
            counts.raw += 1;
            if blocked {
                continue;
            }
            let label = &bytes[tab + 1..];
            let (index, label) = match label.strip_suffix(b"\r").unwrap_or(label) {
                b"0" => (0, "negative"),
                b"1" => (1, "positive"),
                _ => bail!("invalid label at {domain}:{raw}"),
            };
            split.out.write_record([domain, label, text])?;
            split.total.record(&key, index);
            counts.record(&key, index);
        }
        ensure!(raw == member_rows, "unexpected {domain} row count: {raw}");
        summary["raw_rows"][domain] = json!(raw);
    }
    for (name, mut split) in NAMES.into_iter().zip(splits) {
        split.out.flush()?;
        let mut stats = split.total.summary();
        let csv = File::open(dir.join(format!("{name}.csv")))?;
        stats["sha256"] = json!(crate::install::sha256(csv)?);
        stats["domains"] = json!({});
        for (domain, counts) in split.domains {
            stats["domains"][domain] = counts.summary();
        }
        summary["splits"][name] = stats;
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Write};
    use zip::{ZipArchive, ZipWriter, write::SimpleFileOptions};

    #[test]
    fn unicode_bags_and_fixed_routes() {
        assert_eq!(bag("Été_İn ９! ÉTÉ, n"), "i n été ９");
        assert_eq!(bag("..."), "");
        assert_eq!(route(""), 0);
        assert_eq!(route("a"), 1);
        assert_eq!(route("b"), 2);
    }

    fn fixture(held_label: u8, yelp: Option<&[u8]>) -> Result<ZipArchive<Cursor<Vec<u8>>>> {
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        // Different archive order; literal quotes, commas, whitespace, CRLF,
        // an internal tab, missing final newline, and an empty normalized bag.
        zip.start_file(MEMBERS[1].1, SimpleFileOptions::default())?;
        zip.write_all(b"a\t0\n!!!\t0\nB\t1")?;
        zip.start_file(MEMBERS[0].1, SimpleFileOptions::default())?;
        zip.write_all(b"  \"A,\ta\"  \t1\r\nb b\t")?;
        zip.write_all(&[held_label])?;
        zip.write_all(b"\n?\t1\n")?;
        if let Some(rows) = yelp {
            zip.start_file(MEMBERS[2].1, SimpleFileOptions::default())?;
            zip.write_all(rows)?;
        }
        Ok(ZipArchive::new(zip.finish()?)?)
    }

    #[test]
    fn validation_skips_unreadable_label_and_missing_target() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let stats = write_splits(&mut fixture(0xff, None)?, dir.path(), false, 3)?;
        assert_eq!(fs::read_dir(dir.path())?.count(), 2);
        assert_eq!(stats["splits"]["validation"]["distinct_bags"], 1);
        assert_eq!(stats["splits"]["train"]["rows"], 2);
        assert_eq!(
            fs::read_to_string(dir.path().join("validation.csv"))?,
            "domain,label,text\namazon,positive,\"  \"\"A,\ta\"\"  \"\nimdb,negative,a\n"
        );
        let other = tempfile::tempdir()?;
        let bad = write_splits(&mut fixture(0xff, Some(TARGET))?, other.path(), true, 3);
        assert!(bad.unwrap_err().to_string().contains("invalid label"));
        Ok(())
    }

    const TARGET: &[u8] = b"B!\t\xff\nfresh\t1\nFRESH fresh\t0\n";

    #[test]
    fn opt_in_blocks_all_source_splits_but_keeps_target_copies() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let stats = write_splits(&mut fixture(b'0', Some(TARGET))?, dir.path(), true, 3)?;
        let target = &stats["splits"]["target_test"];
        assert_eq!(target["raw_rows"], 3);
        assert_eq!(target["blocked"], 1);
        assert_eq!(target["distinct_bags"], 1);
        assert_eq!(target["domains"]["yelp"]["negative"], 1);
        assert_eq!(
            fs::read_to_string(dir.path().join("target_test.csv"))?,
            "domain,label,text\nyelp,positive,fresh\nyelp,negative,FRESH fresh\n"
        );
        assert_eq!(
            fs::read_to_string(dir.path().join("source_test.csv"))?,
            "domain,label,text\namazon,negative,b b\nimdb,positive,B\n"
        );
        let other = tempfile::tempdir()?;
        let mut overlaps = fixture(b'1', Some(b"...\t1\nA A\t0\nB!\t1\n"))?;
        let stats = write_splits(&mut overlaps, other.path(), true, 3)?;
        assert_eq!(stats["splits"]["target_test"]["blocked"], 3);
        Ok(())
    }

    #[test]
    fn rerun_checks_existing_files_before_adding_tests() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dest = root.path().join("sentences");
        let stage = tempfile::tempdir_in(root.path())?;
        let initial = write_splits(&mut fixture(0xff, None)?, stage.path(), false, 3)?;
        publish(stage.path(), &dest, &initial)?;
        let full = tempfile::tempdir_in(root.path())?;
        let stats = write_splits(&mut fixture(b'0', Some(TARGET))?, full.path(), true, 3)?;
        let validation = dest.join("validation.csv");
        fs::remove_file(&validation)?;
        assert!(publish(full.path(), &dest, &stats).is_err());
        fs::write(&validation, "edited")?;
        assert!(publish(full.path(), &dest, &stats).is_err());
        assert!(!dest.join("source_test.csv").exists());
        fs::copy(full.path().join("validation.csv"), &validation)?;
        let target = dest.join("target_test.csv");
        fs::write(&target, "edited")?;
        assert!(publish(full.path(), &dest, &stats).is_err());
        assert!(!dest.join("source_test.csv").exists());
        fs::remove_file(target)?;
        publish(full.path(), &dest, &stats)?;
        publish(full.path(), &dest, &stats)?;
        assert_eq!(fs::read_dir(dest)?.count(), 4);
        Ok(())
    }
}

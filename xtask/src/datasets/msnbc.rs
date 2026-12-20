//! One prediction per visitor: requests one through five predict request six.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{fmt::Write, fs, io::BufRead, io::BufReader, path::Path};

// Reuse the live projection without linking the model engine into xtask.
#[path = "../../../src/features/history.rs"]
mod history;

// This order comes from the sequence file's own codebook. The descriptive
// prose on the archive page lists the MSN categories in a different order.
const SECTIONS: &str = "frontpage news tech local opinion on-air misc weather msn-news health living business msn-sports sports summary bbs travel";

pub fn msnbc(root: &Path) -> Result<()> {
    let archive = crate::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/133/msnbc+com+anonymous+web+data.zip",
        "MSNBC_ARCHIVE",
        "c5b8295caef74a6ed592e743c1c92c488e44a1e3c0287ed6940f3778a83df708",
    )?;
    let mut zip = zip::ZipArchive::new(archive)?;
    let source = zip.by_name("msnbc990928.seq.gz")?;
    let mut reader = BufReader::new(flate2::read::GzDecoder::new(source));
    let mut line = String::new();
    for expected in [
        "% Different categories found in input file:",
        "",
        SECTIONS,
        "",
        "",
        "% Sequences:",
    ] {
        line.clear();
        ensure!(
            reader.read_line(&mut line)? > 0 && line.trim() == expected,
            "unexpected MSNBC codebook"
        );
    }
    let mut sections = String::from("class,section\n");
    for (id, name) in SECTIONS.split_ascii_whitespace().enumerate() {
        writeln!(sections, "{id},{name}")?;
    }
    let mut splits: [String; 3] = std::array::from_fn(|_| {
        "lag5,lag4,lag3,lag2,lag1,distinct,switches,streak,last_count,next\n".into()
    });
    let (mut visitors, mut clicks, mut eligible) = (0_u64, 0, 0);
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let mut first = [0; 6];
        let mut length = 0;
        for event in line.split_ascii_whitespace() {
            let event: u8 = event.parse()?;
            ensure!((1..=17).contains(&event), "unknown section");
            if let Some(slot) = first.get_mut(length) {
                *slot = event - 1;
            }
            length += 1;
        }
        if length == 0 {
            continue;
        }
        visitors += 1;
        clicks += length;
        if length < 6 {
            continue;
        }
        eligible += 1;
        // The one-based source ordinal identifies a visitor, independently of
        // section choices, outcomes and the number of requests after six.
        let key = Sha256::digest(visitors.to_be_bytes());
        let split = match u64::from_be_bytes(key[..8].try_into()?) % 100 {
            0..70 => 0,
            70..85 => 1,
            _ => 2,
        };
        let [a, b, c, d, e, next] = first;
        let h = history::History::from_events(&first[..5])?;
        writeln!(
            splits[split],
            "{a},{b},{c},{d},{e},{},{},{},{},{next}",
            h.distinct, h.switches, h.streak, h.last_count
        )?;
    }
    ensure!(
        (visitors, clicks, eligible) == (989_818, 4_698_794, 246_859),
        "unexpected MSNBC totals"
    );
    println!("{visitors} visitors · {clicks} requests · {eligible} sixth requests");
    let [train, validation, test] = splits;
    fs::create_dir_all(root)?;
    super::save(
        root,
        "msnbc",
        ["train", "validation", "test", "sections"],
        [train, validation, test, sections],
    )
}

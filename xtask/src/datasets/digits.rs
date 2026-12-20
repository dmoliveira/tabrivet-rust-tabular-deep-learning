use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, io::Read, path::Path};

pub fn digits(root: &Path) -> Result<()> {
    let file = crate::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip",
        "DIGITS_ARCHIVE",
        "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
    )?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut header = String::new();
    for row in 0..8 {
        for col in 0..8 {
            header.push_str(&format!("p{row}{col},"));
        }
    }
    header.push_str("class\n");
    let mut splits = std::array::from_fn(|_| header.clone());
    let mut seen = HashMap::new();
    for (member, count) in [("optdigits.tra", 3823), ("optdigits.tes", 1797)] {
        let mut data = String::new();
        zip.by_name(member)?.read_to_string(&mut data)?;
        ensure!(
            data.lines().count() == count,
            "unexpected {member} row count"
        );
        for line in data.lines() {
            let mut fields = line.split(',');
            let mut pixels = [0_u8; 64];
            for pixel in &mut pixels {
                *pixel = fields.next().context("missing pixel")?.parse()?;
                ensure!(*pixel <= 16, "invalid pixel in {member}");
            }
            let class: u8 = fields.next().context("missing class")?.parse()?;
            ensure!(
                class <= 9 && fields.next().is_none(),
                "invalid digit row in {member}"
            );

            // Keep UCI's held-out writers intact. Hash only the training pixels.
            let split = if member == "optdigits.tes" {
                2
            } else {
                let hash = Sha256::digest(pixels);
                usize::from(u64::from_be_bytes(hash[..8].try_into()?) % 100 >= 80)
            };
            ensure!(
                *seen.entry(pixels).or_insert(split) == split,
                "matching digit pixels across splits"
            );
            splits[split].push_str(line);
            splits[split].push('\n');
        }
    }
    ensure!(
        splits.each_ref().map(|s| s.lines().count() - 1) == [3054, 769, 1797],
        "unexpected digits split"
    );
    fs::create_dir_all(root)?;
    super::save(root, "digits", ["train", "validation", "test"], splits)
}

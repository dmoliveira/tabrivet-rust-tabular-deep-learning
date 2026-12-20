//! UCI Spambase: message-level statistics, not message text.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path};

const HEADER: &str = "word_freq_make,word_freq_address,word_freq_all,word_freq_3d,\
    word_freq_our,word_freq_over,word_freq_remove,word_freq_internet,word_freq_order,\
    word_freq_mail,word_freq_receive,word_freq_will,word_freq_people,word_freq_report,\
    word_freq_addresses,word_freq_free,word_freq_business,word_freq_email,word_freq_you,\
    word_freq_credit,word_freq_your,word_freq_font,word_freq_000,word_freq_money,\
    word_freq_hp,word_freq_hpl,word_freq_george,word_freq_650,word_freq_lab,word_freq_labs,\
    word_freq_telnet,word_freq_857,word_freq_data,word_freq_415,word_freq_85,\
    word_freq_technology,word_freq_1999,word_freq_parts,word_freq_pm,word_freq_direct,\
    word_freq_cs,word_freq_meeting,word_freq_original,word_freq_project,word_freq_re,\
    word_freq_edu,word_freq_table,word_freq_conference,char_freq_semicolon,\
    char_freq_left_paren,char_freq_left_bracket,char_freq_exclamation,char_freq_dollar,\
    char_freq_hash,capital_run_length_average,capital_run_length_longest,capital_run_length_total,spam";

pub fn spam(root: &Path) -> Result<()> {
    let file = crate::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/94/spambase.zip",
        "SPAM_ARCHIVE",
        "813ac1df8effac70463c09c9c4b11e8803eefcab54771af66150852bcdcd1636",
    )?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut data = String::new();
    zip.by_name("spambase.data")?.read_to_string(&mut data)?;
    let mut rows = Vec::with_capacity(4601);
    for line in data.lines() {
        let mut fields = line.split(',');
        let mut hash = Sha256::new();
        for i in 0..57 {
            let x: f32 = fields.next().context("missing Spambase input")?.parse()?;
            ensure!(x.is_finite() && x >= 0., "invalid Spambase input");
            if i < 54 {
                ensure!(x <= 100., "invalid Spambase percentage");
            } else {
                ensure!(
                    x >= 1. && (i == 54 || x.fract() == 0.),
                    "invalid capital run"
                );
            }
            hash.update(if x == 0. { 0_f32 } else { x }.to_le_bytes());
        }
        ensure!(
            matches!(fields.next(), Some("0" | "1")) && fields.next().is_none(),
            "expected one binary spam label"
        );
        rows.push((<[u8; 32]>::from(hash.finalize()), line));
    }
    ensure!(rows.len() == 4601, "unexpected Spambase size");
    // Stable sort preserves source order within ties, including conflicting labels.
    rows.sort_by_key(|r| r.0);
    let mut splits: [String; 3] = std::array::from_fn(|_| format!("{HEADER}\n"));
    for (key, line) in rows {
        let split = match u64::from_be_bytes(key[..8].try_into()?) % 100 {
            0..60 => 0,
            60..80 => 1,
            _ => 2,
        };
        splits[split].push_str(line);
        splits[split].push('\n');
    }
    fs::create_dir_all(root)?;
    super::save(root, "spam", ["train", "validation", "test"], splits)
}

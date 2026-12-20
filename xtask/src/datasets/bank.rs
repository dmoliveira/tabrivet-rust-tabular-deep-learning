//! Predict recorded subscription immediately before the represented call.
use anyhow::{Context, Result, bail, ensure};
use std::{
    fs,
    io::{Cursor, Read},
    path::Path,
};

const N: usize = 41_188;
const INPUT: &str = "age;job;marital;education;default;housing;loan;contact;month;day_of_week;duration;campaign;pdays;previous;poutcome;emp.var.rate;cons.price.idx;cons.conf.idx;euribor3m;nr.employed;y";
const OUTPUT: &str = "age,job,marital,education,default,housing,loan,contact,month,day_of_week,prior_calls,pdays_known,pdays_or_zero,previous,poutcome,subscribed\n";

pub fn bank(root: &Path) -> Result<()> {
    let file = crate::install::archive(
        root,
        "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        "BANK_ARCHIVE",
        "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
    )?;
    let mut outer = zip::ZipArchive::new(file)?;
    let mut inner = Vec::new();
    outer
        .by_name("bank-additional.zip")?
        .read_to_end(&mut inner)?;
    let mut zip = zip::ZipArchive::new(Cursor::new(inner))?;
    let mut csv = csv::ReaderBuilder::new()
        .delimiter(b';')
        .from_reader(zip.by_name("bank-additional/bank-additional-full.csv")?);
    ensure!(
        csv.headers()?.iter().eq(INPUT.split(';')),
        "unexpected Bank columns"
    );

    // Preserve UCI date order, including ties. Both cuts round down.
    let mut splits = std::array::from_fn(|_| OUTPUT.to_owned());
    let mut count = 0;
    for (i, record) in csv.records().enumerate() {
        let row = record?;
        ensure!(
            row.iter()
                .all(|s| !s.is_empty() && !s.contains([',', '"', '\r', '\n'])),
            "invalid Bank field at {i}"
        );
        row[0].parse::<u16>()?;
        row[13].parse::<u16>()?;
        // The scheduled attempt counts in campaign. Duration is post-call;
        // the five macro series lack point-in-time publication timestamps.
        let prior = row[11]
            .parse::<u16>()?
            .checked_sub(1)
            .context("zero campaign")?;
        let (known, days) = match row[12].parse::<u16>()? {
            999 => (0, 0),
            d => (1, d),
        };
        let label = match &row[20] {
            "yes" => 1,
            "no" => 0,
            _ => bail!("invalid Bank outcome at {i}"),
        };
        let index = usize::from(i >= N * 3 / 5) + usize::from(i >= N * 4 / 5);
        let out = &mut splits[index];
        for field in row.iter().take(10) {
            out.push_str(field);
            out.push(',');
        }
        use std::fmt::Write;
        writeln!(
            out,
            "{prior},{known},{days},{},{},{label}",
            &row[13], &row[14]
        )?;
        count += 1;
    }
    ensure!(count == N, "unexpected Bank contact count: {count}");
    fs::create_dir_all(root)?;
    super::save(root, "bank", ["train", "validation", "test"], splits)
}

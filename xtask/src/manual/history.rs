//! Check the shared quickstart command directly against the bundled events.
use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    process::Command,
};

const PREFIX: &str = "cargo run --quiet --locked --no-default-features --example history -- ";

pub(super) fn command() -> Result<&'static str> {
    super::example_command(PREFIX)
}

pub(super) fn ticket_command() -> Result<&'static str> {
    super::example_command(&format!("{PREFIX}--data examples/tickets "))
}

// Exercise the same unsorted receipts and limits as the ticket viewer.
fn tickets(bin: &Path) -> Result<()> {
    let line = ticket_command()?;
    let args = line[PREFIX.len()..].split_ascii_whitespace();
    let run = Command::new(bin).args(args.clone()).output()?;
    ensure!(
        run.status.success() && run.stdout == b"row,shopper,item,days\n0,7,0,1.0\n0,7,1,2.0\n",
        "ticket counts or order changed"
    );
    // No explicit input limit. All day numbers would also fit as item
    // IDs at width eight, so a positional parser could silently swap them.
    let all = |bytes: usize| {
        Command::new(bin)
            .args(["--data", "examples/tickets", "--products", "8"])
            .args(["--counts-before", "5", "--all-shoppers", "--max-bytes"])
            .arg(bytes.to_string())
            .output()
    };
    let bytes = 2 * 8 + 3 * 8 + 3 * size_of::<usize>();
    let exact = all(bytes)?;
    let short = all(bytes - 1)?;
    ensure!(
        exact.status.success()
            && exact.stdout == b"row,shopper,item,days\n0,7,0,1.0\n0,7,1,2.0\n1,8,0,1.0\n"
            && !short.status.success()
            && short.stdout.is_empty()
            && String::from_utf8_lossy(&short.stderr).contains("byte budget"),
        "all-shopper column mapping or combined byte limit changed"
    );
    for limit in 0..8 {
        let mut flags = args
            .clone()
            .take_while(|&arg| arg != "--max-events")
            .collect::<Vec<_>>();
        flags.extend(["--counts-before", "0", "--max-events"]);
        let out = Command::new(bin)
            .args(flags)
            .arg(limit.to_string())
            .output()?;
        ensure!(
            !out.status.success()
                && out.stdout.is_empty()
                && String::from_utf8_lossy(&out.stderr)
                    .contains(&format!("purchase row {}", limit + 1)),
            "ticket input limit {limit} did not reject the next record"
        );
    }
    println!("tickets: checked day-5 CSVs, joint byte budget and eight short input limits");
    Ok(())
}

pub(super) fn example(dir: &Path) -> Result<()> {
    let bin = crate::artifact("history", &["--no-default-features"])?;
    tickets(&bin)?;
    let args = command()?[PREFIX.len()..].split_ascii_whitespace();
    let out = Command::new(&bin).args(args.clone()).output()?;
    ensure!(
        out.status.success(),
        "history: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // No catalog is available to this export. The explicit width must
    // suffice even when some of the products were never purchased.
    let only = tempfile::tempdir_in(dir)?;
    fs::copy("examples/retail/events.csv", only.path().join("events.csv"))?;
    let export = |width: &str, extra: &[&str]| {
        Command::new(&bin)
            .args(args.clone())
            .args(["--products", width, "--data"])
            .arg(only.path())
            .args(extra)
            .output()
    };
    let counts = export("128", &[])?;
    let missing = export("127", &[])?;
    ensure!(
        counts.status.success()
            && counts.stdout == out.stdout
            && counts.stderr == out.stderr
            && !missing.status.success()
            && missing.stdout.is_empty()
            && String::from_utf8_lossy(&missing.stderr).contains("unknown item index"),
        "event-only export or catalog bounds changed"
    );
    let exact = export("128", &["--max-events", "79150"])?;
    let short = export("128", &["--max-events", "79149"])?;
    ensure!(
        exact.status.success()
            && exact.stdout == out.stdout
            && exact.stderr == out.stderr
            && !short.status.success()
            && short.stdout.is_empty()
            && String::from_utf8_lossy(&short.stderr).contains("purchase row 79150"),
        "streamed export or raw input limit changed"
    );
    let streamed = Command::new(&bin)
        .args(args.take_while(|&arg| arg != "--max-bytes"))
        .args(["--max-events", "79150"])
        .args(["--session-bytes", "1536", "--products", "128", "--data"])
        .arg(only.path())
        .output()?;
    ensure!(
        streamed.status.success() && streamed.stdout == out.stdout,
        "different history session CSV: {}",
        String::from_utf8_lossy(&streamed.stderr)
    );
    let mut products = BTreeMap::<u32, BTreeSet<u32>>::new();
    let mut first = u32::MAX;
    let mut events = csv::Reader::from_path("examples/retail/events.csv")?;
    for event in events.deserialize::<(u32, u64, u32)>() {
        let (day, shopper, item) = event?;
        if shopper == 0 && day < 304 {
            products.entry(item).or_default().insert(day);
        } else if shopper == 3976 {
            first = first.min(day);
        }
    }
    ensure!(
        products.len() == 24 && first == 364,
        "changed Retail example"
    );
    // Row numbers identify requests. Each nonempty row expands to one
    // record per product; the middle row must keep two empty CSV fields.
    let counts = |row| {
        products
            .iter()
            .map(move |(&item, days)| (row, 0u64, Some(item), Some(days.len() as f32)))
    };
    let expected = counts(0).chain([(1, 3976, None, None)]).chain(counts(2));
    let mut csv = csv::Reader::from_reader(out.stdout.as_slice());
    ensure!(
        csv.headers()?.iter().eq(["row", "shopper", "item", "days"])
            && csv
                .deserialize::<(usize, u64, Option<u32>, Option<f32>)>()
                .collect::<csv::Result<Vec<_>>>()?
                .into_iter()
                .eq(expected),
        "history: changed ID order, empty row, or purchase counts"
    );
    fs::write(dir.join("history.csv"), out.stdout)?;
    println!(
        "history.csv: collected and streamed counts match both 24-product rows and the empty middle row; checked exact and short event limits"
    );
    Ok(())
}

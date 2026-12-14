//! Fresh-process `check` timings across the in-memory / spill boundary.
use super::{digest, read_json, report::median, save, trials, valid_hash};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    env,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "native-quartiles.json";
const BLOCK: usize = 1 << 20;
const SIZES: [usize; 3] = [BLOCK, BLOCK + 1, 8 * BLOCK + 1];
const NORMAL_IQR: f64 = 1.3489795003921634;
const VALIDATION: &str = "x,y\n90001,15000001\n90002,15000002\n90003,15000003\n";

#[derive(clap::Args)]
pub struct Args {
    /// Saved cc6da14 tabrivet executable for the previous Robust control.
    #[arg(long, value_name = "PATH", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Verify and summarize the published three-way measurements.
    #[arg(long)]
    archive: bool,
}

pub(super) struct Comparison {
    pub rows: usize,
    pub spill_bytes: usize,
    pub standard: Medians,
    pub previous: Option<Medians>,
    pub current: Medians,
    pub paired_wall: Option<(f64, usize)>,
}

pub(super) struct Medians {
    pub wall_ms: f64,
    pub check_ms: f64,
    pub peak_mib: Option<f64>,
}

fn schedule(previous: bool) -> impl Iterator<Item = (usize, &'static str)> {
    trials::schedule(if previous {
        &["standard", "previous", "current"]
    } else {
        &["standard", "current"]
    })
}

fn config(mode: &str) -> String {
    format!(
        r#"version = 1
[data]
train = "train.csv"
validation = "validation.csv"
[schema]
task = "regression"
features = ["x"]
target = "y"
target_scaling = "{mode}"
"#
    )
}

fn spill(rows: usize) -> usize {
    if rows == BLOCK { 0 } else { 4 * rows }
}

// Pin the original inputs and independent answers so charts can
// verify the archive without generating or sorting ten million labels.
fn reference(i: usize) -> Result<Value> {
    let rows = SIZES[i];
    let train = [
        "0727168ba063d6c51a4315a32e25833d9ef1c38f43fcb02e0de2edb2bfcdc253",
        "f0940f144f3e4eb101922fc38ccce9deae4a58166e5157c7182ec284cd72f396",
        "ba36bb47bf8dbffb41f57de955314b16714ab069ca7c37b8ee0529da47015b8e",
    ][i];
    let column = [
        [-0.49212646484375, 2364.813191842234],
        [-0.4959092179210492, 2364.81523661983],
        [-0.4378050043815369, 2364.7274674200294],
    ][i];
    let standard = [
        [30.080078125, 319638.83243133005],
        [29.603212734973205, 319639.0530098495],
        [30.02046990150572, 319638.86000371526],
    ][i];
    let [q1, center, q3] = if rows == BLOCK {
        [-262144.25, -0.5, 262143.25]
    } else {
        [-262145., -1., 262143.]
    };
    let hash = |s: &str| crate::install::sha256(s.as_bytes());
    Ok(json!({
        "inputs": {
            "train": {"rows": rows, "sha256": train},
            "validation": {"rows": 3, "sha256": hash(VALIDATION)?}
        },
        "config_sha256": {
            "standard": hash(&config("standard"))?, "robust": hash(&config("robust"))?
        },
        "column": {"mean": column[0], "std": column[1]},
        "standard": {"mean": standard[0], "std": standard[1]},
        "robust": {"mean": center, "std": (q3-q1)/NORMAL_IQR},
        "target_quartiles": {"q1": q1, "median": center, "q3": q3, "spill_bytes": spill(rows)}
    }))
}

#[derive(Default)]
struct Moments {
    sum: i128,
    squares: i128,
}

impl Moments {
    fn add(&mut self, value: i32) {
        let v = i128::from(value);
        self.sum += v;
        self.squares += v * v;
    }

    fn scale(self, rows: usize) -> Value {
        let n = rows as i128;
        let variance = (n * self.squares - self.sum * self.sum) as f64 / (n * n) as f64;
        json!({"mean": self.sum as f64 / n as f64, "std": variance.sqrt()})
    }
}

fn generate(dir: &Path, rows: usize, expected: &Value) -> Result<()> {
    fs::create_dir(dir)?;
    let train = dir.join("train.csv");
    let mut out = BufWriter::with_capacity(BLOCK, File::create_new(&train)?);
    writeln!(out, "x,y")?;
    let mut labels = Vec::with_capacity(rows);
    let (mut xs, mut ys) = (Moments::default(), Moments::default());
    for i in 0..rows {
        let x = (i % 8191) as i32 - 4095;
        let k = ((i as u64 * 741103 + 141) % BLOCK as u64) as i32;
        let y = match k {
            0..=31 => -12_000_000,
            32..=65535 => -500_000,
            1048544.. => 13_000_000,
            983040.. => 500_000,
            _ => k - 524288,
        };
        writeln!(out, "{x},{y}")?;
        xs.add(x);
        ys.add(y);
        labels.push(y);
    }
    out.flush()?;
    drop(out);
    File::create_new(dir.join("validation.csv"))?.write_all(VALIDATION.as_bytes())?;
    for mode in ["standard", "robust"] {
        File::create_new(dir.join(format!("{mode}.toml")))?.write_all(config(mode).as_bytes())?;
    }
    labels.sort_unstable();
    let [q1, center, q3] = [0.25, 0.5, 0.75].map(|p| {
        let pos = (rows - 1) as f64 * p;
        let a = f64::from(labels[pos.floor() as usize]);
        let b = f64::from(labels[pos.ceil() as usize]);
        a + pos.fract() * (b - a)
    });
    ensure!(
        expected["inputs"]["train"]["sha256"] == digest(&train)?
            && xs.scale(rows) == expected["column"]
            && ys.scale(rows) == expected["standard"]
            && json!({"q1": q1, "median": center, "q3": q3, "spill_bytes": spill(rows)})
                == expected["target_quartiles"],
        "fixture differs from the reference"
    );
    Ok(())
}

fn moments(actual: &Value, expected: &Value) -> Result<()> {
    for key in ["mean", "std"] {
        let a = actual[key].as_f64().context("missing fitted moment")?;
        let b = expected[key].as_f64().context("missing reference moment")?;
        ensure!(
            (a - b).abs() <= 1e-8 + 1e-11 * b.abs(),
            "{key}: got {a}, expected {b}"
        );
    }
    Ok(())
}

// Keep one copy of each fitted profile, requiring identical results on
// warm-ups, repetitions and both Robust implementations.
fn verify(fitted: &Value, expected: &Value) -> Result<()> {
    let standard = &fitted["standard"];
    let robust = &fitted["robust"];
    let schema = &standard["schema"];
    ensure!(
        schema["task"] == "regression"
            && schema["features"] == json!(["x"])
            && schema["target"] == "y"
            && schema.get("target_scaling").is_none_or(|v| v == "standard")
            && standard["model"] == json!({"width": 32, "blocks": 1})
            && standard["columns"].as_array().is_some_and(|c| c.len() == 1),
        "unexpected Standard profile"
    );
    moments(&standard["columns"][0], &expected["column"]).context("x")?;
    moments(&standard["target"], &expected["standard"]).context("y")?;
    let mut want = standard.clone();
    want["schema"]["target_scaling"] = json!("robust");
    want["target"] = expected["robust"].clone();
    ensure!(robust == &want, "unexpected Robust profile or scale");
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: trials::Trial,
    check_seconds: f64,
}

fn study(dir: &Path, i: usize, current: &Path, previous: Option<&Path>) -> Result<Value> {
    let rows = SIZES[i];
    let expected = reference(i)?;
    generate(dir, rows, &expected)?;
    let mut fitted = json!({});
    let mut samples = Vec::new();
    for (round, mode) in schedule(previous.is_some()) {
        let scaling = if mode == "standard" {
            "standard"
        } else {
            "robust"
        };
        let bin = if mode == "previous" {
            previous.context("missing control")?
        } else {
            current
        };
        let path = dir.join(format!("{scaling}.toml"));
        ensure!(
            expected["config_sha256"][scaling] == digest(&path)?,
            "config changed"
        );
        let mut cmd = Command::new(bin);
        cmd.arg("check").arg(path).env("TMPDIR", dir);
        let job =
            crate::replay::timed(&cmd, None, 0).with_context(|| format!("{mode} round {round}"))?;
        let result = &job["result"];
        ensure!(
            result["inputs"] == expected["inputs"],
            "CSV hashes or row counts differ"
        );
        let quartiles = (scaling == "robust").then_some(&expected["target_quartiles"]);
        ensure!(
            result.get("target_quartiles") == quartiles,
            "{mode}: wrong quartiles or spill"
        );
        if fitted.get(scaling).is_none() {
            fitted[scaling] = result["profile"].clone();
        }
        ensure!(
            result["profile"] == fitted[scaling],
            "{mode}: profile changed"
        );
        if round != 0 {
            samples.push(Sample {
                trial: trials::Trial::new(round, mode, &job)?,
                check_seconds: result["elapsed_seconds"]
                    .as_f64()
                    .context("missing check time")?,
            });
        }
        if round == 0 && mode == "current" {
            verify(&fitted, &expected)?;
        }
    }
    Ok(json!({"rows": rows, "reference": expected, "fitted": fitted, "samples": samples}))
}

fn summarize(case: &Value, i: usize, previous: bool) -> Result<Comparison> {
    let rows = SIZES[i];
    let expected = reference(i)?;
    ensure!(
        case["rows"] == rows && case["reference"] == expected,
        "wrong inputs or reference"
    );
    verify(&case["fitted"], &expected)?;
    let samples: Vec<Sample> = serde_json::from_value(case["samples"].clone())?;
    let trials = samples.iter().map(|s| s.trial.clone()).collect::<Vec<_>>();
    trials::check(&trials, schedule(previous))?;
    ensure!(
        samples
            .iter()
            .all(|s| s.check_seconds > 0. && s.check_seconds <= s.trial.wall_seconds()),
        "invalid inspection time"
    );
    let medians = |mode: &str| -> Result<Medians> {
        let (wall_ms, peak_mib) = trials::measurements(&trials, mode).context("missing mode")?;
        let mut check = samples
            .iter()
            .filter(|s| s.trial.mode() == mode)
            .map(|s| s.check_seconds * 1_000.)
            .collect::<Vec<_>>();
        Ok(Medians {
            wall_ms,
            check_ms: median(&mut check),
            peak_mib,
        })
    };
    Ok(Comparison {
        rows,
        spill_bytes: spill(rows),
        standard: medians("standard")?,
        previous: previous.then(|| medians("previous")).transpose()?,
        current: medians("current")?,
        paired_wall: previous
            .then(|| trials::paired_ms(&trials, "previous", "current"))
            .transpose()?,
    })
}

fn binary(path: &Path) -> Result<Value> {
    let output = Command::new(path).arg("--version").output()?;
    ensure!(
        output.status.success(),
        "cannot identify {}",
        path.display()
    );
    let version = String::from_utf8(output.stdout)?;
    Ok(json!({"version": version.trim(), "sha256": digest(path)?}))
}

fn comparisons(data: &Value, archive: bool) -> Result<Vec<Comparison>> {
    let previous = !data["previous"].is_null();
    ensure!(!archive || previous, "archive requires the cc6da14 control");
    ensure!(
        data["excluded_warmups_per_mode"] == 1,
        "wrong warm-up count"
    );
    if previous {
        ensure!(
            data["previous_revision"] == "cc6da14"
                && data["previous"]["version"] == "tabrivet 0.1.0-alpha.1",
            "unexpected cc6da14 control metadata"
        );
    }
    for key in ["current", "previous"]
        .into_iter()
        .take(if previous { 2 } else { 1 })
    {
        let cli = &data[key];
        ensure!(
            cli["version"]
                .as_str()
                .is_some_and(|v| v.starts_with("tabrivet "))
                && cli["sha256"].as_str().is_some_and(valid_hash),
            "invalid {key} executable metadata"
        );
    }
    ensure!(
        data["current"]["sha256"] != data["previous"]["sha256"],
        "identical executables"
    );
    let cases = data["cases"].as_array().context("missing cases")?;
    ensure!(cases.len() == SIZES.len(), "expected three datasets");
    cases
        .iter()
        .enumerate()
        .map(|(i, case)| summarize(case, i, previous).with_context(|| format!("rows={}", SIZES[i])))
        .collect()
}

pub(super) fn archived(dir: &Path) -> Result<[Vec<Comparison>; 2]> {
    let first = dir.join(FILE);
    let repeat = dir.join("native-quartiles-repeat.json");
    ensure!(
        digest(&first)? == "67143f5d625bce047dde7b04b084eed2516b9a6e517d916f4ed2b93a1a7012e7"
            && digest(&repeat)?
                == "4bbd1f27606cdf1eaa1406cf7ad913838492b6520494c07f0990d58a01857107",
        "unexpected quartile benchmark archive"
    );
    let a = read_json(&first)?;
    let b = read_json(&repeat)?;
    ensure!(
        ["current", "previous", "os", "arch"]
            .iter()
            .all(|&k| a[k] == b[k]),
        "repeat uses different binaries or platform"
    );
    Ok([comparisons(&a, true)?, comparisons(&b, true)?])
}

pub fn run(args: Args) -> Result<()> {
    if args.archive {
        for (name, cases) in ["First", "Repeat"]
            .into_iter()
            .zip(archived(Path::new("benchmarks/results"))?)
        {
            println!("{name} session");
            print(&cases);
        }
        return Ok(());
    }
    let dir = {
        let previous = args
            .previous
            .as_deref()
            .map(Path::canonicalize)
            .transpose()?;
        let control = previous.as_deref().map(binary).transpose()?;
        let bin = crate::build("tabrivet", true)?;
        let current = binary(&bin)?;
        if let (Some(path), Some(c)) = (&previous, &control) {
            ensure!(
                c["version"] == "tabrivet 0.1.0-alpha.1"
                    && c["sha256"] == digest(path)?
                    && c["sha256"] != current["sha256"],
                "expected a separate saved cc6da14 executable"
            );
        }
        let dir = crate::output_dir("quartiles.")?.canonicalize()?;
        println!("Saving results in {}", dir.display());
        let mut cases = Vec::new();
        for (i, rows) in SIZES.into_iter().enumerate() {
            cases.push(
                study(&dir.join(rows.to_string()), i, &bin, previous.as_deref())
                    .with_context(|| format!("rows={rows}"))?,
            );
        }
        ensure!(
            binary(&bin)? == current && previous.as_deref().map(binary).transpose()? == control,
            "executable changed during study"
        );
        save(
            &dir.join(FILE),
            &json!({
                "os": env::consts::OS, "arch": env::consts::ARCH,
                "previous_revision": previous.as_ref().map(|_| "cc6da14"),
                "current": current, "previous": control, "excluded_warmups_per_mode": 1,
                "cases": cases
            }),
        )?;
        dir
    };
    print(&comparisons(&read_json(&dir.join(FILE))?, false)?);
    Ok(())
}

fn print(cases: &[Comparison]) {
    println!("Six-round medians: rows spill_bytes mode wall_ms ↓ check_ms ↓ peak_MiB ↓");
    for c in cases {
        let show = |mode: &str, m: &Medians| {
            println!(
                "{} {} {mode} {:.3} {:.3} {}",
                c.rows,
                if mode == "standard" { 0 } else { c.spill_bytes },
                m.wall_ms,
                m.check_ms,
                trials::format_mib(m.peak_mib)
            );
        };
        show("standard", &c.standard);
        if let Some(m) = &c.previous {
            show("previous", m);
        }
        show("current", &c.current);
        if let Some((delta, faster)) = c.paired_wall {
            println!("Robust paired wall change {delta:+.2} ms · faster in {faster}/6 rounds");
        }
    }
}

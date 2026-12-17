//! Show the cost of changing a first choice as well as the average score.
use super::{Group, generated, panel, scaled_panel};
use crate::compare::suffix::{self, Metrics, Study, Training, WEIGHTS};
use anyhow::{Context, Result, ensure};
use std::{fmt::Write, path::Path};

const GROUPS: [&str; 3] = ["All", "Stay", "Switch"];

fn depth(study: &Study, write: bool) -> Result<[String; 2]> {
    let mut table = String::from(
        "| Depth | Histories | Longest match | Top 1 ↑ | Top 3 ↑ | Log loss ↓ | Switch top 3 ↑ |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut loss = Group {
        title: "All visitors",
        bars: vec![],
    };
    let mut switches = Group {
        title: "Visitors who switched",
        bars: vec![],
    };
    for (d, label) in [
        "Popularity",
        "Last one",
        "Last two",
        "Last three",
        "Last four",
        "All five",
    ]
    .into_iter()
    .enumerate()
    {
        let rule = study
            .grid
            .iter()
            .find(|r| r.order == d && r.strength == 100)
            .context("missing history depth")?;
        let [all, _, other] = rule.quality.groups;
        let rate = 100. * other.hits[1] as f64 / other.rows as f64;
        loss.bars.push((label, all.log_loss));
        switches.bars.push((label, rate));
        writeln!(
            table,
            "| {d} | {} | {} | {} | {} | {:.6} | {rate:.2}% |",
            study.size.contexts[d], study.size.matched[d], all.hits[0], all.hits[1], all.log_loss
        )?;
    }
    generated("design/suffix-depth.md", &table, write)?;
    let subtitle = "Validation · strength 100 at every depth";
    Ok([
        panel("Log loss", subtitle, false, 4, &[loss])?,
        scaled_panel("Top 3 (%)", subtitle, true, 2, &[switches], 100.)?,
    ])
}

fn quality(study: &Study, write: bool) -> Result<()> {
    let mut weights = String::from(
        "| History share | Seed 42 | Seed 7 | Seed 123 | Mean log loss ↓ |\n| ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (i, w) in WEIGHTS.into_iter().enumerate() {
        write!(weights, "| {}% |", w * 100.)?;
        for fit in &study.fits {
            write!(weights, " {:.6} |", fit.sweep[i].groups[0].log_loss)?;
        }
        writeln!(weights, " {:.6} |", study.mean_loss(i))?;
    }
    generated("design/suffix-weights.md", &weights, write)?;
    let mut scores = String::from(
        "| Visitors | Method | Top 1 ↑ | Top 3 ↑ | Log loss ↓ | Brier ↓ |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut changes = String::from(
        "| Seed | Visitors | Top 1 fixed ↑ | Lost ↓ | Net | Top 3 fixed ↑ | Lost ↓ | Net |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (g, group) in GROUPS.into_iter().enumerate() {
        let mut methods = [vec![], vec![], vec![], vec![]];
        for fit in &study.fits {
            let baseline = fit.sweep[0].groups[g];
            let blend = fit.sweep[study.weight].groups[g];
            methods[0].push(baseline);
            methods[1].push(study.grid[study.rule].quality.groups[g]);
            methods[2].push(blend);
            methods[3].push(
                fit.tree_quality
                    .as_ref()
                    .context("missing reference")?
                    .groups[g],
            );
            write!(changes, "| {} | {group} |", fit.seed)?;
            for k in 0..2 {
                let fixed = blend.helped[k];
                let lost = blend.hurt[k];
                ensure!(baseline.hits[k] + fixed == blend.hits[k] + lost);
                write!(
                    changes,
                    " {fixed} | {lost} | {:+} |",
                    fixed as i64 - lost as i64
                )?;
            }
            changes.push('\n');
        }
        for (name, rows) in ["Network", "History", "Blend", "XGBoost"]
            .into_iter()
            .zip(methods)
        {
            let mean =
                |get: fn(&Metrics) -> f64| rows.iter().map(get).sum::<f64>() / rows.len() as f64;
            let accuracy = |k: usize| {
                100. * rows.iter().map(|m| m.hits[k]).sum::<usize>() as f64
                    / rows.iter().map(|m| m.rows).sum::<usize>() as f64
            };
            writeln!(
                scores,
                "| {group} | {name} | {:.3}% | {:.3}% | {:.6} | {:.6} |",
                accuracy(0),
                accuracy(1),
                mean(|m| m.log_loss),
                mean(|m| m.brier)
            )?;
        }
    }
    generated("design/suffix-quality.md", &scores, write)?;
    generated("design/suffix-changes.md", &changes, write)
}

fn changes(study: &Study) -> Result<[String; 2]> {
    let [_, stay, switch] = study.fits[0].sweep[study.weight].groups;
    let make = |values: fn(Metrics) -> [usize; 2]| {
        [(0, "First choice"), (1, "First three")].map(|(k, title)| Group {
            title,
            bars: vec![
                ("Stay", values(stay)[k] as f64),
                ("Switch", values(switch)[k] as f64),
            ],
        })
    };
    let fixed = make(|m| m.helped);
    let lost = make(|m| m.hurt);
    let scale = fixed
        .iter()
        .chain(&lost)
        .flat_map(|g| &g.bars)
        .map(|b| b.1)
        .fold(0., f64::max);
    let subtitle = "Network → blend · seed 42 · validation";
    Ok([
        scaled_panel("New hits", subtitle, true, 0, &fixed, scale)?,
        scaled_panel("Lost hits", subtitle, false, 0, &lost, scale)?,
    ])
}

fn resources(study: &Study, write: bool) -> Result<[String; 2]> {
    let mut fits = String::from(
        "| Model | Seed | Epoch or round | File bytes | Wall s ↓ | Fit peak MiB ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut add = |model: &str, seed: Option<u64>, fit: &Training| -> Result<()> {
        let show = |v: Option<u64>| v.map_or_else(|| "—".into(), |x| x.to_string());
        writeln!(
            fits,
            "| {model} | {} | {} | {} | {:.3} | {:.2} |",
            show(seed),
            show(fit.selected),
            fit.artifact_bytes,
            fit.wall_seconds,
            fit.fit_peak_bytes.context("missing fit peak")? as f64 / 1_048_576.
        )?;
        Ok(())
    };
    add("History", None, &study.history)?;
    for f in &study.fits {
        add("Network", Some(f.seed), &f.network)?;
        add(
            "XGBoost",
            Some(f.seed),
            f.tree.as_ref().context("missing tree")?,
        )?;
    }
    generated("design/suffix-fits.md", &fits, write)?;
    let mut times = String::from(
        "| Method | Load ms ↓ | Predict ms ↓ | Wall ms ↓ | Peak MiB ↓ | Δ predict ms | Δ peak MiB |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let group = || Group {
        title: "37,053 visitors",
        bars: vec![],
    };
    let (mut time, mut peak) = (group(), group());
    for s in study.summary()? {
        let mib = s.peak_mib.context("missing prediction peak")?;
        time.bars.push((s.name, s.predict_ms));
        peak.bars.push((s.name, mib));
        let change = if s.name == "Network" {
            "— | —".into()
        } else {
            format!(
                "{:+.2} | {:+.2}",
                s.paired_ms,
                s.paired_peak_mib.context("missing paired peak")?
            )
        };
        writeln!(
            times,
            "| {} | {:.2} | {:.2} | {:.2} | {mib:.2} | {change} |",
            s.name, s.load_ms, s.predict_ms, s.wall_ms
        )?;
    }
    generated("design/suffix-times.md", &times, write)?;
    let subtitle = "Seed 42 · four threads · six-run median";
    Ok([
        panel("CSV prediction (ms)", subtitle, false, 2, &[time])?,
        panel("Peak RAM (MiB)", subtitle, false, 2, &[peak])?,
    ])
}

fn writers(data: &Path, study: &Study, write: bool) -> Result<[String; 2]> {
    let mut costs = String::from(
        "| Session | Method | Writer | CSV bytes | Load ms ↓ | Predict ms ↓ | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut pairs = String::from(
        "| Session | Method | Δ predict ms | Faster exports | Δ wall ms | Faster processes | Δ peak MiB |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut time, mut ram) = (vec![], vec![]);
    let [first, repeat] = suffix::exports::archived(data, study)?;
    for (a, b) in first.into_iter().zip(repeat) {
        let group = || Group {
            title: a.name,
            bars: vec![],
        };
        let (mut elapsed, mut memory) = (group(), group());
        for (session, case, labels) in [
            ("First", a, ["General 1", "Numeric 1"]),
            ("Repeat", b, ["General 2", "Numeric 2"]),
        ] {
            let s = case.stats;
            for (writer, label, load, m) in [
                ("General", labels[0], case.load_ms[0], s.previous),
                ("Numeric", labels[1], case.load_ms[1], s.current),
            ] {
                let peak = m.peak_mib.context("missing export peak")?;
                elapsed.bars.push((label, m.operation_ms));
                memory.bars.push((label, peak));
                writeln!(
                    costs,
                    "| {session} | {} | {writer} | {} | {load:.2} | {:.2} | {:.2} | {peak:.2} |",
                    case.name, case.csv_bytes, m.operation_ms, m.wall_ms
                )?;
            }
            writeln!(
                pairs,
                "| {session} | {} | {:+.2} | {}/6 | {:+.2} | {}/6 | {:+.2} |",
                case.name,
                s.paired_ms,
                s.faster,
                s.paired_wall_ms,
                s.wall_faster,
                s.paired_peak_mib.context("missing paired export peak")?
            )?;
        }
        time.push(elapsed);
        ram.push(memory);
    }
    generated("design/export-costs.md", &costs, write)?;
    generated("design/export-pairs.md", &pairs, write)?;
    let subtitle = "37,053 visitors · sessions 1 and 2 · median of 6";
    Ok([
        panel("CSV prediction (ms)", subtitle, false, 2, &time)?,
        panel("Peak RAM (MiB)", subtitle, false, 2, &ram)?,
    ])
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut samples = suffix::shortlists::Samples::default();
    let (study, viewer) = suffix::verify_with(data, true, Some(&mut samples))?;
    let rule = &study.grid[study.rule];
    ensure!((rule.order, rule.strength) == (5, 100) && WEIGHTS[study.weight] == 0.25);
    generated("design/suffix.json", &(viewer.to_string() + "\n"), write)?;
    quality(&study, write)?;
    let [loss, switches] = depth(&study, write)?;
    let [fixed, lost] = changes(&study)?;
    let [time, peak] = resources(&study, write)?;
    let [exports, ram] = writers(data, &study, write)?;
    let mut figures = vec![
        ("suffix-loss", loss),
        ("suffix-switches", switches),
        ("suffix-fixed", fixed),
        ("suffix-lost", lost),
        ("suffix-time", time),
        ("suffix-ram", peak),
        ("exports-time", exports),
        ("exports-ram", ram),
    ];
    figures.extend(super::class_session::figures(
        data,
        samples.finish(&study)?,
        write,
    )?);
    Ok(figures)
}

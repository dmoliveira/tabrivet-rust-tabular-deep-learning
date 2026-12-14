//! Compare only searches returning the exact August hybrid lists. Rebuild
//! the logical index size from the separate text and shared-buyer studies.
use super::{
    Group,
    candidates::{count, matrix},
    panel,
};
use crate::candidates::Study;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Evidence {
    revision: String,
    studies: [Study; 2],
}

pub(super) fn figures(
    data: &Path,
    hybrid: &[Study; 2],
    text: [&Study; 2],
    graphs: &Value,
) -> Result<Vec<(&'static str, String)>> {
    let run: Evidence = serde_json::from_reader(File::open(data.join("native-index.json"))?)?;
    ensure!(
        run.revision == "e69a303"
            && run.studies.iter().all(|s| s.worker_sha256
                == "a686e324ed8898f784c31929d9c262bf1944e6d1629e17021e25c45fb36bd589"),
        "unexpected hybrid index worker"
    );
    let mut charts: [Vec<Group>; 6] = Default::default();
    for (i, study) in run.studies.iter().enumerate() {
        ensure!(
            study.catalog_sha256 == hybrid[i].catalog_sha256
                && study.events_sha256 == hybrid[i].events_sha256
                && study.results.len() == 1,
            "changed index inputs"
        );
        let comparison = &study.results[0];
        let r = &comparison.report;
        let baseline = &hybrid[i].results[2].report;
        let pool = &baseline["outcomes"]["hybrid"];
        ensure!(
            [
                "start",
                "end",
                "links",
                "pool",
                "constant",
                "window_sha256",
                "history",
                "labels"
            ]
            .iter()
            .all(|&k| r[k] == baseline[k])
                && r["quality"] == pool["quality"]
                && r["candidates_sha256"] == pool["candidates_sha256"]
                && r["candidates"]["nonzero"] == pool["quality"]["ranking"]["rows"],
            "index search differs from August hybrid"
        );
        let items = &text[i].results[0].report["items"];
        let graph = &graphs["studies"][i]["results"][0]["report"]["graph"];
        matrix(
            &r["candidates"],
            count(&r["history"]["rows"])?,
            count(&items["rows"])?,
        )?;
        // The transpose keeps every entry but has one row per term.
        let inverted = 8 * (count(&items["columns"])? + 1 + count(&items["nonzero"])?);
        ensure!(
            r["index_bytes"]
                == count(&items["sparse_bytes"])? + inverted + count(&graph["sparse_bytes"])?,
            "wrong index byte count"
        );
        let mut groups: [Group; 6] = std::array::from_fn(|_| Group {
            title: ["128 products", "2,877 products"][i],
            bars: Vec::new(),
        });
        for m in comparison.published_medians()? {
            let phase = m.index.context("missing index timings")?;
            let name = match m.method {
                "matrices" => "Matrices",
                "serial" => "1 thread",
                "parallel" => "4 threads",
                _ => anyhow::bail!("unknown index method"),
            };
            let values = [
                phase.build_seconds * 1000.,
                phase.first_seconds * 1000.,
                m.step_seconds * 1000.,
                phase.reused_seconds * 1000.,
                m.wall_seconds * 1000.,
                m.peak_bytes.context("missing index peak RAM")? as f64 / 1_048_576.,
            ];
            for (group, value) in groups.iter_mut().zip(values) {
                group.bars.push((name, value));
            }
        }
        for (chart, group) in charts.iter_mut().zip(groups) {
            chart.push(group);
        }
    }
    [
        (
            "index-build",
            "Build index",
            "Graph and transpose · ms · median of 9",
        ),
        (
            "index-first",
            "First search",
            "All shoppers · ms · median of 9",
        ),
        (
            "index-start",
            "Build + first",
            "Index and one batch · ms · median of 9 sums",
        ),
        (
            "index-reuse",
            "Repeat search",
            "All shoppers · ms · median of 9 runs",
        ),
        (
            "index-wall",
            "Wall time",
            "Four searches and setup · ms · median of 9",
        ),
        ("index-ram", "Peak RAM", "Whole process · MiB · median of 9"),
    ]
    .into_iter()
    .zip(charts)
    .map(|((name, title, units), groups)| Ok((name, panel(title, units, false, 2, &groups)?)))
    .collect()
}

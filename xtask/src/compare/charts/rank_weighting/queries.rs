//! Resolve within-query indices back to the bundled catalogs. Check grades
//! in original candidate order before including any names in the manual.
use super::{Summary, generated};
use crate::compare::paired::ranking::Dataset;
use anyhow::{Result, ensure};
use serde_json::json;
use std::collections::BTreeMap;

struct Items {
    title: String,
    names: Vec<String>,
    grades: Vec<u8>,
}

fn catalog(path: &str, column: usize) -> Result<Vec<String>> {
    let mut names = vec![];
    for row in csv::Reader::from_path(path)?.records() {
        let row = row?;
        ensure!(row[0].parse::<usize>()? == names.len());
        let name = row[column].split_whitespace().collect::<Vec<_>>().join(" ");
        names.push(format!("{} · {name}", &row[0]));
    }
    Ok(names)
}

fn shoppers(n: usize) -> Result<Vec<Items>> {
    let names = catalog("examples/retail/catalog.csv", 1)?;
    let mut buyers = BTreeMap::new();
    for row in csv::Reader::from_path("examples/retail/events.csv")?.deserialize() {
        let (day, shopper, item): (u32, u64, usize) = row?;
        if day < 243 {
            buyers
                .entry(shopper)
                .or_insert_with(|| vec![0; names.len()]);
        } else if day < 304
            && let Some(grades) = buyers.get_mut(&shopper)
        {
            grades[item] = 1;
        }
    }
    Ok(buyers
        .into_iter()
        .take(n)
        .map(|(id, grades)| Items {
            title: format!("Shopper {id}"),
            names: names.clone(),
            grades,
        })
        .collect())
}

fn visitors(n: usize) -> Result<Vec<Items>> {
    let areas = catalog("examples/msweb/areas.csv", 2)?;
    let mut visitors = vec![];
    for row in csv::Reader::from_path("examples/msweb/validation.csv")?
        .deserialize()
        .take(n)
    {
        let (id, seen, hidden): (String, String, usize) = row?;
        let seen = seen
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let (names, grades) = areas
            .iter()
            .enumerate()
            .filter(|(i, _)| !seen.contains(i))
            .map(|(i, name)| (name.clone(), u8::from(i == hidden)))
            .unzip();
        visitors.push(Items {
            title: format!("Visitor {id}"),
            names,
            grades,
        });
    }
    Ok(visitors)
}

fn diners() -> Result<Vec<Items>> {
    let mut diners = BTreeMap::new();
    for row in csv::Reader::from_path("examples/restaurants/validation.csv")?.records() {
        let row = row?;
        let items = diners.entry(row[0].to_owned()).or_insert_with(|| Items {
            title: format!("Diner {}", &row[0]),
            names: vec![],
            grades: vec![],
        });
        items.names.push(format!("Venue {}", &row[1]));
        items.grades.push(row[2].parse()?);
    }
    Ok(diners.into_values().collect())
}

pub(super) fn generate(studies: &[Summary], write: bool) -> Result<()> {
    let mut examples = vec![];
    for study in studies {
        let dataset = study.experiment.dataset;
        let n = study.queries.len();
        let groups = match dataset {
            Dataset::Retail => shoppers(n)?,
            Dataset::Msweb => visitors(n)?,
            Dataset::Restaurants => diners()?,
        };
        ensure!(groups.len() == n && n == 28);
        for (group, query) in groups.iter().zip(&study.queries) {
            ensure!(group.grades == query.grades && query.rankings.len() == 3);
            let mut items = BTreeMap::new();
            for &index in query
                .rankings
                .iter()
                .flat_map(|r| r.blocks.iter().flatten())
            {
                let i = usize::from(index);
                items.insert(index, (&group.names[i], query.grades[i]));
            }
            examples.push(json!({
                "dataset": dataset.title(), "title": group.title, "items": items,
                "total": query.grades.len(), "positive": query.grades.iter().filter(|&&g|g>0).count(),
                "rankings": query.rankings,
            }));
        }
    }
    let text = serde_json::to_string(&examples)?;
    ensure!(!text.contains("--") && !text.contains('<'));
    generated(
        "design/rank-weighting-lists.json",
        &format!("{text}\n"),
        write,
    )
}

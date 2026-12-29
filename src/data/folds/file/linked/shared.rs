//! Opt-in linked folds for columns that share an entity namespace.
use super::*;
use std::collections::BTreeSet;

/// Aggregate exposure for one shared key space, without individual IDs.
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct SharedLinkAudit {
    /// Column names in this key space, in the supplied order.
    pub columns: Vec<String>,
    /// Distinct nonempty IDs across all columns in the space.
    pub distinct: usize,
    /// IDs appearing in more than one fold.
    pub divided: usize,
    /// Physical rows containing at least one divided ID, counted once.
    pub affected_rows: u64,
    /// Empty secondary cells skipped under [`MissingLink::Ignore`].
    pub missing_cells: u64,
}

struct Layout<'a> {
    columns: Vec<&'a str>,
    namespaces: Vec<usize>,
    primary_space: Option<usize>,
}

fn layout<'a>(primary: &str, spaces: &[&[&'a str]]) -> Result<Layout<'a>> {
    ensure!(!spaces.is_empty(), "supply at least one key space");
    let mut names = BTreeSet::new();
    let mut columns = Vec::new();
    let mut namespaces = Vec::new();
    let mut primary_space = None;
    for (space, entries) in spaces.iter().enumerate() {
        ensure!(!entries.is_empty(), "key spaces must not be empty");
        for &name in *entries {
            ensure!(
                !name.is_empty() && names.insert(name),
                "expected distinct column names"
            );
            if name == primary {
                primary_space = Some(space);
            } else {
                columns.push(name);
                namespaces.push(space);
            }
        }
    }
    Ok(Layout {
        columns,
        namespaces,
        primary_space,
    })
}

fn space_indices(
    layout: &Layout<'_>,
    indices: &[usize],
    primary: usize,
    count: usize,
) -> Vec<Vec<usize>> {
    let mut groups = vec![Vec::new(); count];
    if let Some(space) = layout.primary_space {
        groups[space].push(primary);
    }
    for (&index, &space) in indices.iter().zip(&layout.namespaces) {
        groups[space].push(index);
    }
    groups
}

struct SharedExposure {
    first: usize,
    divided: bool,
}

impl CsvFolds {
    /// Audit IDs across explicitly shared column namespaces.
    ///
    /// Each inner slice is one key space. Include the plan's primary column
    /// to compare it with other roles. Column names must be distinct across
    /// spaces. Empty secondary cells follow `missing`; the primary is always
    /// required. A row containing multiple divided IDs in one space is
    /// counted once. Both scans check the planned source fingerprint.
    pub fn audit_shared_links(
        &self,
        spaces: &[&[&str]],
        missing: MissingLink,
    ) -> Result<Vec<SharedLinkAudit>> {
        let layout = layout(&self.group, spaces)?;
        let (rows, indices) = Rows::columns(&self.path, &self.group, &layout.columns)?;
        let primary = rows.column;
        let groups = space_indices(&layout, &indices, primary, spaces.len());
        let mut counts: Vec<BTreeMap<String, SharedExposure>> =
            (0..spaces.len()).map(|_| BTreeMap::new()).collect();
        let mut missing_cells = vec![0u64; spaces.len()];
        let mut budget = Budget::default();
        self.visit(
            rows,
            || Ok(()),
            |row, fold, fields| {
                for (space, columns) in groups.iter().enumerate() {
                    for &column in columns {
                        let raw = fields.raw_field(column);
                        let value = if column == primary {
                            Some(raw)
                        } else {
                            secondary(raw, row, missing)?
                        };
                        let Some(id) = value else {
                            missing_cells[space] = missing_cells[space]
                                .checked_add(1)
                                .context("missing linked cell count overflow")?;
                            continue;
                        };
                        if let Some(exposure) = counts[space].get_mut(id) {
                            exposure.divided |= exposure.first != fold;
                        } else {
                            budget.insert(id)?;
                            counts[space].insert(
                                id.to_owned(),
                                SharedExposure {
                                    first: fold,
                                    divided: false,
                                },
                            );
                        }
                    }
                }
                Ok(())
            },
        )?;

        let (rows, indices) = Rows::columns(&self.path, &self.group, &layout.columns)?;
        let primary = rows.column;
        let groups = space_indices(&layout, &indices, primary, spaces.len());
        let mut affected = vec![0u64; spaces.len()];
        self.visit(
            rows,
            || Ok(()),
            |row, _, fields| {
                for (space, columns) in groups.iter().enumerate() {
                    let mut divided = false;
                    for &column in columns {
                        let raw = fields.raw_field(column);
                        let value = if column == primary {
                            Some(raw)
                        } else {
                            secondary(raw, row, missing)?
                        };
                        if let Some(id) = value {
                            divided |= counts[space].get(id).is_some_and(|e| e.divided);
                        }
                    }
                    if divided {
                        affected[space] = affected[space]
                            .checked_add(1)
                            .context("affected linked row count overflow")?;
                    }
                }
                Ok(())
            },
        )?;

        Ok(spaces
            .iter()
            .enumerate()
            .map(|(space, columns)| SharedLinkAudit {
                columns: columns.iter().map(|name| (*name).to_owned()).collect(),
                distinct: counts[space].len(),
                divided: counts[space].values().filter(|e| e.divided).count(),
                affected_rows: affected[space],
                missing_cells: missing_cells[space],
            })
            .collect())
    }

    /// Keep rows linked by IDs in the same explicitly shared key space.
    ///
    /// Each inner slice names columns that share a namespace. Different
    /// slices remain independent, even when their IDs have the same text.
    /// Include `primary` in a slice to share it with other roles; if omitted,
    /// it remains independent. A column can appear at most once. The
    /// combined index has the same distinct-key and byte limits as
    /// [`CsvFolds::from_linked_csv`], counting each ID once per key space.
    ///
    /// ```no_run
    /// use std::path::Path;
    /// use tabrivet::data::{CsvFolds, MissingLink};
    /// let plan = CsvFolds::from_linked_csv_with_spaces(
    ///     Path::new("routes.csv"), "src", &[&["src", "dst"]],
    ///     MissingLink::Reject, 3, 17,
    /// )?;
    /// let audit = plan.plan.audit_shared_links(&[&["src", "dst"]], MissingLink::Reject)?;
    /// assert_eq!(audit[0].divided, 0);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn from_linked_csv_with_spaces(
        path: &Path,
        primary: &str,
        spaces: &[&[&str]],
        missing: MissingLink,
        folds: usize,
        seed: u64,
    ) -> Result<LinkedPlan> {
        ensure!((2..=1024).contains(&folds), "expected 2 to 1024 folds");
        let layout = layout(primary, spaces)?;
        ensure!(!layout.columns.is_empty(), "supply a secondary ID column");
        let path = path.canonicalize()?;
        let (mut rows, indices) = Rows::columns(&path, primary, &layout.columns)?;
        let mut ids = BTreeMap::<String, Group>::new();
        let mut other: Vec<BTreeMap<String, usize>> =
            (0..spaces.len()).map(|_| BTreeMap::new()).collect();
        let mut components = Components::default();
        let mut budget = Budget::default();
        let mut id_bytes = 0;
        let mut row = 0;
        while let Some((id, fields)) = rows.next()? {
            row += 1;
            let node = if let Some(group) = ids.get_mut(id) {
                group.rows += 1;
                group.fold
            } else {
                let previous = layout
                    .primary_space
                    .and_then(|space| other[space].remove_entry(id));
                let node = components.add();
                let name = if let Some((name, first)) = previous {
                    components.join(first, node);
                    name
                } else {
                    budget.insert(id)?;
                    id.to_owned()
                };
                id_bytes += id.len();
                ids.insert(
                    name,
                    Group {
                        rows: 1,
                        fold: node,
                    },
                );
                node
            };
            for (&column, &space) in indices.iter().zip(&layout.namespaces) {
                let Some(key) = secondary(fields.raw_field(column), row, missing)? else {
                    continue;
                };
                if layout.primary_space == Some(space)
                    && let Some(group) = ids.get(key)
                {
                    components.join(group.fold, node);
                } else if let Some(&first) = other[space].get(key) {
                    components.join(first, node);
                } else {
                    budget.insert(key)?;
                    other[space].insert(key.to_owned(), node);
                }
            }
        }
        drop(other);
        let input = Dataset {
            rows: rows.count,
            groups: Some(ids.len() as u64),
            sha256: rows.decoder.into_sha256()?,
        };
        let mut ranks = vec![usize::MAX; ids.len()];
        let mut totals = Vec::<u64>::new();
        for group in ids.values_mut() {
            let root = components.root(group.fold);
            if ranks[root] == usize::MAX {
                ranks[root] = totals.len();
                totals.push(0);
            }
            group.fold = ranks[root];
            totals[group.fold] += group.rows;
        }
        let components = totals.len();
        let largest_component = totals.iter().copied().max().unwrap_or(0);
        ensure!(
            components >= folds,
            "only {components} connected components for {folds} folds; largest component: {largest_component} rows"
        );
        let split = GroupFolds::from_counts(totals.into_iter().enumerate(), folds, seed)?;
        let mut sizes = vec![FoldSize::default(); folds];
        let mut largest = 0;
        for group in ids.values_mut() {
            group.fold = split.groups[&group.fold].fold;
            largest = largest.max(group.rows);
            sizes[group.fold].rows += group.rows;
            sizes[group.fold].groups += 1;
        }
        let plan = GroupFolds {
            groups: ids,
            sizes,
            largest,
        };
        Ok(LinkedPlan {
            plan: Self {
                path,
                input,
                group: primary.into(),
                id_bytes,
                seed,
                plan,
                config: None,
            },
            components,
            largest_component,
            distinct_keys: budget.keys,
            key_bytes: budget.bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_accepts_exact_limits_and_rejects_the_next_key_or_byte() -> Result<()> {
        let mut keys = Budget {
            keys: super::super::super::MAX_GROUPS - 1,
            bytes: 0,
        };
        keys.insert("x")?;
        assert!(keys.insert("y").is_err());

        let mut bytes = Budget {
            keys: 0,
            bytes: super::super::super::MAX_ID_BYTES - 1,
        };
        bytes.insert("x")?;
        assert!(bytes.insert("y").is_err());
        Ok(())
    }
}

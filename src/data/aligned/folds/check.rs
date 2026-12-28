//! Replay the held-out routing into SHA-256 sinks. This also catches
//! incorrect assignments when two interleaved folds have equal sizes.
use super::{AlignedCsv, FoldExport, Metrics};
use crate::{
    data::{csv::Fields, folds::write_row},
    storage::DigestStream,
};
use anyhow::{Context, Result, ensure};
use csv::Writer;
use std::io::{Sink, sink};

type Hash = DigestStream<Sink>;

struct Route {
    remaining: u64,
    csv: Writer<Hash>,
}

pub(in crate::data::aligned) struct Check<'a> {
    run: &'a FoldExport,
    routes: Vec<Route>,
}

impl<'a> Check<'a> {
    pub(super) fn new(run: &'a FoldExport, csv: &AlignedCsv<'_>) -> Result<(Self, Vec<String>)> {
        let scores = csv.extra.as_ref().context("missing fold export")?;
        let width = scores.columns.len();
        let ranking = matches!(run.pooled(), Metrics::Ranking { .. });
        let classes = if matches!(run.pooled(), Metrics::Classification { .. }) {
            ensure!((5..=259).contains(&width), "expected 2–256 probabilities");
            width - 3
        } else {
            ensure!(width == 3, "expected three fold export columns");
            0
        };
        let names: Vec<_> = (0..classes).map(|i| format!("probability_{i}")).collect();
        let header = scores.reader.replay(width)?;
        ensure!(
            header.raw_field(0) == "source_row"
                && header.raw_field(1) == "fold"
                && header.raw_field(2) == if ranking { "score" } else { "prediction" }
                && names
                    .iter()
                    .enumerate()
                    .all(|(i, name)| header.raw_field(3 + i) == name),
            "unexpected out-of-fold.csv header"
        );
        if let Some(group) = &run.report.group {
            csv.label(group)?;
        }
        // Each split has the same normalized header, even when a source
        // record spans several lines. Hash it just once and clone that state.
        let mut start = Writer::from_writer(Hash::new(sink()));
        write_row(
            &mut start,
            csv.labels.reader.replay(csv.labels.columns.len())?,
        )?;
        let start = start
            .into_inner()
            .map_err(csv::IntoInnerError::into_error)?;
        let routes = run
            .report
            .folds
            .iter()
            .map(|f| Route {
                remaining: f.outer.rows,
                csv: csv::WriterBuilder::new()
                    .buffer_capacity(1024)
                    .from_writer(start.clone()),
            })
            .collect();
        Ok((Self { run, routes }, names))
    }

    pub(in crate::data::aligned) fn skip(&self) -> u64 {
        self.run.first_source_row() - 1
    }

    pub(in crate::data::aligned) fn push(
        &mut self,
        row: u64,
        fields: Fields<'_>,
        predictions: Fields<'_>,
    ) -> Result<()> {
        let mut digits = itoa::Buffer::new();
        ensure!(
            predictions.raw_field(0) == digits.format(row),
            "data row {row}: mismatched source_row"
        );
        let id = predictions.raw_field(1);
        let fold = id
            .parse::<usize>()
            .with_context(|| format!("data row {row}: invalid fold"))?;
        ensure!(
            id == digits.format(fold),
            "data row {row}: unexpected fold {id}"
        );
        self.route(row, fields, fold)
    }

    // Both readers route the original records in source order, even when
    // a repeated comparison first reorders a checksummed forecast file.
    pub(super) fn route(&mut self, row: u64, fields: Fields<'_>, fold: usize) -> Result<()> {
        let route = self
            .routes
            .get_mut(fold)
            .with_context(|| format!("data row {row}: unknown fold {fold}"))?;
        ensure!(
            route.remaining > 0
                && self.run.report.folds[fold]
                    .window
                    .as_ref()
                    .is_none_or(|w| w.test.contains(&(row - 1))),
            "data row {row}: unexpected fold {fold}"
        );
        route.remaining -= 1;
        write_row(&mut route.csv, fields)
    }

    pub(in crate::data::aligned) fn finish(
        self,
        rows: u64,
        input: &str,
        bytes: u64,
        scores: &str,
    ) -> Result<()> {
        let source = self.run.source();
        let export = self.run.predictions();
        ensure!(
            source.rows == rows && source.sha256 == input,
            "source CSV differs from fold report"
        );
        ensure!(
            export.bytes == bytes && export.sha256 == scores,
            "out-of-fold.csv differs from fold report"
        );
        for (route, expected) in self.routes.into_iter().zip(&self.run.report.folds) {
            let digest = route
                .csv
                .into_inner()
                .map_err(csv::IntoInnerError::into_error)?;
            ensure!(
                route.remaining == 0 && digest.finish().1 == expected.outer.sha256,
                "held-out rows differ from fold {}",
                expected.fold
            );
        }
        Ok(())
    }
}

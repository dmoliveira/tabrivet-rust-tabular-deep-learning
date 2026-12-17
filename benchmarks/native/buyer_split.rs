//! A reference shopper contributes to the graph. A query shopper receives
//! recommendations. All shares the matrix; Incoming splits on the shopper ID.
use super::{
    checksum,
    design::{Cohort, HORIZON},
    purchase_trace::BUDGET,
};
use anyhow::Result;
use serde_json::{Value, json};
use std::borrow::Cow;
use tabrivet::{
    baskets::{PurchaseLog, Snapshot},
    matrix::CsrMatrix,
};

pub struct Buyers<'a> {
    cohort: Cohort,
    pub reference: Cow<'a, CsrMatrix>,
    pub history: Cow<'a, CsrMatrix>,
    /// Query row -> full snapshot row, including shoppers with no future orders.
    pub rows: Vec<usize>,
}

impl<'a> Buyers<'a> {
    pub fn new(past: &'a Snapshot<'_>, cohort: Cohort) -> Result<Self> {
        let h = past.history();
        let rows = 0..past.shoppers().len();
        if cohort == Cohort::All {
            return Ok(Self {
                cohort,
                reference: Cow::Borrowed(h),
                history: Cow::Borrowed(h),
                rows: rows.collect(),
            });
        }
        let (base, rows): (Vec<_>, Vec<_>) = rows.partition(|&i| past.shoppers()[i] % 2 == 0);
        Ok(Self {
            cohort,
            reference: Cow::Owned(h.select_rows(&base, BUDGET)?),
            history: Cow::Owned(h.select_rows(&rows, BUDGET)?),
            rows,
        })
    }

    pub fn select(&self, matrix: CsrMatrix) -> Result<CsrMatrix> {
        match self.cohort {
            Cohort::All => Ok(matrix),
            Cohort::Incoming => matrix.select_rows(&self.rows, BUDGET),
        }
    }

    pub fn identity(&self, text: &CsrMatrix) -> Result<Value> {
        Ok(json!({
            "text_sha256":checksum::digest(text,None)?,
            "reference_sha256":checksum::digest(&self.reference,None)?,
            "history_sha256":checksum::digest(&self.history,None)?,
        }))
    }

    /// Bind both the complete window and the scored subset, including buyer IDs.
    pub fn labels(
        &self,
        log: &PurchaseLog,
        past: &Snapshot<'_>,
        day: u32,
        w: &mut Value,
    ) -> Result<CsrMatrix> {
        let labels = log.labels_until(past, day + HORIZON)?;
        w["window_sha256"] = json!(checksum::digest(
            past.history(),
            Some((past.shoppers(), &labels))
        )?);
        let labels = self.select(labels)?;
        let ids = self
            .rows
            .iter()
            .map(|&i| past.shoppers()[i])
            .collect::<Vec<_>>();
        w["queries_sha256"] = json!(checksum::digest(&self.history, Some((&ids, &labels)))?);
        w["days"] = json!([day, day + HORIZON]);
        w["cohort"] = json!(self.cohort.name());
        w["reference"] = json!(self.reference.summary());
        w["history"] = json!(self.history.summary());
        w["labels"] = json!(labels.summary());
        Ok(labels)
    }
}

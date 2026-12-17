//! One shopper ID → purchase counts → query → ranked products. The verifier
//! observes the same requests as the clocks, without retaining any lists.
#[path = "../csr_cosine/catalog.rs"]
mod catalog;
#[path = "../../../examples/retail/online.rs"]
mod online;
#[path = "../retail_rank.rs"]
mod rank;
#[path = "../selected_history/rows.rs"]
mod rows;

use anyhow::{Context, Result, ensure};
use catalog::{
    active,
    design::{BUDGET, CUTOFF, Case, K, PRECISIONS},
};
use clap::ValueEnum;
use online::Products;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{hint::black_box, path::Path};
use tabrivet::{
    IndexPrecision,
    baskets::{HistorySession, PurchaseLog},
    matrix::ProductSession,
    ranking::SparseCosineSession,
};

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Owned,
    Borrowed,
}

pub struct Inputs {
    pub case: &'static Case,
    pub shoppers: Vec<u64>,
    products: Products,
    log: PurchaseLog,
    active: Vec<usize>,
    history: Value,
}

impl Inputs {
    pub fn load(data: &Path, precision: IndexPrecision) -> Result<Self> {
        let catalog::Data {
            case,
            active,
            products,
            events,
        } = catalog::load(data)?;
        let anchors: Value =
            serde_json::from_str(include_str!("../../selected-history-anchors.json"))?;
        let catalog = anchors["catalogs"]
            .as_array()
            .context("missing catalogs")?
            .iter()
            .find(|a| a["products"] == case.items)
            .context("missing history reference")?;
        let history = catalog["cases"][5].clone();
        let shoppers = rows::Query::All.ids(&events, CUTOFF);
        ensure!(
            history["cutoff"] == CUTOFF
                && history["query"] == "all"
                && history["rows"] == shoppers.len()
                && shoppers.len() == case.shoppers
                && events.len() == if case.items == 128 { 61_152 } else { 227_050 }
                && rows::BUDGET == BUDGET,
            "unexpected request population"
        );
        let log = PurchaseLog::from_sparse(products.clone(), events)?;
        let products = Products::new(products, precision)?;
        Ok(Self {
            case,
            shoppers,
            products,
            log,
            active,
            history,
        })
    }

    pub fn session(&self, mode: Mode) -> Result<Session<'_>> {
        let workspace = match mode {
            Mode::Owned => None,
            Mode::Borrowed => Some((
                self.log.history_session(self.case.items * 12)?,
                self.products
                    .vectors()
                    .product_session(self.case.width * 8)?,
            )),
        };
        let index = &self.products.index;
        Ok(Session {
            inputs: self,
            mode,
            workspace,
            ids: Vec::with_capacity(self.active.len()),
            search: index.session(K, index.session_bytes(K)?)?,
        })
    }
}

pub struct Session<'a> {
    inputs: &'a Inputs,
    mode: Mode,
    workspace: Option<(HistorySession<'a>, ProductSession<'a>)>,
    ids: Vec<usize>,
    search: SparseCosineSession<'a>,
}

#[derive(Default)]
struct Trace {
    history: Sha256,
    profiles: Sha256,
    eligible: Sha256,
    answers: Sha256,
    bytes: Vec<u8>,
    history_cells: usize,
    profile_cells: usize,
    eligible_pairs: usize,
}

impl Session<'_> {
    fn sizes(&self) -> [usize; 4] {
        let (history, profile) = self
            .workspace
            .as_ref()
            .map_or((0, 0), |(h, p)| (h.buffer_bytes(), p.buffer_bytes()));
        [
            history,
            profile,
            self.ids.capacity() * size_of::<usize>(),
            self.search.buffer_bytes(),
        ]
    }

    pub fn buffer_bytes(&self) -> usize {
        self.sizes().into_iter().sum()
    }

    pub fn call(&mut self, shopper: u64) -> Result<usize> {
        self.request(shopper, None)
    }

    fn request(&mut self, shopper: u64, trace: Option<&mut Trace>) -> Result<usize> {
        let (counts, profile);
        let (history, query) = if let Some((reader, product)) = &mut self.workspace {
            let history = reader.row(CUTOFF, shopper);
            (history, product.normalized_row(history)?)
        } else {
            counts = self.inputs.log.history_for(CUTOFF, &[shopper], BUDGET)?;
            profile = {
                let mut p = counts.mul_sparse(self.inputs.products.vectors(), BUDGET)?;
                p.normalize_rows();
                p
            };
            (counts.row(0)?, profile.row(0)?)
        };
        active::unseen(&self.inputs.active, history, &mut self.ids);
        let hits = self.search.search_within(query, &self.ids)?;
        ensure!(hits.len() == K.min(self.ids.len()), "incomplete result");
        if let Some(t) = trace {
            rows::record(&mut t.history, shopper, history);
            catalog::record_vector(&mut t.profiles, &mut t.bytes, query);
            rank::record_ids(&mut t.eligible, shopper, &self.ids);
            rank::record(
                &mut t.answers,
                hits.iter().map(|&(id, score)| (id as u32, score.to_bits())),
            );
            t.history_cells += history.len();
            t.profile_cells += query.len();
            t.eligible_pairs += self.ids.len();
        }
        Ok(black_box(hits).len())
    }

    pub fn verify(&mut self) -> Result<Value> {
        let case = self.inputs.case;
        let p = usize::from(self.inputs.products.index.precision() == IndexPrecision::Int8);
        let mut trace = Trace {
            bytes: vec![0; case.width * 4],
            ..Default::default()
        };
        let mut results = 0;
        for &id in &self.inputs.shoppers {
            results += self.request(id, Some(&mut trace))?;
        }
        let history = hex::encode(trace.history.finalize());
        let profiles = hex::encode(trace.profiles.finalize());
        let eligible = hex::encode(trace.eligible.finalize());
        let answers = hex::encode(trace.answers.finalize());
        ensure!(
            self.inputs.history["nonzeros"] == trace.history_cells
                && self.inputs.history["sha256"] == history
                && trace.profile_cells == case.profile_nnz
                && profiles == case.profiles_sha256
                && trace.eligible_pairs == case.eligible_pairs
                && eligible == case.eligible_sha256
                && results == case.results
                && answers == case.answers_sha256[p],
            "changed history, profile, eligibility or ranked scores"
        );
        let [h, q, ids, session] = self.sizes();
        Ok(json!({
            "items":case.items,"precision":PRECISIONS[p],"mode":self.mode,
            "history_sha256":history,"profiles_sha256":profiles,"eligible_sha256":eligible,
            "answers_sha256":answers,"results":results,
            "history_bytes":h,"profile_bytes":q,"id_bytes":ids,"session_bytes":session
        }))
    }
}

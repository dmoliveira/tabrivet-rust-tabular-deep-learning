//! Both paths start from the same CSR matrices, checked one row at a time.
#[path = "catalog.rs"]
mod catalog;
#[path = "../retail_rank.rs"]
pub mod rank;

use anyhow::{Result, ensure};
pub use catalog::design::{BUDGET, K};
use catalog::{
    active,
    design::{CUTOFF, Case, PRECISIONS},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;
use tabrivet::{
    IndexPrecision, baskets::PurchaseLog, matrix::CsrMatrix, ranking::SparseCosineIndex,
};

pub struct Requests<'a> {
    pub case: &'static Case,
    pub precision: IndexPrecision,
    pub shoppers: &'a [u64],
    active: &'a [usize],
    history: &'a CsrMatrix,
}

pub fn with_inputs(
    data: &Path,
    precision: IndexPrecision,
    run: impl FnOnce(Requests<'_>, CsrMatrix, CsrMatrix) -> Result<()>,
) -> Result<()> {
    let catalog::Data {
        case,
        active,
        products,
        events,
    } = catalog::load(data)?;
    let log = PurchaseLog::from_sparse(products.clone(), events)?;
    let (shoppers, history) = log.before(CUTOFF)?.into_history();
    drop(log);
    ensure!(shoppers.len() == case.shoppers);
    let requests = Requests {
        case,
        precision,
        shoppers: &shoppers,
        active: &active,
        history: &history,
    };
    let mut ids = Vec::with_capacity(active.len());
    let mut hash = Sha256::new();
    let (mut pairs, mut minimum) = (0, active.len());
    for (i, &shopper) in requests.shoppers.iter().enumerate() {
        requests.eligible(i, &mut ids)?;
        pairs += ids.len();
        minimum = minimum.min(ids.len());
        rank::record_ids(&mut hash, shopper, &ids);
    }
    drop(ids);
    ensure!(
        pairs == case.eligible_pairs
            && minimum == case.minimum
            && hex::encode(hash.finalize()) == case.eligible_sha256,
        "changed eligibility"
    );
    let mut profiles = history.mul_sparse(&products, BUDGET)?;
    profiles.normalize_rows();
    ensure!(profiles.shape() == (case.shoppers, case.width));
    catalog::check_matrix(&profiles, case.profile_nnz, case.profiles_sha256)?;
    run(requests, products, profiles)
}

impl Requests<'_> {
    pub fn eligible(&self, i: usize, ids: &mut Vec<usize>) -> Result<()> {
        active::unseen(self.active, self.history.row(i)?, ids);
        Ok(())
    }

    pub fn sparse_index(&self, products: CsrMatrix) -> Result<SparseCosineIndex> {
        match self.precision {
            IndexPrecision::F32 => SparseCosineIndex::new(products),
            IndexPrecision::Int8 => SparseCosineIndex::quantized(&products),
        }
    }

    /// Check the entire ordered answer, including every zero and short row.
    pub fn verify(
        &self,
        mut search: impl FnMut(usize, &mut Sha256) -> Result<usize>,
    ) -> Result<Value> {
        let mut hash = Sha256::new();
        let mut results = 0;
        for i in 0..self.case.shoppers {
            results += search(i, &mut hash)?;
        }
        let digest = hex::encode(hash.finalize());
        let p = usize::from(self.precision == IndexPrecision::Int8);
        ensure!(
            results == self.case.results && digest == self.case.answers_sha256[p],
            "different ranking or cosine bits"
        );
        Ok(json!({
            "items":self.case.items,"precision":PRECISIONS[p],"answers_sha256":digest,"results":results
        }))
    }
}

pub fn record(hash: &mut Sha256, hits: &[(usize, f64)]) -> usize {
    rank::record(
        hash,
        hits.iter().map(|&(id, score)| (id as u32, score.to_bits())),
    );
    hits.len()
}

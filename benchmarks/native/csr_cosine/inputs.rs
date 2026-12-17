//! Both paths start from the same CSR matrices, checked one row at a time.
#[path = "../../../examples/retail/active.rs"]
mod active;
#[path = "design.rs"]
mod design;
#[path = "../retail_rank.rs"]
mod rank;
#[path = "../../../examples/retail/mod.rs"]
mod retail;

use anyhow::{Context, Result, ensure};
pub use design::{BUDGET, K};
use design::{CASES, CUTOFF, Case, PRECISIONS};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;
use tabrivet::{
    IndexPrecision, baskets::PurchaseLog, features::Tfidf, matrix::CsrMatrix,
    ranking::SparseCosineIndex,
};

fn check_matrix(matrix: &CsrMatrix, nonzero: usize, expected: &str) -> Result<()> {
    let info = matrix.summary();
    ensure!(
        info.nonzero == nonzero && info.sparse_bytes <= BUDGET,
        "unexpected CSR size"
    );
    let mut bytes = vec![0; matrix.shape().1 * 4];
    let mut hash = Sha256::new();
    for i in 0..matrix.shape().0 {
        bytes.fill(0);
        for &(j, x) in matrix.row(i)? {
            let start = j as usize * 4;
            bytes[start..start + 4].copy_from_slice(&x.to_le_bytes());
        }
        hash.update(&bytes);
    }
    ensure!(
        hex::encode(hash.finalize()) == expected,
        "different input vectors"
    );
    Ok(())
}

pub struct Requests<'a> {
    pub case: &'static Case,
    pub precision: IndexPrecision,
    active: &'a [usize],
    history: &'a CsrMatrix,
}

pub fn with_inputs(
    data: &Path,
    precision: IndexPrecision,
    run: impl FnOnce(Requests<'_>, CsrMatrix, CsrMatrix) -> Result<()>,
) -> Result<()> {
    let retail::Retail { names, mut events } = retail::load(data)?;
    let case = CASES
        .iter()
        .find(|c| c.items == names.len())
        .context("unknown catalog")?;
    events.retain(|e| e.0 < CUTOFF);
    let active = active::recent(&events, CUTOFF);
    ensure!(active.len() == case.active && active.capacity() == case.active);
    let products = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    drop(names);
    ensure!(products.shape() == (case.items, case.width));
    check_matrix(&products, case.product_nnz, case.products_sha256)?;
    let log = PurchaseLog::from_sparse(products.clone(), events)?;
    let (shoppers, history) = log.before(CUTOFF)?.into_history();
    drop(log);
    ensure!(shoppers.len() == case.shoppers);
    let requests = Requests {
        case,
        precision,
        active: &active,
        history: &history,
    };
    let mut ids = Vec::with_capacity(active.len());
    let mut hash = Sha256::new();
    let (mut pairs, mut minimum) = (0, active.len());
    for (i, shopper) in shoppers.into_iter().enumerate() {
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
    check_matrix(&profiles, case.profile_nnz, case.profiles_sha256)?;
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

//! Identical catalog, cutoff and row encoding for precomputed and live queries.
#[path = "../../../examples/retail/active.rs"]
pub mod active;
#[path = "design.rs"]
pub mod design;
#[path = "../../../examples/retail/mod.rs"]
mod retail;

use anyhow::{Context, Result, ensure};
use design::{BUDGET, CASES, CUTOFF, Case};
use sha2::{Digest, Sha256};
use std::path::Path;
use tabrivet::{features::Tfidf, matrix::CsrMatrix};

pub struct Data {
    pub case: &'static Case,
    pub active: Vec<usize>,
    pub products: CsrMatrix,
    pub events: Vec<(u32, u64, usize)>,
}

pub fn load(data: &Path) -> Result<Data> {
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
    Ok(Data {
        case,
        active,
        products,
        events,
    })
}

pub fn record_vector(hash: &mut Sha256, bytes: &mut [u8], row: &[(u32, f32)]) {
    bytes.fill(0);
    for &(j, x) in row {
        let start = j as usize * 4;
        bytes[start..start + 4].copy_from_slice(&x.to_le_bytes());
    }
    hash.update(bytes);
}

pub fn check_matrix(matrix: &CsrMatrix, nonzero: usize, expected: &str) -> Result<()> {
    let info = matrix.summary();
    ensure!(
        info.nonzero == nonzero && info.sparse_bytes <= BUDGET,
        "unexpected CSR size"
    );
    let mut bytes = vec![0; matrix.shape().1 * 4];
    let mut hash = Sha256::new();
    for i in 0..matrix.shape().0 {
        record_vector(&mut hash, &mut bytes, matrix.row(i)?);
    }
    ensure!(
        hex::encode(hash.finalize()) == expected,
        "different input vectors"
    );
    Ok(())
}

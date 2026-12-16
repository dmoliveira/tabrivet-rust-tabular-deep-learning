//! Reproduce the byte stream of topics::write_matrix so that older study
//! digests cover every column, value and row boundary.
use anyhow::Result;
use sha2::{Digest, Sha256};
use tabrivet::matrix::CsrMatrix;

pub fn fingerprint(x: &CsrMatrix) -> Result<String> {
    let (rows, columns) = x.shape();
    let mut hash = Sha256::new();
    hash.update((rows as u64).to_le_bytes());
    hash.update((columns as u64).to_le_bytes());
    for i in 0..rows {
        let row = x.row(i)?;
        hash.update((row.len() as u64).to_le_bytes());
        for &(column, value) in row {
            hash.update(column.to_le_bytes());
            hash.update(value.to_le_bytes());
        }
    }
    Ok(hex::encode(hash.finalize()))
}

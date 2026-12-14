//! The study digests include empty rows. A window additionally binds each
//! history and label row to the shopper ID used by the snapshot.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use tabrivet::matrix::CsrMatrix;

pub fn digest(matrix: &CsrMatrix, window: Option<(&[u64], &CsrMatrix)>) -> Result<String> {
    let mut hash = Sha256::new();
    if let Some((shoppers, labels)) = window {
        ensure!(shoppers.len() == matrix.shape().0 && matrix.shape() == labels.shape());
    }
    for i in 0..matrix.shape().0 {
        if let Some((shoppers, _)) = window {
            hash.update(shoppers[i].to_le_bytes());
        }
        for source in [Some(matrix), window.map(|(_, labels)| labels)]
            .into_iter()
            .flatten()
        {
            let row = source.row(i)?;
            hash.update((row.len() as u32).to_le_bytes());
            for &(item, score) in row {
                hash.update(item.to_le_bytes());
                hash.update(score.to_le_bytes());
            }
        }
    }
    Ok(hex::encode(hash.finalize()))
}

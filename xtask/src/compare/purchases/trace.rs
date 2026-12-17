//! Read the per-shopper trace without the original full-catalog download.
use super::*;
use flate2::bufread::GzDecoder;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
};

pub(in crate::compare) fn read<const N: usize>(
    path: &Path,
    width: usize,
    w: &Value,
    methods: [&str; N],
) -> Result<Vec<Query<N>>>
where
    [List; N]: serde::de::DeserializeOwned,
{
    ensure!(
        w["history"] == w["affinity"]
            && w["graph"]["columns"] == width
            && w["graph"]["rows"] == width
            && hash(&w["graph_sha256"])
            && hash(&w["decay_sha256"]),
        "invalid purchase decay inputs"
    );
    read_lists(path, width, w, methods)
}

/// Shared list checks for studies with one or several reference graphs.
pub(in crate::compare) fn read_lists<const N: usize>(
    path: &Path,
    width: usize,
    w: &Value,
    methods: [&str; N],
) -> Result<Vec<Query<N>>>
where
    [List; N]: serde::de::DeserializeOwned,
{
    let mut gz = GzDecoder::new(BufReader::new(File::open(path)?));
    let mut buf = Vec::new();
    gz.by_ref().take(16 << 20).read_to_end(&mut buf)?;
    ensure!(
        buf.len() < 16 << 20 && gz.into_inner().fill_buf()?.is_empty(),
        "oversized or trailing shopper trace"
    );
    let rows: Vec<Query<N>> = serde_json::from_slice(&buf)?;
    ensure!(
        !rows.is_empty()
            && rows.windows(2).all(|q| q[0].shopper < q[1].shopper)
            && w["days"] == json!([304, 365])
            && w["history"]["rows"] == rows.len()
            && w["history"]["columns"] == width
            && w["labels"]["rows"] == rows.len()
            && w["labels"]["columns"] == width,
        "invalid cohort, catalog or window"
    );
    for field in ["history_sha256", "window_sha256"] {
        ensure!(hash(&w[field]), "missing {field}");
    }
    let sorted = |ids: &[u32]| {
        ids.windows(2).all(|a| a[0] < a[1]) && ids.last().is_none_or(|&id| (id as usize) < width)
    };
    let mut hashes: [_; N] = std::array::from_fn(|_| Sha256::new());
    let mut visited = vec![0; width];
    let mut counts = [0usize; 2];
    for (i, q) in rows.iter().enumerate() {
        ensure!(
            (1..=304).contains(&q.gap)
                && !q.history.is_empty()
                && sorted(&q.history)
                && sorted(&q.labels),
            "invalid history or labels for shopper {}",
            q.shopper
        );
        counts[0] += q.history.len();
        counts[1] += q.labels.len();
        for (j, list) in q.lists.iter().enumerate() {
            ensure!(
                list.ids.len() <= POOL && list.scores.is_none() == q.labels.is_empty(),
                "invalid shortlist or score support"
            );
            let stamp = i * N + j + 1;
            hashes[j].update((list.ids.len() as u32).to_le_bytes());
            for &id in &list.ids {
                let slot = visited.get_mut(id as usize).context("unknown product")?;
                ensure!(*slot != stamp, "duplicate product");
                *slot = stamp;
                hashes[j].update(id.to_le_bytes());
            }
        }
    }
    ensure!(
        w["history"]["nonzero"] == counts[0]
            && w["labels"]["nonzero"] == counts[1]
            && counts[1] > 0
    );
    for (name, digest) in methods.into_iter().zip(hashes) {
        let m = &w["methods"][name];
        ensure!(
            m["ranked_sha256"] == hex::encode(digest.finalize())
                && if name == "reserved" {
                    m["candidates_sha256"].is_null()
                } else {
                    hash(&m["candidates_sha256"])
                },
            "{name}: ranked IDs or score digest"
        );
    }
    Ok(rows)
}

use super::*;
use safetensors::SafeTensors;
use serde_json::{Value, json};
use std::fs;

#[test]
fn saved_search_preserves_the_exact_index_and_query_arithmetic() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for method in [
        SearchMethod::default(),
        SearchMethod::Bm25 {
            k1: f64::MAX,
            b: 1.,
        },
        SearchMethod::Tfidf,
    ] {
        let dir = tempfile::tempdir_in(dir.path())?;
        let path = dir.path().join("catalog.safetensors");
        let catalog = ["", "ΑΡΧΟΣ İX", "İX 井 café café", "井", "ΑΡΧΟΣ İX", ""];
        let index = SearchIndex::new(catalog, method, 4096)?;
        let saved = index.save(&path)?;
        assert_eq!(saved.documents, 6);
        assert!(saved.source.is_none());
        assert!(index.save(&path).is_err());
        let bytes = fs::read(&path)?;
        let envelope = SafeTensors::deserialize(&bytes)?;
        assert_eq!(bytes.len(), saved.artifact_bytes);
        assert_eq!(envelope.tensor("weights")?.dtype(), Dtype::F32);
        let ids = envelope.tensor("document_ids")?;
        let mut stored = ids
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);
        assert!(
            stored
                .by_ref()
                .eq(index.postings.csr_parts().1.iter().map(|e| e.0))
        );
        assert!(SearchIndex::load(&path, saved.index_bytes - 1).is_err());
        let (loaded, info) = SearchIndex::load_with_info(&path, saved.index_bytes)?;
        assert_eq!(info, saved);
        assert_eq!(loaded.method(), method);
        assert!(loaded.terms().eq(index.terms()));
        assert_eq!(loaded.postings(), index.postings());
        assert_eq!(
            loaded.save(&dir.path().join("copy"))?.content_sha256,
            saved.content_sha256
        );
        let (mut before, mut after) = (index.session(), loaded.session());
        for q in ["ΑΡΧΟΣ", "İX café café", "井", "unseen", ""] {
            assert_eq!(before.encode(q)?, after.encode(q)?);
            assert_eq!(before.search(q, 3)?, after.search(q, 3)?);
            assert_eq!(
                before.search_excluding(q, &[1], 2)?,
                after.search_within(q, &[0, 2, 3, 4, 5], 2)?
            );
            assert_eq!(
                before.search_within(q, &[1, 3], 1)?,
                after.search_excluding(q, &[0, 2, 4, 5], 1)?
            );
        }
    }
    Ok(())
}

#[test]
fn long_postings_cross_buffers_and_bind_the_last_document() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("index");
    let index = SearchIndex::new(
        std::iter::repeat_n("word", 20_000),
        SearchMethod::default(),
        200_000,
    )?;
    let saved = index.save(&path)?;
    assert!(saved.artifact_bytes > 2 * BUFFER);
    assert_eq!(
        SearchIndex::load(&path, 200_000)?.postings(),
        index.postings()
    );
    let mut bytes = fs::read(&path)?;
    let (n, metadata) = SafeTensors::read_metadata(&bytes)?;
    let end = metadata.info("weights").unwrap().data_offsets.1;
    bytes[8 + n + end - 4] ^= 1; // still a valid positive float
    fs::write(&path, &bytes)?;
    assert!(
        SearchIndex::load(&path, 200_000)
            .unwrap_err()
            .to_string()
            .contains("checksum")
    );
    Ok(())
}

// Re-sign invalid files: a valid digest cannot replace shape, vocabulary
// and CSR checks. Use the actual wire metadata, independent of key order.
#[test]
fn reject_structurally_invalid_files_even_with_new_digests() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("index");
    SearchIndex::new(["aa bb", "aa"], SearchMethod::Tfidf, 1024)?.save(&path)?;
    let bytes = fs::read(&path)?;
    let (n, metadata) = SafeTensors::read_metadata(&bytes)?;
    let raw = &bytes[8 + n..];
    let meta: Value = serde_json::from_slice(&bytes[8..8 + n])?;
    let reject = |mut envelope: Value, raw: &[u8]| -> Result<()> {
        let header = envelope["__metadata__"][KEY].as_str().unwrap();
        let hash = start(header).chain_update(raw).finalize();
        envelope["__metadata__"]["sha256"] = json!(hex::encode(hash));
        let mut header = serde_json::to_vec(&envelope)?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(raw);
        fs::write(&path, file)?;
        let err = SearchIndex::load(&path, usize::MAX).unwrap_err();
        assert!(!err.to_string().contains("checksum"), "{err}");
        Ok(())
    };
    for (key, val) in [
        ("version", json!(2)),
        ("postings", json!(usize::MAX)),
        ("documents", json!(0)),
        ("terms", json!(100_001)),
        ("term_bytes", json!(usize::MAX)),
        ("method", json!({"bm25":{"b":1.2,"k1":1.2}})),
    ] {
        let mut envelope = meta.clone();
        let mut h: Value = serde_json::from_str(meta["__metadata__"][KEY].as_str().unwrap())?;
        h[key] = val;
        envelope["__metadata__"][KEY] = json!(h.to_string());
        reject(envelope, raw)?;
    }
    let mut changed = meta.clone();
    changed["weights"]["dtype"] = json!("U32");
    reject(changed, raw)?;
    for (tensor, pos, value) in [
        ("document_ids", 0, 1u32.to_le_bytes()), // duplicate ID
        ("document_ids", 0, 2u32.to_le_bytes()), // outside catalog
        ("row_offsets", 4, 0u32.to_le_bytes()),
        ("query_idf", 4, 0u32.to_le_bytes()),
        ("weights", 4, f32::NAN.to_le_bytes()),
        ("weights", 4, (-1f32).to_le_bytes()),
        ("weights", 4, 1.5f32.to_le_bytes()),
        ("vocabulary", 0, [0, 0, b'a', b'a']),
        ("vocabulary", 0, [2, 0, b'A', b'a']),
        ("vocabulary", 4, [2, 0, b'a', b'a']),
        ("vocabulary", 4, [2, 0, b'a', 255]),
    ] {
        let mut corrupt = raw.to_vec();
        let at = metadata.info(tensor).unwrap().data_offsets.0 + pos;
        corrupt[at..at + 4].copy_from_slice(&value);
        reject(meta.clone(), &corrupt)?;
    }
    for corrupt in [
        bytes[..bytes.len() - 1].to_vec(),
        [bytes.as_slice(), &[0]].concat(),
        u64::MAX.to_le_bytes().to_vec(),
    ] {
        fs::write(&path, corrupt)?;
        assert!(SearchIndex::load(&path, usize::MAX).is_err());
    }
    Ok(())
}

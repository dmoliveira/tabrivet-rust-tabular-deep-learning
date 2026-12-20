use super::*;
use crate::features::Tfidf;

#[test]
fn long_documents_preserve_full_counts_and_query_limits() -> Result<()> {
    let long = "é ".repeat(2048) + "tail";
    let docs = [long.as_str(), "é", "tail"];
    for method in [SearchMethod::Tfidf, SearchMethod::default()] {
        let build =
            |bytes| SearchIndex::try_new_with_document_limit(docs.map(Ok), method, 8192, bytes);
        assert!(SearchIndex::new(docs, method, 8192).is_err());
        for n in [0, long.len() - 1, (1 << 20) + 1] {
            assert!(build(n).is_err());
        }
        let index = build(long.len())?;
        let mut session = index.session();
        assert!(session.search(&long, 1).is_err());
        let hits = session.search("tail", 3)?;
        assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), [2, 0]);
        if method == SearchMethod::Tfidf {
            let original = Tfidf::fit(docs, 100)?.transform(docs)?.transpose()?;
            assert_eq!(index.postings(), &original);
        }
    }
    Ok(())
}

#[test]
fn tfidf_matches_original_matrix_path_including_contextual_case() -> Result<()> {
    let docs = [
        "İX ΑΣ ΜΟΣ",
        "i\u{307}x",
        "TRÈS très thé",
        "ΟΣ",
        "",
        "αΣ",
        "the THE thé",
        "123 中文 É",
        "the 123",
    ];
    let queries = [
        "the très thé thé",
        "İX",
        "ΑΣ",
        "ΟΣ",
        "中文 123",
        "?",
        "unseen",
    ];
    let tf = Tfidf::fit(docs, 100)?;
    let index = SearchIndex::new(docs, SearchMethod::Tfidf, 4096)?;
    assert!(tf.terms().eq(index.terms()));
    let reference = tf.transform(docs)?.transpose()?;
    assert_eq!(index.postings(), &reference);
    let rows = tf.transform(queries)?;
    let products = rows.mul_sparse_top_k(&reference, 2, 4096)?;
    let mut s = index.session();
    for (i, (text, ids)) in queries
        .into_iter()
        .zip(products.ranked_columns())
        .enumerate()
    {
        assert_eq!(s.encode(text)?, rows.row(i)?);
        let hits = s.search(text, 2)?;
        assert!(hits.iter().map(|e| e.0).eq(ids));
        for &(id, score) in hits {
            assert_eq!(score, products.get(i, id as usize)?);
        }
    }
    Ok(())
}

#[test]
fn candidate_only_session_keeps_catalog_weights_and_reuses_small_buffers() -> Result<()> {
    let docs = (0..8192).map(|i| match i % 4 {
        0 => "blue café",
        1 => "café café",
        2 => "red",
        _ => "",
    });
    let ids: Vec<u32> = (0..8192).step_by(257).collect();
    for method in [SearchMethod::default(), SearchMethod::Tfidf] {
        let index = SearchIndex::new(docs.clone(), method, 1 << 20)?;
        let text = "CAFÉ café blue";
        let mut s = index.session();
        let mut full = index.session();
        let expected: Vec<_> = full
            .search(text, 8192)?
            .iter()
            .copied()
            .filter(|p| ids.contains(&p.0))
            .collect();
        assert_eq!(s.buffer_bytes(), 0);
        assert_eq!(s.search_within(text, &ids, 20)?, expected);
        let bytes = s.buffer_bytes();
        assert!(bytes > 0 && bytes < 4096);
        assert!(s.search_within("?", &[1, 1], 1).is_err());
        assert!(s.search_within(text, &[], 1)?.is_empty());
        assert_eq!(s.search_within(text, &ids, 3)?, &expected[..3]);
        assert_eq!(s.buffer_bytes(), bytes);
        assert_eq!(s.search(text, 3)?, full.search(text, 3)?);
        assert!(s.buffer_bytes() >= 8192 * size_of::<u32>());
    }
    Ok(())
}

#[test]
fn bm25_counts_repeats_once_in_the_query_and_includes_empty_documents() -> Result<()> {
    let docs = ["red red", "", "red mug", "blue mug"];
    let index = SearchIndex::new(docs, SearchMethod::default(), 1024)?;
    let mut s = index.session();
    // N=4, df(red)=2, mean length=1.5, k1 × (1 - b + b × 2/1.5)=1.5.
    let first = (2_f64.ln() * 2. * 2.2 / 3.5) as f32;
    let second = (2_f64.ln() * 2.2 / 2.5) as f32;
    assert_eq!(s.search("RED red RED", 3)?, [(0, first), (2, second)]);
    assert_eq!(s.search_excluding("red", &[0], 1)?, [(2, second)]);
    assert!(s.search_excluding("red", &[0, 2], 1)?.is_empty());
    assert!(s.search_excluding("red", &[4], 3).is_err());
    assert!(s.search(&"x".repeat(257), 1).is_err());
    assert!(s.search(&" ".repeat(4097), 1).is_err());
    assert!(s.search("unseen", 1)?.is_empty());
    assert_eq!(s.search("red", 1)?, [(0, first)]);
    for k1 in [0., f64::MAX] {
        let index = SearchIndex::new(["tea tea", "tea"], SearchMethod::Bm25 { k1, b: 1. }, 1024)?;
        let mut search = index.session();
        let hits = search.search("tea", 10)?;
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, 0);
        assert_eq!(hits[0].1, hits[1].1);
    }
    // An early rescale of a valid lexical posting changes this f32 by one ULP.
    let (k1, b) = (1e260, 0.3862932869361446);
    let index = SearchIndex::new(["red blue", ""], SearchMethod::Bm25 { k1, b }, 1024)?;
    let old = 1.0_f64.ln_1p() * (k1 + 1.) / (1. + k1 * (1. - b + b * 2.));
    assert_eq!(index.session().search("red", 1)?, [(0, old as f32)]);
    Ok(())
}

#[test]
fn repeated_terms_across_gaps_charge_only_distinct_postings() -> Result<()> {
    let docs = ["Tea TEA tea", "", "tea Tea", "TEA", "", "tea", "tea TEA"];
    for method in [SearchMethod::default(), SearchMethod::Tfidf] {
        let bytes = 2 * size_of::<usize>()
            + size_of::<String>()
            + 3
            + 5 * 8
            + if method == SearchMethod::Tfidf { 8 } else { 0 };
        let index = SearchIndex::new(docs, method, bytes)?;
        let hits = index.session().search("tea", 10)?.to_vec();
        let expected = if method == SearchMethod::Tfidf {
            [0, 2, 3, 5, 6]
        } else {
            [0, 2, 6, 3, 5]
        };
        assert_eq!(hits.iter().map(|p| p.0).collect::<Vec<_>>(), expected);
        assert_eq!(index.storage_bytes(), bytes);

        // Repeating in row 1 must succeed. A second posting needs eight
        // more bytes, so fail at row 3 without reading a later source error.
        let stream = docs[..3]
            .iter()
            .copied()
            .map(Ok)
            .chain(std::iter::from_fn(|| {
                panic!("read after the first budget error")
            }));
        let err = SearchIndex::try_new(stream, method, bytes - 4 * 8).unwrap_err();
        assert_eq!(err.to_string(), "indexing catalog row 3");
        assert_eq!(
            err.root_cause().to_string(),
            "search index exceeds byte budget"
        );
    }
    Ok(())
}

#[test]
fn exact_logical_budget_and_input_errors() -> Result<()> {
    for method in [SearchMethod::default(), SearchMethod::Tfidf] {
        // Two words, three postings. Repetition doesn't grow the index.
        let docs = ["é É lamp", "lamp"];
        let bytes = 3 * size_of::<usize>()
            + 3 * 8
            + 2 * size_of::<String>()
            + 6
            + if method == SearchMethod::Tfidf { 16 } else { 0 };
        let index = SearchIndex::new(docs, method, bytes)?;
        assert_eq!(index.storage_bytes(), bytes);
        assert!(SearchIndex::new(docs, method, bytes - 1).is_err());
        assert!(SearchIndex::new(["", "---"], method, 2048).is_err());
        let bad = [Ok("one"), Err(anyhow::anyhow!("read failed"))]
            .into_iter()
            .chain(std::iter::from_fn(|| panic!("read after error")));
        let e = SearchIndex::try_new(bad, method, 2048).unwrap_err();
        assert_eq!(e.root_cause().to_string(), "read failed");
    }
    for (k1, b) in [
        (-1., 0.),
        (f64::NAN, 0.),
        (f64::INFINITY, 0.),
        (1., f64::NAN),
        (1., 1.01),
    ] {
        assert!(SearchIndex::new(["tea"], SearchMethod::Bm25 { k1, b }, 2048).is_err());
    }
    Ok(())
}

use super::*;
use crate::features::Tfidf;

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

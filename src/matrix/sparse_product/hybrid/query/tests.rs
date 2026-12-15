use super::*;
use crate::matrix::HybridIndex;

#[test]
fn history_masks_both_sources_independently_of_their_inputs() -> Result<()> {
    // Both sources prefer 0. It occurs only in the mask. The replacement
    // winner, 1, occurs only in the content input and must remain eligible.
    let text = CsrMatrix::from_sorted_rows(1, [[(0, 1.)]; 3])?;
    let graph = CsrMatrix::from_triplets(3, 3, [(2, 0, 3.), (2, 1, 2.)])?;
    let index = HybridIndex::new(text, graph, 1024)?
        .exclude_seen()
        .with_threads(2)?;
    let h = CsrMatrix::from_triplets(3, 3, [(0, 0, -1.), (2, 0, 1.)])?;
    let x = CsrMatrix::from_triplets(3, 3, [(0, 1, 1.), (1, 1, 1.)])?;
    let z = CsrMatrix::from_triplets(3, 3, [(0, 2, 1.)])?;
    let q = HybridQuery::new(&h).with_content(&x).with_behavior(&z);
    let mut session = index.session();
    let want: [&[Cell]; 3] = [&[(1, 2. / 61.)], &[(0, 1. / 61.)], &[]];
    let mut seen = 0;
    index.search_each_with(q, 1, |i, hits| {
        assert_eq!(i, seen);
        assert_eq!(hits, want[i]);
        assert_eq!(session.search_with(q.row(i)?, 1)?, hits);
        seen += 1;
        Ok(())
    })?;
    assert_eq!(seen, want.len());
    assert!(q.row(want.len()).is_err());
    Ok(())
}

#[test]
fn reject_misalignment_before_streaming_even_for_an_unused_source() -> Result<()> {
    let h = CsrMatrix::from_sorted_rows(2, [[(0, 1.)], [(1, 1.)]])?;
    let index = HybridIndex::new(h.clone(), h.clone(), 1024)?.with_fusion([1., 0.], 0)?;
    for other in [
        CsrMatrix::from_triplets(1, 2, [])?,
        CsrMatrix::from_triplets(2, 3, [])?,
    ] {
        let q = HybridQuery::new(&h);
        for bad in [q.with_content(&other), q.with_behavior(&other)] {
            assert!(bad.row(0).is_err());
            assert!(index.search_with(bad, 1, 1024).is_err());
            assert!(
                index
                    .search_each_with(bad, 1, |_, _| panic!("partial output"))
                    .is_err()
            );
        }
    }
    let mut session = index.session();
    let valid = HybridQuery::new(h.row(0)?).with_content(h.row(1)?);
    for bad in [
        &[(2, 1.)][..],
        &[(0, 1.), (0, -1.)],
        &[(1, f32::NAN)],
        &[(1, -0.)],
    ] {
        assert!(session.search_with(valid.with_behavior(bad), 1).is_err());
        assert!(
            session
                .search_with(valid.with_content(bad).with_behavior(bad), 1)
                .is_err()
        );
        assert_eq!(session.search_with(valid, 1)?, [(1, 1.)]);
    }
    Ok(())
}

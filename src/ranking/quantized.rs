//! Symmetric row-wise quantization for exhaustive cosine search. Separate
//! scales cancel in the cosine, so we never need to store or recover them.
use anyhow::{Result, ensure};

pub(super) const MAX_WIDTH: usize = 65_536;

// The absolute sum of all products is at most 65536 × 127². This also
// bounds any intermediate sum if the optimizer vectorizes the reduction.
const _: () = assert!(MAX_WIDTH * 127 * 127 <= i32::MAX as usize);

#[inline]
pub(super) fn dot(a: &[i8], b: &[i8]) -> f64 {
    let sum: i32 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum();
    f64::from(sum)
}

/// Both dense and sparse rows widen before multiplying or dividing so
/// even subnormals and ±f32::MAX have usable scales.
#[inline]
pub(super) fn code(x: f32, max: f32) -> i8 {
    (f64::from(x) * 127. / f64::from(max)).round() as i8
}

/// Append one row and return its *quantized* norm.
pub(super) fn append(row: &[f32], codes: &mut Vec<i8>) -> Result<f64> {
    debug_assert!(row.len() <= MAX_WIDTH);
    let mut max = 0_f32;
    for &x in row {
        ensure!(x.is_finite(), "expected a finite, nonzero embedding");
        max = max.max(x.abs());
    }
    ensure!(max > 0., "expected a finite, nonzero embedding");
    let start = codes.len();
    codes.try_reserve(row.len())?;
    codes.extend(row.iter().map(|&x| code(x, max)));
    let packed = &codes[start..];
    Ok(dot(packed, packed).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Embeddings, IndexPrecision,
        ranking::{CosineIndex, neighbors},
    };

    #[test]
    fn row_scaling_rounds_half_away_from_zero_at_extreme_magnitudes() -> Result<()> {
        let mut codes = vec![];
        for x in [1., f32::MAX, f32::MIN_POSITIVE, f32::from_bits(2)] {
            let n = append(&[x, -x, x * 0.5, -x * 0.5, -0.], &mut codes)?;
            assert_eq!(n, f64::sqrt(2. * (127. * 127. + 64. * 64.)));
        }
        assert_eq!(codes, [127, -127, 64, -64, 0].repeat(4));
        let q = vec![f32::MAX; MAX_WIDTH];
        let index = CosineIndex::quantized([&q])?;
        assert_eq!(index.search(&vec![-1.; MAX_WIDTH], 1)?[0].1, -1.);
        assert_eq!(index.storage_bytes(), MAX_WIDTH + 8);
        assert!(CosineIndex::quantized([vec![1.; MAX_WIDTH + 1]]).is_err());
        assert!(IndexPrecision::F32.row_bytes(usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn all_search_paths_match_exhaustive_cosines_of_the_codes() -> Result<()> {
        // Noninteger inputs with a known quantization. Repeated codes create
        // ties on either side of the shard, tile and shortlist boundaries.
        let catalog: Vec<_> = (0..539)
            .map(|i| [127., (i % 7) as f32 - 4., (i % 13) as f32 - 5., -96.])
            .collect();
        let rows = catalog.iter().map(|&[x, y, z, t]| [x, y + 0.3, z - 0.4, t]);
        let queries = Embeddings::from_flat(4, [-1., 0.5, 0., 1., 0., 0., 0., 0.].repeat(19))?;
        let expected = neighbors(&[-127., 64., 0., 127.], &catalog, 7)?
            .into_iter()
            .map(|(i, score)| (i as usize, score))
            .collect::<Vec<_>>();
        for threads in [1, 4] {
            let index = CosineIndex::quantized(rows.clone())?.with_threads(threads)?;
            assert_eq!(index.precision(), IndexPrecision::Int8);
            assert_eq!(index.search(queries.row(0)?, 7)?, expected);
            let ids = [36, 0, 2, 4, 0].repeat(8);
            let mut calls = 0;
            index.search_selected_each(&queries, &ids, 7, |i, hits| {
                assert_eq!(i, ids[calls]);
                assert_eq!(hits, expected);
                calls += 1;
                Ok(())
            })?;
            assert_eq!(calls, ids.len());
            let mut seen = 0;
            index.related_each(5, |i, hits| {
                assert_eq!(i, seen);
                seen += 1;
                let best: Vec<_> = neighbors(&catalog[i], &catalog, 6)?
                    .into_iter()
                    .filter(|&(j, _)| j as usize != i)
                    .take(5)
                    .map(|(j, score)| (j as usize, score))
                    .collect();
                assert_eq!(hits, best);
                Ok(())
            })?;
            assert_eq!(seen, catalog.len());
        }
        Ok(())
    }

    #[test]
    fn invalid_catalogs_and_queries_fail_before_output() -> Result<()> {
        let index = CosineIndex::quantized([[0., 1.]])?;
        for row in [[0., -0.], [f32::NAN, 1.], [1., f32::NEG_INFINITY]] {
            assert!(CosineIndex::quantized([row]).is_err());
            assert!(index.search(&row, 1).is_err());
        }
        assert!(CosineIndex::quantized([vec![1.], vec![2., 3.]]).is_err());
        let q = Embeddings::from_flat(2, vec![1., 0., 0., 0.])?;
        assert!(index.search_each(&q, 1, |_, _| panic!()).is_err());
        assert!(
            index
                .search_selected_each(&q, &[0, 2], 1, |_, _| panic!())
                .is_err()
        );
        index.related_each(1, |i, hits| {
            assert_eq!((i, hits.len()), (0, 0));
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_quantized_dot_and_squared_norms_match_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Quantized.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        assert_eq!(text.lines().count(), 55);
        for line in text.lines() {
            let mut fields = line.split_ascii_whitespace();
            let mut expected = [0.; 3];
            for value in &mut expected {
                *value = fields.next().unwrap().parse()?;
            }
            let values = fields
                .map(str::parse::<i8>)
                .collect::<Result<Vec<_>, _>>()?;
            let (pairs, tail) = values.as_chunks::<2>();
            assert!(tail.is_empty());
            let (x, y): (Vec<_>, Vec<_>) = pairs.iter().map(|&[x, y]| (x, y)).unzip();
            assert_eq!([dot(&x, &y), dot(&x, &x), dot(&y, &y)], expected);
        }
        Ok(())
    }
}

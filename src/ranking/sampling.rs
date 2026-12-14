//! Draw positions in the eligible population, then map them to catalog IDs.
use anyhow::{Result, ensure};
use rand::{SeedableRng, seq::index};
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};

/// Draw `count` distinct items uniformly from `0..catalog_size` excluding
/// `blocked`. Return the sample in increasing ID order. Supply all known
/// positives (including any hidden targets) in `blocked`, sorted and unique.
///
/// Use a stable query key to keep the alternatives fixed across model fits
/// and independent of query order or worker count. The key's SHA-256 digest
/// seeds ChaCha8. Pin the `rand` version for exact replay of its index sampler.
///
/// The catalog can contain 1 to 2³¹−1 items. Request 1 to 65,536 items;
/// asking for more than are eligible is an error. No list of eligible
/// catalog IDs is needed. After sampling positions, mapping them costs
/// `O(count log count + blocked.len())` time and no extra catalog storage.
///
/// ```
/// use tabrivet::ranking::sample_unseen;
///
/// let seen = [1, 4];
/// let hidden = 3;
/// let sample = sample_unseen(100, &[1, 3, 4], 31, "negatives:visitor7")?;
/// assert_eq!(sample.len(), 31);
/// assert!(sample.iter().all(|id| !seen.contains(id) && *id != hidden));
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn sample_unseen(
    catalog_size: usize,
    blocked: &[usize],
    count: usize,
    key: impl AsRef<[u8]>,
) -> Result<Vec<usize>> {
    ensure!(
        (1..=i32::MAX as usize).contains(&catalog_size),
        "invalid catalog size"
    );
    ensure!(
        (1..=65_536).contains(&count),
        "sample size must be 1..65536"
    );
    ensure!(
        blocked.last().is_none_or(|&id| id < catalog_size)
            && blocked.windows(2).all(|pair| pair[0] < pair[1]),
        "expected unique, sorted blocked IDs in bounds"
    );
    let available = catalog_size - blocked.len();
    ensure!(
        count <= available,
        "requested {count} samples but only {available} items are eligible"
    );
    let mut rng = ChaCha8Rng::from_seed(Sha256::digest(key).into());
    let mut ids = index::sample(&mut rng, available, count).into_vec();
    ids.sort_unstable();
    expand(&mut ids, blocked);
    Ok(ids)
}

// Every blocked ID at or below the current position shifts the answer by
// one, possibly across another blocked ID. The next position is larger,
// so it must skip at least this many. See proofs/Sampling.lean.
fn expand(positions: &mut [usize], blocked: &[usize]) {
    let mut skipped = 0;
    for id in positions {
        while skipped < blocked.len() && blocked[skipped] <= *id + skipped {
            skipped += 1;
        }
        *id += skipped;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn blocked_runs_limits_and_repeatable_large_catalogs() -> Result<()> {
        let seen = [0, 1, 4, 6, 7, 8, 9];
        assert_eq!(sample_unseen(10, &seen, 3, "x")?, [2, 3, 5]);
        assert!(sample_unseen(10, &seen, 4, "x").is_err());
        for invalid in [&[2, 1][..], &[2, 2], &[0, 10], &[usize::MAX]] {
            assert!(sample_unseen(10, invalid, 2, "x").is_err());
        }
        for (size, count) in [(0, 1), (usize::MAX, 1), (1, 0), (1_000_000, 65537)] {
            assert!(sample_unseen(size, &[], count, "x").is_err());
        }
        let n = i32::MAX as usize;
        let draw = |key| sample_unseen(n, &[0, 11, 99, n - 1], 65_536, key);
        let a = draw("visitor:1")?;
        let b = draw("visitor:2")?;
        assert_eq!(a, draw("visitor:1")?);
        assert_ne!(a, b);
        assert_eq!(a.len(), 65_536);
        assert!(a.windows(2).all(|p| p[0] < p[1]));
        assert!(
            a.iter()
                .all(|&id| id > 0 && id < n - 1 && id != 11 && id != 99)
        );
        Ok(())
    }

    proptest! {
        #[test]
        fn sampled_ids_match_an_explicit_filtered_catalog(
            mask in prop::collection::vec(any::<bool>(), 1..500),
            seed in any::<u64>(), requested in 1usize..256,
        ) {
            let (blocked, eligible): (Vec<_>, Vec<_>) = (0..mask.len()).partition(|&i|mask[i]);
            let count = requested.min(eligible.len());
            if count > 0 {
                let sample = sample_unseen(mask.len(), &blocked, count, seed.to_le_bytes()).unwrap();
                let mut rng = ChaCha8Rng::from_seed(Sha256::digest(seed.to_le_bytes()).into());
                let mut expected: Vec<_> = index::sample(&mut rng, eligible.len(), count)
                    .iter().map(|i| eligible[i]).collect();
                expected.sort_unstable();
                prop_assert_eq!(sample, expected);
            }
        }
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_sampling_skips_the_same_blocked_runs() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Sampling.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let cases = std::str::from_utf8(&out.stdout)?;
        ensure!(cases.lines().count() == 1024, "missing exclusion masks");
        for (mask, line) in cases.lines().enumerate() {
            let expected = line
                .split_whitespace()
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            let blocked: Vec<_> = (0..10).filter(|i| mask & (1 << i) != 0).collect();
            let mut positions: Vec<_> = (0..10 - blocked.len()).collect();
            expand(&mut positions, &blocked);
            assert_eq!(positions, expected, "mask {mask}");
        }
        Ok(())
    }
}

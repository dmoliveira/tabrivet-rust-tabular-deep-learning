//! Stable wire-format hash. Do not replace this with a randomized map hasher.
use super::missing;
use crate::config::MAX_HASH_BUCKETS;
use anyhow::{Result, ensure};

/// Zero-based bucket before frequency pooling, or `None` for a missing value.
///
/// TabRivet trims the value and hashes the remaining UTF-8 bytes with
/// MurmurHash3 x86 32, seed 0. The unsigned magnitude of the signed result
/// modulo `buckets` matches scikit-learn's `FeatureHasher` index for one
/// nonmissing token. There is no sign change or Unicode normalization.
/// Different strings can give the same bucket. The trimmed input must
/// contain at most 256 bytes and no control characters. Empty strings,
/// `NA` and `null` (ASCII case-insensitive) count as missing.
///
/// ```
/// use tabrivet::data::category_bucket;
/// assert_eq!(category_bucket(" foo ", 100)?, Some(12));
/// assert_eq!(category_bucket("NA", 100)?, None);
/// assert!(category_bucket("foo", 0).is_err());
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn category_bucket(value: &str, buckets: usize) -> Result<Option<usize>> {
    ensure!(
        (1..=MAX_HASH_BUCKETS).contains(&buckets),
        "expected 1..={MAX_HASH_BUCKETS} hash buckets"
    );
    let value = value.trim();
    super::validate_value(value)?;
    Ok((!missing(value)).then(|| bucket(value, buckets)))
}

/// A nonmissing, trimmed value and a positive, validated bucket count.
pub(in crate::data) fn bucket(value: &str, buckets: usize) -> usize {
    murmur32(value.as_bytes()).unsigned_abs() as usize % buckets
}

fn murmur32(bytes: &[u8]) -> i32 {
    let mix = |k: u32| {
        k.wrapping_mul(0xcc9e_2d51)
            .rotate_left(15)
            .wrapping_mul(0x1b87_3593)
    };
    let mut h = 0u32;
    let (blocks, tail) = bytes.as_chunks::<4>();
    for &block in blocks {
        h ^= mix(u32::from_le_bytes(block));
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
    }
    if !tail.is_empty() {
        let mut last = [0; 4];
        last[..tail.len()].copy_from_slice(tail);
        h ^= mix(u32::from_le_bytes(last));
    }
    h ^= bytes.len() as u32;
    h = (h ^ (h >> 16)).wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
    (h ^ (h >> 16)) as i32
}

#[test]
fn signed_murmur_vectors_cover_all_tail_lengths() {
    for (s, expected) in [
        ("", 0),
        ("a", 1009084850),
        ("ab", -1681926305),
        ("abc", -1277324294),
        ("abcd", 1139631978),
        ("foo", -156908512),
        ("hello", 613153351),
    ] {
        assert_eq!(murmur32(s.as_bytes()), expected, "{s}");
    }
}

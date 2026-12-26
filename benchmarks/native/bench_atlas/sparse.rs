//! Read the two parallel CSR files directly into the classifier's entry buffer.
use anyhow::{Result, ensure};
use std::{fs::File, io::Read, path::Path};
use tabrivet::matrix::CsrMatrix;

const BLOCK: usize = 4096;

fn count(file: &File) -> Result<usize> {
    let bytes = file.metadata()?.len();
    ensure!(bytes.is_multiple_of(4), "partial CSR word");
    Ok(usize::try_from(bytes / 4)?)
}

pub fn read(root: &Path, width: usize, budget: usize) -> Result<CsrMatrix> {
    ensure!((1..=100_000).contains(&width), "invalid CSR width");
    let mut ptr = File::open(root.with_extension("ptr"))?;
    let mut col = File::open(root.with_extension("col"))?;
    let mut values = File::open(root.with_extension("f32"))?;
    let pointers = count(&ptr)?;
    let n = count(&col)?;
    ensure!(pointers >= 2 && n == count(&values)?, "CSR dimensions");
    ensure!(
        pointers <= budget / size_of::<usize>()
            && n <= (budget - pointers * size_of::<usize>()) / size_of::<(u32, f32)>(),
        "CSR matrix exceeds input budget"
    );

    let mut a = [0u8; BLOCK * 4];
    let mut b = [0u8; BLOCK * 4];
    let mut offsets = Vec::new();
    offsets.try_reserve_exact(pointers)?;
    while offsets.len() < pointers {
        let buf = &mut a[..4 * BLOCK.min(pointers - offsets.len())];
        ptr.read_exact(buf)?;
        offsets.extend(
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|&x| u32::from_le_bytes(x) as usize),
        );
    }
    ensure!(offsets.last() == Some(&n), "wrong CSR entry count");
    let mut entries = Vec::new();
    entries.try_reserve_exact(n)?;
    while entries.len() < n {
        let len = 4 * BLOCK.min(n - entries.len());
        col.read_exact(&mut a[..len])?;
        values.read_exact(&mut b[..len])?;
        entries.extend(
            a[..len]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(b[..len].as_chunks::<4>().0)
                .map(|(&j, &v)| (u32::from_le_bytes(j), f32::from_le_bytes(v))),
        );
    }
    for mut file in [ptr, col, values] {
        ensure!(file.read(&mut a[..1])? == 0, "CSR input grew while reading");
    }
    CsrMatrix::from_csr_parts(width, offsets, entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tabrivet::matrix::classifier::{Architecture, Config};

    fn words(root: &Path, ext: &str, values: impl IntoIterator<Item = u32>) -> Result<()> {
        let bytes: Vec<_> = values.into_iter().flat_map(u32::to_le_bytes).collect();
        Ok(fs::write(root.with_extension(ext), bytes)?)
    }

    #[test]
    fn uneven_blocks_and_empty_rows() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let p = &temp.path().join("fit");
        let n = BLOCK + 1;
        words(p, "ptr", [0].into_iter().chain(0..=n as u32))?;
        words(p, "col", (0..n).map(|i| (i % 3) as u32))?;
        words(p, "f32", (0..n).map(|i| (-(i as f32) - 1.).to_bits()))?;
        let bytes = (n + 2) * size_of::<usize>() + n * size_of::<(u32, f32)>();
        let x = read(p, 3, bytes)?;
        assert_eq!(x.shape(), (n + 1, 3));
        assert!(x.row(0)?.is_empty());
        for i in 0..n {
            assert_eq!(x.row(i + 1)?, [((i % 3) as u32, -(i as f32) - 1.)]);
        }
        assert!(read(p, 3, bytes - 1).is_err());
        let c = Config::new(Architecture::Logistic, 2);
        let budget = c.fit_bytes(n + 1, 3)?;
        let y = vec![0; n + 1];
        assert!(c.fit((&x, &y), (&x, &y), budget - 1).is_err());
        Ok(())
    }

    #[test]
    fn reject_malformed_streams_and_noncanonical_rows() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let p = &temp.path().join("fit");
        words(p, "ptr", [0, 2])?;
        words(p, "col", [0, 1])?;
        let one = 1f32.to_bits();
        for bad in [0., -0., f32::NAN, f32::INFINITY] {
            words(p, "f32", [one, bad.to_bits()])?;
            assert!(read(p, 2, 256).is_err());
        }
        words(p, "f32", [one, one])?;
        assert_eq!(read(p, 2, 256)?.row(0)?, [(0, 1.), (1, 1.)]);
        for bad in [[1, 0], [1, 1], [0, 2]] {
            words(p, "col", bad)?;
            assert!(read(p, 2, 256).is_err());
        }
        words(p, "col", [0, 1])?;
        for bad in [[0, 2, 1, 2], [1, 1, 1, 2], [0, 0, 0, 3]] {
            words(p, "ptr", bad)?;
            assert!(read(p, 2, 256).is_err());
        }
        words(p, "ptr", [0, 2])?;
        for ext in ["ptr", "col", "f32"] {
            let path = p.with_extension(ext);
            let bytes = fs::read(&path)?;
            for len in [4, 7, 9, 12] {
                let mut bad = bytes.clone();
                bad.resize(len, 1);
                fs::write(&path, bad)?;
                assert!(read(p, 2, 256).is_err());
            }
            fs::write(path, bytes)?;
        }
        Ok(())
    }
}

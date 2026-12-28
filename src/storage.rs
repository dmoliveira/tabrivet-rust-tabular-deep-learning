//! Local, same-filesystem writes. A reader can see only a complete old or new file.
use anyhow::{Context, Result, ensure};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use tempfile::NamedTempFile;

#[cfg(feature = "train")]
pub(crate) mod run;

/// An owned advisory lock. Explicit unlock prevents a pre-exec child from
/// extending the lock lifetime through an inherited file description.
pub(crate) struct Lock(File);

impl Lock {
    #[cfg(feature = "train")]
    pub(crate) fn exclusive(file: File) -> Result<Self> {
        file.try_lock()?;
        Ok(Self(file))
    }

    pub(crate) fn shared(file: File) -> Result<Self> {
        file.try_lock_shared()?;
        Ok(Self(file))
    }

    #[cfg(all(test, unix))]
    pub(crate) fn duplicate_for_test(&self) -> std::io::Result<File> {
        self.0.try_clone()
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        // The file still closes if the explicit unlock fails.
        let _ = self.0.unlock();
    }
}

/// Hash exactly the bytes read or accepted by the destination, including
/// short reads and writes. Buffer *outside* this wrapper for large transfers.
#[derive(Clone)]
pub(crate) struct DigestStream<S> {
    inner: S,
    hash: sha2::Sha256,
}

impl<S> DigestStream<S> {
    pub fn new(inner: S) -> Self {
        Self::with_hash(inner, Default::default())
    }

    pub fn with_hash(inner: S, hash: sha2::Sha256) -> Self {
        Self { inner, hash }
    }

    pub fn finish(self) -> (S, String) {
        use sha2::Digest;
        (self.inner, hex::encode(self.hash.finalize()))
    }
}

impl<R: Read> Read for DigestStream<R> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        use sha2::Digest;
        let n = self.inner.read(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
}

impl<W: Write> Write for DigestStream<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        use sha2::Digest;
        let n = self.inner.write(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Conformal cutoffs, binary rules and temperatures each fit in one page.
pub(crate) fn read_sidecar<T: serde::de::DeserializeOwned>(path: &Path, kind: &str) -> Result<T> {
    let file =
        File::open(path).with_context(|| format!("cannot open {kind} {}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(4097).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 4096, "oversized {kind} file");
    serde_json::from_slice(&bytes).with_context(|| format!("invalid {kind} JSON"))
}

pub(crate) fn atomic<T>(
    path: &Path,
    replace: bool,
    write: impl FnOnce(&mut File) -> Result<T>,
) -> Result<T> {
    #[cfg(feature = "train")]
    if run::active() {
        return write_atomic(path, replace, write)
            .with_context(|| format!("cannot publish {}", path.display()));
    }
    write_atomic(path, replace, write)
}

fn write_atomic<T>(
    path: &Path,
    replace: bool,
    write: impl FnOnce(&mut File) -> Result<T>,
) -> Result<T> {
    #[cfg(feature = "train")]
    run::file(path)?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !replace {
        ensure!(
            !path.try_exists()?,
            "{} exists, choose a new output",
            path.display()
        );
    }
    let mut tmp = NamedTempFile::new_in(dir)
        .with_context(|| format!("cannot create a temporary file in {}", dir.display()))?;
    let result = write(tmp.as_file_mut())?;
    tmp.as_file_mut().flush()?;
    tmp.as_file().sync_all()?;
    #[cfg(feature = "train")]
    run::file(path)?;
    if replace {
        tmp.persist(path)?;
    } else {
        tmp.persist_noclobber(path)?;
    }
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(result)
}

#[cfg(feature = "train")]
pub(crate) fn backup(latest: &Path, previous: &Path) -> Result<()> {
    atomic(previous, true, |file| {
        std::io::copy(&mut File::open(latest)?, file)?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn shared_readers_block_writers_until_the_last_reader_leaves() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("lock");
        File::create(&path)?;
        let first = Lock::shared(File::open(&path)?)?;
        let second = Lock::shared(File::open(&path)?)?;
        let writer = File::options().read(true).write(true).open(&path)?;
        assert!(writer.try_lock().is_err());
        drop(first);
        assert!(writer.try_lock().is_err());
        drop(second);
        writer.try_lock()?;
        assert!(Lock::shared(File::open(&path)?).is_err());
        writer.unlock()?;
        Lock::shared(File::open(&path)?)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn shared_lock_releases_on_error_with_a_duplicate_open() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("lock");
        File::create(&path)?;
        let other = Lock::shared(File::open(&path)?)?;
        let mut inherited = None;
        let failed = (|| -> Result<()> {
            let first = Lock::shared(File::open(&path)?)?;
            inherited = Some(first.0.try_clone()?);
            anyhow::bail!("simulated read failure")
        })();
        assert!(failed.is_err());
        let writer = File::options().read(true).write(true).open(&path)?;
        assert!(writer.try_lock().is_err());
        drop(other);
        writer.try_lock()?;
        drop(inherited);
        assert!(Lock::shared(File::open(&path)?).is_err());
        writer.unlock()?;
        Lock::shared(File::open(&path)?)?;
        Ok(())
    }

    #[test]
    fn failed_write_leaves_committed_bytes_and_no_partial_output() -> Result<()> {
        let d = tempfile::tempdir()?;
        let path = d.path().join("test");
        fs::write(&path, b"committed")?;
        let result: Result<()> = atomic(&path, true, |f| {
            f.write_all(b"broken")?;
            anyhow::bail!("simulated disk error")
        });
        assert!(result.is_err());
        assert_eq!(fs::read(&path)?, b"committed");
        assert_eq!(fs::read_dir(d.path())?.count(), 1);
        assert!(atomic(&path, false, |_| Ok(())).is_err());
        Ok(())
    }
}

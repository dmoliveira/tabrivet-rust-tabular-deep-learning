//! Protect opt-in run writes on the synchronous training/search writer.
//! Worker threads compute gradients; only the invoking thread publishes.
//! Each invocation holds directory identities until it exits, including
//! during input scans, backup rotation and temporary file synchronization.
use anyhow::{Context, Result, ensure};
use same_file::Handle;
use std::{
    cell::RefCell,
    env, fs, io,
    path::{Component, Path, PathBuf},
};

#[cfg(test)]
mod tests;

struct Guard {
    root: PathBuf,
    identity: Handle,
    // Only the active branch is needed: a search visits one fit at a
    // time, and can have thousands of completed sibling directories.
    branch: Vec<(PathBuf, Handle)>,
}

enum Missing {
    Stop,
    Create,
    Reject,
}

fn link(m: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Includes directory junctions and other reparse points.
        m.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        m.is_symlink()
    }
}

impl Guard {
    fn open(root: PathBuf) -> Result<Self> {
        ensure!(
            root.is_absolute() && root.is_dir(),
            "TABRIVET_RUN_ROOT must be an existing absolute directory"
        );
        let identity = Handle::from_path(&root).context("cannot open TABRIVET_RUN_ROOT")?;
        tempfile::Builder::new()
            .prefix(".tabrivet-write-")
            .tempfile_in(&root)
            .context("TABRIVET_RUN_ROOT must be writable")?
            .close()?;
        Ok(Self {
            root,
            identity,
            branch: Vec::new(),
        })
    }

    fn walk(&mut self, dir: &Path, missing: Missing) -> Result<()> {
        let suffix = dir
            .strip_prefix(&self.root)
            .context("write outside TABRIVET_RUN_ROOT")?;
        ensure!(
            Handle::from_path(&self.root).context("lost TABRIVET_RUN_ROOT")? == self.identity,
            "TABRIVET_RUN_ROOT changed during the run"
        );
        let mut current = self.root.clone();
        for (i, part) in suffix.components().enumerate() {
            ensure!(
                matches!(part, Component::Normal(_)),
                "invalid run directory component"
            );
            current.push(part);
            if self.branch.get(i).is_some_and(|(p, _)| p != &current) {
                self.branch.truncate(i);
            }
            let pinned = self.branch.get(i);
            let metadata = match fs::symlink_metadata(&current) {
                Ok(m) => m,
                Err(e) if e.kind() == io::ErrorKind::NotFound && pinned.is_none() => {
                    match missing {
                        Missing::Stop => break,
                        Missing::Reject => return Err(e.into()),
                        Missing::Create => {
                            // Never recursively recreate the mount or a lost ancestor.
                            fs::create_dir(&current)?;
                            fs::symlink_metadata(&current)?
                        }
                    }
                }
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("lost run directory {}", current.display()));
                }
            };
            ensure!(
                metadata.is_dir() && !link(&metadata),
                "expected a directory without symlinks under @run: {}",
                current.display()
            );
            let observed = Handle::from_path(&current)?;
            if let Some((_, prior)) = pinned {
                ensure!(
                    *prior == observed,
                    "run directory changed: {}",
                    current.display()
                );
            } else {
                self.branch.push((current.clone(), observed));
            }
        }
        Ok(())
    }
}

// Scope the guard to one writer, without a process-wide path override or
// changes to public training options. Never hold the borrow across I/O
// callbacks: a checkpoint write can itself publish a tuning receipt.
thread_local! {
    static ACTIVE: RefCell<Option<Guard>> = const { RefCell::new(None) };
}

pub(super) fn active() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        ACTIVE.set(None);
    }
}

fn scoped<T>(
    mut guard: Guard,
    relative: &Path,
    task: impl FnOnce(&Path) -> Result<T>,
) -> Result<T> {
    let dest = guard.root.join(relative);
    guard.walk(&dest, Missing::Stop)?;
    ensure!(!active(), "nested run root");
    ACTIVE.set(Some(guard));
    let _reset = Reset;
    let result = task(&dest)?;
    directory(&dest)?;
    Ok(result)
}

pub(crate) enum Kind {
    Train,
    Tune,
    #[cfg(not(feature = "torch"))]
    MultiBinary {
        decoded: bool,
    },
}

pub(crate) fn within<T>(
    path: &Path,
    kind: Kind,
    task: impl FnOnce(&Path) -> Result<T>,
) -> Result<T> {
    let Ok(relative) = path.strip_prefix("@run") else {
        return task(path);
    };
    ensure!(
        !relative.as_os_str().is_empty()
            && relative.components().all(|c| {
                matches!(c, Component::Normal(_))
                    && c.as_os_str().to_str().is_some_and(|s| {
                        !s.contains([':', '\\', '\''])
                            && !s.chars().any(char::is_control)
                            && !s.ends_with(['.', ' '])
                    })
            }),
        "expected a child path under @run without parent components"
    );
    let result = env::var_os("TABRIVET_RUN_ROOT")
        .context("set TABRIVET_RUN_ROOT to use @run paths")
        .and_then(|root| Guard::open(root.into()))
        .and_then(|guard| scoped(guard, relative, task));
    result.with_context(|| {
        let name = path.display();
        let resume = match kind {
            Kind::Train => format!("tabrivet resume '{name}'"),
            Kind::Tune => format!("tabrivet tune CONFIG --grid GRID --run '{name}' --resume (same recipe, grid and trial count)"),
            #[cfg(not(feature = "torch"))]
            Kind::MultiBinary { decoded } => {
                let monitor = if decoded { " --decoded-rmse SPEC" } else { "" };
                format!("tabrivet multi-binary train CONFIG --run '{name}' --resume{monitor}")
            }
        };
        format!("cannot finish {name}; verify the original volume and inputs, then continue a committed run with {resume}")
    })
}

/// Hold the same exclusive writer lock for either training format.
pub(crate) struct WriterLock(fs::File);

impl Drop for WriterLock {
    fn drop(&mut self) {
        // A child spawned by another thread may briefly retain a duplicate
        // before exec. Close-on-exec alone can delay release after this writer
        // has finished. The file still closes if an explicit unlock fails.
        let _ = self.0.unlock();
    }
}

pub(crate) fn lock(path: &Path, create: bool) -> Result<WriterLock> {
    if create {
        if let Some(dir) = path.parent() {
            parents(dir)?;
        }
        fs::create_dir(path).with_context(|| {
            format!(
                "cannot create run {}. Use a new directory or resume an existing run",
                path.display()
            )
        })?;
    }
    file(&path.join("run.lock"))?;
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(create)
        .truncate(false)
        .open(path.join("run.lock"))
        .context("missing run.lock, expected a TabRivet run")?;
    lock.try_lock()
        .context("run already in use or filesystem locking unavailable")?;
    Ok(WriterLock(lock))
}

pub(crate) fn parents(dir: &Path) -> Result<()> {
    ACTIVE.with_borrow_mut(|active| match active {
        None => Ok(fs::create_dir_all(dir)?),
        Some(guard) => guard
            .walk(dir, Missing::Create)
            .with_context(|| format!("cannot prepare run directory {}", dir.display())),
    })
}

pub(crate) fn directory(dir: &Path) -> Result<()> {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(guard) = active {
            guard
                .walk(dir, Missing::Reject)
                .with_context(|| format!("cannot verify run directory {}", dir.display()))?;
        }
        Ok(())
    })
}

pub(crate) fn file(path: &Path) -> Result<()> {
    if !active() {
        return Ok(());
    }
    directory(path.parent().context("missing run directory")?)?;
    match fs::symlink_metadata(path) {
        Ok(m) => ensure!(
            !link(&m) && m.is_file(),
            "expected a regular run file: {}",
            path.display()
        ),
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

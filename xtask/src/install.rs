//! Only pinned downloads. Verify the complete archive before unpacking and
//! stage each installation on the destination filesystem.
use crate::{build, cargo, run};
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    env::{
        self,
        consts::{ARCH, OS},
    },
    fs::{self, File},
    io::{self, BufReader, Read, Seek},
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

pub fn sha256(mut input: impl Read) -> Result<String> {
    let mut hash = Sha256::new();
    let mut buf = vec![0; 128 * 1024];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hex::encode(hash.finalize()))
}

fn verify(input: impl Read, digest: &str) -> Result<()> {
    let actual = sha256(input)?;
    ensure!(
        actual == digest,
        "SHA-256 mismatch: expected {digest}, got {actual}"
    );
    Ok(())
}

pub fn archive(root: &Path, url: &str, variable: &str, digest: &str) -> Result<File> {
    fetch(url, variable, digest, Some(root))
}

fn tool_archive(url: &str, variable: &str, digest: &str) -> Result<File> {
    fetch(url, variable, digest, None)
}

fn fetch(url: &str, variable: &str, digest: &str, scratch: Option<&Path>) -> Result<File> {
    let mut file = if let Some(path) = env::var_os(variable).filter(|s| !s.is_empty()) {
        let path = if scratch.is_some() {
            crate::datasets::dataset_path(path)?
        } else {
            PathBuf::from(path)
        };
        File::open(&path).with_context(|| format!("opening {path:?}"))?
    } else {
        let agent = ureq::Agent::config_builder()
            .https_only(true)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_global(Some(Duration::from_secs(900)))
            .build()
            .new_agent();
        eprintln!("Fetching {url}");
        let mut archive = match scratch {
            Some(root) => crate::datasets::scratch(root)?,
            None => tempfile::tempfile()?,
        };
        let response = agent.get(url).call().with_context(|| {
            format!("download failed; set {variable} to a verified local archive")
        })?;
        const LIMIT: u64 = 2 << 30;
        let bytes = io::copy(
            &mut response.into_body().into_reader().take(LIMIT + 1),
            &mut archive,
        )?;
        ensure!(bytes <= LIMIT, "archive exceeds 2 GiB");
        archive.rewind()?;
        archive
    };
    verify(&file, digest).with_context(|| format!("checking {url}"))?;
    file.rewind()?;
    Ok(file)
}

fn verify_bike(dir: &Path) -> Result<()> {
    for line in include_str!("../../scripts/bike.sha256").lines() {
        let (hash, name) = line
            .split_once("  data/bike/")
            .context("invalid Bike Sharing manifest")?;
        let path = dir.join(name);
        verify(
            File::open(&path).with_context(|| path.display().to_string())?,
            hash,
        )
        .with_context(|| path.display().to_string())?;
    }
    Ok(())
}

pub fn bike_archive(root: &Path) -> Result<zip::ZipArchive<File>> {
    let file = archive(
        root,
        "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        "BIKE_ARCHIVE",
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    )?;
    Ok(zip::ZipArchive::new(file)?)
}

pub fn bike(dir: &Path) -> Result<()> {
    if dir.try_exists()? {
        verify_bike(dir)
            .context("incomplete or modified Bike Sharing directory; use a fresh path")?;
    } else {
        let parent = dir.parent().context("expected a destination directory")?;
        fs::create_dir_all(parent)?;
        let temp = tempfile::tempdir_in(parent)?;
        let mut zip = bike_archive(temp.path())?;
        let source = temp.path().join("hour.csv");
        io::copy(
            &mut zip.by_name("hour.csv")?,
            &mut File::create_new(&source)?,
        )?;
        let generated = temp.path().join("prepared");
        run(Command::new(build("bike", true)?)
            .arg(source)
            .arg(&generated))?;
        verify_bike(&generated)?;
        fs::rename(generated, dir)?;
    }
    println!(
        "Verified Bike Sharing in {}. Source and attribution: docs/evaluation.md",
        dir.display()
    );
    Ok(())
}

pub fn mdbook() -> Result<PathBuf> {
    if let Some(path) = env::var_os("MDBOOK").filter(|s| !s.is_empty()) {
        return Ok(path.into());
    }
    let (platform, hash) = match (OS, ARCH) {
        ("macos", "aarch64") => (
            "aarch64-apple-darwin",
            "03e8a6d8b13a2971e0b3280affd03b388373c1485e26f73407c3a76b0b1838df",
        ),
        ("linux", "x86_64") => (
            "x86_64-unknown-linux-gnu",
            "3f28de05dafca9d0f2eab99c662116b0e37b89b1d96a08f8f430b9eeae958cd7",
        ),
        _ => bail!("set MDBOOK to the path of mdBook 0.5.4"),
    };
    let name = format!("mdbook-v0.5.4-{platform}");
    let bin = Path::new(".deps/bin").join(&name);
    if !bin.is_file() {
        fs::create_dir_all(".deps/bin")?;
        let work = tempfile::tempdir_in(".deps")?;
        let url =
            format!("https://github.com/rust-lang/mdBook/releases/download/v0.5.4/{name}.tar.gz");
        let file = tool_archive(&url, "MDBOOK_ARCHIVE", hash)?;
        tar::Archive::new(flate2::read::GzDecoder::new(file)).unpack(work.path())?;
        fs::rename(work.path().join("mdbook"), &bin)?;
    }
    Ok(bin)
}

fn installed(dir: &Path, hash: &str) -> Result<bool> {
    if !dir.try_exists()? {
        fs::create_dir_all(".deps")?;
        return Ok(false);
    }
    ensure!(
        fs::read_to_string(dir.join(".archive-sha256"))?.trim() == hash,
        "unknown installation in {}; move it aside first",
        dir.display()
    );
    Ok(true)
}

fn publish(source: &Path, dir: &Path, hash: &str) -> Result<()> {
    fs::write(source.join(".archive-sha256"), format!("{hash}\n"))?;
    fs::rename(source, dir)?;
    Ok(())
}

pub fn lean() -> Result<()> {
    let version = "4.36.0";
    ensure!(
        include_str!("../../proofs/lean-toolchain").trim()
            == format!("leanprover/lean4:v{version}"),
        "update Lean toolchain and digests together"
    );
    let (platform, hash) = match (OS, ARCH) {
        ("macos", "aarch64") => (
            "darwin_aarch64",
            "49acada8749ad1343eff1224a3d2510ac61ed53363d37b5e738e8c587e7deabd",
        ),
        ("linux", "x86_64") => (
            "linux",
            "2b7ab1ed8b92d2e6abfaf41344823b510064dbc9c0260cac73eb496ab2dea6eb",
        ),
        _ => bail!("install proofs/lean-toolchain and put lean on PATH"),
    };
    let dir = Path::new(".deps/lean");
    if !installed(dir, hash)? {
        let work = tempfile::tempdir_in(".deps")?;
        let name = format!("lean-{version}-{platform}");
        let url = format!(
            "https://github.com/leanprover/lean4/releases/download/v{version}/{name}.tar.zst"
        );
        let file = tool_archive(&url, "LEAN_ARCHIVE", hash)?;
        let decoder = ruzstd::decoding::StreamingDecoder::new(BufReader::new(file))?;
        tar::Archive::new(decoder).unpack(work.path())?;
        let extracted = work.path().join(name);
        ensure!(
            extracted.join("bin/lean").is_file(),
            "missing Lean executable"
        );
        publish(&extracted, dir, hash)?;
    }
    run(Command::new(dir.join("bin/lean")).arg("--version"))
}

pub fn torch() -> Result<()> {
    let (name, hash) = match (OS, ARCH) {
        ("macos", "aarch64") => (
            "libtorch-macos-arm64-2.15.0.zip",
            "9fb883c4defb251733a068c6776bc9937e5a20543ed9d5d9c88a395c287a6b70",
        ),
        ("linux", "x86_64") => (
            "libtorch-shared-with-deps-2.15.0%2Bcpu.zip",
            "f26d7550019005bac238fec4ae316b220b006cfcca29b40d7313c50f26875f60",
        ),
        ("windows", "x86_64") => (
            "libtorch-win-shared-with-deps-2.15.0%2Bcpu.zip",
            "390bdedd984c71c6b8120a99f7179269f8c17c4d53a3b00c76c73915eba5412f",
        ),
        _ => bail!("set LIBTORCH to an existing LibTorch 2.15.0 directory"),
    };
    let dir = Path::new(".deps/libtorch");
    if !installed(dir, hash)? {
        let work = tempfile::tempdir_in(".deps")?;
        let url = format!("https://download.pytorch.org/libtorch/cpu/{name}");
        let file = tool_archive(&url, "LIBTORCH_ARCHIVE", hash)?;
        zip::ZipArchive::new(file)?.extract(work.path())?;
        publish(&work.path().join("libtorch"), dir, hash)?;
    }
    ensure!(dir.join("lib").is_dir(), "missing LibTorch libraries");
    if cfg!(windows) {
        prepare_msvc(Path::new(".deps/torch-sys-0.27.0-msvc"))?;
        println!("In PowerShell: $env:Path = \"$PWD\\.deps\\libtorch\\lib;$env:Path\"");
    }
    println!("LibTorch 2.15.0 ready in {}", dir.display());
    Ok(())
}

// MSVC treats a line starting with `module` as a C++20 module declaration.
// Only change the return type spelling in a checked, local override.
fn prepare_msvc(destination: &Path) -> Result<()> {
    let output = cargo()
        .args([
            "metadata",
            "--locked",
            "--format-version",
            "1",
            "--features",
            "torch",
            "--filter-platform",
            "x86_64-pc-windows-msvc",
        ])
        .stderr(std::process::Stdio::inherit())
        .output()?;
    ensure!(output.status.success(), "cannot locate locked dependencies");
    let metadata: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let mut bindings = metadata["packages"]
        .as_array()
        .context("missing packages")?
        .iter()
        .filter(|p| p["name"] == "torch-sys" && p["version"] == "0.27.0");
    let manifest = bindings
        .next()
        .and_then(|p| p["manifest_path"].as_str())
        .context("review torch-sys version")?;
    ensure!(bindings.next().is_none(), "ambiguous torch-sys package");
    let src = Path::new(manifest)
        .parent()
        .context("missing package directory")?;
    let work = tempfile::tempdir_in(destination.parent().context("missing override directory")?)?;
    for item in ["Cargo.toml", "build.rs", "src", "libtch"] {
        copy(&src.join(item), &work.path().join(item))?;
    }
    for (file, hash) in [
        (
            "torch_api.h",
            "b5120b143c396a0ed0c1ca19f3cad1dbe2b605351e2ab5eba2b536e17131bb97",
        ),
        (
            "torch_api.cpp",
            "3b416a34ff5a6dda9ec6e88ef8e6e8735228e2501ec3c2a01919d93217eaccea",
        ),
    ] {
        let path = work.path().join("libtch").join(file);
        let text = fs::read_to_string(&path)?;
        verify(text.as_bytes(), hash).with_context(|| format!("review MSVC fix for {file}"))?;
        ensure!(
            text.matches("\nmodule atm_").count() == 5,
            "unexpected declarations in {file}"
        );
        fs::write(path, text.replace("\nmodule atm_", "\n::module atm_"))?;
    }
    if destination.try_exists()? {
        verify_copy(work.path(), destination)?;
    } else {
        fs::rename(work.path(), destination)?;
    }
    Ok(())
}

fn copy(src: &Path, dest: &Path) -> Result<()> {
    if src.is_dir() {
        fs::create_dir(dest)?;
        for entry in fs::read_dir(src)? {
            let entry = entry?;
            copy(&entry.path(), &dest.join(entry.file_name()))?;
        }
    } else {
        fs::copy(src, dest)?;
    }
    Ok(())
}

fn verify_copy(source: &Path, destination: &Path) -> Result<()> {
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let dest = destination.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            verify_copy(&entry.path(), &dest)?;
        } else {
            ensure!(
                fs::read(entry.path())? == fs::read(&dest)?,
                "unexpected local override: {}",
                dest.display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires the complete locked Cargo cache for Windows"]
    fn msvc_override_is_reusable() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("override");
        super::prepare_msvc(&path)?;
        super::prepare_msvc(&path)
    }
}

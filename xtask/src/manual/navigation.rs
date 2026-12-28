//! mdBook 0.5.4 uses an empty unload handler to disable the back/forward
//! cache. Chromium now rejects it. Retire this step when updating mdBook.
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};

const ORIGINAL: &str = "book-609e4cb8.js";
pub(super) const SCRIPT: &str = "book-2e309a5e.js";
const HANDLER: &str = "// Fix back button cache problem\nwindow.onunload = function() { };\n\n";

fn without_handler(source: &str) -> Result<String> {
    let (before, after) = source
        .split_once(HANDLER)
        .context("review mdBook's unload handler")?;
    let result = format!("{before}{after}");
    ensure!(!result.contains("onunload"), "unexpected unload handler");
    Ok(result)
}

pub(super) fn prepare(book: &Path) -> Result<()> {
    let old = book.join(ORIGINAL);
    let source = fs::read_to_string(&old).context("review the mdBook 0.5.4 script")?;
    ensure!(
        sha256(source.as_bytes())?
            == "609e4cb80f92aa954a3f48869c751f6f8848433604f1297bb70fde0e3e58a569",
        "unexpected mdBook script"
    );
    let script = without_handler(&source)?;
    // Match mdBook's content-addressed name so returning readers get the fix.
    let digest = sha256(script.as_bytes())?;
    ensure!(
        SCRIPT == format!("book-{}.js", &digest[..8]),
        "stale script name"
    );
    fs::write(book.join(SCRIPT), script)?;
    fs::remove_file(old)?;
    Ok(())
}

pub(super) fn update(html: &mut String) -> Result<()> {
    let tag = format!(r#"<script src="{ORIGINAL}"></script>"#);
    ensure!(
        html.matches(&tag).count() == 1,
        "expected one mdBook script"
    );
    *html = html.replacen(&tag, &format!(r#"<script src="{SCRIPT}"></script>"#), 1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_only_the_pinned_handler_and_update_the_script_tag() -> Result<()> {
        let src = format!("before\n{HANDLER}after\n");
        assert_eq!(without_handler(&src)?, "before\nafter\n");
        assert!(without_handler("unknown").is_err());
        assert!(without_handler(&src.repeat(2)).is_err());
        let mut html = format!(r#"<code>{ORIGINAL}</code><script src="{ORIGINAL}"></script>"#);
        assert!(update(&mut html.repeat(2)).is_err());
        update(&mut html)?;
        assert_eq!(
            html,
            format!(r#"<code>{ORIGINAL}</code><script src="{SCRIPT}"></script>"#)
        );
        assert!(update(&mut html).is_err());
        Ok(())
    }
}

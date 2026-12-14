//! Common output rules for standalone report graphics.
use anyhow::Result;
use std::{io::Write, path::Path};

/// Escape plain text for XML text nodes.
pub(crate) fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Don't round a small tail away at either end of a probability scale.
pub(crate) fn percent_text(x: f64) -> String {
    if x > 0. && x < 0.0001 {
        "<0.01%".into()
    } else if x > 0.9999 && x < 1. {
        ">99.99%".into()
    } else {
        format!("{:.2}%", x * 100.)
    }
}

pub(crate) fn percent(x: f64) -> String {
    escape(&percent_text(x))
}

pub(crate) fn save(path: &Path, svg: &str) -> Result<()> {
    crate::storage::atomic(path, false, |file| Ok(file.write_all(svg.as_bytes())?))
}

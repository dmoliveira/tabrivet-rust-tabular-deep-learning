//! Common output rules for standalone report graphics.
use anyhow::Result;
use std::{io::Write, path::Path};

/// Escape plain text for XML text nodes.
pub(crate) fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Escape a short axis label. Reserve more room for wide characters and
/// distinguish abbreviated names with a one-based position.
pub(crate) fn label(name: &str, i: usize) -> String {
    let mut width = 0;
    let short: String = name
        .chars()
        .take_while(|c| {
            width += if c.is_ascii() { 1 } else { 2 };
            width <= 12
        })
        .collect();
    if short.len() == name.len() {
        escape(name)
    } else {
        let prefix: String = short
            .chars()
            .take(if short.is_ascii() { 7 } else { 3 })
            .collect();
        format!("{}… #{}", escape(&prefix), i + 1)
    }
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

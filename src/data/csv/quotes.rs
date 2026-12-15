//! csv-core tolerates malformed quotes. Check the consumed raw bytes for
//! strict scans, carrying the field state across input buffer boundaries.
use anyhow::{Result, bail, ensure};

pub(super) enum Quotes {
    Start,
    Bare,
    Quoted,
    AfterQuote,
}

impl Quotes {
    pub(super) fn check(&mut self, mut bytes: &[u8], offset: u64) -> Result<()> {
        use Quotes::*;
        if offset == 0 {
            bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
        }
        for &byte in bytes {
            *self = match (&*self, byte) {
                (Quoted, b'"') => AfterQuote,
                (Quoted, _) => Quoted,
                (_, b',' | b'\r' | b'\n') => Start,
                (Start | AfterQuote, b'"') => Quoted,
                (Bare, b'"') | (AfterQuote, _) => bail!("invalid CSV quoting"),
                _ => Bare,
            };
        }
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<()> {
        ensure!(!matches!(self, Self::Quoted), "unterminated CSV quote");
        Ok(())
    }
}

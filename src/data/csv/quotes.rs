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
        // Most numeric records contain no quotes. Outside a quoted field
        // only the last byte then determines whether a quote in the next
        // buffer can begin a new field. AfterQuote still needs the full check.
        if matches!(self, Start | Bare) && !bytes.contains(&b'"') {
            if let Some(last) = bytes.last() {
                *self = match last {
                    b',' | b'\r' | b'\n' => Start,
                    _ => Bare,
                };
            }
            return Ok(());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoting_is_independent_of_input_boundaries() {
        for (bytes, valid) in [
            ("12,34,\"a,b\",56", true),
            ("123\"4\",56", false),
            ("12,\"34\"x,56", false),
            ("12,\"34\"\"5\",6", true),
            ("12,\"34\r\n5\",6", true),
            ("12,34,\"56", false),
        ] {
            for i in 0..=bytes.len() {
                for j in i..=bytes.len() {
                    let mut state = Quotes::Start;
                    let result = state
                        .check(&bytes.as_bytes()[..i], 0)
                        .and_then(|_| state.check(&bytes.as_bytes()[i..j], i as u64))
                        .and_then(|_| state.check(&bytes.as_bytes()[j..], j as u64))
                        .and_then(|_| state.finish());
                    assert_eq!(result.is_ok(), valid, "{bytes:?} split at {i} and {j}");
                }
            }
        }
    }
}

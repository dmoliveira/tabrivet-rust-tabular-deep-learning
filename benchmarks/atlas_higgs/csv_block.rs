//! Match the bounded pandas export, including NumPy's float32 exponent spelling.
use super::WIDTH;
use std::io::{Error, ErrorKind, Read, Result, Write};

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

fn feature(out: &mut impl Write, buf: &mut ryu::Buffer, x: f32) -> Result<()> {
    if !(-8.0..=8.0).contains(&x) {
        return Err(invalid("expected finite clipped feature"));
    }
    let text = buf.format_finite(x);
    // NumPy compares against 10^-4 in double precision, before rounding
    // to decimal. The nearest f32 to 10^-4 lies just below that threshold.
    if x == 0.0 || f64::from(x.abs()) >= 1e-4 {
        return out.write_all(text.as_bytes());
    }
    if let Some((mantissa, exp)) = text.split_once("e-") {
        out.write_all(mantissa.as_bytes())?;
        out.write_all(if exp.len() == 1 { b"e-0" } else { b"e-" })?;
        return out.write_all(exp.as_bytes());
    }
    // Ryū still writes these small numbers with a leading "0.".
    if x.is_sign_negative() {
        out.write_all(b"-")?;
    }
    let decimal = &text.trim_start_matches('-')[2..];
    let digits = decimal.trim_start_matches('0').as_bytes();
    let exponent = decimal.len() - digits.len() + 1;
    out.write_all(&digits[..1])?;
    if digits.len() > 1 {
        out.write_all(b".")?;
        out.write_all(&digits[1..])?;
    }
    write!(out, "e-{exponent:02}")
}

pub(super) fn write(
    input: &mut impl Read,
    out: &mut impl Write,
    rows: usize,
    header: bool,
) -> Result<()> {
    if !(1..=100_000).contains(&rows) {
        return Err(invalid("expected one bounded HIGGS block"));
    }
    if header {
        out.write_all(b"target")?;
        for i in 0..WIDTH {
            write!(out, ",x{i}")?;
        }
        out.write_all(b"\n")?;
    }
    let mut buf = ryu::Buffer::new();
    let mut bytes = [0; (WIDTH + 1) * 4];
    for _ in 0..rows {
        input.read_exact(&mut bytes)?;
        let (label, features) = bytes.as_chunks::<4>().0.split_first().unwrap();
        match f32::from_ne_bytes(*label) {
            0.0 => out.write_all(b"0")?,
            1.0 => out.write_all(b"1")?,
            _ => return Err(invalid("expected binary label")),
        }
        for value in features {
            out.write_all(b",")?;
            feature(out, &mut buf, f32::from_ne_bytes(*value))?;
        }
        out.write_all(b"\n")?;
    }
    if input.read(&mut [0])? != 0 {
        return Err(invalid("trailing HIGGS data"));
    }
    Ok(())
}

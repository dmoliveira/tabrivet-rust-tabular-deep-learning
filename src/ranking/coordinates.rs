//! Coordinate payload for a labeled reference. Norms are derived on load.
use super::{Coordinates, CosineIndex, IndexBuilder, IndexPrecision, model};
use anyhow::{Result, ensure};
use std::io::{Read, Write};

impl CosineIndex {
    pub(crate) fn write_coordinates(&self, writer: &mut impl Write) -> Result<()> {
        match &self.vectors {
            Coordinates::F32(v) => {
                for x in v {
                    writer.write_all(&x.to_le_bytes())?;
                }
            }
            Coordinates::Int8(v) => {
                for x in v {
                    writer.write_all(&x.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn read_coordinates(
        reader: &mut impl Read,
        rows: usize,
        width: usize,
        precision: IndexPrecision,
        pool: model::Pool,
    ) -> Result<Self> {
        let mut builder = IndexBuilder::new(width, precision, pool)?;
        // The loader has already checked the tensor shapes and byte budget.
        builder.0.norms.try_reserve_exact(rows)?;
        match &mut builder.0.vectors {
            Coordinates::F32(v) => v.try_reserve_exact(rows * width)?,
            Coordinates::Int8(v) => v.try_reserve_exact(rows * width)?,
        }
        let mut row = vec![0.; width];
        for _ in 0..rows {
            match precision {
                IndexPrecision::F32 => {
                    for x in &mut row {
                        let mut bytes = [0; 4];
                        reader.read_exact(&mut bytes)?;
                        *x = f32::from_le_bytes(bytes);
                    }
                }
                IndexPrecision::Int8 => {
                    // Every quantized row has max absolute code 127. Feeding
                    // these integers through the builder reproduces each code.
                    let mut max = 0u8;
                    for x in &mut row {
                        let mut byte = [0];
                        reader.read_exact(&mut byte)?;
                        let code = i8::from_le_bytes(byte);
                        max = max.max(code.unsigned_abs());
                        *x = f32::from(code);
                    }
                    ensure!(max == 127, "invalid int8 reference row");
                }
            }
            builder.push(&row)?;
        }
        builder.finish()
    }
}

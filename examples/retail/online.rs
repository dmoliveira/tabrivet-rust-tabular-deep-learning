//! Share the original projection matrix with a Float32 index. Int8 needs
//! the original weights as well as its rounded codes.
use anyhow::Result;
use tabrivet::{IndexPrecision, matrix::CsrMatrix, ranking::SparseCosineIndex};

pub struct Products {
    pub index: SparseCosineIndex,
    pub(super) original: Option<CsrMatrix>,
}

impl Products {
    pub fn new(items: CsrMatrix, precision: IndexPrecision) -> Result<Self> {
        let (index, original) = match precision {
            IndexPrecision::F32 => (SparseCosineIndex::new(items)?, None),
            IndexPrecision::Int8 => (SparseCosineIndex::quantized(&items)?, Some(items)),
        };
        Ok(Self { index, original })
    }

    pub fn vectors(&self) -> &CsrMatrix {
        self.index
            .float_items()
            .or(self.original.as_ref())
            .expect("either the index or the catalog holds the original weights")
    }
}

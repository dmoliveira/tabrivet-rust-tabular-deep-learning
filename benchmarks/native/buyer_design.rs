//! Frozen cohorts and retrieval limits shared by the hybrid-age and
//! buyer-BM25 protocols. The date is a day offset from 1 December 2010.
pub const LINKS: usize = 10;
pub const TERMS: usize = 16_384;
pub const CONSTANT: u16 = 60;
pub const FINAL: u32 = 304;
pub const HORIZON: u32 = 61;

#[derive(Clone, Copy, clap::ValueEnum, PartialEq, Eq)]
pub enum Cohort {
    All,
    Incoming,
}

impl Cohort {
    pub fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Incoming => "incoming",
        }
    }
}

//! The order of the four lists is part of the shopper trace format.
use clap::ValueEnum;

pub const LINKS: usize = 10;
pub const TERMS: usize = 16_384;
pub const CONSTANT: u16 = 60;
pub const PASSES: usize = 10;
pub const WINDOWS: [u32; 3] = [121, 182, 243];
pub const FINAL: u32 = 304;
pub const HORIZON: u32 = 61;

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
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

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum Rule {
    Count,
    Both,
    Text,
    Buyers,
}

pub const RULES: [Rule; 4] = [Rule::Count, Rule::Both, Rule::Text, Rule::Buyers];

impl Rule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Both => "both",
            Self::Text => "text",
            Self::Buyers => "buyers",
        }
    }
}

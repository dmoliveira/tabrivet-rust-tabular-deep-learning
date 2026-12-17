//! The order of the four lists is part of the shopper trace format.
pub use super::buyer_design::{CONSTANT, Cohort, FINAL, HORIZON, LINKS, TERMS};
use clap::ValueEnum;

pub const PASSES: usize = 10;
pub const WINDOWS: [u32; 3] = [121, 182, 243];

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

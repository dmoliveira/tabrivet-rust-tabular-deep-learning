//! One order for both allocation and latency studies. A numeric regression
//! has no temperature or shortlist; the measured builds predate dense top-k.
use super::Dataset;

impl Dataset {
    pub(super) fn answers(self) -> impl Iterator<Item = (bool, u64)> {
        let k = match self {
            Self::Airfoil => 0,
            Self::Spam => 1,
            Self::Digits => 3,
        };
        [(false, 0), (false, k), (true, 0), (true, k)]
            .into_iter()
            .take(if k == 0 { 1 } else { 4 })
    }
}

pub(super) fn batches(k: u64) -> impl Iterator<Item = (&'static str, usize)> {
    [
        ("row", 1),
        ("rows", 1),
        ("dense", 1),
        ("csr", 1),
        ("rows", 32),
        ("dense", 32),
        ("csr", 32),
    ]
    .into_iter()
    .filter(move |&(route, _)| k == 0 || route != "dense")
}

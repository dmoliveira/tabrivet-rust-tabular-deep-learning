//! Anchors fixed by the independent CSV reference in csr-cosine-protocol.md.
use serde::Serialize;

pub const CUTOFF: u32 = 304;
pub const K: usize = 50;
pub const BUDGET: usize = 64 << 20;
pub const PRECISIONS: [&str; 2] = ["f32", "int8"];

#[derive(Serialize)]
pub struct Case {
    pub items: usize,
    pub width: usize,
    pub product_nnz: usize,
    pub shoppers: usize,
    pub profile_nnz: usize,
    pub active: usize,
    pub eligible_pairs: usize,
    pub minimum: usize,
    pub results: usize,
    pub passes: usize,
    pub products_sha256: &'static str,
    pub profiles_sha256: &'static str,
    pub eligible_sha256: &'static str,
    pub answers_sha256: [&'static str; 2],
}

pub static CASES: [Case; 2] = [
    Case {
        items: 128,
        width: 233,
        product_nnz: 581,
        shoppers: 3351,
        profile_nnz: 111212,
        active: 126,
        eligible_pairs: 385429,
        minimum: 10,
        results: 167415,
        passes: 4,
        products_sha256: "066e7a2e0984b5a3499b64775406a32ed26f066653e11cf608ff353071dac5db",
        profiles_sha256: "0c0614e56c72fd356e97d1b13bd3369cfa59f68fe5aacf9e3b3a3bb5b11dcacb",
        eligible_sha256: "93f5a4473682140924a62149fac3883f69b3dec7620dd16d5ca93c770cf949f6",
        answers_sha256: [
            "e6b768cd12173ec9e31e13a39b156c7e888db6a00ed5ecbe011bdd7fed9fa916",
            "4624bdd8d6dd0fe95339ffc88ab8b43dea0568b710349e7d3bf67bf9fcba7b6c",
        ],
    },
    Case {
        items: 2877,
        width: 1808,
        product_nnz: 12764,
        shoppers: 3602,
        profile_nnz: 361977,
        active: 1551,
        eligible_pairs: 5447715,
        minimum: 636,
        results: 180100,
        passes: 1,
        products_sha256: "b8cf48af27962d06b38d55c90816158a5a3f765d518d2b166148bc67dbb83454",
        profiles_sha256: "229bd39ff4f7ff8ad51240cb1324a535d17ab9a7e729203cca08a9bc4b9bb20b",
        eligible_sha256: "7f4de67314a427fe12ca18d38a9a4416c99dd20c2407e880501a7b941d0ea37d",
        answers_sha256: [
            "abac2f4d5fcbc44270e7d0738924ce39faef9fefb27f00aacbedead6a65955ec",
            "61457bb58187dd88ae7cc120123eef5bdd39737bb72c78b3343a909d960db9f1",
        ],
    },
];

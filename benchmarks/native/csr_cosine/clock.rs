//! One precomputed query, from eligibility merge to consuming the ranked list.
use super::{
    call_clock::{measure, ns},
    inputs::{self, K, Requests},
};
use anyhow::{Result, ensure};
use serde_json::json;
use sha2::Sha256;
use std::{hint::black_box, time::Instant};
use tabrivet::{ProcessMemory, matrix::CsrMatrix, ranking::SparseCosineSession};

pub fn consume(hits: &[(usize, f64)], hash: Option<&mut Sha256>) -> usize {
    if let Some(hash) = hash {
        inputs::record(hash, hits)
    } else {
        black_box(hits).len()
    }
}

pub struct Run<'a> {
    pub requests: Requests<'a>,
    pub passes: usize,
    pub histogram: bool,
    pub load_ns: u64,
    pub start: Instant,
    // The original Dense/CSR report counted both ID lists. The inverted
    // study budgets the active list separately from one caller's workspace.
    pub include_active: bool,
}

impl Run<'_> {
    pub fn sparse(
        &self,
        index_bytes: usize,
        profiles: &CsrMatrix,
        mut session: SparseCosineSession<'_>,
    ) -> Result<()> {
        let bytes = session.buffer_bytes();
        self.measure(
            index_bytes,
            profiles.summary().sparse_bytes,
            bytes,
            |i, ids, hash| {
                let hits = session.search_within(profiles.row(i)?, ids)?;
                Ok(consume(hits, hash))
            },
        )?;
        ensure!(session.buffer_bytes() == bytes, "workspace grew");
        Ok(())
    }

    pub fn measure(
        &self,
        index_bytes: usize,
        profile_bytes: usize,
        session_bytes: usize,
        mut search: impl FnMut(usize, &[usize], Option<&mut Sha256>) -> Result<usize>,
    ) -> Result<()> {
        let case = self.requests.case;
        ensure!(self.passes == case.passes, "wrong pass count");
        let mut ids = Vec::with_capacity(case.active);
        let setup_ns = ns(self.start);
        let mut call = |i, hash: Option<&mut Sha256>| {
            self.requests.eligible(i, &mut ids)?;
            let hits = search(i, &ids, hash)?;
            ensure!(hits == K.min(ids.len()), "wrong result count for row {i}");
            Ok(hits)
        };
        let start = Instant::now();
        call(0, None)?;
        let first_ns = ns(start);
        let mut output = self.requests.verify(|i, hash| call(i, Some(hash)))?;
        let rows: Vec<_> = (0..case.shoppers).collect();
        let mut results = 0;
        let mut timing = measure(&rows, case.passes, self.histogram, |&i| {
            results += call(i, None)?;
            Ok(())
        })?;
        ensure!(
            results == case.passes * case.results,
            "incomplete timed pass"
        );
        ensure!(ids.capacity() == case.active);
        let id_bytes = ids.capacity() * size_of::<usize>() * (1 + usize::from(self.include_active));
        output["index_bytes"] = index_bytes.into();
        output["profile_bytes"] = profile_bytes.into();
        output["session_bytes"] = session_bytes.into();
        output["id_bytes"] = id_bytes.into();
        timing["buffer_bytes"] = (id_bytes + session_bytes).into();
        timing["load_ns"] = self.load_ns.into();
        timing["setup_ns"] = setup_ns.into();
        timing["first_ns"] = first_ns.into();
        timing["output"] = output;
        timing["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
        println!("{timing}");
        Ok(())
    }
}

//! Both projection builds use the same 55 untimed requests as the scratch
//! study. Only the frozen subset gets clocks. Never infer the experiment,
//! order or primary case from a submitted archive.
use super::{Dataset, FILE, Request, SIDES, WORKER, calls, digest, plan, sha256, valid_hash};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

const RESIDUAL: &str = include_str!("../../../../../../benchmarks/residual-speed-protocol.md");
const PROTOCOL: &str = "e16e3b5f3fa855ae459f6788a369b20d4360bc03e3a96a81abe15dcca582b4ea";
const PATCH: &str = "6ae60f1a4c43f65ae803e19962447c674634f9bb27ac2fc71196108de271c77c";

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Experiment {
    Reuse,
    Residual,
}

impl Experiment {
    pub(super) fn sides(self) -> &'static [&'static str; 2] {
        match self {
            Self::Reuse => &SIDES,
            Self::Residual => &["generic", "fixed"],
        }
    }

    pub(super) fn file(self) -> &'static str {
        match self {
            Self::Reuse => FILE,
            Self::Residual => "residual-speed.json.gz",
        }
    }

    pub(super) fn indices(self) -> Vec<usize> {
        match self {
            Self::Reuse => (0..55).collect(),
            Self::Residual => [2].into_iter().chain(7..=30).chain([53]).collect(),
        }
    }

    pub(super) fn totals(self) -> (usize, usize) {
        match self {
            Self::Reuse => (9_871_872, 22_960_128),
            Self::Residual => (5_038_848, 11_892_480),
        }
    }

    pub(super) fn primary(self, w: &Request) -> bool {
        w.dataset == Dataset::Spam
            && w.scaled
            && (w.route, w.batch, w.k)
                == match self {
                    Self::Reuse => ("dense", 1, 0),
                    Self::Residual => ("rows", 32, 1),
                }
    }

    pub(super) fn plan(self) -> Result<Value> {
        if self == Self::Reuse {
            return plan();
        }
        let patch = include_bytes!("../../../../../../benchmarks/native/residual48.patch");
        ensure!(
            sha256(RESIDUAL.as_bytes())? == PROTOCOL && sha256(&patch[..])? == PATCH,
            "changed residual protocol or candidate"
        );
        Ok(json!({
            "protocol_sha256":PROTOCOL, "source_sha256":WORKER, "sides":self.sides(),
            "revision":"3c555fa61e269db79ebb6587a279885c1e3da2ef",
            "trees":["d3b8d316c70d830cf90f249e35e1fa16a4b49651","2d5ae8b5a4c84756ab73873c4f18ad6e4a51c298"],
            "patch_sha256":PATCH, "timed_indices":self.indices(),
            "threads":1, "reference_batch":512, "warmup":0, "pairs":6,
            "passes":{"1":64,"32":128}
        }))
    }

    pub(super) fn check_sources(self) -> Result<()> {
        if self == Self::Residual {
            let mut count = 0;
            for line in RESIDUAL.lines() {
                if let Some((pin, path)) = line.split_once("  ")
                    && valid_hash(pin)
                {
                    ensure!(digest(Path::new(path))? == pin, "changed {path}");
                    count += 1;
                }
            }
            ensure!(count == 10, "missing common source pins");
        }
        Ok(())
    }

    pub(super) fn decision(self, workloads: &[Value], primary: usize) -> Value {
        let mut result = calls::batch_decision(workloads, primary);
        if self == Self::Residual {
            let affected = workloads
                .iter()
                .filter(|w| w["dataset"] == "spam" && w["qualified"] == true)
                .count();
            let clear = ["warm_flags", "p99_flags", "peak_flags", "peak_unavailable"]
                .iter()
                .all(|&flag| result[flag] == 0);
            result["affected_qualified"] = affected.into();
            result["adopt"] = (result["primary_passed"] == true && affected >= 12 && clear).into();
        }
        result
    }
}

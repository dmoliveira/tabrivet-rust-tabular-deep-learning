//! Load exactly one fixture. Prepare owned rows and the reference outside
//! the allocator regions. In the timing study, only the separate verification
//! processes need the full-distribution forward and both CSV layouts.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};
use tabrivet::{
    Backend, ClassScore, ClassSession, Ensemble, Prediction, Predictor, Row, Temperature,
    TemperatureScaled,
    matrix::{CsrMatrix, DenseMatrix},
};

pub const PLAN: &str = include_str!("../../class-session-protocol.md");
pub const SHARED: &str = include_str!("../../shared-scratch-protocol.md");

pub fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[derive(clap::Parser)]
pub struct Args {
    /// Original validation file, or the selection file for a scaled model.
    input: PathBuf,
    /// One network or three independent models in seed order 42, 7, 123.
    #[arg(long = "model", required = true)]
    models: Vec<PathBuf>,
    /// Temperature for a single three-head shared file.
    #[arg(long)]
    temperature: Option<PathBuf>,
    /// Require the original model identities, sidecars and both output CSVs.
    #[arg(long)]
    pub pinned: bool,
    /// Check references and both APIs without collecting allocator results.
    #[arg(long)]
    pub verify_only: bool,
}

pub enum Service<'a> {
    Solo(&'a Predictor),
    Mean(&'a Ensemble),
    Scaled(TemperatureScaled<'a>),
}

pub struct Fixture<'a> {
    pub service: Service<'a>,
    pub encoder: &'a Predictor,
    pub rows: Vec<Row<'a>>,
    pub k: usize,
    pub expected: Vec<ClassScore>,
    pub identity: Value,
}

impl Args {
    pub fn with_fixture<T>(
        &self,
        full_reference: bool,
        run: impl FnOnce(Fixture<'_>) -> Result<T>,
    ) -> Result<T> {
        ensure!(
            !self.pinned || full_reference,
            "pins require full verification"
        );
        let (single, mean, temperature);
        let (encoder, service, mode) = match (self.models.as_slice(), &self.temperature) {
            ([path], None) => {
                single = Predictor::load(path, Backend::Cpu)?;
                (&single, Service::Solo(&single), "solo")
            }
            ([_, _, _], None) => {
                mean = Ensemble::load(&self.models)?;
                let first = &mean.resident_members().unwrap()[0];
                (first, Service::Mean(&mean), "mean")
            }
            ([path], Some(sidecar)) => {
                single = Predictor::load(path, Backend::Cpu)?;
                temperature = Temperature::load(sidecar)?;
                let view = single.temperature_scaled(&temperature)?;
                (&single, Service::Scaled(view), "scaled")
            }
            _ => anyhow::bail!("expected a solo, mean or scaled classifier"),
        };
        let p = encoder.profile();
        let scaled = self.temperature.is_some();
        let (name, n, k, channels, width, blocks) = match (p.schema.classes, scaled) {
            (None, _) => ("spam", if scaled { 425 } else { 875 }, 1, 114, 48, 1),
            (Some(10), _) => ("digits", if scaled { 364 } else { 769 }, 3, 128, 96, 2),
            (Some(17), false) => ("msnbc", 37_053, 3, 103, 32, 1),
            _ => anyhow::bail!("unexpected fixture"),
        };
        ensure!(
            p.inputs() == channels
                && p.model.width == width
                && p.model.blocks == blocks
                && p.model.shared_members == if scaled { 3 } else { 1 },
            "wrong classifier architecture"
        );
        let plan = if scaled { SHARED } else { PLAN };
        let pin = |file: &str, hash: &str| {
            let line = format!("{hash}  {name}/{file}");
            ensure!(plan.lines().any(|s| s == line), "different {name}/{file}");
            Ok(())
        };
        ensure!(self.input.metadata()?.len() <= 1 << 20);
        let bytes = fs::read(&self.input)?;
        let input_hash = digest(&bytes);
        pin("validation.csv", &input_hash)?;
        let ids = match &service {
            Service::Mean(m) => m.member_sha256().to_vec(),
            _ => vec![encoder.content_sha256().to_owned()],
        };
        let sidecar = self
            .temperature
            .as_ref()
            .map(fs::read)
            .transpose()?
            .map(|s| digest(&s));
        if self.pinned {
            if let Some(hash) = &sidecar {
                pin("model", &ids[0])?;
                pin("temperature.json", hash)?;
            } else {
                for (seed, id) in ["42", "7", "123"].into_iter().zip(&ids) {
                    pin(seed, id)?;
                }
            }
        }
        let mut csv = csv::Reader::from_reader(bytes.as_slice());
        let header = csv.headers()?;
        let locate = |name: &String| {
            header
                .iter()
                .position(|s| s == name)
                .context("missing column")
        };
        let numbers = p
            .schema
            .features
            .iter()
            .map(locate)
            .collect::<Result<Vec<_>>>()?;
        let keys = p
            .schema
            .categorical
            .iter()
            .map(locate)
            .collect::<Result<Vec<_>>>()?;
        ensure!(!numbers.is_empty() && keys.len() == if name == "msnbc" { 5 } else { 0 });
        let mut values = Vec::with_capacity(n * numbers.len());
        let mut levels = Vec::with_capacity(n * keys.len());
        // MSNBC's five categorical strings are the literal decimal IDs.
        let labels = (0..17).map(|i| i.to_string()).collect::<Vec<_>>();
        for record in csv.records() {
            let record = record?;
            for &j in &numbers {
                values.push(Some(record[j].parse::<f32>()?));
            }
            for &j in &keys {
                let label = labels
                    .get(record[j].parse::<usize>()?)
                    .context("bad section")?;
                ensure!(label == &record[j]);
                levels.push(Some(label.as_str()));
            }
        }
        ensure!(values.len() == n * numbers.len());
        let rows: Vec<_> = values
            .chunks_exact(numbers.len())
            .enumerate()
            .map(|(i, x)| Row::new(x, &levels[i * keys.len()..(i + 1) * keys.len()]))
            .collect();
        let mut identity = json!({
            "dataset":name,"mode":mode,"rows":n,"k":k,"input_sha256":input_hash,
            "model_sha256":ids,"sidecar_sha256":sidecar,
        });
        let mut expected = Vec::new();
        if full_reference {
            let raw = match &service {
                Service::Mean(m) => m.predict_mixed_batch(&rows)?,
                _ => encoder.predict_mixed_batch(&rows)?,
            };
            let adjusted = match &service {
                Service::Scaled(m) => Some(m.predict_batch(&rows)?),
                _ => None,
            };
            let (lists, full, top) =
                reference(&raw, adjusted.as_deref().unwrap_or(&raw), k, mode == "solo")?;
            ensure!(lists.len() == n * k);
            if self.pinned {
                pin(&format!("{mode}.csv"), &full)?;
                pin(&format!("{mode}-top.csv"), &top)?;
            }
            identity["full_sha256"] = full.into();
            identity["top_sha256"] = top.into();
            expected = lists;
        }
        run(Fixture {
            service,
            encoder,
            rows,
            k,
            expected,
            identity,
        })
    }
}

pub fn ranked_csv<W: std::io::Write>(out: W, k: usize) -> Result<csv::Writer<W>> {
    let mut writer = csv::WriterBuilder::new()
        .has_headers(false)
        .from_writer(out);
    writer.write_record(
        (1..=k).flat_map(|r| [format!("class_rank_{r}"), format!("probability_rank_{r}")]),
    )?;
    Ok(writer)
}

fn reference(
    raw: &[Prediction],
    served: &[Prediction],
    k: usize,
    solo: bool,
) -> Result<(Vec<ClassScore>, String, String)> {
    let Some(Prediction::Classification { probabilities, .. }) = raw.first() else {
        anyhow::bail!("expected a classifier")
    };
    let n = probabilities.len();
    ensure!(raw.len() == served.len() && k <= n);
    let mut full = csv::WriterBuilder::new()
        .has_headers(false)
        .from_writer(Vec::new());
    let mut top = ranked_csv(Vec::new(), k)?;
    full.write_record(
        std::iter::once("prediction".to_owned()).chain((0..n).map(|j| format!("probability_{j}"))),
    )?;
    let mut expected = Vec::with_capacity(raw.len() * k);
    for (a, b) in raw.iter().zip(served) {
        let (
            Prediction::Classification {
                prediction: first,
                probabilities: p,
            },
            Prediction::Classification {
                prediction,
                probabilities: q,
            },
        ) = (a, b)
        else {
            anyhow::bail!("changed prediction type")
        };
        for values in [p, q] {
            ensure!(
                values.len() == n
                    && values.iter().all(|x| (0.0..=1.0).contains(x))
                    && (values.iter().sum::<f64>() - 1.).abs() < 1e-12
            );
        }
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&x, &y| p[y].partial_cmp(&p[x]).unwrap());
        // Solo ranks original logits. Probabilities suffice to reconstruct
        // that ordering only if rounding did not collapse adjacent scores.
        ensure!(
            !solo || order.windows(2).all(|w| p[w[0]] != p[w[1]]),
            "ambiguous Solo order"
        );
        ensure!(order[0] == *first && first == prediction);
        full.serialize((prediction, q))?;
        let start = expected.len();
        expected.extend(order[..k].iter().map(|&class| ClassScore {
            class,
            probability: q[class],
        }));
        top.serialize(&expected[start..])?;
    }
    let finish = |w: csv::Writer<Vec<u8>>| {
        Ok::<_, anyhow::Error>(digest(&w.into_inner().map_err(|e| e.into_error())?))
    };
    Ok((expected, finish(full)?, finish(top)?))
}

impl Service<'_> {
    pub fn session(&self, k: usize) -> Result<ClassSession<'_>> {
        match self {
            Self::Solo(m) => m.class_session(k),
            Self::Mean(m) => m.class_session(k),
            Self::Scaled(m) => m.class_session(k),
        }
    }
}

pub enum Request<'a> {
    Row(Row<'a>),
    Rows(&'a [Row<'a>]),
    Dense(DenseMatrix),
    Csr(CsrMatrix),
}

impl Request<'_> {
    pub fn owned(
        &self,
        service: &Service<'_>,
        k: usize,
        mut emit: impl FnMut(usize, &[ClassScore]) -> Result<()>,
    ) -> Result<()> {
        macro_rules! lists {
            ($model:expr) => {
                match self {
                    Self::Row(r) => return emit(0, &$model.top_classes(*r, k)?),
                    Self::Rows(r) => $model.top_classes_batch(r, k)?,
                    Self::Dense(x) => $model.top_classes_transformed(x, k)?,
                    Self::Csr(x) => $model.top_classes_sparse(x, k)?,
                }
            };
        }
        let lists = match service {
            Service::Solo(m) => lists!(m),
            Service::Mean(m) => lists!(m),
            Service::Scaled(m) => lists!(m),
        };
        for (i, list) in lists.iter().enumerate() {
            emit(i, list)?;
        }
        Ok(())
    }

    pub fn borrowed(
        &self,
        s: &mut ClassSession<'_>,
        mut emit: impl FnMut(usize, &[ClassScore]) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Row(r) => emit(0, s.top_classes(*r)?),
            Self::Rows(r) => s.for_each(r, emit),
            Self::Dense(x) => s.for_each_transformed(x, emit),
            Self::Csr(x) => s.for_each_sparse(x, emit),
        }
    }
}

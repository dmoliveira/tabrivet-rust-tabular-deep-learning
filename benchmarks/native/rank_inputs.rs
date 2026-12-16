//! The allocator probe and the two clocks visit exactly the same shortlists.
use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    hint::black_box,
    io::{BufReader, Read},
    path::PathBuf,
};
use tabrivet::{
    Backend, Ensemble, EnsembleRankSession, Prediction, Predictor, RankSession, Row, Task,
    matrix::{CsrMatrix, DenseMatrix},
    ranking::top_k,
};

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Dense,
    Rows,
    Csr,
    Embeddings,
}

#[derive(Args)]
pub struct Input {
    dir: PathBuf,
    format: Format,
    /// Load three rankers in the frozen seed order instead of Uniform 42.
    #[arg(long, value_parser = ["uniform", "swap"])]
    ensemble: Option<String>,
}

pub enum Model {
    Single(Box<Predictor>),
    Mean(Ensemble),
}

pub enum Session<'a> {
    Single(RankSession<'a>),
    Mean(EnsembleRankSession<'a>),
}

impl Model {
    pub fn first(&self) -> &Predictor {
        match self {
            Self::Single(p) => p,
            Self::Mean(m) => &m.resident_members().expect("resident models")[0],
        }
    }

    pub fn content_sha256(&self) -> String {
        match self {
            Self::Single(p) => p.content_sha256().to_owned(),
            // Ordered, fixed-length ASCII hex digests.
            Self::Mean(m) => hex::encode(Sha256::digest(m.member_sha256().concat())),
        }
    }

    pub fn rank_session(&self, k: usize) -> Result<Session<'_>> {
        Ok(match self {
            Self::Single(p) => Session::Single(p.rank_session(k)?),
            Self::Mean(m) => Session::Mean(m.rank_session(k)?),
        })
    }
}

impl Session<'_> {
    pub fn buffer_bytes(&self) -> usize {
        match self {
            Self::Single(s) => s.buffer_bytes(),
            Self::Mean(s) => s.buffer_bytes(),
        }
    }
}

pub enum Query<'a> {
    Dense(DenseMatrix),
    Rows(Vec<Row<'a>>),
    Csr(CsrMatrix),
    Embeddings(DenseMatrix),
}

impl Query<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Dense(x) | Self::Embeddings(x) => x.shape().0,
            Self::Rows(rows) => rows.len(),
            Self::Csr(x) => x.shape().0,
        }
    }
}

// Only the raw-row run retains untransformed features. The numeric studies
// have no missing numeric values. Restaurant categories can be blank.
#[derive(Default)]
struct Raw {
    numbers: Vec<Option<f32>>,
    categories: Vec<String>,
}

impl Input {
    pub fn format(&self) -> &'static str {
        match self.format {
            Format::Dense => "dense",
            Format::Rows => "rows",
            Format::Csr => "csr",
            Format::Embeddings => "embeddings",
        }
    }

    pub fn load(&self) -> Result<Model> {
        let path = |method, seed| self.dir.join(format!("{method}-{seed}/best.safetensors"));
        if let Some(method) = &self.ensemble {
            ensure!(
                !matches!(self.format, Format::Embeddings),
                "embeddings depend on their model"
            );
            let files = [42, 7, 123].map(|s| path(method.as_str(), s));
            Ok(Model::Mean(Ensemble::load(&files)?))
        } else {
            Ok(Model::Single(Box::new(Predictor::load(
                &path("uniform", 42),
                Backend::Cpu,
            )?)))
        }
    }

    fn raw(&self, model: &Predictor, groups: &[usize]) -> Result<Raw> {
        let schema = &model.profile().schema;
        let mut csv = csv::Reader::from_path(self.dir.join("validation.csv"))?;
        let header = csv.headers()?;
        let find = |key: &String| {
            header
                .iter()
                .position(|s| s == key)
                .context("missing column")
        };
        let group = find(schema.group.as_ref().context("missing group")?)?;
        let numbers = schema
            .features
            .iter()
            .map(find)
            .collect::<Result<Vec<_>>>()?;
        let levels = schema
            .categorical
            .iter()
            .map(find)
            .collect::<Result<Vec<_>>>()?;
        let mut data = Raw {
            numbers: Vec::with_capacity(groups.iter().sum::<usize>() * numbers.len()),
            categories: Vec::with_capacity(groups.iter().sum::<usize>() * levels.len()),
        };
        let mut record = csv::StringRecord::new();
        let mut last = String::new();
        for &n in groups {
            for i in 0..n {
                ensure!(csv.read_record(&mut record)?, "short validation file");
                if i == 0 {
                    ensure!(
                        record[group].trim() > last.as_str(),
                        "unexpected query order"
                    );
                    last = record[group].trim().to_owned();
                } else {
                    ensure!(record[group].trim() == last, "query boundary changed");
                }
                for &j in &numbers {
                    data.numbers.push(Some(record[j].trim().parse()?));
                }
                data.categories
                    .extend(levels.iter().map(|&j| record[j].to_owned()));
            }
        }
        ensure!(!csv.read_record(&mut record)? || record[group].trim() > last.as_str());
        Ok(data)
    }

    pub fn with_queries<T>(
        &self,
        model: &Predictor,
        use_queries: impl FnOnce(&[Query<'_>]) -> Result<T>,
    ) -> Result<T> {
        let p = model.profile();
        ensure!(
            p.schema.task == Task::Ranking
                && (1..=312).contains(&p.inputs())
                && p.model.width == 16
        );
        let groups = self.dir.join("prefix.groups");
        ensure!(groups.metadata()?.len() <= 128 * 4);
        let bytes = fs::read(groups)?;
        let (sizes, rest) = bytes.as_chunks::<4>();
        let sizes: Vec<_> = sizes
            .iter()
            .map(|&b| u32::from_le_bytes(b) as usize)
            .collect();
        ensure!(
            !sizes.is_empty() && rest.is_empty() && sizes.iter().all(|n| (1..=294).contains(n))
        );
        let raw = if matches!(self.format, Format::Rows) {
            self.raw(model, &sizes)?
        } else {
            Raw::default()
        };
        let categories: Vec<_> = raw.categories.iter().map(|s| Some(s.as_str())).collect();
        let (numeric, levels) = (p.columns.len(), p.vocabularies.len());
        let mut file = BufReader::new(File::open(self.dir.join("prefix.f32"))?);
        let mut queries = Vec::with_capacity(sizes.len());
        let mut offset = 0;
        for n in sizes {
            let mut bytes = vec![0; 4 * n * p.inputs()];
            file.read_exact(&mut bytes)?;
            let x = DenseMatrix::from_flat(
                p.inputs(),
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect(),
            )?;
            queries.push(match self.format {
                Format::Dense => Query::Dense(x),
                Format::Csr => Query::Csr(x.to_sparse(64 << 20)?),
                Format::Embeddings => Query::Embeddings(model.embed_transformed(&x)?),
                Format::Rows => {
                    let rows: Vec<_> = (offset..offset + n)
                        .map(|i| {
                            Row::new(
                                &raw.numbers[i * numeric..(i + 1) * numeric],
                                &categories[i * levels..(i + 1) * levels],
                            )
                        })
                        .collect();
                    let actual = model.transform_batch(&rows)?;
                    ensure!(
                        actual
                            .as_flat()
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(x.as_flat().iter().map(|v| v.to_bits())),
                        "fitted rows changed"
                    );
                    Query::Rows(rows)
                }
            });
            offset += n;
        }
        ensure!(file.read(&mut [0])? == 0, "trailing prefix");
        use_queries(&queries)
    }
}

pub trait Reader {
    fn visit(&mut self, q: &Query<'_>, consume: impl FnMut(usize, f64)) -> Result<()>;
}

pub struct Batch<'a>(pub &'a Model, pub usize);

impl Reader for Batch<'_> {
    fn visit(&mut self, q: &Query<'_>, mut consume: impl FnMut(usize, f64)) -> Result<()> {
        let predictions = match (self.0, black_box(q)) {
            (Model::Single(m), Query::Dense(x)) => m.predict_transformed(x)?,
            (Model::Single(m), Query::Rows(x)) => m.predict_mixed_batch(x)?,
            (Model::Single(m), Query::Csr(x)) => m.predict_sparse(x)?,
            (Model::Single(m), Query::Embeddings(x)) => m.predict_embeddings(x)?,
            (Model::Mean(m), Query::Dense(x)) => m.predict_transformed(x)?,
            (Model::Mean(m), Query::Rows(x)) => m.predict_mixed_batch(x)?,
            (Model::Mean(m), Query::Csr(x)) => m.predict_sparse(x)?,
            (Model::Mean(_), Query::Embeddings(_)) => anyhow::bail!("expected fitted inputs"),
        };
        let scores = predictions
            .into_iter()
            .map(|p| match p {
                Prediction::Ranking { score } => Ok(score),
                _ => anyhow::bail!("expected ranking scores"),
            })
            .collect::<Result<Vec<_>>>()?;
        for i in top_k(&scores, self.1)? {
            consume(i, scores[i]);
        }
        Ok(())
    }
}

impl Reader for Session<'_> {
    fn visit(&mut self, q: &Query<'_>, mut consume: impl FnMut(usize, f64)) -> Result<()> {
        let hits = match (self, black_box(q)) {
            (Self::Single(s), Query::Dense(x)) => s.rank_transformed(x)?,
            (Self::Single(s), Query::Rows(x)) => s.rank(x)?,
            (Self::Single(s), Query::Csr(x)) => s.rank_sparse(x)?,
            (Self::Single(s), Query::Embeddings(x)) => s.rank_embeddings(x)?,
            (Self::Mean(s), Query::Dense(x)) => s.rank_transformed(x)?,
            (Self::Mean(s), Query::Rows(x)) => s.rank(x)?,
            (Self::Mean(s), Query::Csr(x)) => s.rank_sparse(x)?,
            (Self::Mean(_), Query::Embeddings(_)) => anyhow::bail!("expected fitted inputs"),
        };
        for hit in hits {
            consume(hit.index, hit.score);
        }
        Ok(())
    }
}

impl Input {
    pub fn fingerprint(
        &self,
        reader: &mut impl Reader,
        queries: &[Query<'_>],
        k: usize,
    ) -> Result<String> {
        let mut hash = Sha256::new();
        for q in queries {
            let n = q.len().min(k);
            hash.update((n as u32).to_le_bytes());
            let mut hits = 0;
            reader.visit(q, |index, value| {
                hash.update((index as u32).to_le_bytes());
                if self.ensemble.is_some() {
                    hash.update(value.to_le_bytes());
                } else {
                    hash.update((value as f32).to_le_bytes());
                }
                hits += 1;
            })?;
            ensure!(hits == n, "incomplete response");
        }
        Ok(hex::encode(hash.finalize()))
    }
}

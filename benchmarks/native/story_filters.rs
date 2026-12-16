//! Direct eligible-column reference and single-session filtered search clocks.
mod call_clock;

use anyhow::{Context, Result, ensure};
use call_clock::{measure, ns};
use clap::{Parser, ValueEnum};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    hint::black_box,
    path::{Path, PathBuf},
    time::Instant,
};
use tabrivet::{
    ProcessMemory,
    text::{SearchIndex, SearchMethod, SearchSession},
};

const LIMIT: usize = 64 << 20;
const K: usize = 10;

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Reference,
    Exclude,
    Within,
}

#[derive(Parser)]
struct Args {
    index: PathBuf,
    queries: PathBuf,
    stride: usize,
    mode: Mode,
    passes: usize,
    #[arg(long)]
    histogram: bool,
    #[arg(long)]
    catalog: Option<PathBuf>,
    #[arg(long)]
    answers: Option<PathBuf>,
}

#[derive(Default)]
struct Fingerprint {
    hash: Sha256,
    matches: usize,
}

impl Fingerprint {
    fn add(&mut self, hits: &[(u32, f32)]) {
        self.matches += hits.len();
        self.hash.update([hits.len() as u8]);
        for &(id, score) in hits {
            self.hash.update(id.to_le_bytes());
            self.hash.update(score.to_le_bytes());
        }
    }
}

fn reference(
    index: &SearchIndex,
    queries: &[String],
    stride: usize,
    path: &Path,
) -> Result<Fingerprint> {
    let mut csv = csv::Writer::from_writer(File::create_new(path)?);
    csv.write_record(["query_index", "rank", "index", "score"])?;
    let mut fingerprint = Fingerprint::default();
    let mut session = index.session();
    let postings = index.postings();
    let mut scores = vec![0.0_f32; postings.summary().columns.div_ceil(stride)];
    let mut hits = Vec::with_capacity(scores.len());
    for (q, text) in queries.iter().enumerate() {
        scores.fill(0.);
        // Encoded terms are lexical; dense slot i represents catalog ID i * stride.
        for &(term, weight) in session.encode(text)? {
            for &(id, value) in postings.row(term as usize)? {
                let id = id as usize;
                if id.is_multiple_of(stride) {
                    scores[id / stride] += weight * value;
                }
            }
        }
        hits.clear();
        for (i, &score) in scores.iter().enumerate() {
            if score > 0. {
                hits.push(((i * stride) as u32, score));
            }
        }
        hits.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        hits.truncate(K);
        fingerprint.add(&hits);
        for (rank, &(id, score)) in hits.iter().enumerate() {
            csv.serialize((q, rank + 1, id, score))?;
        }
    }
    csv.flush()?;
    Ok(fingerprint)
}

fn timed(
    index: &SearchIndex,
    queries: &[String],
    args: &Args,
) -> Result<(Fingerprint, Value, String)> {
    let start = Instant::now();
    let mut session = index.session();
    let within = matches!(args.mode, Mode::Within);
    let documents = index.postings().summary().columns;
    let eligible = documents.div_ceil(args.stride);
    let mut ids = Vec::with_capacity(if within {
        eligible
    } else {
        documents - eligible
    });
    let mut hash = Sha256::new();
    for id in 0..documents {
        if id.is_multiple_of(args.stride) == within {
            ids.push(id as u32);
            hash.update((id as u32).to_le_bytes());
        }
    }
    let ids_sha256 = hex::encode(hash.finalize());
    let setup_ns = ns(start);

    let search = |session: &mut SearchSession<'_>,
                  text: &str,
                  fingerprint: Option<&mut Fingerprint>|
     -> Result<()> {
        let hits = if within {
            session.search_within(text, &ids, K)?
        } else {
            session.search_excluding(text, &ids, K)?
        };
        if let Some(fingerprint) = fingerprint {
            fingerprint.add(hits);
        } else {
            black_box(hits);
        }
        Ok(())
    };
    let start = Instant::now();
    search(&mut session, &queries[0], None)?;
    let first_ns = ns(start);
    let mut fingerprint = Fingerprint::default();
    for text in queries {
        search(&mut session, text, Some(&mut fingerprint))?;
    }
    let buffer_bytes = session.buffer_bytes();
    let mut timing = measure(queries, args.passes, args.histogram, |text| {
        search(&mut session, text, None)
    })?;
    ensure!(
        session.buffer_bytes() == buffer_bytes,
        "session buffers grew"
    );
    timing["setup_ns"] = setup_ns.into();
    timing["first_ns"] = first_ns.into();
    timing["buffer_bytes"] = buffer_bytes.into();
    Ok((fingerprint, timing, ids_sha256))
}

fn titles(path: &Path) -> Result<(Vec<String>, String)> {
    let bytes = fs::read(path)?;
    let mut reader = csv::Reader::from_reader(bytes.as_slice());
    ensure!(
        reader.headers()?.iter().eq(["title"]),
        "expected title-only CSV"
    );
    let queries: Vec<String> = reader.deserialize().collect::<csv::Result<_>>()?;
    ensure!(!queries.is_empty(), "no queries");
    Ok((queries, hex::encode(Sha256::digest(&bytes))))
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(matches!(args.stride, 256 | 16) && args.passes == 1);
    let (queries, queries_sha256) = titles(&args.queries)?;
    let answers = match args.mode {
        Mode::Reference => {
            ensure!(!args.histogram, "reference is untimed");
            let catalog = args.catalog.as_deref().context("expected --catalog")?;
            let path = args.answers.as_deref().context("expected --answers")?;
            SearchIndex::from_csv(catalog, "title", SearchMethod::default(), LIMIT)?
                .save(&args.index)?;
            Some(path)
        }
        Mode::Exclude | Mode::Within => {
            ensure!(
                args.catalog.is_none() && args.answers.is_none(),
                "catalog and answers are reference-only"
            );
            None
        }
    };
    let start = Instant::now();
    let (index, info) = SearchIndex::load_with_info(&args.index, LIMIT)?;
    let load_ns = ns(start);
    let source = info.source.context("missing catalog identity")?;
    ensure!(source.text == "title" && info.method == SearchMethod::default());
    let (fingerprint, timing) = if let Some(path) = answers {
        (reference(&index, &queries, args.stride, path)?, None)
    } else {
        let (fingerprint, timing, ids_sha256) = timed(&index, &queries, &args)?;
        (fingerprint, Some((timing, ids_sha256)))
    };
    let output = json!({
        "catalog_sha256": source.catalog.sha256,
        "queries_sha256": queries_sha256,
        "content_sha256": info.content_sha256,
        "index_bytes": info.index_bytes,
        "documents": info.documents,
        "queries": queries.len(),
        "stride": args.stride,
        "eligible": info.documents.div_ceil(args.stride),
        "matches": fingerprint.matches,
        "answers_sha256": hex::encode(fingerprint.hash.finalize()),
    });
    if let Some((mut timing, ids_sha256)) = timing {
        timing["load_ns"] = load_ns.into();
        timing["output"] = output;
        timing["output"]["ids_sha256"] = ids_sha256.into();
        timing["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
        println!("{timing}");
    } else {
        println!("{output}");
    }
    Ok(())
}

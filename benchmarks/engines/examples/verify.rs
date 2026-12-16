//! Optional independent numerical audit of a fresh `story-engines` run.
//! Uses only std and csv. Rebuild the three formulas from raw counts, without
//! calling a search library or trusting the archived answers. Tantivy can
//! accumulate terms in a different order: check an error bound, not equality.
use std::{
    collections::{BTreeSet, HashMap},
    env,
    path::Path,
    process::ExitCode,
};

type Check<T> = Result<T, String>;
const K: usize = 10;
const ENGINES: [&str; 3] = ["tabrivet", "bm25", "tantivy"];
const TV: usize = 2;

fn records(
    dir: &Path,
    name: &str,
    header: &[&str],
    mut visit: impl FnMut(&csv::StringRecord) -> Check<()>,
) -> Check<()> {
    let mut reader = csv::Reader::from_path(dir.join(format!("{name}.csv")))
        .map_err(|_| format!("cannot open {name}.csv"))?;
    if !reader
        .headers()
        .is_ok_and(|h| h.iter().eq(header.iter().copied()))
    {
        return Err(format!("{name}.csv: bad header"));
    }
    let mut row = csv::StringRecord::new();
    let mut number = 2;
    while reader
        .read_record(&mut row)
        .map_err(|_| format!("{name}.csv: bad record {number}"))?
    {
        visit(&row).map_err(|e| format!("{name}.csv record {number}: {e}"))?;
        number += 1;
    }
    if number == 2 && header.len() == 1 {
        return Err(format!("{name}.csv: no titles"));
    }
    Ok(())
}

fn words(title: &str) -> impl Iterator<Item = String> + '_ {
    title
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
}

// Tantivy 0.27 fieldnorm/code.rs: reconstruct all 256 decoded lengths,
// then encode by taking the greatest representable length <= the input.
fn norms() -> [u32; 256] {
    std::array::from_fn(|i| {
        if i < 32 {
            i as u32
        } else {
            let code = i as u32 - 24;
            24 + ((8 + (code & 7)) << ((code >> 3) - 1))
        }
    })
}

#[derive(Default)]
struct Term {
    counts: Vec<(usize, u32)>,
    weights: Vec<[f32; 3]>,
}

struct Corpus {
    terms: HashMap<String, Term>,
    lengths: Vec<u32>,
    tokens: u64,
    rounded: usize,
    postings: usize,
}

fn catalog(dir: &Path) -> Check<Corpus> {
    let mut terms = HashMap::<String, Term>::new();
    let mut lengths = Vec::new();
    records(dir, "catalog", &["title"], |row| {
        let id = lengths.len();
        let mut len = 0u32;
        for word in words(&row[0]) {
            len = len.checked_add(1).ok_or("title too long")?;
            let counts = &mut terms.entry(word).or_default().counts;
            match counts.last_mut() {
                Some((prev, count)) if *prev == id => *count += 1,
                _ => counts.push((id, 1)),
            }
        }
        lengths.push(len); // Even an empty embedding contributes to N and avgdl.
        Ok(())
    })?;

    let n = lengths.len();
    let tokens = lengths.iter().map(|&l| u64::from(l)).sum::<u64>();
    let mean = tokens as f64 / n as f64;
    let tv_mean = tokens as f32 / n as f32;
    let table = norms();
    let mut rounded = 0;
    let decoded: Vec<_> = lengths
        .iter()
        .map(|&len| {
            let norm = table[table.partition_point(|&x| x <= len) - 1];
            rounded += usize::from(norm != len);
            norm
        })
        .collect();

    let mut postings = 0;
    for term in terms.values_mut() {
        let df = term.counts.len();
        postings += df;
        let tr_idf = ((n as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln_1p();
        let bm_idf = (1.0 + (n as f32 - df as f32 + 0.5) / (df as f32 + 0.5)).ln();
        let tv_idf = (1.0 + ((n - df) as f32 + 0.5) / (df as f32 + 0.5)).ln();
        term.weights.reserve(df);
        for &(id, count) in &term.counts {
            let len = lengths[id];
            let tf = count as f64;
            let adj = 1.0 - 0.75 + 0.75 * len as f64 / mean;
            let tr = (tr_idf * tf * (1.2 + 1.0) / (tf + 1.2 * adj)) as f32;

            // bm25 2.3.2: all copies have the same value; scorer finds just
            // the first copy. Fit in f64, cast mean, divide before scaling.
            let tf = count as f32;
            let bm_norm = 1.2 * (1.0 - 0.75 + 0.75 * (len as f32 / mean as f32));
            let bm = bm_idf * (tf * (1.2 + 1.0) / (tf + bm_norm));
            let tv_norm = 1.2 * (1.0 - 0.75 + 0.75 * decoded[id] as f32 / tv_mean);
            let tv = (tv_idf * (1.0 + 1.2)) * (tf / (tf + tv_norm));
            let weights = [tr, bm, tv];
            if !weights.iter().all(|x| x.is_normal() && *x > 0.0) {
                return Err(format!("unsupported posting at document {id}"));
            }
            term.weights.push(weights);
        }
    }
    Ok(Corpus {
        terms,
        lengths,
        tokens,
        rounded,
        postings,
    })
}

#[derive(Clone, Copy, Default)]
struct Hit {
    id: usize,
    score: f32,
}

impl Hit {
    fn beats(self, other: Self) -> bool {
        self.score > other.score || (self.score == other.score && self.id < other.id)
    }
}

fn export(dir: &Path, name: &str, n: usize, queries: usize) -> Check<Vec<Vec<Hit>>> {
    let mut lists = vec![Vec::<Hit>::new(); queries];
    let mut prev = 0;
    records(
        dir,
        name,
        &["query_index", "rank", "index", "score"],
        |row| {
            let integer = |i: usize| row[i].parse::<usize>().map_err(|_| "invalid integer");
            let q = integer(0)?;
            let rank = integer(1)?;
            let id = integer(2)?;
            let score = row[3].parse::<f32>().map_err(|_| "invalid score")?;
            if q < prev || q >= queries || id >= n || !score.is_finite() || score <= 0.0 {
                return Err("invalid query order, ID or score".into());
            }
            prev = q;
            let list = &mut lists[q];
            let hit = Hit { id, score };
            if rank != list.len() + 1
                || rank > K
                || list.iter().any(|h| h.id == id)
                || list.last().is_some_and(|h| !h.beats(hit))
            {
                return Err(format!(
                    "query {q}: invalid rank, duplicate or unordered hit"
                ));
            }
            list.push(hit);
            Ok(())
        },
    )?;
    Ok(lists)
}

#[derive(Clone, Copy, Default)]
struct Sum {
    lexical: [f32; 3],
    exact: f64,
    first_three: [f32; 3],
    matches: u32,
}

impl Sum {
    fn add(&mut self, weights: [f32; 3]) -> Check<()> {
        for (s, w) in self.lexical.iter_mut().zip(weights) {
            *s += w;
        }
        let x = f64::from(weights[TV]);
        let sum = self.exact + x;
        // FastTwoSum: fail closed if even one f64 addition lost a bit.
        if sum - self.exact.max(x) != self.exact.min(x) {
            return Err("Tantivy reference sum not exact in f64".into());
        }
        self.exact = sum;
        if let Some(slot) = self.first_three.get_mut(self.matches as usize) {
            *slot = weights[TV];
        }
        self.matches += 1;
        Ok(())
    }

    fn bounds(&self) -> (f32, f32) {
        if self.matches <= 2 {
            let only = self.exact as f32;
            return (only, only);
        }
        if self.matches == 3 {
            // Each possible reduction starts by adding one of these pairs.
            // At a rounding midpoint a general error bound can be a step wider.
            let [a, b, c] = self.first_three;
            let (x, y, z) = (a + b + c, a + c + b, b + c + a);
            return (x.min(y).min(z), x.max(y).max(z));
        }
        // Before the final addition rounds, each positive leaf has passed
        // through at most m-2 roundings, even with a different reduction tree.
        // gamma_r = r*u/(1-r*u), u=2^-24. Bound absolute error also by
        // r half-ULPs of the largest possible partial sum (no cancellation).
        // Outward f64 rounding; the final f32 rounding is monotone.
        let r = f64::from(self.matches - 2);
        let ru = r / 16_777_216.0;
        let s = self.exact;
        let relative = ((ru / (1.0 - ru)).next_up() * s).next_up();
        let upper = (s + relative).next_up() as f32;
        let half_ulp = f64::from(upper.next_up() - upper) * 0.5;
        let error = relative.min(r * half_ulp);
        ((s - error).next_down() as f32, (s + error).next_up() as f32)
    }
}

// Keep only ten, but compare every candidate including all cutoff ties.
fn insert(top: &mut Vec<Hit>, hit: Hit) {
    if top.len() == K && !hit.beats(top[K - 1]) {
        return;
    }
    let pos = top.partition_point(|h| h.beats(hit));
    top.insert(pos, hit);
    top.truncate(K);
}

#[derive(Default)]
struct Stats {
    hits: usize,
    empty: usize,
    matching_postings: u64,
    matching_docs: u64,
    tv_same_doc_bits: usize,
    tv_ids: usize,
    tv_bits: usize,
    tv_id_lists: usize,
    tv_exact_lists: usize,
    ambiguous_lists: usize,
    ambiguous_docs: usize,
}

fn verify_query(ids: &[usize], sums: &[Sum], actual: [&[Hit]; 3], stats: &mut Stats) -> Check<()> {
    let count = ids.len().min(K);
    stats.hits += count;
    stats.empty += usize::from(count == 0);
    stats.matching_docs += ids.len() as u64;
    let mut top: [Vec<Hit>; 3] = std::array::from_fn(|_| Vec::with_capacity(K + 1));
    for (i, list) in actual.iter().enumerate() {
        if list.len() != count {
            return Err(format!(
                "{} expected {count} hits, got {}",
                ENGINES[i],
                list.len()
            ));
        }
    }
    let cutoff = actual[TV].last().copied();
    let mut ambiguous = 0;
    for &id in ids {
        let sum = &sums[id];
        for (list, score) in top.iter_mut().zip(sum.lexical) {
            insert(list, Hit { id, score });
        }
        let (low, high) = sum.bounds();
        let last = cutoff.unwrap(); // count > 0 whenever there is a candidate
        if (Hit { id, score: high }).beats(last) && !actual[TV].iter().any(|h| h.id == id) {
            if (Hit { id, score: low }).beats(last) {
                return Err(format!(
                    "tantivy omitted document {id} guaranteed ahead of {}",
                    last.id
                ));
            }
            ambiguous += 1;
        }
    }
    stats.ambiguous_docs += ambiguous;
    stats.ambiguous_lists += usize::from(ambiguous > 0);
    for i in 0..TV {
        for (rank, (got, want)) in actual[i].iter().zip(&top[i]).enumerate() {
            if got.id != want.id || got.score.to_bits() != want.score.to_bits() {
                return Err(format!(
                    "{} rank {}: got {}:{:08x}, expected {}:{:08x}",
                    ENGINES[i],
                    rank + 1,
                    got.id,
                    got.score.to_bits(),
                    want.id,
                    want.score.to_bits()
                ));
            }
        }
    }
    let mut ids_equal = true;
    let mut exact = true;
    for (got, want) in actual[TV].iter().zip(&top[TV]) {
        let sum = &sums[got.id];
        let (low, high) = sum.bounds();
        if sum.matches == 0 || !(low..=high).contains(&got.score) {
            return Err(format!(
                "tantivy document {}: {} outside [{low}, {high}]",
                got.id, got.score
            ));
        }
        let same_id = got.id == want.id;
        let bits = got.score.to_bits() == sum.lexical[TV].to_bits();
        stats.tv_same_doc_bits += usize::from(bits);
        stats.tv_ids += usize::from(same_id);
        stats.tv_bits += usize::from(same_id && bits);
        ids_equal &= same_id;
        exact &= same_id && bits;
    }
    stats.tv_id_lists += usize::from(ids_equal);
    stats.tv_exact_lists += usize::from(exact);
    Ok(())
}

fn window(root: &Path, name: &str, documents: usize, expected_queries: usize) -> Check<()> {
    let dir = root.join(name);
    let mut corpus = catalog(&dir)?;
    let n = corpus.lengths.len();
    let document_terms = corpus.terms.len();
    let mut queries = Vec::new();
    records(&dir, "queries", &["title"], |row| {
        let terms = words(&row[0]).collect::<BTreeSet<_>>();
        for word in &terms {
            if !corpus.terms.contains_key(word) {
                corpus.terms.insert(word.clone(), Term::default());
            }
        }
        queries.push(terms);
        Ok(())
    })?;
    let lists = queries.len();
    if (n, lists) != (documents, expected_queries) {
        return Err(format!(
            "unexpected input size: {n} documents, {lists} queries"
        ));
    }
    let exports = ENGINES
        .iter()
        .map(|e| export(&dir, e, n, lists))
        .collect::<Check<Vec<_>>>()?;
    let mut sums = vec![Sum::default(); n];
    let mut touched = Vec::new();
    let mut stats = Stats::default();
    for (q, terms) in queries.iter().enumerate() {
        for word in terms {
            let term = &corpus.terms[word];
            stats.matching_postings += term.counts.len() as u64;
            for (&(id, _), &weights) in term.counts.iter().zip(&term.weights) {
                let sum = &mut sums[id];
                if sum.matches == 0 {
                    touched.push(id);
                }
                sum.add(weights)
                    .map_err(|e| format!("query {q}, document {id}: {e}"))?;
                if sum.matches >= 16_777_216 {
                    return Err(format!("query {q}: too many terms for rounding bound"));
                }
            }
        }
        let actual = std::array::from_fn(|i| exports[i][q].as_slice());
        verify_query(&touched, &sums, actual, &mut stats).map_err(|e| format!("query {q}: {e}"))?;
        for id in touched.drain(..) {
            sums[id] = Sum::default();
        }
    }
    println!(
        "{name}: docs={n} empty_docs={} tokens={} terms={document_terms} union_terms={} rounded_lengths={} postings={}",
        corpus.lengths.iter().filter(|&&l| l == 0).count(),
        corpus.tokens,
        corpus.terms.len(),
        corpus.rounded,
        corpus.postings
    );
    println!(
        "  lists={lists} empty_lists={} matching_postings={} matching_query_docs={} hits_per_engine={}",
        stats.empty, stats.matching_postings, stats.matching_docs, stats.hits
    );
    println!(
        "  tabrivet and bm25 EACH EXACT: {lists} ordered lists, {} IDs and f32 bits",
        stats.hits
    );
    println!(
        "  tantivy BOUNDED: {} scores, ambiguous_cutoff_lists={} ambiguous_omitted_docs={}",
        stats.hits, stats.ambiguous_lists, stats.ambiguous_docs
    );
    println!(
        "  tantivy vs lexical (observed): same_doc_bits={} rank_ids={} rank_ids_and_bits={} id_lists={} exact_lists={}",
        stats.tv_same_doc_bits,
        stats.tv_ids,
        stats.tv_bits,
        stats.tv_id_lists,
        stats.tv_exact_lists
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 1 {
        eprintln!("usage: verify RUN_DIR");
        return ExitCode::FAILURE;
    }
    for (name, documents, queries) in [("validation", 53806, 13451), ("test", 64407, 16101)] {
        if let Err(e) = window(Path::new(&args[0]), name, documents, queries) {
            eprintln!("{name}: {e}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allow_different_addition_orders_but_not_a_missing_contribution() -> Check<()> {
        let mut sum = Sum::default();
        // The two small contributions can disappear individually or combine
        // into one representable step at 1.0.
        let half_step = f32::EPSILON * 0.5;
        for x in [1., half_step, half_step] {
            sum.add([x; 3])?;
        }
        let (low, high) = sum.bounds();
        assert_eq!(low, 1.);
        assert_eq!(high, 1. + f32::EPSILON);
        assert!(half_step + half_step < low);
        // Test the conservative bound used beyond three matching terms.
        sum.add([0.25; 3])?;
        let (low, high) = sum.bounds();
        assert!(low <= 1.25 && high >= 1.25 + f32::EPSILON);
        assert!(high - low <= 4. * f32::EPSILON);
        Ok(())
    }

    #[test]
    fn an_omitted_earlier_id_wins_an_exact_cutoff_tie() {
        let sums = [Sum {
            lexical: [1.; 3],
            exact: 1.,
            first_three: [1., 0., 0.],
            matches: 1,
        }; K + 1];
        let ids = (0..=K).collect::<Vec<_>>();
        let list = ids
            .iter()
            .map(|&id| Hit { id, score: 1. })
            .collect::<Vec<_>>();
        let expected = &list[..K];
        let wrong = &list[1..];
        let error = verify_query(
            &ids,
            &sums,
            [expected, expected, wrong],
            &mut Stats::default(),
        )
        .unwrap_err();
        assert!(error.contains("omitted document 0"));
    }
}

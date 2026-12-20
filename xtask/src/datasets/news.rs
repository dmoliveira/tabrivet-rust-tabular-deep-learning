//! Fabio Gasparetti, UCI News Aggregator (doi:10.24432/C5F61C, CC BY 4.0).
//! Chronological, story-disjoint splits with cross-window lexical filtering.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    ops::Range,
    path::Path,
    str,
};

const URL: &str = "https://archive.ics.uci.edu/static/public/359/news+aggregator.zip";
pub(crate) const SHA256: &str = "1f5f08691f0ce576cb0b5cfdbcb8c55e0ec14dda8f3e07933da72c500338845a";
const MEMBER_BYTES: u64 = 102_297_000;
const JUNE: u64 = 1_401_580_800_000; // 2014-06-01 00:00 UTC, milliseconds
const JULY: u64 = 1_404_172_800_000;
pub(crate) const NAMES: [&str; 3] = ["train", "validation", "test"];
pub(crate) const RAW: [usize; 3] = [266_965, 71_013, 84_959];
pub(crate) const RAW_STORIES: [usize; 3] = [4_717, 1_126, 1_388];
pub(crate) const BLOCKED: [usize; 3] = [0, 714, 1_194];
pub(crate) const KEPT: [usize; 3] = [253_441, 67_257, 80_508];
pub(crate) const KEPT_STORIES: [usize; 3] = [4_697, 1_125, 1_383];

pub(crate) fn archive(root: &Path) -> Result<File> {
    crate::install::archive(root, URL, "NEWS_ARCHIVE", SHA256)
}

/// Pass false for validation. Explicitly opting in later can add test.csv
/// only after the existing train and validation files have been verified.
pub(crate) fn prepare(root: &Path, include_test: bool) -> Result<Value> {
    let mut zip = zip::ZipArchive::new(archive(root)?)?;
    let member = zip.by_name("newsCorpora.csv")?;
    ensure!(member.size() == MEMBER_BYTES, "unexpected news member size");
    let (mut corpus, raw) = read(BufReader::new(member), include_test)?;
    ensure!(raw == RAW, "unexpected news counts: {raw:?}");

    fs::create_dir_all(root)?;
    let stage = tempfile::tempdir_in(root)?;
    let dest = root.join("news");
    let mut prior = Prior::new(corpus.vocabulary);
    let count = if include_test { 3 } else { 2 };
    let mut summary = json!({"source_sha256": SHA256, "splits": {}});
    for (i, name) in NAMES[..count].iter().enumerate() {
        let path = stage.path().join(format!("{name}.csv"));
        let stats = corpus.write_window(i, &prior, File::create_new(path)?)?;
        summary["splits"][name] = json!({
            "raw_rows":raw[i], "raw_stories":stats.stories, "blocked":stats.blocked,
            "duplicates":raw[i] - stats.blocked - stats.kept, "rows":stats.kept,
            "stories":stats.retained, "posting_visits":stats.visits
        });
        ensure!(
            stats.blocked == BLOCKED[i]
                && stats.kept == KEPT[i]
                && stats.stories == RAW_STORIES[i]
                && stats.retained == KEPT_STORIES[i],
            "unexpected {name} split"
        );
        if i + 1 < count {
            // Always index the *raw* window, even rows blocked by earlier ones.
            prior.extend(&corpus.windows[i], &corpus.text, &mut corpus.tokens);
        }
    }
    if dest.try_exists()? {
        for name in &NAMES[..count] {
            let csv = format!("{name}.csv");
            let existing = dest.join(&csv);
            if *name == "test" && !existing.try_exists()? {
                // The staged file is complete and on the same filesystem.
                // hard_link fails rather than replacing a concurrent writer.
                fs::hard_link(stage.path().join(&csv), existing)?;
                continue;
            }
            ensure!(
                crate::install::sha256(
                    File::open(&existing).with_context(|| existing.display().to_string())?
                )? == crate::install::sha256(File::open(stage.path().join(&csv))?)?,
                "modified news: {csv}"
            );
        }
    } else {
        fs::rename(stage.path(), dest)?;
    }
    Ok(summary)
}

// The verified member bounds byte offsets, source ordinals and token counts.
// Keep only the projection and compact references into two contiguous arenas.
struct Row {
    timestamp: u64,
    ordinal: u32,
    title: Range<u32>,
    story_end: u32,
    category: u8,
    sequence: Range<u32>,
}

impl Row {
    fn story<'a>(&self, text: &'a str) -> &'a str {
        &text[self.title.end as usize..self.story_end as usize]
    }

    fn span(&self) -> Range<usize> {
        self.sequence.start as usize..self.sequence.end as usize
    }
}

#[derive(Default)]
struct Corpus {
    text: String,
    tokens: Vec<u32>,
    windows: [Vec<Row>; 3],
    vocabulary: usize,
}

#[derive(Default)]
struct Dictionary {
    ids: HashMap<Box<str>, u32>,
    train_counts: Vec<u32>,
}

impl Dictionary {
    fn token(&mut self, word: &str, train: bool) -> u32 {
        let id = if let Some(&id) = self.ids.get(word) {
            id
        } else {
            let id = self.train_counts.len() as u32;
            self.ids.insert(word.into(), id);
            self.train_counts.push(0);
            id
        };
        if train {
            self.train_counts[id as usize] += 1;
        }
        id
    }

    // A single rare-first order for prefix filtering only. A bijection keeps
    // sequence equality exact; neither this order nor these counts are features.
    fn rank(self, tokens: &mut [u32]) {
        drop(self.ids);
        let mut order: Vec<_> = (0..self.train_counts.len()).collect();
        order.sort_unstable_by_key(|&id| (self.train_counts[id], id));
        let mut ranks = vec![0; order.len()];
        for (rank, id) in order.into_iter().enumerate() {
            ranks[id] = rank as u32;
        }
        for id in tokens {
            *id = ranks[*id as usize];
        }
    }
}

fn window(line: &[u8]) -> Result<(usize, u64)> {
    let last = line
        .rsplit(|&b| b == b'\t')
        .next()
        .context("empty record")?;
    let ts = str::from_utf8(last)?.trim_end().parse::<u64>()?;
    let i = if ts < JUNE {
        0
    } else if ts < JULY {
        1
    } else {
        2
    };
    Ok((i, ts))
}

fn read(mut input: impl BufRead, include_test: bool) -> Result<(Corpus, [usize; 3])> {
    let mut data = Corpus::default();
    for (i, rows) in data.windows.iter_mut().enumerate() {
        if i != 2 || include_test {
            rows.reserve_exact(RAW[i]);
        }
    }
    let mut dict = Dictionary::default();
    let mut raw = [0; 3];
    let mut line = Vec::new();
    let mut ordinal = 0;
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        ordinal += 1;
        let (i, timestamp) =
            window(&line).with_context(|| format!("news timestamp at row {ordinal}"))?;
        raw[i] += 1;
        if i == 2 && !include_test {
            continue;
        }
        // Literal tab separators; source quotes are title content, not syntax.
        let mut fields = line.split(|&b| b == b'\t');
        let title = str::from_utf8(fields.nth(1).context("missing title")?)?;
        let [category] = fields.nth(2).context("missing category")? else {
            bail!("invalid category width at row {ordinal}");
        };
        let story = str::from_utf8(fields.next().context("missing story")?)?;
        ensure!(
            !story.is_empty() && fields.count() == 2,
            "invalid news row {ordinal}"
        );
        let start = data.text.len() as u32;
        data.text.push_str(title);
        let end = data.text.len() as u32;
        data.text.push_str(story);
        let first = data.tokens.len() as u32;
        for word in title
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
        {
            data.tokens.push(dict.token(word, i == 0));
        }
        let last = data.tokens.len() as u32;
        ensure!(last > first, "empty normalized title at row {ordinal}");
        data.windows[i].push(Row {
            timestamp,
            ordinal,
            title: start..end,
            story_end: data.text.len() as u32,
            category: *category,
            sequence: first..last,
        });
    }
    data.vocabulary = dict.ids.len();
    dict.rank(&mut data.tokens);
    for rows in &mut data.windows {
        rows.sort_unstable_by_key(|r| (r.timestamp, r.ordinal));
    }
    Ok((data, raw))
}

struct Stats {
    stories: usize,
    blocked: usize,
    kept: usize,
    retained: usize,
    visits: usize,
}

impl Corpus {
    fn write_window(&self, i: usize, prior: &Prior<'_>, output: impl Write) -> Result<Stats> {
        let mut out = csv::Writer::from_writer(output);
        out.write_record(["timestamp", "story", "topic", "title"])?;
        let mut seen = HashSet::with_capacity(self.windows[i].len());
        let mut stories = HashSet::new();
        let mut retained = HashSet::new();
        let mut blocked = 0;
        let mut set = Vec::new();
        let mut visits = 0;
        for row in &self.windows[i] {
            let story = row.story(&self.text);
            stories.insert(story);
            let sequence = &self.tokens[row.span()];
            if prior.stories.contains(story)
                || (i != 0
                    && prior.matches(distinct(sequence, &mut set), &self.tokens, &mut visits)?)
            {
                blocked += 1;
                continue;
            }
            if !seen.insert(sequence) {
                continue;
            }
            retained.insert(story);
            // Decode the target only for serialization, after every decision.
            let topic: u8 = match row.category {
                b'b' => 0,
                b'e' => 1,
                b'm' => 2,
                b't' => 3,
                _ => bail!("unknown news category at row {}", row.ordinal),
            };
            let title = &self.text[row.title.start as usize..row.title.end as usize];
            out.serialize((row.timestamp, story, topic, title))?;
        }
        out.flush()?;
        Ok(Stats {
            stories: stories.len(),
            blocked,
            kept: seen.len(),
            retained: retained.len(),
            visits,
        })
    }
}

fn distinct<'a>(sequence: &[u32], set: &'a mut Vec<u32>) -> &'a [u32] {
    set.clear();
    set.extend_from_slice(sequence);
    sorted_set(set)
}

fn sorted_set(set: &mut [u32]) -> &[u32] {
    set.sort_unstable();
    let mut n = 0;
    for i in 0..set.len() {
        if n == 0 || set[n - 1] != set[i] {
            set[n] = set[i];
            n += 1;
        }
    }
    &set[..n]
}

// At Jaccard >= 4/5 at most floor(n/5) tokens on either side can
// be absent from the other. The first common token lies in both prefixes.
fn prefix(set: &[u32]) -> &[u32] {
    &set[..set.len() / 5 + 1]
}

struct Prior<'a> {
    stories: HashSet<&'a str>,
    postings: Vec<Vec<Range<u32>>>,
}

impl<'a> Prior<'a> {
    fn new(vocabulary: usize) -> Self {
        Self {
            stories: HashSet::new(),
            postings: vec![Vec::new(); vocabulary],
        }
    }

    fn extend(&mut self, rows: &[Row], text: &'a str, tokens: &mut [u32]) {
        for row in rows {
            self.stories.insert(row.story(text));
            // Within-window exact matching is over. Reuse this row's disjoint
            // sequence storage for its set instead of copying the entire index.
            let set = sorted_set(&mut tokens[row.span()]);
            let start = row.sequence.start;
            let end = start + set.len() as u32;
            for &id in prefix(set) {
                self.postings[id as usize].push(start..end);
            }
        }
        for list in &mut self.postings {
            list.sort_unstable_by_key(|range| range.len());
        }
    }

    fn matches(&self, set: &[u32], tokens: &[u32], visits: &mut usize) -> Result<bool> {
        // Even total containment cannot beat min(lengths) / max(lengths).
        let min = (4 * set.len()).div_ceil(5);
        let max = 5 * set.len() / 4;
        for &id in prefix(set) {
            let list = &self.postings[id as usize];
            let lo = list.partition_point(|r| r.len() < min);
            let hi = list.partition_point(|r| r.len() <= max);
            for range in &list[lo..hi] {
                // Fail the entire prepare on pathological fanout, never return
                // an approximate negative or publish a truncated split.
                *visits += 1;
                ensure!(*visits <= 64_000_000, "news prefix work budget exceeded");
                let other = &tokens[range.start as usize..range.end as usize];
                if near(set, other) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

// Includes exact sequence matches (identical sets). Use integer arithmetic:
// 5 * intersection >= 4 * union iff 9 * intersection >= 4 * (a + b).
fn near(a: &[u32], b: &[u32]) -> bool {
    let required = (4 * (a.len() + b.len())).div_ceil(9);
    let (mut i, mut j, mut hits) = (0, 0, 0);
    while hits + (a.len() - i).min(b.len() - j) >= required {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                hits += 1;
                if hits == required {
                    return true;
                }
                i += 1;
                j += 1;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_gate_and_earliest_exact_copy() -> Result<()> {
        // No valid fields before the July timestamp. Decoding the whole line
        // or even looking for a category before gating would fail this test.
        let source = b"\xff\t1404172800000\n\
            2\tone two\t-\t-\tt\tlater\t-\t1401580799999\n\
            3\tOne, \"two\"\t-\t-\te\tfirst\t-\t1401580799998\n\
            4\tONE TWO\t-\t-\tb\ttied\t-\t1401580799998\n\
            5\tTwo one\t-\t-\tm\torder\t-\t1401580799998\n\
            6\tone two two\t-\t-\tb\trepeat\t-\t1401580799999\n\
            7\tfresh\t-\t-\tt\tnew\t-\t1401580800000\n";
        let (data, raw) = read(&source[..], false)?;
        assert_eq!(raw, [5, 1, 1]);
        assert!(data.windows[2].is_empty());
        let mut csv = Vec::new();
        data.write_window(0, &Prior::new(data.vocabulary), &mut csv)?;
        assert_eq!(
            str::from_utf8(&csv)?,
            "timestamp,story,topic,title\n\
            1401580799998,first,1,\"One, \"\"two\"\"\"\n\
            1401580799998,order,2,Two one\n\
            1401580799999,repeat,0,one two two\n"
        );
        Ok(())
    }

    #[test]
    fn raw_history_and_inclusive_threshold() -> Result<()> {
        let source = b"1\ta b c d\t-\t-\tb\tx\t-\t1401580799999\n\
            2\ta b c d e\t-\t-\tm\ty\t-\t1401580800000\n\
            3\tunrelated\t-\t-\te\tx\t-\t1401580800001\n\
            4\ta b c\t-\t-\tt\tz\t-\t1401580800002\n";
        let (mut data, _) = read(&source[..], false)?;
        let mut prior = Prior::new(data.vocabulary);
        prior.extend(&data.windows[0], &data.text, &mut data.tokens);
        let mut csv = Vec::new();
        let stats = data.write_window(1, &prior, &mut csv)?;
        assert_eq!((stats.blocked, stats.kept), (2, 1));
        assert_eq!(
            str::from_utf8(&csv)?,
            "timestamp,story,topic,title\n1401580800002,z,3,a b c\n"
        );
        prior.extend(&data.windows[1], &data.text, &mut data.tokens);
        assert!(prior.stories.contains("y"));
        let rejected = &data.tokens[data.windows[1][1].span()];
        assert!(prior.matches(rejected, &data.tokens, &mut 0)?);
        Ok(())
    }
}

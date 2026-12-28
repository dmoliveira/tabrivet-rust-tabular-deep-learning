//! Pack mdBook's repeated search fields without changing their JSON.
//!
//! The breadcrumbs trie repeats much of the body trie. Store the body once,
//! then represent the original breadcrumbs JSON as UTF-16 copy ranges and
//! literals. A small external script reconstructs the exact JSON before
//! mdBook loads it. Keep the original assets if packing would not save space.
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::{collections::HashMap, fs, io::Write, ops::Range, path::Path};

const PREFIX: &str = "window.search = Object.assign(window.search, JSON.parse('";
const SUFFIX: &str = "'));";
const KEY: usize = 24;
const STEP: usize = 8;
const MINIMUM: usize = 32;
// Larger indexes keep mdBook's original representation rather than using
// unbounded build-time scratch. This limit does not remove search content.
const MAX_SOURCE: usize = 64 << 20;
const DECODER: &str = r#";const out=[];for(const v of p[3])out.push(typeof v==="string"?v:p[1].slice(v[0],v[0]+v[1]));const q=out.join("");Object.assign(window.search,JSON.parse(p[0]+(p[5]?p[1]+p[2]+q:q+p[2]+p[1])+p[4]))})();"#;
const ORIGINAL_SEARCHER: &str = "searcher-09f2665d.js";
const TEMPLATE_REF: &str = "path_to_root + 'searchindex-00000000.js'";
const TEMPLATE_SHA256: &str = "f4f6e4bc0bfaa78e0b8220f3d9abc8c57a474e3441dd5c63016ae37bbb67fb8d";

#[derive(Deserialize)]
struct Root<'a> {
    #[serde(borrow)]
    index: &'a RawValue,
}

#[derive(Deserialize)]
struct Index<'a> {
    #[serde(borrow)]
    index: &'a RawValue,
}

#[derive(Deserialize)]
struct Fields<'a> {
    #[serde(borrow)]
    body: &'a RawValue,
    #[serde(borrow)]
    breadcrumbs: &'a RawValue,
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
enum Op {
    Literal(String),
    Copy([usize; 2]),
}

/// mdBook 0.5.4 emits a single-quoted JS literal with these two escapes.
/// Fail rather than silently reinterpret a future format.
fn json_from_script(script: &str) -> Result<String> {
    let text = script
        .strip_prefix(PREFIX)
        .and_then(|s| s.strip_suffix(SUFFIX))
        .context("unexpected mdBook search-index wrapper")?;
    let mut out = Vec::with_capacity(text.len());
    let mut bytes = text.bytes();
    while let Some(b) = bytes.next() {
        if b == b'\\' {
            let escaped = bytes.next().context("incomplete search-index escape")?;
            ensure!(
                matches!(escaped, b'\\' | b'\''),
                "unknown search-index escape"
            );
            out.push(escaped);
        } else {
            out.push(b);
        }
    }
    Ok(String::from_utf8(out)?)
}

fn sections(json: &str) -> Result<(&str, &str)> {
    let root: Root<'_> = serde_json::from_str(json)?;
    let index: Index<'_> = serde_json::from_str(root.index.get())?;
    let fields: Fields<'_> = serde_json::from_str(index.index.get())?;
    Ok((fields.body.get(), fields.breadcrumbs.get()))
}

fn range(whole: &str, part: &str) -> Result<Range<usize>> {
    let start = (part.as_ptr() as usize)
        .checked_sub(whole.as_ptr() as usize)
        .context("search field is outside its source")?;
    let end = start
        .checked_add(part.len())
        .context("search field overflow")?;
    ensure!(
        whole.get(start..end) == Some(part),
        "invalid search field range"
    );
    Ok(start..end)
}

fn boundary(text: &[u16], index: usize) -> bool {
    index == 0
        || index == text.len()
        || !(matches!(text[index - 1], 0xd800..=0xdbff) && matches!(text[index], 0xdc00..=0xdfff))
}

fn delta(body: &str, breadcrumbs: &str) -> Result<Vec<Op>> {
    let body: Vec<_> = body.encode_utf16().collect();
    let target: Vec<_> = breadcrumbs.encode_utf16().collect();
    if body.len() < KEY || target.len() < KEY {
        return Ok(vec![Op::Literal(breadcrumbs.to_owned())]);
    }
    let mut dictionary = HashMap::<[u16; KEY], u32>::new();
    dictionary.try_reserve(body.len() / STEP + 1)?;
    for i in (0..=body.len() - KEY).step_by(STEP) {
        if boundary(&body, i) {
            let key = body[i..i + KEY].try_into().expect("fixed slice");
            dictionary.insert(key, u32::try_from(i)?);
        }
    }

    let (mut index, mut literal) = (0, 0);
    let mut ops = Vec::new();
    while index + KEY <= target.len() {
        if !boundary(&target, index) {
            index += 1;
            continue;
        }
        let key: [u16; KEY] = target[index..index + KEY].try_into().expect("fixed slice");
        let Some(&offset) = dictionary.get(&key) else {
            index += 1;
            continue;
        };
        let offset = offset as usize;
        let mut len = KEY;
        while offset + len < body.len()
            && index + len < target.len()
            && body[offset + len] == target[index + len]
        {
            len += 1;
        }
        while len >= MINIMUM && (!boundary(&body, offset + len) || !boundary(&target, index + len))
        {
            len -= 1;
        }
        if len < MINIMUM {
            index += 1;
            continue;
        }
        if literal < index {
            ops.push(Op::Literal(String::from_utf16(&target[literal..index])?));
        }
        ops.push(Op::Copy([offset, len]));
        index += len;
        literal = index;
    }
    if literal < target.len() {
        ops.push(Op::Literal(String::from_utf16(&target[literal..])?));
    }
    Ok(ops)
}

fn expand(body: &str, ops: &[Op]) -> Result<String> {
    let body: Vec<_> = body.encode_utf16().collect();
    let mut out = String::new();
    for op in ops {
        match op {
            Op::Literal(text) => out.push_str(text),
            Op::Copy([offset, len]) => {
                let end = offset.checked_add(*len).context("search copy overflow")?;
                let part = body.get(*offset..end).context("invalid search copy")?;
                out.push_str(&String::from_utf16(part)?);
            }
        }
    }
    Ok(out)
}

fn pack(script: &str) -> Result<String> {
    let json = json_from_script(script)?;
    let (body, breadcrumbs) = sections(&json)?;
    let body_range = range(&json, body)?;
    let breadcrumb_range = range(&json, breadcrumbs)?;
    let (prefix, middle, suffix, body_first) = if body_range.end <= breadcrumb_range.start {
        (
            &json[..body_range.start],
            &json[body_range.end..breadcrumb_range.start],
            &json[breadcrumb_range.end..],
            true,
        )
    } else {
        ensure!(
            breadcrumb_range.end <= body_range.start,
            "overlapping search fields"
        );
        (
            &json[..breadcrumb_range.start],
            &json[breadcrumb_range.end..body_range.start],
            &json[body_range.end..],
            false,
        )
    };
    let ops = delta(body, breadcrumbs)?;
    ensure!(expand(body, &ops)? == breadcrumbs, "search delta mismatch");
    let payload = serde_json::to_string(&(prefix, body, middle, &ops, suffix, body_first))?
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029");
    Ok(format!("(()=>{{const p={payload}{DECODER}\n"))
}

fn gzip_len(bytes: &[u8]) -> Result<usize> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder.write_all(bytes)?;
    Ok(encoder.finish()?.len())
}

fn asset(book: &Path, prefix: &str) -> Result<(String, Vec<u8>)> {
    let mut names = Vec::new();
    for entry in fs::read_dir(book)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(hash) = name
            .strip_prefix(prefix)
            .and_then(|s| s.strip_suffix(".js"))
        else {
            continue;
        };
        if hash.len() == 8 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            ensure!(entry.file_type()?.is_file(), "unexpected search asset type");
            names.push(name.to_owned());
        }
    }
    ensure!(names.len() == 1, "expected one {prefix} asset");
    let name = names.pop().expect("one asset");
    let data = fs::read(book.join(&name))?;
    Ok((name, data))
}

fn content_name(name: &str, prefix: &str, data: &[u8]) -> Result<()> {
    ensure!(
        name == format!("{prefix}{}.js", &sha256(data)?[..8]),
        "search asset hash mismatch"
    );
    Ok(())
}

fn replace_once(text: &str, before: &str, after: &str) -> Result<String> {
    ensure!(
        text.matches(before).count() == 1,
        "unexpected search reference"
    );
    Ok(text.replacen(before, after, 1))
}

fn check_searcher(name: &str, bytes: &[u8], index: &str) -> Result<()> {
    let text = std::str::from_utf8(bytes)?;
    let reference = format!("path_to_root + '{index}'");
    let template = replace_once(text, &reference, TEMPLATE_REF)?;
    if name == ORIGINAL_SEARCHER {
        ensure!(
            sha256(template.as_bytes())? == TEMPLATE_SHA256,
            "unexpected mdBook searcher template"
        );
    } else {
        content_name(name, "searcher-", bytes)?;
    }
    Ok(())
}

pub(super) fn published_assets(book: &Path) -> Result<[String; 2]> {
    let (index, bytes) = asset(book, "searchindex-")?;
    content_name(&index, "searchindex-", &bytes)?;
    let (searcher, bytes) = asset(book, "searcher-")?;
    check_searcher(&searcher, &bytes, &index)?;
    Ok([index, searcher])
}

fn store(book: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let path = book.join(name);
    match fs::symlink_metadata(&path) {
        Ok(info) => ensure!(
            info.is_file() && fs::read(&path)? == bytes,
            "search asset exists"
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => fs::write(path, bytes)?,
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

pub(super) struct SearchAssets {
    old_index: String,
    new_index: String,
    old_searcher: String,
    new_searcher: String,
}

impl SearchAssets {
    pub(super) fn update(&self, html: &mut String) -> Result<()> {
        let old_index = format!("window.path_to_searchindex_js = \"{}\";", self.old_index);
        let new_index = format!("window.path_to_searchindex_js = \"{}\";", self.new_index);
        let old_searcher = format!(r#"<script src="{}"></script>"#, self.old_searcher);
        let new_searcher = format!(r#"<script src="{}"></script>"#, self.new_searcher);
        *html = replace_once(html, &old_index, &new_index)?;
        *html = replace_once(html, &old_searcher, &new_searcher)?;
        Ok(())
    }
}

pub(super) fn prepare(book: &Path) -> Result<Option<SearchAssets>> {
    let (old_index, original) = asset(book, "searchindex-")?;
    content_name(&old_index, "searchindex-", &original)?;
    if original.len() > MAX_SOURCE {
        println!("Search-index packing skipped above {MAX_SOURCE} bytes.");
        return Ok(None);
    }
    let candidate = pack(std::str::from_utf8(&original)?)?;
    let before = gzip_len(&original)?;
    let after = gzip_len(candidate.as_bytes())?;
    if candidate.len() >= original.len() || after >= before {
        println!("Search-index packing skipped: no size reduction.");
        return Ok(None);
    }
    let new_index = format!("searchindex-{}.js", &sha256(candidate.as_bytes())?[..8]);
    ensure!(new_index != old_index, "unchanged search-index name");
    let (old_searcher, searcher) = asset(book, "searcher-")?;
    ensure!(
        old_searcher == ORIGINAL_SEARCHER,
        "unexpected mdBook searcher name"
    );
    check_searcher(&old_searcher, &searcher, &old_index)?;
    let searcher = std::str::from_utf8(&searcher)?;
    let old_ref = format!("path_to_root + '{old_index}'");
    let new_ref = format!("path_to_root + '{new_index}'");
    let searcher = replace_once(searcher, &old_ref, &new_ref)?;
    let new_searcher = format!("searcher-{}.js", &sha256(searcher.as_bytes())?[..8]);
    ensure!(new_searcher != old_searcher, "unchanged searcher name");
    store(book, &new_index, candidate.as_bytes())?;
    store(book, &new_searcher, searcher.as_bytes())?;
    fs::remove_file(book.join(&old_index))?;
    fs::remove_file(book.join(&old_searcher))?;
    println!(
        "Search index: {} -> {} bytes; gzip {before} -> {after} bytes.",
        original.len(),
        candidate.len()
    );
    Ok(Some(SearchAssets {
        old_index,
        new_index,
        old_searcher,
        new_searcher,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn script(json: &str) -> String {
        format!(
            "{PREFIX}{}{SUFFIX}",
            json.replace('\\', "\\\\").replace('\'', "\\'")
        )
    }

    #[test]
    fn decode_only_the_known_mdbook_wrapper() -> Result<()> {
        let json = r#"{"text":"l'œuf\\folder\n😀"}"#;
        assert_eq!(json_from_script(&script(json))?, json);
        assert!(json_from_script("unexpected").is_err());
        assert!(json_from_script(&format!("{PREFIX}\\n{SUFFIX}")).is_err());
        Ok(())
    }

    #[test]
    fn delta_round_trips_unicode_and_repeated_text() -> Result<()> {
        let body = "une phrase 😀 et 漢字 with repeated entries ".repeat(80);
        let target = format!("before {body} between {body} after");
        let ops = delta(&body, &target)?;
        assert!(ops.iter().any(|op| matches!(op, Op::Copy(_))));
        assert_eq!(expand(&body, &ops)?, target);
        assert_eq!(ops, delta(&body, &target)?);
        assert_eq!(expand("short", &delta("short", "😀")?)?, "😀");
        assert!(expand("small", &[Op::Copy([4, 20])]).is_err());
        Ok(())
    }

    #[test]
    fn packed_payload_reconstructs_every_json_byte() -> Result<()> {
        let body = serde_json::to_string(
            &"😀 é \u{2028} </script> \"quoted\" and repeated words ".repeat(30),
        )?;
        for fields in [
            format!(r#""body":{body},"breadcrumbs":{body}"#),
            format!(r#""breadcrumbs":{body},"body":{body}"#),
        ] {
            let json = format!(r#"{{"__proto__":"a\\b","index":{{"index":{{{fields}}}}}}}"#);
            let packed = pack(&script(&json))?;
            let payload = packed
                .strip_prefix("(()=>{const p=")
                .and_then(|s| s.strip_suffix(&format!("{DECODER}\n")))
                .context("unexpected packed script")?;
            let (prefix, body, middle, ops, suffix, body_first): (
                String,
                String,
                String,
                Vec<Op>,
                String,
                bool,
            ) = serde_json::from_str(payload)?;
            let crumbs = expand(&body, &ops)?;
            let result = if body_first {
                format!("{prefix}{body}{middle}{crumbs}{suffix}")
            } else {
                format!("{prefix}{crumbs}{middle}{body}{suffix}")
            };
            assert_eq!(result, json);
        }
        Ok(())
    }

    #[test]
    fn content_addressed_assets_refuse_unexpected_files() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let book = temp.path();
        let data = b"search asset";
        let name = format!("searchindex-{}.js", &sha256(data.as_slice())?[..8]);
        store(book, &name, data)?;
        store(book, &name, data)?;
        assert!(store(book, &name, b"changed").is_err());
        assert_eq!(asset(book, "searchindex-")?, (name.clone(), data.to_vec()));
        content_name(&name, "searchindex-", data)?;
        let emitted = format!("fallback = path_to_root + '{name}'");
        let emitted_name = format!("searcher-{}.js", &sha256(emitted.as_bytes())?[..8]);
        store(book, &emitted_name, emitted.as_bytes())?;
        assert_eq!(published_assets(book)?, [name.clone(), emitted_name]);
        fs::write(book.join("searchindex-deadbeef.js"), b"other")?;
        assert!(asset(book, "searchindex-").is_err());
        fs::remove_file(book.join("searchindex-deadbeef.js"))?;
        fs::write(book.join(&name), b"changed")?;
        let (name, changed) = asset(book, "searchindex-")?;
        assert!(content_name(&name, "searchindex-", &changed).is_err());
        let index = "searchindex-12345678.js";
        let script = format!("fallback = path_to_root + '{index}'");
        let searcher = format!("searcher-{}.js", &sha256(script.as_bytes())?[..8]);
        check_searcher(&searcher, script.as_bytes(), index)?;
        assert!(check_searcher(&searcher, script.as_bytes(), "searchindex-87654321.js").is_err());
        assert!(check_searcher("searcher-00000000.js", script.as_bytes(), index).is_err());
        assert!(check_searcher(ORIGINAL_SEARCHER, script.as_bytes(), index).is_err());
        Ok(())
    }

    #[test]
    fn keeps_the_original_index_when_packing_does_not_save_space() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let book = temp.path();
        let original = script(r#"{"index":{"index":{"body":{},"breadcrumbs":{}}}}"#);
        let name = format!("searchindex-{}.js", &sha256(original.as_bytes())?[..8]);
        fs::write(book.join(&name), &original)?;
        assert!(prepare(book)?.is_none());
        assert_eq!(asset(book, "searchindex-")?, (name, original.into_bytes()));
        Ok(())
    }

    #[test]
    fn update_only_the_two_expected_html_references() -> Result<()> {
        let assets = SearchAssets {
            old_index: "searchindex-11111111.js".into(),
            new_index: "searchindex-22222222.js".into(),
            old_searcher: "searcher-33333333.js".into(),
            new_searcher: "searcher-44444444.js".into(),
        };
        let mut page = format!(
            "window.path_to_searchindex_js = \"{}\";<script src=\"{}\"></script>",
            assets.old_index, assets.old_searcher
        );
        assert!(assets.update(&mut page.repeat(2)).is_err());
        assets.update(&mut page)?;
        assert!(page.contains(&assets.new_index) && page.contains(&assets.new_searcher));
        assert!(assets.update(&mut page).is_err());
        Ok(())
    }
}

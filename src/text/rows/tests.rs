use super::*;
use sha2::{Digest, Sha256};
use std::io::Write;
use tempfile::NamedTempFile;

fn csv(bytes: &[u8]) -> NamedTempFile {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(bytes).unwrap();
    file
}

#[test]
fn exact_fields_and_complete_raw_fingerprint() -> Result<()> {
    let bytes =
        b"\xef\xbb\xbf\"label\", body ,extra\r\n\" A \",\"  x,\"\"y\"\"\r\nz  \",1\r\nA,,2\r\n\r\n";
    let file = csv(bytes);
    let labels = ["A".to_owned(), " A ".to_owned()];
    let mut docs = open(file.path(), "body", Some(("label", &labels)))?;
    assert_eq!(
        docs.by_ref().collect::<Result<Vec<_>>>()?,
        [
            ("  x,\"y\"\r\nz  ".into(), Some(1)),
            (String::new(), Some(0))
        ]
    );
    assert_eq!(
        docs.finish()?,
        Dataset {
            rows: 2,
            groups: None,
            sha256: hex::encode(Sha256::digest(bytes)),
        }
    );
    Ok(())
}

#[test]
fn prediction_ignores_labels_but_hashes_every_buffer() -> Result<()> {
    let mut previous = None;
    for suffix in ['a', 'b'] {
        // Split a doubled quote across the decoder's 128 KiB input boundary.
        let prefix = "body,label\n  abc  ,\"";
        let pad = "z".repeat(128 * 1024 - prefix.len() - 1);
        let raw = format!("{prefix}{pad}\"\"{suffix}\"\n\"\",unknown");
        let file = csv(raw.as_bytes());
        let mut docs = open(file.path(), "body", None)?;
        assert_eq!(
            docs.by_ref().collect::<Result<Vec<_>>>()?,
            [("  abc  ".into(), None), (String::new(), None)]
        );
        let dataset = docs.finish()?;
        assert_eq!(dataset.sha256, hex::encode(Sha256::digest(raw.as_bytes())));
        assert_ne!(previous.as_ref(), Some(&dataset));
        previous = Some(dataset);
    }
    Ok(())
}

#[test]
fn exhaust_before_finishing_and_stop_on_first_error() -> Result<()> {
    let file = csv(b"body,label\nok,A\nprivate,private\nlater,A\n");
    let labels = ["A".to_owned()];
    let mut partial = open(file.path(), "body", None)?;
    partial.next().unwrap()?;
    assert!(partial.finish().is_err());
    let mut docs = open(file.path(), "body", Some(("label", &labels)))?;
    docs.next().unwrap()?;
    let error = docs.next().unwrap().unwrap_err();
    assert!(!format!("{error:#}").contains("private"));
    assert!(docs.next().is_none());
    assert!(docs.finish().is_err());
    Ok(())
}

fn reject(bytes: &[u8]) {
    let file = csv(bytes);
    let labels = ["A".to_owned()];
    let error = open(file.path(), "body", Some(("label", &labels)))
        .and_then(|mut docs| docs.try_for_each(|row| row.map(drop)))
        .unwrap_err();
    assert!(!format!("{error:#}").contains("private"));
}

#[test]
fn invalid_headers_rows_and_quotes() {
    for raw in [
        "",
        "body,label\n\n",
        "body\nprivate",
        "label\nA",
        "body,label, x,x\nprivate,A,,",
        "body,label,\nprivate,A,",
        "bo\"dy,label\nprivate,A",
        "body,label\nprivate",
        "body,label\nprivate,A,more",
        "body,label\nprivate, A",
        "body,label\nprivate,a",
        "body,label\nprivate,\"A",
        "body,label\n\"private\"x,A",
        "body,label\npri\"vate,A",
        "body,label,x\nprivate,A,\"unclosed\nnext",
    ] {
        reject(raw.as_bytes());
    }
    reject(b"body,label,x\nprivate,A,\xff");
    reject(b"body,label,x,y\nprivate,A,\xc3,\xa9");
    let file = csv(b"body\nprivate");
    assert!(open(file.path(), "body", Some(("body", &[]))).is_err());
}

#[test]
fn decoded_byte_and_field_limits() -> Result<()> {
    let exact = "é".repeat(2048);
    let file = csv(format!("body\n{exact}").as_bytes());
    let mut docs = open(file.path(), "body", None)?;
    assert_eq!(docs.next().unwrap()?, (exact.clone(), None));
    reject(format!("body,label\n{exact} ,A").as_bytes());
    reject(format!("body,label,x\nprivate,A,{}", "x".repeat(1024 * 1024)).as_bytes());
    let extra = (0..4095).map(|i| format!(",x{i}")).collect::<String>();
    reject(format!("body,label{extra}\nprivate,A{}", ",".repeat(4095)).as_bytes());
    Ok(())
}

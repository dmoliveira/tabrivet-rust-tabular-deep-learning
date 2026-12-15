use super::*;

const LIMITS: VocabularyLimits = VocabularyLimits {
    max_terms: 8,
    max_token_bytes: 8,
    max_document_bytes: 64,
};

#[test]
fn trigrams_are_scalar_windows_with_independent_binary_df() -> Result<()> {
    let f = TextFeatures::WordsAndTrigrams;
    let limits = VocabularyLimits::default();
    let docs = ["É! 即食麵 cat cat", "é 即食麵 CATCH", "cat"];
    let v = f.fit(docs, 2, limits)?;
    assert!(v.terms().eq([
        "cat",
        "~^ca",
        "~^é$",
        "~^即食",
        "~at$",
        "~cat",
        "~即食麵",
        "~食麵$",
        "é",
        "即食麵"
    ]));
    let new = ["CATALOG", "é", "食麵", "c at", "CAT cat", ""];
    let x = v.transform(new, 512)?;
    assert_eq!(x.row(0)?, [(1, 1.), (5, 1.)]);
    assert_eq!(x.row(3)?, [(4, 1.)]); // "at" ends here but no "cat" spans the space
    assert!(x.row_lengths().eq([2, 2, 1, 1, 4, 0]));
    let restored = BinaryVocabulary::from_terms(v.terms().map(String::from).collect(), limits)?;
    assert_eq!(restored.transform(new, 512)?, x);
    assert!(f.fit(["aaaaa", "aa"], 2, limits)?.column("~aaa").is_none());
    assert!(f.fit(["aaaaa"], 2, limits).is_err());
    assert!(
        f.fit(
            ["abcd abcd"],
            1,
            VocabularyLimits {
                max_terms: 4,
                ..limits
            }
        )
        .is_err()
    );
    for invalid in ["~", "~a", "~abcx", "~~ab", "~^a^", "~a$b", "~^^$", "~Été"] {
        assert!(BinaryVocabulary::from_terms(vec![invalid.into()], limits).is_err());
    }
    Ok(())
}

#[test]
fn training_df_is_binary_and_order_independent() -> Result<()> {
    let docs = ["Z Z z rare RARE rare", "beta z alpha", "", "ALPHA beta"];
    let a = BinaryVocabulary::fit(docs, 2, LIMITS)?;
    let b = BinaryVocabulary::fit(docs.into_iter().rev(), 2, LIMITS)?;
    assert!(a.terms().eq(["alpha", "beta", "z"]));
    assert!(a.terms().eq(b.terms()));
    let expected = CsrMatrix::from_triplets(
        4,
        3,
        [
            (0, 2, 1.),
            (1, 0, 1.),
            (1, 1, 1.),
            (1, 2, 1.),
            (3, 0, 1.),
            (3, 1, 1.),
        ],
    )?;
    assert_eq!(a.transform(docs, 256)?, expected);
    let held_out = ["rare new", "new rare", "z Z alpha Z", "", "!!!"];
    let x = a.transform(held_out, 256)?;
    assert_eq!(x.shape(), (5, 3));
    assert!(x.row_lengths().eq([0, 0, 2, 0, 0]));
    assert_eq!(x.row(2)?, [(0, 1.), (2, 1.)]);
    let saved = a.terms().map(str::to_owned).collect();
    let restored = BinaryVocabulary::from_terms(saved, LIMITS)?;
    assert_eq!(restored.transform(held_out, 256)?, x);
    Ok(())
}

#[test]
fn full_unicode_lowercase_precedes_splitting() -> Result<()> {
    let words = BinaryVocabulary::fit(["İX 42_Été ΟΣ A'B"], 1, LIMITS)?;
    assert!(words.terms().eq(["42", "a", "b", "i", "x", "été", "ος"]));
    let x = words.transform(["İX", "ΟΣ", "E\u{301}te\u{301}"], 128)?;
    assert_eq!(x.row(0)?, [(3, 1.), (4, 1.)]);
    assert_eq!(x.row(1)?, [(6, 1.)]);
    assert!(x.row(2)?.is_empty()); // no Unicode normalization
    Ok(())
}

#[test]
fn empty_axes_fail_but_empty_rows_are_real() -> Result<()> {
    let empty = std::iter::empty::<&str>();
    assert!(BinaryVocabulary::fit(empty.clone(), 1, LIMITS).is_err());
    assert!(BinaryVocabulary::fit(["", "?!"], 1, LIMITS).is_err());
    assert!(BinaryVocabulary::fit(["x x"], 2, LIMITS).is_err());
    assert!(BinaryVocabulary::fit(["x"], 0, LIMITS).is_err());
    let v = BinaryVocabulary::fit(["x"], 1, LIMITS)?;
    assert!(v.transform(empty, 64).is_err());
    let offsets = 3 * size_of::<usize>();
    let x = v.transform(["", "unknown"], offsets)?;
    assert_eq!(x.shape(), (2, 1));
    assert_eq!(x.summary().nonzero, 0);
    assert!(v.transform(["", ""], offsets - 1).is_err());
    let docs = ["x x", ""];
    let bytes = offsets + 8;
    assert_eq!(v.transform(docs, bytes)?.summary().sparse_bytes, bytes);
    assert!(v.transform(docs, bytes - 1).is_err());
    Ok(())
}

#[test]
fn limits_apply_before_filtering_and_lookup() -> Result<()> {
    let limits = VocabularyLimits {
        max_terms: 2,
        max_token_bytes: 2,
        max_document_bytes: 5,
    };
    let v = BinaryVocabulary::fit(["É É", "a É"], 2, limits)?;
    assert!(v.terms().eq(["é"]));
    assert_eq!(v.transform(["É É"], 64)?.row(0)?, [(0, 1.)]);
    let e = BinaryVocabulary::fit(["a b c", "a"], 2, limits).unwrap_err();
    assert!(format!("{e:#}").contains("distinct terms"));
    for (doc, reason) in [("éé", "token"), ("!!!!!!", "document")] {
        let fit = BinaryVocabulary::fit([doc], 1, limits).unwrap_err();
        let apply = v.transform([doc], 64).unwrap_err();
        for error in [fit, apply] {
            assert!(format!("{error:#}").contains(&format!("{reason} exceeds")));
        }
    }
    for bad in [
        VocabularyLimits {
            max_terms: 0,
            ..limits
        },
        VocabularyLimits {
            max_token_bytes: 0,
            ..limits
        },
        VocabularyLimits {
            max_document_bytes: 0,
            ..limits
        },
    ] {
        assert!(BinaryVocabulary::fit(["a"], 1, bad).is_err());
        assert!(BinaryVocabulary::from_terms(vec!["a".into()], bad).is_err());
    }
    Ok(())
}

#[test]
fn restore_rejects_invalid_columns_instead_of_reordering() {
    for terms in [
        vec![],
        vec![""],
        vec!["a", "a"],
        vec!["z", "a"],
        vec!["A"],
        vec!["a-b"],
        vec!["a b"],
        vec!["i\u{307}"],
        vec!["ééééé"],
    ] {
        assert!(
            BinaryVocabulary::from_terms(terms.into_iter().map(String::from).collect(), LIMITS)
                .is_err()
        );
    }
    let limits = VocabularyLimits {
        max_terms: 1,
        ..LIMITS
    };
    assert!(BinaryVocabulary::from_terms(vec!["a".into(), "b".into()], limits).is_err());
}

#[test]
fn source_and_budget_errors_stop_consumption() -> Result<()> {
    fn failing() -> impl Iterator<Item = Result<String>> {
        [
            Ok("a".to_owned()),
            Err(std::io::Error::other("source failed").into()),
        ]
        .into_iter()
        .chain(std::iter::once_with(|| panic!("read past error")))
    }
    let v = BinaryVocabulary::fit(["a"], 1, LIMITS)?;
    for e in [
        BinaryVocabulary::try_fit(failing(), 1, LIMITS).unwrap_err(),
        v.try_transform(failing(), 256).unwrap_err(),
    ] {
        assert!(e.is::<std::io::Error>());
        assert!(format!("{e:#}").contains("document 2"));
    }
    let docs = std::iter::once(Ok("a")).chain(std::iter::once_with(|| panic!("read past budget")));
    assert!(v.try_transform(docs, 2 * size_of::<usize>()).is_err());
    Ok(())
}

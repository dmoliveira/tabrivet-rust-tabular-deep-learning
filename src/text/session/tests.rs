use super::*;
use crate::{
    features::TextFeatures::{self, Words, WordsAndTrigrams},
    matrix::classifier::{
        Architecture::{self, Logistic, Relu},
        Classifier, Shape,
    },
};

fn fixture(
    features: TextFeatures,
    architecture: Architecture,
    classes: usize,
) -> Result<Predictor> {
    let vocabulary = features.fit(["a cat İX ΟΣ été 𐐀 中国 abc 10"], 1, Default::default())?;
    let shape = Shape {
        features: vocabulary.terms().len(),
        architecture,
        classes,
    };
    let weights = (0..shape.parameter_count()?)
        .map(|i| ((i * 11 % 37) as f32 - 18.) / 32.)
        .collect();
    let model = Classifier::from_parameters(shape, weights)?;
    let labels = (0..classes)
        .map(|i| format!("label{i}"))
        .collect::<Vec<_>>();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("one.safetensors");
    let digest = model.save(&path, &vocabulary.into_terms(), &labels)?;
    let reader = Predictor::load(&path)?;
    assert_eq!(reader.content_sha256(), digest);
    assert_eq!(reader.labels(), labels);
    Ok(reader)
}

fn bits(scores: &[f32]) -> Vec<u32> {
    scores.iter().map(|p| p.to_bits()).collect()
}

#[test]
fn sessions_match_owned_and_batched_predictions_bit_for_bit() -> Result<()> {
    let full = "a ".repeat(2048);
    let expanded = "İ".repeat(2048);
    let longest = "é".repeat(128);
    let docs = [
        full.as_str(),
        "",
        "!!!",
        "qv9",
        "CAT a Cat",
        "a cat",
        "catalog",
        "ΟΣ",
        "İX",
        "i x",
        "𐐀 中国 10/10",
        "E\u{301}te\u{301}",
        "été",
        &expanded,
        &longest,
    ];
    for f in [Words, WordsAndTrigrams] {
        for arch in [Logistic, Relu { hidden: 7 }] {
            for k in [2, 4] {
                let model = fixture(f, arch, k)?;
                assert_eq!(model.vocabulary().lookup_bytes() > 0, f == WordsAndTrigrams);
                let x = model.vocabulary().transform(docs, MATRIX_BYTES)?;
                let batch = model.classifier().predict_proba(&x, OUTPUT_BYTES)?;
                let vectors = model.classifier().embed(&x, OUTPUT_BYTES)?;
                let mut a = model.session()?;
                let mut b = model.session()?;
                let saved = a.predict_one("a")?.to_vec();
                let mut other = b.predict_one("cat")?;
                for (i, doc) in docs.iter().enumerate() {
                    let expected = bits(batch.row(i)?);
                    assert_eq!(bits(&model.predict_one(doc)?), expected);
                    assert_eq!(bits(a.predict_one(doc)?), expected);
                    let embedding = bits(vectors.row(i)?);
                    assert_eq!(bits(a.embed_one(doc)?), embedding);
                    let pair = a.predict_with_embedding(doc)?;
                    assert_eq!(bits(pair.probabilities), expected);
                    assert_eq!(bits(pair.embedding), embedding);
                    assert_eq!(other, model.predict_one("cat")?);
                    other = b.predict_one("cat")?;
                }
                assert_eq!(a.predict_one(&full)?, saved);
                assert_eq!(batch.row(1)?, batch.row(2)?);
                assert_eq!(batch.row(4)?, batch.row(5)?);
                assert_eq!(batch.row(8)?, batch.row(9)?);
                let bytes = a.buffer_bytes();
                let pointer = a.predict_one("")?.as_ptr();
                let vector = a.embed_one("")?.as_ptr();
                for doc in docs.iter().rev() {
                    let pair = a.predict_with_embedding(doc)?;
                    assert_eq!(pair.probabilities.as_ptr(), pointer);
                    assert_eq!(pair.embedding.as_ptr(), vector);
                    assert_eq!(a.buffer_bytes(), bytes);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn rejected_suffix_does_not_leak_a_valid_prefix_or_discard_capacity() -> Result<()> {
    let model = fixture(WordsAndTrigrams, Relu { hidden: 4 }, 2)?;
    let mut session = model.session()?;
    let long = "a ".repeat(2048);
    let expected = session.predict_one(&long)?.to_vec();
    let bytes = session.buffer_bytes();
    let empty = model.predict_one("")?;
    assert_ne!(expected, empty);
    for bad in [
        format!("{long}b"),
        format!("cat {}", "q".repeat(257)),
        format!("a {}", "中".repeat(86)),
        format!("a {}", "é".repeat(129)),
    ] {
        let owned = model.predict_one(&bad).unwrap_err();
        let error = session.predict_one(&bad).unwrap_err();
        assert_eq!(format!("{error:#}"), format!("{owned:#}"));
        assert!(session.embed_one(&bad).is_err());
        assert!(session.predict_with_embedding(&bad).is_err());
        assert_eq!(session.predict_one("!")?, empty);
        assert_eq!(session.predict_one("a")?, expected);
        assert_eq!(session.buffer_bytes(), bytes);
    }
    assert_eq!(session.predict_one(&"q".repeat(256))?, empty);
    Ok(())
}

#[test]
fn column_order_and_multiplicity_cannot_change_a_rounded_tie() -> Result<()> {
    let huge = (1u64 << 54) as f32;
    let model = Predictor {
        model: Classifier::from_parameters(
            Shape {
                features: 3,
                classes: 2,
                architecture: Logistic,
            },
            vec![huge, 0., 1., 0., -huge, 0., 0., 0.],
        )?,
        vocabulary: Words.fit(["a b c"], 1, Default::default())?,
        labels: vec!["left".into(), "right".into()],
        digest: String::new(),
    };
    let mut session = model.session()?;
    // In encounter order (a, c, b) the small term would survive.
    assert_eq!(session.predict_one("a c b a")?, [0.5, 0.5]);
    assert_eq!(session.predict_one("B b")?, model.predict_one("b")?);
    assert!(session.predict_one("b")?[0] > 0.7);
    Ok(())
}

#[test]
fn the_session_observes_the_same_logical_budget_as_an_owned_row() -> Result<()> {
    let model = fixture(Words, Relu { hidden: 4 }, 2)?;
    let width = model.vocabulary().terms().len();
    let m = model.classifier();
    let x = model.vocabulary().transform([""], MATRIX_BYTES)?;
    // Work: six f64, output: two f32, collected result: two f32.
    for limit in [63, 64] {
        let session = Scorer::for_text(m, width, MATRIX_BYTES, limit);
        assert_eq!(session.is_ok(), m.predict_proba(&x, limit).is_ok());
        assert_eq!(session.is_ok(), limit == 64);
    }
    let mut scorer = Scorer::for_text(m, width, MATRIX_BYTES, 64)?;
    assert_eq!(scorer.buffer_bytes(), 56);
    // The borrowed pair needs 56 + 16 bytes. A rejected request must
    // leave ordinary probabilities usable within their smaller budget.
    let expected = scorer.presence(&[])?.to_vec();
    assert!(scorer.paired_presence(&[]).is_err());
    assert!(scorer.embed_presence(&[]).is_err());
    assert_eq!(scorer.buffer_bytes(), 56);
    assert_eq!(scorer.presence(&[])?, expected);
    let mut exact = Scorer::for_text(m, width, MATRIX_BYTES, 72)?;
    assert_eq!(exact.buffer_bytes(), 56);
    assert_eq!(exact.paired_presence(&[])?.probabilities, expected);
    assert_eq!(exact.buffer_bytes(), 72);
    assert!(scorer.presence(&[width as u32]).is_err());
    assert!(Scorer::for_text(m, width + 1, MATRIX_BYTES, 64).is_err());
    Ok(())
}

#[test]
fn rounded_embeddings_do_not_feed_the_head_or_softmax() -> Result<()> {
    // Both logits round to 2^26 in f32. In f64 they differ by one.
    let big = (1_u64 << 26) as f32;
    for (architecture, weights) in [
        (Logistic, vec![1., 0., big, big]),
        (Relu { hidden: 1 }, vec![1., big, 1., 0., 0., big]),
    ] {
        let model = Predictor {
            model: Classifier::from_parameters(
                Shape {
                    features: 1,
                    classes: 2,
                    architecture,
                },
                weights,
            )?,
            vocabulary: Words.fit(["soup"], 1, Default::default())?,
            labels: vec!["left".into(), "right".into()],
            digest: String::new(),
        };
        let mut session = model.session()?;
        let row = session.predict_with_embedding("soup")?;
        assert_eq!(
            row.embedding,
            vec![big; model.classifier().shape().embedding_width()]
        );
        assert_eq!(row.probabilities, model.predict_one("soup")?);
        assert!((row.probabilities[0] - 0.7310586).abs() < 1e-7);
    }
    Ok(())
}

#[test]
fn unrepresentable_logit_rejects_only_the_requested_vector() -> Result<()> {
    let model = Predictor {
        model: Classifier::from_parameters(
            Shape {
                features: 2,
                classes: 2,
                architecture: Logistic,
            },
            vec![f32::MAX, 0., f32::MAX, 0., 0., 0.],
        )?,
        vocabulary: Words.fit(["a b"], 1, Default::default())?,
        labels: vec!["left".into(), "right".into()],
        digest: String::new(),
    };
    let mut session = model.session()?;
    assert!(session.predict_with_embedding("b a").is_err());
    assert!(session.embed_one("a b").is_err());
    assert_eq!(session.predict_one("a b")?, [1., 0.]);
    let next = session.predict_with_embedding("")?;
    assert_eq!(next.embedding, [0., 0.]);
    assert_eq!(next.probabilities, [0.5, 0.5]);
    Ok(())
}

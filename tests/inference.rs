//! Independent v1 fixture for both build modes. No trainer or download required.
use anyhow::Result;
use safetensors::{
    Dtype,
    tensor::{self, TensorView},
};
use std::{collections::HashMap, fs, path::Path};
use tabrivet::{
    Calibration, IndexPrecision, NeighborOptions, PermutationOptions, Predictor, RankedRow, Region,
    RetrievalOptions, Row, artifact,
    device::Backend,
    matrix::{CsrMatrix, DenseMatrix},
    metrics::Prediction,
    ranking,
};

#[path = "inference/class_session.rs"]
mod class_session;
#[path = "inference/dataset_root.rs"]
mod dataset_root;
#[path = "inference/ensemble.rs"]
mod ensemble;
#[path = "inference/fold_export.rs"]
mod fold_export;
#[path = "inference/label_audit.rs"]
mod label_audit;
#[path = "inference/neighbor_support.rs"]
mod neighbor_support;
#[path = "inference/piecewise.rs"]
mod piecewise;
#[cfg(not(feature = "torch"))]
#[path = "inference/shared.rs"]
mod shared;
#[path = "inference/stopping.rs"]
mod stopping;
#[path = "inference/weighted.rs"]
mod weighted;

fn fixture(path: &Path) -> Result<()> {
    // Fixed bytes and digest keep the loader test independent of the writer.
    let header = r#"{"version":1,"profile":{"schema":{"task":"regression","target":"y","features":["x"],"classes":null},"model":{"width":2,"blocks":1},"columns":[{"mean":3.0,"std":2.0}],"target":{"mean":10.0,"std":2.0}},"progress":null}"#;
    write_fixture(
        path,
        header,
        vec![1., 2., 3., 4.],
        Some("e9009ceb0ab29f4a4f6457315762c4a3d9a680e7a6f485aa4c92f8cd44936a72"),
    )
}

fn write_fixture(path: &Path, header: &str, weights: Vec<f32>, digest: Option<&str>) -> Result<()> {
    let tensors = [
        ("model.input.weight", vec![2, weights.len() / 2], weights),
        ("model.input.bias", vec![2], vec![0.5, -1.]),
        ("model.block.0.weight", vec![2, 2], vec![0., 1., 1., 0.]),
        ("model.block.0.bias", vec![2], vec![0., 0.]),
        ("model.output.weight", vec![1, 2], vec![0.25, -0.5]),
        ("model.output.bias", vec![1], vec![1.]),
    ];
    write_layers(path, header, tensors, digest)
}

fn write_layers<const N: usize>(
    path: &Path,
    header: &str,
    layers: [(&str, Vec<usize>, Vec<f32>); N],
    digest: Option<&str>,
) -> Result<()> {
    let tensors = layers.map(|(name, shape, data)| {
        (
            name,
            shape,
            data.into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
    });
    let digest = digest.map(str::to_owned).unwrap_or_else(|| {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(b"tabrivet-v1\0");
        let mut field = |bytes: &[u8]| {
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        field(header.as_bytes());
        for (name, _, bytes) in &tensors {
            field(name.as_bytes());
            field(bytes);
        }
        hex::encode(hash.finalize())
    });
    let metadata = HashMap::from([
        ("tabrivet".to_owned(), header.to_owned()),
        ("sha256".to_owned(), digest),
    ]);
    let mut views = Vec::new();
    for (name, shape, bytes) in &tensors {
        views.push((*name, TensorView::new(Dtype::F32, shape.clone(), bytes)?));
    }
    fs::write(path, tensor::serialize(views, Some(metadata))?)?;
    Ok(())
}

fn binary_fixture(path: &Path) -> Result<()> {
    let header = r#"{"version":1,"profile":{"schema":{"task":"binary","target":"y","features":["x"],"classes":null},"model":{"width":2,"blocks":1},"columns":[{"mean":3.0,"std":2.0}],"target":{"mean":0.0,"std":1.0}},"progress":null}"#;
    write_fixture(path, header, vec![1., 2., 3., 4.], None)
}

#[test]
fn review_queues_keep_cutoff_ties_across_batches_and_temperature_scaling() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let path = p.join("binary.safetensors");
    binary_fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let cal = p.join("cal.csv");
    let input = p.join("fresh.csv");
    fs::write(&cal, "x,y\n2,0\n4,1\n6,0\n")?;
    fs::write(&input, "x,y\n3,1\n3,0\n3,0\n3,1\n3,1\n")?;
    let (temperature, _) = model.fit_temperature(&cal, 1)?;
    let scaled = model.temperature_scaled(&temperature)?;
    let budgets = &[20, 40, 60, 80, 100];
    assert!(
        scaled
            .classification_report_with_review(&cal, 2, budgets)
            .is_err()
    );
    let raw = model.classification_report_with_review(&input, 1, budgets)?;
    let calibrated = scaled.classification_report_with_review(&input, 3, budgets)?;
    let options = tabrivet::ClassificationOptions {
        positive_reliability: true,
        ..Default::default()
    };
    let check = p.join("check.csv");
    fs::write(&check, "x,y\n4,1\n4,0\n")?;
    for report in [
        model.classification_report_with_options(&check, 1, options)?,
        scaled.classification_report_with_options(&check, 2, options)?,
    ] {
        let p = report.positive_reliability.unwrap().bins[0].mean_probability;
        assert!((report.brier_score - ((1. - p).powi(2) + p * p) / 2.).abs() < 1e-14);
    }
    assert_eq!(raw.review, calibrated.review);
    let queue = raw.review.unwrap();
    let b = &queue.budgets[2];
    assert_eq!((b.reviewed, b.min_positives, b.max_positives), (3, 1, 3));
    assert_eq!(b.expected_positives, 1.8);
    assert_eq!(b.tie.unwrap().rows, 5);
    assert!(queue.svg()?.contains("expected positives 1.80, range 1–3"));
    Ok(())
}

#[test]
fn suffix_csv_keeps_raw_event_ids_and_publishes_only_complete_results() -> Result<()> {
    use tabrivet::{Schema, Task, features::SuffixModel};
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let mut schema = Schema::new(Task::Binary, "next", vec!["numeric".into()]);
    schema.categorical = vec!["earlier".into(), "last".into()];
    schema.hash_buckets.insert("last".into(), 1);
    schema.piecewise_bins.insert("numeric".into(), 4);
    schema.min_frequency = Some(10);
    let training = p.join("train.csv");
    fs::write(&training, "next,last,earlier\n1,0,1\n1,0,1\n0,1,0\n")?;
    let counts = SuffixModel::fit_csv(&training, &schema, 2, 512)?;
    assert_eq!(counts.counts(&[1, 0])?, [0, 2]);
    let path = p.join("history.safetensors");
    counts.save(&path)?;
    let model = SuffixModel::load(&path, 512)?.with_threads(2)?;
    assert_eq!(model.source(), counts.source());
    assert!(model.source().unwrap().schema.hash_buckets.is_empty());
    assert!(model.source().unwrap().schema.piecewise_bins.is_empty());
    let input = p.join("queries.csv");
    let output = p.join("predictions.csv");
    for invalid in ["", "2", "01", "+1", "1.0", "-1", "??"] {
        fs::write(&input, format!("last,earlier\n0,1\n{invalid},0\n"))?;
        let e = model.predict_csv(&input, &output, 4, 1, None).unwrap_err();
        assert!(e.to_string().contains("data row 2"), "{e}");
        assert!(!output.exists());
    }
    fs::write(&input, "last,earlier\n0,1\n1,0\n")?;
    assert_eq!(model.predict_csv(&input, &output, 4, 1, None)?, 2);
    let before = fs::read(&output)?;
    assert!(model.predict_csv(&input, &output, 2, 1, None).is_err());
    assert_eq!(fs::read(&output)?, before);
    Ok(())
}

#[test]
fn neighbor_votes_blend_and_obey_compact_index_budget() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("binary.safetensors");
    binary_fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    // Three equal cosines for two slots: choosing the first two gives a tied vote.
    let vectors = DenseMatrix::from_flat(2, vec![1., 0., 1., 0., 1., 0., 0., 1.])?;
    let query = DenseMatrix::from_flat(2, vec![1., 0., 0., 1.])?;
    let bytes = 4 * (4 * 2 + 9);
    let options = NeighborOptions {
        k: 2,
        weight: 1.,
        batch_size: 2,
        max_index_bytes: bytes,
        search_threads: Some(1),
    };
    let classifier =
        model.neighbor_classifier_from_embeddings(vectors.clone(), vec![1, 0, 1, 0], options)?;
    assert_eq!(
        (classifier.reference_rows(), classifier.index_bytes()),
        (4, bytes)
    );
    assert_eq!(classifier.reference_sha256(), None);
    let predictions = classifier.predict_embeddings(&query)?;
    assert_eq!(
        predictions,
        vec![
            Prediction::Classification {
                prediction: 0,
                probabilities: vec![0.5, 0.5],
            };
            2
        ]
    );
    let network = model.predict_embeddings(&query)?;
    let zero = classifier.with_rule(2, 0.)?;
    assert_eq!(zero.predict_embeddings(&query)?, network);
    let blend = zero.with_rule(2, 0.4)?;
    for (actual, base) in blend.predict_embeddings(&query)?.iter().zip(&network) {
        let (
            Prediction::Classification {
                prediction,
                probabilities,
            },
            Prediction::Classification {
                probabilities: original,
                ..
            },
        ) = (actual, base)
        else {
            panic!("expected classification")
        };
        for i in 0..2 {
            assert!((probabilities[i] - (0.6 * original[i] + 0.2)).abs() < 1e-6);
        }
        assert_eq!(
            *prediction,
            usize::from(probabilities[1] > probabilities[0])
        );
    }
    let capped = blend.with_rule(65_536, 1.)?;
    assert_eq!(capped.predict_embeddings(&query)?[0], predictions[0]);
    assert!(
        model
            .neighbor_classifier_from_embeddings(
                vectors.clone(),
                vec![1, 0, 1, 0],
                NeighborOptions {
                    max_index_bytes: bytes - 1,
                    ..options
                },
            )
            .is_err()
    );
    for labels in [vec![0, 1], vec![0, 1, 2, 0]] {
        assert!(
            model
                .neighbor_classifier_from_embeddings(vectors.clone(), labels, options)
                .is_err()
        );
    }
    for invalid in [
        NeighborOptions { k: 0, ..options },
        NeighborOptions {
            k: 65_537,
            ..options
        },
        NeighborOptions {
            weight: -0.1,
            ..options
        },
        NeighborOptions {
            weight: 1.1,
            ..options
        },
        NeighborOptions {
            weight: f64::NAN,
            ..options
        },
        NeighborOptions {
            batch_size: 0,
            ..options
        },
        NeighborOptions {
            search_threads: Some(0),
            ..options
        },
    ] {
        assert!(
            model
                .neighbor_classifier_from_embeddings(vectors.clone(), vec![1, 0, 1, 0], invalid)
                .is_err()
        );
    }
    let regression = dir.path().join("regression.safetensors");
    fixture(&regression)?;
    assert!(
        Predictor::load(&regression, Backend::Cpu)?
            .neighbor_classifier_from_embeddings(vectors, vec![1, 0, 1, 0], options)
            .is_err()
    );
    Ok(())
}

#[test]
fn int8_lookup_can_change_a_vote_without_rounding_the_network_input() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("binary.safetensors");
    binary_fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let v = DenseMatrix::from_flat(2, vec![1., 0.002, 1., 0.])?;
    let q = DenseMatrix::from_flat(2, vec![1., 0.0001])?;
    let base = model.predict_embeddings(&q)?;
    let opts = NeighborOptions {
        k: 1,
        weight: 1.,
        max_index_bytes: 22,
        ..Default::default()
    };
    let build = |max_index_bytes| {
        model.neighbor_classifier_from_embeddings_with_precision(
            v.clone(),
            vec![1, 0],
            NeighborOptions {
                max_index_bytes,
                ..opts
            },
            IndexPrecision::Int8,
        )
    };
    assert!(build(21).is_err());
    assert!(
        model
            .neighbor_classifier_from_embeddings(v.clone(), vec![1, 0], opts)
            .is_err()
    );
    let index = build(22)?;
    assert_eq!(index.index_precision(), IndexPrecision::Int8);
    assert_eq!(index.index_bytes(), 22);
    let pair = index.index().search(q.row(0)?, 2)?;
    assert_eq!(pair, [(0, 1.), (1, 1.)]);
    assert_eq!(index.reference_labels(), [1, 0]);
    assert_eq!(
        index.predict_embeddings(&q)?,
        [Prediction::Classification {
            prediction: 1,
            probabilities: vec![0., 1.]
        }]
    );
    assert_eq!(index.with_search_below(0.)?.predict_embeddings(&q)?, base);
    let exact = model.neighbor_classifier_from_embeddings(
        v,
        vec![1, 0],
        NeighborOptions {
            max_index_bytes: 34,
            ..opts
        },
    )?;
    assert_eq!(
        exact.predict_embeddings(&q)?,
        [Prediction::Classification {
            prediction: 0,
            probabilities: vec![1., 0.]
        }]
    );
    Ok(())
}

#[test]
fn selective_search_preserves_interleaved_direct_predictions_and_cutoff_ties() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("binary.safetensors");
    binary_fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let catalog = DenseMatrix::from_flat(2, vec![0., 2.])?;
    let options = NeighborOptions {
        weight: 1.,
        search_threads: Some(4),
        ..Default::default()
    };
    let classifier = model.neighbor_classifier_from_embeddings(catalog, vec![1], options)?;
    // Binary logit = 1 + x/4 − y/2. Only [0,2] has exactly tied classes.
    let mut values = [20., 0., 0., 2., 0., 0., 0., 2.].repeat(18);
    values.extend([0., 20.]);
    let query = DenseMatrix::from_flat(2, values)?;
    let base = model.predict_embeddings(&query)?;
    let classifier = classifier.with_search_below(0.5)?;
    assert_eq!(classifier.predict_embeddings(&query)?, base);
    let classifier = classifier.with_search_below(0.51)?;
    let mixed = classifier.predict_embeddings(&query)?;
    assert_eq!(mixed.len(), base.len());
    for (i, result) in mixed.iter().enumerate() {
        if i % 2 == 1 {
            assert_eq!(
                result,
                &Prediction::Classification {
                    prediction: 1,
                    probabilities: vec![0., 1.]
                }
            );
        } else {
            assert_eq!(result, &base[i]);
        }
    }
    // The zero vector is valid for the network alone, never for cosine.
    assert!(
        classifier
            .with_search_below(0.9)?
            .predict_embeddings(&query)
            .is_err()
    );
    Ok(())
}

#[test]
fn neighbor_csv_compares_fresh_rows_and_detects_reused_bytes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("binary.safetensors");
    binary_fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let row = Row::new(&[Some(3.)], &[]);
    let Prediction::Classification {
        prediction: network_class,
        ..
    } = model.predict_mixed(row.numeric, row.categorical)?
    else {
        panic!("expected classification")
    };
    let vote = 1 - network_class;
    let reference = dir.path().join("reference.csv");
    fs::write(&reference, format!("x,y\n3,{vote}\n3,{vote}\n3,{vote}\n"))?;
    let options = NeighborOptions {
        k: 9,
        weight: 1.,
        batch_size: 2,
        max_index_bytes: 3 * (4 * 2 + 9),
        ..Default::default()
    };
    let classifier = model.neighbor_classifier(&reference, options)?;
    assert_eq!(
        (classifier.reference_rows(), classifier.index_bytes()),
        (3, options.max_index_bytes)
    );
    assert_eq!(classifier.reference_sha256().map(str::len), Some(64));
    assert!(
        model
            .neighbor_classifier(
                &reference,
                NeighborOptions {
                    max_index_bytes: options.max_index_bytes - 1,
                    ..options
                }
            )
            .is_err()
    );
    let copied = dir.path().join("copy.csv");
    fs::copy(&reference, &copied)?;
    assert!(classifier.compare_csv(&copied).is_err());
    let input = dir.path().join("fresh.csv");
    fs::write(&input, format!("x,y\n3,{vote}\n3,{network_class}\n"))?;
    let report = classifier.compare_csv(&input)?;
    let compact = model.neighbor_classifier_with_precision(
        &reference,
        NeighborOptions {
            max_index_bytes: 3 * (2 + 9),
            ..options
        },
        IndexPrecision::Int8,
    )?;
    assert_eq!(compact.index_bytes(), 33);
    assert_eq!(compact.compare_csv(&input)?, report);
    assert!(compact.compare_csv(&copied).is_err());
    assert_eq!(report.searched, 2);
    assert_eq!(
        (report.rows, report.helped, report.hurt, report.changed),
        (2, 1, 1, 2)
    );
    assert_eq!((report.network.correct, report.blended.correct), (1, 1));
    assert_eq!(
        (report.network.accuracy, report.blended.accuracy),
        (0.5, 0.5)
    );
    assert!((report.blended.brier_score - 0.5).abs() < 1e-12);
    assert_eq!(
        (report.blended.log_loss, report.blended.zero_support),
        (None, 1)
    );
    assert!(report.network.log_loss.is_some());
    assert_eq!(report.network.zero_support, 0);
    let predictions = classifier.predict_batch(&[row, row])?;
    assert_eq!(
        predictions,
        classifier.predict_embeddings(&model.embed_batch(&[row, row])?)?
    );
    let output = dir.path().join("predictions.csv");
    assert_eq!(classifier.predict_csv(&input, &output)?, 2);
    assert_eq!(csv::Reader::from_path(output)?.records().count(), 2);
    let zero = classifier.with_rule(1, 0.)?;
    assert_eq!(
        zero.predict_batch(&[row])?,
        model.predict_mixed_batch(&[row])?
    );
    let report = zero.compare_csv(&input)?;
    assert_eq!(report.searched, 0);
    assert_eq!((report.changed, report.helped, report.hurt), (0, 0, 0));
    assert_eq!(report.network.correct, report.blended.correct);
    assert!((report.network.brier_score - report.blended.brier_score).abs() < 1e-12);
    fs::write(&reference, "x,y\n3,2\n")?;
    assert!(model.neighbor_classifier(&reference, options).is_err());
    Ok(())
}

#[test]
fn mixed_features_round_trip_through_csv_and_score_like_raw_rows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("mixed.safetensors");
    let header = r#"{"version":1,"profile":{
        "schema":{"task":"regression","target":"y","features":["x"],"categorical":["city"],"min_frequency":2,"classes":null},
        "model":{"width":2,"blocks":1},"columns":[{"mean":3.0,"std":3.0}],
        "vocabularies":[{"levels":{"Paris":2,"Rome":1},"width":3}],
        "target":{"mean":10.0,"std":2.0}},"progress":null}"#;
    write_fixture(
        &path,
        header,
        vec![1., 2., 3., 4., 5., 5., 4., 3., 2., 1.],
        None,
    )?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let rows = [
        Row::new(&[Some(4.)], &[Some("Paris")]),
        Row::new(&[None], &[Some("Rome")]),
        Row::new(&[Some(3.)], &[None]),
        Row::new(&[Some(0.)], &[Some("Tokyo")]),
    ];
    let inputs = model.transform_batch(&rows)?;
    assert_eq!(inputs.shape(), (4, 5));
    assert_eq!(inputs.row(0)?, [1. / 3., 0., 0., 0., 1.]);
    assert_eq!(inputs.row(1)?, [0., 1., 0., 1., 0.]);
    assert_eq!(inputs.row(2)?, [0., 0., 1., 0., 0.]);
    assert_eq!(inputs.row(3)?, [-1., 0., 0., 0., 0.]);
    assert_eq!(
        model.predict_transformed(&inputs)?,
        model.predict_mixed_batch(&rows)?
    );
    assert_eq!(model.embed_transformed(&inputs)?, model.embed_batch(&rows)?);
    let budget = 5 * size_of::<usize>() + 6 * 8;
    let sparse = model.transform_sparse(&rows, budget)?;
    assert!(model.transform_sparse(&rows, budget - 1).is_err());
    assert_eq!(sparse.to_dense(80)?, inputs);
    assert_eq!(sparse.row(1)?, [(1, 1.), (3, 1.)]);
    assert_eq!(sparse.row(3)?, [(0, -1.)]);
    let direct = model.predict_sparse(&sparse)?;
    for (y, row) in direct.iter().zip(&rows) {
        assert_eq!(y, &model.predict_mixed(row.numeric, row.categorical)?);
    }
    let embedded = model.embed_sparse(&sparse)?;
    for (a, b) in embedded
        .as_flat()
        .iter()
        .zip(model.embed_batch(&rows)?.as_flat())
    {
        assert!((a - b).abs() < 1e-5);
    }

    let csv = dir.path().join("rows.csv");
    let out = dir.path().join("features.csv");
    fs::write(&csv, "city,x,y\nParis,4,9\nRome,NA,2\n,3,4\nTokyo,0,7\n")?;
    assert_eq!(model.transform_csv(&csv, &out, 3)?, 4);
    let mut reader = csv::Reader::from_path(&out)?;
    assert!(reader.headers()?.iter().eq([
        "value_x",
        "missing_x",
        "category_0_city",
        "category_1_city",
        "category_2_city"
    ]));
    let records = reader
        .deserialize::<[f32; 5]>()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(records.as_flattened(), inputs.as_flat());
    Ok(())
}

#[test]
fn scalar_ranker_keeps_zero_bits_and_prefers_the_earlier_zero() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("zeros.safetensors");
    let header = r#"{"version":1,"profile":{
        "schema":{"task":"ranking","group":"user","target":"y","features":["x"]},
        "model":{"width":1,"blocks":0},"columns":[{"mean":0.0,"std":1.0}],
        "target":{"mean":0.0,"std":1.0}},"progress":null}"#;
    write_layers(
        &path,
        header,
        [
            ("model.input.weight", vec![1, 2], vec![1., 1.]),
            ("model.input.bias", vec![1], vec![-0.]),
            ("model.output.weight", vec![1, 1], vec![1.]),
            ("model.output.bias", vec![1], vec![-0.]),
        ],
        None,
    )?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let mut session = model.rank_session(1)?;
    // Sorting by float total order instead would incorrectly pick row 1.
    let vectors = DenseMatrix::from_flat(1, vec![-0., 0.])?;
    let hit = session.rank_embeddings(&vectors)?[0];
    assert_eq!((hit.index, hit.score.to_bits()), (0, (-0_f64).to_bits()));
    let rows = [Row::new(&[Some(0.)], &[])];
    let dense = model.transform_batch(&rows)?;
    let sparse = dense.to_sparse(128)?;
    assert!(sparse.row(0)?.is_empty());
    let bits = session.rank_sparse(&sparse)?[0].score.to_bits();
    assert_eq!(bits, (-0_f64).to_bits());
    assert_eq!(session.rank_transformed(&dense)?[0].score.to_bits(), bits);
    assert_eq!(session.rank(&rows)?[0].score.to_bits(), bits);
    Ok(())
}

#[test]
fn ranking_scratch_is_independent_of_vocabulary_but_limits_use_the_fitted_width() -> Result<()> {
    use serde_json::json;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("keys.safetensors");
    let mut capacity = None;
    for n in [1, 300] {
        let levels = (0..n)
            .map(|i| (format!("k{i:03}"), i + 2))
            .collect::<std::collections::BTreeMap<_, _>>();
        let header = json!({"version":1,"progress":null,"profile":{
            "schema":{"task":"ranking","group":"query","target":"y","categorical":["key"]},
            "model":{"width":1,"blocks":0},"columns":[],
            "vocabularies":[{"levels":levels,"width":n+2}],
            "target":{"mean":0.,"std":1.}
        }});
        let mut weights = vec![0.; n + 2];
        weights[0] = 1.;
        weights[n + 1] = 2.;
        write_layers(
            &path,
            &header.to_string(),
            [
                ("model.input.weight", vec![1, n + 2], weights),
                ("model.input.bias", vec![1], vec![-0.]),
                ("model.output.weight", vec![1, 1], vec![1.]),
                ("model.output.bias", vec![1], vec![-0.]),
            ],
            None,
        )?;
        let model = Predictor::load(&path, Backend::Cpu)?;
        let mut session = model.rank_session(4)?;
        assert_eq!(
            *capacity.get_or_insert(session.buffer_bytes()),
            session.buffer_bytes()
        );
        let last = format!("k{:03}", n - 1);
        let key = [Some(last.as_str())];
        let rows = [
            Row::new(&[], &[Some("unseen")]),
            Row::new(&[], &key),
            Row::new(&[], &[None]),
            Row::new(&[], &[Some("k000")]),
        ];
        if n == 300 {
            let oversized = vec![rows[0]; 65_536];
            assert!(
                session
                    .rank(&oversized)
                    .unwrap_err()
                    .to_string()
                    .contains("encoded batch")
            );
        }
        let expected = model.transform_sparse(&rows, 1024)?;
        let oracle = session.rank_sparse(&expected)?.to_vec();
        let hits = session.rank(&rows)?;
        assert_eq!(hits, oracle);
        if n == 300 {
            assert_eq!(
                hits.iter().map(|r| r.index).collect::<Vec<_>>(),
                [1, 2, 0, 3]
            );
            assert_eq!(hits[2].score.to_bits(), (-0_f64).to_bits());
            assert_eq!(hits[3].score.to_bits(), 0_f64.to_bits());
        }
    }
    Ok(())
}

#[test]
fn ranking_session_resets_mixed_channels_and_keeps_stable_cutoffs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("rank.safetensors");
    let header = r#"{"version":1,"profile":{
        "schema":{"task":"ranking","group":"user","target":"y","features":["x"],
            "categorical":["city","code"],"hash_buckets":{"code":4},"min_frequency":2},
        "model":{"width":2,"blocks":1},"columns":[{"mean":3.0,"std":0.5}],
        "vocabularies":[{"levels":{"Paris":2,"Rome":1},"width":3},
            {"levels":{},"width":4,"hash_ids":[0,2,3,1]}],
        "target":{"mean":0.0,"std":1.0}},"progress":null}"#;
    write_fixture(&path, header, (1..=18).map(|i| i as f32).collect(), None)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let rows = [
        Row::new(&[Some(4.)], &[Some("Paris"), Some("abc")]),
        Row::new(&[None], &[Some("Rome"), Some("hello")]),
        Row::new(&[Some(3.)], &[Some("unseen"), Some("foo")]),
        Row::new(&[None], &[None, None]),
        Row::new(&[Some(4.)], &[Some("Paris"), Some(" a ")]),
        Row::new(&[Some(3.)], &[Some("unseen"), Some("foo")]),
    ];
    let dense = model.transform_batch(&rows)?;
    let sparse = model.transform_sparse(&rows, 1024)?;
    let vectors = model.embed_sparse(&sparse)?;
    assert!(sparse.row(2)?.is_empty());
    // Compare with a full stable sort, independent of the top-k heap.
    let mut order: Vec<_> = model
        .predict_sparse(&sparse)?
        .into_iter()
        .enumerate()
        .map(|(index, p)| {
            let Prediction::Ranking { score } = p else {
                panic!("expected a ranking")
            };
            RankedRow { index, score }
        })
        .collect();
    order.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    assert!(order.last().unwrap().score < 0.);
    assert_eq!([order[0].index, order[1].index], [2, 5]);
    for k in [1, 3, 5, 10, 65536] {
        let mut session = model.rank_session(k)?;
        let bytes = session.buffer_bytes();
        let expected = &order[..k.min(order.len())];
        assert_eq!(session.rank(&rows)?, expected);
        assert_eq!(session.rank_transformed(&dense)?, expected);
        assert_eq!(session.rank_sparse(&sparse)?, expected);
        assert_eq!(session.rank_embeddings(&vectors)?, expected);
        let bad = Row::new(&[None], &[Some("Rome"), Some("bad\tcode")]);
        assert!(session.rank(&[rows[2], bad]).is_err());
        let overflow = Row::new(&[Some(f32::MAX)], &[Some("Rome"), None]);
        assert!(
            session
                .rank(&[rows[2], overflow])
                .unwrap_err()
                .to_string()
                .contains("normalization")
        );
        // A failed call must not leave its winning row in the next query.
        let short = session.rank(&rows[..1])?;
        assert_eq!(short.len(), 1);
        assert_eq!(
            short[0],
            order.iter().find(|r| r.index == 0).copied().unwrap()
        );
        let mut overflow = vec![0.; 18];
        overflow[9] = f32::MAX;
        assert!(
            session
                .rank_transformed(&DenseMatrix::from_flat(9, overflow)?)
                .is_err()
        );
        assert_eq!(session.rank(&rows)?, expected);
        assert_eq!(session.buffer_bytes(), bytes);
    }
    Ok(())
}

#[test]
fn ranking_session_checks_models_and_bounds_before_selection() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    assert!(
        Predictor::load(&path, Backend::Cpu)?
            .rank_session(3)
            .is_err()
    );
    let header = r#"{"version":1,"profile":{
        "schema":{"task":"ranking","group":"user","target":"y","features":["x","z"]},
        "model":{"width":2,"blocks":1},"columns":[{"mean":0.0,"std":1.0},{"mean":0.0,"std":1.0}],
        "target":{"mean":0.0,"std":1.0}},"progress":null}"#;
    write_fixture(&path, header, vec![1.; 8], None)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    for bad in [0, 65537, usize::MAX] {
        assert!(model.rank_session(bad).is_err());
    }
    let mut session = model.rank_session(2)?;
    assert!(session.rank(&[]).is_err());
    assert!(session.rank(&[Row::default()]).is_err());
    assert!(
        session
            .rank(&[Row::new(&[Some(f32::NAN), None], &[])])
            .is_err()
    );
    let query = DenseMatrix::from_flat(4, vec![0.; 4 * 65536])?;
    assert!(session.rank_embeddings(&query).is_err());
    assert!(
        session
            .rank_transformed(&DenseMatrix::from_flat(2, vec![0.; 2])?)
            .is_err()
    );
    assert!(
        session
            .rank_sparse(&CsrMatrix::from_triplets(2, 3, [])?)
            .is_err()
    );
    assert!(
        session
            .rank_sparse(&CsrMatrix::from_triplets(65537, 4, [])?)
            .is_err()
    );
    assert!(
        session
            .rank_embeddings(&DenseMatrix::from_flat(2, vec![0.; 2 * 65537])?)
            .is_err()
    );
    let bytes = session.buffer_bytes();
    let top = session.rank_transformed(&query)?;
    assert_eq!([top[0].index, top[1].index], [0, 1]);
    assert_eq!(session.buffer_bytes(), bytes);
    Ok(())
}

#[test]
fn hash_slots_match_across_dense_sparse_and_csv_and_reject_malformed_bundles() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("hashed.safetensors");
    let header = r#"{"version":1,"profile":{
        "schema":{"task":"regression","target":"y","categorical":["code"],"hash_buckets":{"code":4},"min_frequency":2},
        "model":{"width":2,"blocks":1},"columns":[],
        "vocabularies":[{"levels":{},"width":4,"hash_ids":[0,2,3,1]}],
        "target":{"mean":10.0,"std":2.0}},"progress":null}"#;
    let write = |h: &str| write_fixture(&path, h, vec![1., 2., 3., 4., 4., 3., 2., 1.], None);
    write(header)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let rows = [
        Row::new(&[], &[Some("foo")]),
        Row::new(&[], &[Some("ab")]),
        Row::new(&[], &[Some("abc")]),
        Row::new(&[], &[Some(" a ")]),
        Row::new(&[], &[Some("hello")]),
        Row::new(&[], &[Some(" nA ")]),
        Row::new(&[], &[None]),
    ];
    let dense = model.transform_batch(&rows)?;
    for (i, expected) in [None, Some(2), Some(3), Some(3), Some(1), Some(0), Some(0)]
        .into_iter()
        .enumerate()
    {
        let mut want = [0.; 4];
        if let Some(j) = expected {
            want[j] = 1.;
        }
        assert_eq!(dense.row(i)?, want);
    }
    let sparse = model.transform_sparse(&rows, 512)?;
    assert_eq!(sparse.to_dense(512)?, dense);
    assert_eq!(
        model.predict_sparse(&sparse)?,
        model.predict_mixed_batch(&rows)?
    );
    let input = dir.path().join("input.csv");
    let output = dir.path().join("output.csv");
    fs::write(&input, "code\nfoo\nab\nabc\n a \nhello\n nA \nnull\n")?;
    model.transform_csv(&input, &output, 2)?;
    let csv = csv::Reader::from_path(&output)?
        .deserialize::<[f32; 4]>()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(csv.as_flattened(), dense.as_flat());
    for bad in ["a\tb", &"é".repeat(129)] {
        let values = [Some(bad)];
        assert!(model.predict_mixed(&[], &values).is_err());
        assert!(
            model
                .transform_sparse(&[Row::new(&[], &values)], 512)
                .is_err()
        );
        assert!(tabrivet::data::category_bucket(bad, 4).is_err());
        assert_eq!(model.profile().vocabularies[0].id(Some(bad)), None);
    }
    // Each mutated file has a fresh valid content digest.
    for (old, new) in [
        (r#""code":4"#, r#""code":3"#),
        (r#""code":4"#, r#""code":4,"code":4"#),
        (r#""levels":{}"#, r#""levels":{"leak":1}"#),
        (r#""min_frequency":2"#, r#""min_frequency":1"#),
        ("[0,2,3,1]", "[]"),
        ("[0,2,3,1]", "[0,3,2,1]"),
        ("[0,2,3,1]", "[0,2,2,1]"),
        ("[0,2,3,1]", "[0,2,3,65535]"),
        ("[0,2,3,1]", "[0,2,3,4]"),
    ] {
        write(&header.replace(old, new))?;
        assert!(Predictor::load(&path, Backend::Cpu).is_err(), "{new}");
    }
    Ok(())
}

#[test]
#[cfg(not(feature = "torch"))]
fn signed_sparse_projections_match_dense_across_shard_boundaries() -> Result<()> {
    use rand::{RngExt, SeedableRng};
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("projection.safetensors");
    let header = serde_json::json!({"version":1, "profile":{
        "schema":{"task":"regression","target":"y","features":["a","b","c","d","e"]},
        "model":{"width":2,"blocks":1},"columns":vec![serde_json::json!({"mean":0.0,"std":1.0}); 5],
        "target":{"mean":0.0,"std":1.0}}, "progress":null});
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(614);
    let weights = (0..20).map(|_| rng.random_range(-1.0..1.0)).collect();
    write_fixture(&path, &header.to_string(), weights, None)?;
    let serial = Predictor::load(&path, Backend::Cpu)?;
    let parallel = Predictor::load(&path, Backend::Cpu)?.with_threads(4)?;
    for n in [1, 63, 64, 65, 127, 129, 1003] {
        let cells = (0..10 * n)
            .map(|_| {
                if rng.random_bool(0.7) {
                    0.0
                } else {
                    rng.random_range(-5.0..5.0)
                }
            })
            .collect();
        let dense = DenseMatrix::from_flat(10, cells)?;
        let csr =
            CsrMatrix::from_sorted_rows(10, dense.rows().map(|r| r.iter().copied().enumerate()))?;
        let scores = serial.predict_transformed(&dense)?;
        let vectors = serial.embed_transformed(&dense)?;
        for model in [&serial, &parallel] {
            assert_eq!(model.predict_sparse(&csr)?, scores);
            assert_eq!(model.embed_sparse(&csr)?, vectors);
            assert_eq!(model.predict_embeddings(&vectors)?, scores);
            assert!(model.top_classes_sparse(&csr, 1).is_err());
        }
    }
    Ok(())
}

#[cfg(feature = "torch")]
#[test]
fn sparse_scoring_rejects_an_accelerator_instead_of_moving_weights_to_cpu() -> Result<()> {
    let device = Backend::Auto.resolve()?;
    if device == Backend::Cpu {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("accelerator.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, device)?;
    let csr = model.transform_sparse(&[Row::new(&[Some(1.)], &[])], 64)?;
    let dense = csr.to_dense(8)?;
    let vectors = model.embed_transformed(&dense)?;
    let [
        Prediction::Regression { prediction: a },
        Prediction::Regression { prediction: b },
    ] = [
        model.predict_transformed(&dense)?.remove(0),
        model.predict_embeddings(&vectors)?.remove(0),
    ]
    else {
        unreachable!()
    };
    assert!((a - b).abs() < 1e-5);
    for error in [
        model.predict_sparse(&csr).unwrap_err(),
        model.embed_sparse(&csr).unwrap_err(),
    ] {
        assert!(
            error
                .to_string()
                .contains("sparse inputs require a CPU predictor")
        );
    }
    Ok(())
}

#[test]
fn sparse_batches_can_exceed_the_dense_limit_and_preserve_empty_rows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("wide.safetensors");
    let levels: std::collections::BTreeMap<_, _> =
        (0..512).map(|i| (format!("key{i:03}"), i + 2)).collect();
    let header = serde_json::json!({"version":1, "profile":{
        "schema":{"task":"regression","target":"y","features":[],"categorical":["key"]},
        "model":{"width":2,"blocks":1},"columns":[],
        "vocabularies":[{"levels":levels,"width":514}],
        "target":{"mean":0.0,"std":1.0}},"progress":null});
    let mut weights = vec![0.; 514 * 2];
    weights[0] = 1.;
    weights[513] = -1.;
    write_fixture(&path, &header.to_string(), weights, None)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let cases = [
        Row::new(&[], &[Some("key511")]),
        Row::new(&[], &[Some("other")]),
        Row::new(&[], &[None]),
    ];
    let reference = model.transform_batch(&cases)?;
    let predicted = model.predict_transformed(&reference)?;
    let embeddings = model.embed_transformed(&reference)?;
    assert_ne!(predicted[0], predicted[1]);
    assert_ne!(predicted[1], predicted[2]);
    let mut rows: Vec<_> = cases.into_iter().cycle().take(65_535).collect();
    assert!(model.transform_batch(&rows).is_err());
    let sparse = model.transform_sparse(&rows, 1 << 20)?;
    assert_eq!(sparse.row(0)?, [(513, 1.)]);
    assert!(sparse.row(1)?.is_empty());
    assert_eq!(sparse.row(2)?, [(0, 1.)]);
    #[cfg(not(feature = "torch"))]
    let model = model.with_threads(4)?;
    let scores = model.predict_sparse(&sparse)?;
    let vectors = model.embed_sparse(&sparse)?;
    let from_vectors = model.predict_embeddings(&vectors)?;
    assert_eq!(scores.len(), rows.len());
    assert_eq!(vectors.shape(), (rows.len(), 2));
    for (i, (score, vector)) in scores.iter().zip(vectors.rows()).enumerate() {
        let Prediction::Regression { prediction: a } = score else {
            unreachable!()
        };
        let Prediction::Regression { prediction: b } = predicted[i % 3] else {
            unreachable!()
        };
        assert!((a - b).abs() < 1e-6);
        let Prediction::Regression { prediction: c } = from_vectors[i] else {
            unreachable!()
        };
        assert!((a - c).abs() < 1e-6);
        for (x, y) in vector.iter().zip(embeddings.row(i % 3)?) {
            assert!((x - y).abs() < 1e-6);
        }
    }
    rows.extend([cases[0], cases[1]]);
    assert!(model.transform_sparse(&rows, usize::MAX).is_err());
    Ok(())
}

#[test]
fn transform_cli_reports_identity_and_preserves_existing_output() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let csv = dir.path().join("rows.csv");
    let out = dir.path().join("features.csv");
    fs::write(&csv, "x\n5\nbad\n")?;
    assert!(model.transform_csv(&csv, &out, 1).is_err());
    assert!(!out.exists());
    fs::write(&csv, "x\n5\nNA\n")?;
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_tabrivet"))
        .arg("transform")
        .arg(&path)
        .arg(&csv)
        .arg("-o")
        .arg(&out)
        .args(["--batch-size", "128"])
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&result.stdout)?;
    assert_eq!(report["rows"], 2);
    assert_eq!(report["dimensions"], 2);
    assert_eq!(report["output"], serde_json::json!(out));
    assert_eq!(report["model_content_sha256"], model.content_sha256());
    assert!(report["elapsed_seconds"].is_number());
    assert!(report.get("peak_rss_bytes").is_some() && report.get("peak_rss_mib").is_some());
    let original = fs::read(&out)?;
    fs::write(&csv, "x\n1\n")?;
    assert!(model.transform_csv(&csv, &out, 1).is_err());
    assert_eq!(fs::read(out)?, original);
    Ok(())
}

#[test]
fn transformed_batches_enforce_input_and_scoring_limits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    assert!(model.transform_batch(&[]).is_err());
    assert!(
        model
            .transform_batch(&[Row::new(&[Some(f32::NAN)], &[])])
            .is_err()
    );
    let wrong_width = DenseMatrix::from_flat(1, vec![0., 1.])?;
    assert!(model.predict_transformed(&wrong_width).is_err());
    let oversized = DenseMatrix::from_flat(2, vec![0.; 2 * 65_537])?;
    assert!(model.predict_transformed(&oversized).is_err());
    assert!(model.embed_transformed(&wrong_width).is_err());
    assert!(model.predict_embeddings(&wrong_width).is_err());
    assert!(model.predict_embeddings(&oversized).is_err());
    for invalid in [
        Row::new(&[Some(f32::INFINITY)], &[]),
        Row::new(&[Some(f32::NAN)], &[]),
        Row::new(&[None], &[Some("extra")]),
        Row::default(),
    ] {
        assert!(model.transform_sparse(&[invalid], 1024).is_err());
    }
    assert!(model.transform_sparse(&[], 1024).is_err());
    for invalid in [
        CsrMatrix::from_triplets(1, 1, [])?,
        CsrMatrix::from_triplets(65_537, 2, [])?,
        CsrMatrix::from_triplets(1, 2, [(0, 0, f32::MAX)])?,
    ] {
        assert!(model.predict_sparse(&invalid).is_err());
        assert!(model.embed_sparse(&invalid).is_err());
    }
    let inputs = model.transform_batch(&[Row::new(&[Some(3.)], &[])])?;
    assert!(model.top_classes_transformed(&inputs, 1).is_err());
    let classifier = dir.path().join("binary.safetensors");
    binary_fixture(&classifier)?;
    let binary = Predictor::load(&classifier, Backend::Cpu)?;
    for invalid in [&wrong_width, &oversized] {
        assert_eq!(
            binary
                .top_classes_transformed(invalid, 1)
                .unwrap_err()
                .to_string(),
            binary.predict_transformed(invalid).unwrap_err().to_string()
        );
    }
    Ok(())
}

#[test]
fn output_layer_preserves_bias_units_and_reordered_embeddings() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    // Output logit = 1 + x / 4 - y / 2. Restore the original units: 10 + 2z.
    let vectors = DenseMatrix::from_flat(2, vec![0., 0., -8., 2., 4., -1.])?;
    let selected = vectors.select_rows(&[1, 0, 2, 1], 32)?;
    assert_eq!(
        model.predict_embeddings(&selected)?,
        [6., 12., 15., 6.].map(|prediction| Prediction::Regression { prediction })
    );
    assert!(model.top_classes_embeddings(&vectors, 1).is_err());
    Ok(())
}

#[test]
fn scores_a_portable_model_with_missing_values_and_a_short_final_batch() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let predictor = Predictor::load(&path, Backend::Cpu)?;
    let rows = [[Some(5.)], [None], [Some(1.)]];
    // Scalar float64 evaluation of the two hidden units, residual and output.
    let expected = [10.65506726836, 9.54695138936, 12.04572315888];
    let batch = predictor.predict_batch(&rows)?;
    let csv = dir.path().join("input.csv");
    fs::write(&csv, "x,y\n5,10\nNA,9\n1,12\n")?;
    assert_eq!(predictor.evaluate(&csv, 2)?.rows(), 3);
    assert!(predictor.classification_report(&csv, 2).is_err());
    assert!(predictor.fit_temperature(&csv, 2).is_err());
    let stats = predictor.benchmark(&csv, 2, 5)?;
    assert_eq!((stats.rows, stats.batches), (15, 10));
    assert!(stats.p50_us <= stats.p95_us && stats.p95_us <= stats.p99_us);
    assert!(stats.rows_per_second > 0. && stats.rows_per_second.is_finite());
    #[cfg(any(target_os = "macos", target_os = "linux", windows))]
    assert!(stats.memory.peak_rss_bytes.is_some_and(|n| n > 0));
    assert!(predictor.benchmark(&csv, 2, 0).is_err());
    let output = dir.path().join("predictions.csv");
    assert_eq!(predictor.predict_csv(&csv, &output, 2)?, 3);
    let results = fs::read_to_string(output)?;
    let mut lines = results.lines().skip(1);
    for ((row, item), expected) in rows.iter().zip(batch).zip(expected) {
        let csv_value: f64 = lines.next().unwrap().parse()?;
        assert!((csv_value - expected).abs() < 2e-6);
        for prediction in [predictor.predict(row)?, item] {
            let Prediction::Regression { prediction } = prediction else {
                panic!("wrong task")
            };
            assert!((prediction - expected).abs() < 2e-6);
        }
    }
    Ok(())
}

const RETRIEVAL_HEADER: &str = "query_index,query_id,rank,index,item,cosine";

#[test]
fn csv_retrieval_matches_in_memory_neighbors_across_batches() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let catalog = dir.path().join("catalog.csv");
    let queries = dir.path().join("queries.csv");
    fs::write(&catalog, "id,x\n\" é,1 \",5\n B ,1\n\"é,1\",5\n猫,3\n")?;
    fs::write(&queries, "x,q\n5,\" é,1 \"\n3, two \n1,two\n")?;
    let items = ["é,1", "B", "é,1", "猫"];
    let vectors = [5., 1., 5., 3.]
        .map(|x| model.embed(&[Some(x)]))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let mut offsets = vec![];
    let n = model.embed_csv_each(&queries, 2, |base, rows| {
        offsets.push((base, rows.shape().0));
        for (i, row) in rows.rows().enumerate() {
            assert_eq!(row, vectors[[0, 3, 1][base as usize + i]]);
        }
        Ok(())
    })?;
    assert_eq!((n, offsets), (3, vec![(0, 2), (2, 1)]));
    let err = model
        .embed_csv_each(&queries, 1, |base, _| {
            assert_eq!(base, 0);
            anyhow::bail!("stop after first row")
        })
        .unwrap_err();
    assert!(err.to_string().contains("stop after first row"));
    let bytes = 4 * (4 * 2 + 8 + size_of::<usize>()) + items.concat().len();
    let options = RetrievalOptions {
        k: 2,
        batch_size: 2,
        item: Some("id"),
        max_index_bytes: bytes,
        ..Default::default()
    };
    let out = dir.path().join("neighbors.csv");
    let short = RetrievalOptions {
        max_index_bytes: bytes - 1,
        ..options
    };
    assert!(
        model
            .neighbors_batch_csv(&queries, &catalog, &out, Some("q"), short)
            .is_err()
    );
    assert!(!out.exists());
    let neighbors = model.neighbors_batch_csv(&queries, &catalog, &out, Some("q"), options)?;
    let related_out = dir.path().join("related.csv");
    let related = model.related_csv(&catalog, &related_out, options)?;
    let packed = dir.path().join("int8.csv");
    let limit = bytes - 4 * 2 * 3;
    let small = |max_index_bytes| RetrievalOptions {
        max_index_bytes,
        ..options
    };
    assert!(
        model
            .neighbors_batch_csv_with_precision(
                &queries,
                &catalog,
                &packed,
                Some("q"),
                small(limit - 1),
                IndexPrecision::Int8
            )
            .is_err()
    );
    assert!(!packed.exists());
    let r = model.neighbors_batch_csv_with_precision(
        &queries,
        &catalog,
        &packed,
        Some("q"),
        small(limit),
        IndexPrecision::Int8,
    )?;
    assert_eq!(r.index_bytes, limit);
    let reference = ranking::CosineIndex::quantized(&vectors)?;
    let mut input = csv::Reader::from_path(&packed)?;
    let mut entries = input.deserialize::<(usize, String, usize, usize, String, f64)>();
    for (q, source) in [0, 3, 1].into_iter().enumerate() {
        for (rank, (i, score)) in reference
            .search(&vectors[source], 2)?
            .into_iter()
            .enumerate()
        {
            let (query, _, pos, id, item, cosine) = entries.next().unwrap()?;
            assert_eq!(
                (query, pos, id, item.as_str(), cosine),
                (q, rank + 1, i, items[i], score)
            );
        }
    }
    assert!(entries.next().is_none());

    // Query vectors are catalog rows 0, 3, 1. Only related drops the source row.
    for (file, report, sources, ids, exclude_self) in [
        (
            out,
            neighbors,
            &[0, 3, 1][..],
            &["é,1", "two", "two"][..],
            false,
        ),
        (related_out, related, &[0, 1, 2, 3][..], &items[..], true),
    ] {
        assert_eq!((report.catalog_rows, report.index_bytes), (4, bytes));
        assert_eq!(
            (report.query_rows, report.rows),
            (ids.len() as u64, 2 * ids.len() as u64)
        );
        let mut reader = csv::Reader::from_path(file)?;
        assert!(reader.headers()?.iter().eq(RETRIEVAL_HEADER.split(',')));
        let mut rows = reader.deserialize::<(usize, String, usize, u64, String, f64)>();
        for (q, &source) in sources.iter().enumerate() {
            let hits = ranking::neighbors(&vectors[source], &vectors, vectors.len())?;
            for (r, (i, score)) in hits
                .into_iter()
                .filter(|&(i, _)| !exclude_self || i != q as u64)
                .take(options.k)
                .enumerate()
            {
                let (query, id, rank, index, item, cosine) = rows.next().unwrap()?;
                assert_eq!((query, id.as_str(), rank), (q, ids[q], r + 1));
                assert_eq!((index, item.as_str()), (i, items[i as usize]));
                assert!((cosine - score).abs() < 1e-5);
            }
        }
        assert!(rows.next().is_none());
    }
    Ok(())
}

#[test]
fn singleton_without_ids_matches_itself_only_in_batch_search() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let catalog = dir.path().join("catalog.csv");
    let out = dir.path().join("related.csv");
    fs::write(&catalog, "x\n5\n")?;
    let options = RetrievalOptions {
        max_index_bytes: 16,
        ..Default::default()
    };
    let report = model.related_csv(&catalog, &out, options)?;
    assert_eq!(
        (
            report.catalog_rows,
            report.query_rows,
            report.rows,
            report.index_bytes
        ),
        (1, 1, 0, 16)
    );
    assert_eq!(fs::read_to_string(out)?.trim_end(), RETRIEVAL_HEADER);
    let out = dir.path().join("neighbors.csv");
    let report = model.neighbors_batch_csv(&catalog, &catalog, &out, None, options)?;
    assert_eq!(report.rows, 1);
    let row = csv::Reader::from_path(out)?.records().next().unwrap()?;
    assert!(row.iter().take(5).eq(["0", "", "1", "0", ""]));
    Ok(())
}

#[test]
fn batch_neighbors_publish_only_complete_results_and_never_overwrite() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let catalog = dir.path().join("catalog.csv");
    let queries = dir.path().join("queries.csv");
    let out = dir.path().join("neighbors.csv");
    fs::write(&catalog, "x\n5\n")?;
    let options = RetrievalOptions {
        batch_size: 1,
        ..Default::default()
    };
    let search = || model.neighbors_batch_csv(&queries, &catalog, &out, None, options);
    fs::write(&queries, "x\n5\nbad\n")?;
    assert!(search().is_err());
    assert!(!out.exists());
    fs::write(&out, "original")?;
    fs::write(&queries, "x\n5\n1\n")?;
    assert!(search().is_err());
    assert_eq!(fs::read_to_string(&out)?, "original");
    Ok(())
}

#[test]
fn permutations_move_missing_flags_and_cross_scoring_batches() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let csv = dir.path().join("held-out.csv");
    // Both inputs have zero normalized value. Only the missing flag differs.
    fs::write(&csv, "x,y\n3,11\nNA,9\n")?;
    let swapped = dir.path().join("swapped.csv");
    fs::write(&swapped, "x,y\nNA,11\n3,9\n")?;
    let baseline = model.evaluate(&csv, 1)?;
    let delta = model.evaluate(&swapped, 1)?.score() - baseline.score();
    assert!(delta > 0.1);
    let options = PermutationOptions {
        repeats: 32,
        seed: 7,
        sample_rows: None,
    };
    let report = model.permutation_importance(&csv, 1, options)?;
    assert_eq!(report.baseline, baseline);
    // For two rows the only two changes in RMSE are 0 and delta.
    let effect = &report.features[0];
    let p = effect.loss_increase / delta;
    assert!((0.1..0.9).contains(&p));
    assert!((32. * p - (32. * p).round()).abs() < 1e-10);
    assert!((effect.stddev - delta * (p * (1. - p)).sqrt()).abs() < 1e-10);
    Ok(())
}

#[test]
fn seeded_row_sample_uses_the_whole_file_and_preserves_pairs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let csv = dir.path().join("sorted.csv");
    let values = format!(
        "x,y\n{}{}",
        "5,10.655067\n".repeat(200),
        "1,12.045723\n".repeat(200)
    );
    fs::write(&csv, values)?;
    let options = PermutationOptions {
        sample_rows: Some(41),
        ..Default::default()
    };
    let a = model.permutation_importance(&csv, 7, options)?;
    let b = model.permutation_importance(&csv, 31, options)?;
    assert_eq!(a.rows_seen, 400);
    assert_eq!(a.baseline.rows(), 41);
    assert!(a.baseline.score() < 2e-5);
    assert!(a.features[0].loss_increase > 0.5);
    assert!((a.features[0].loss_increase - b.features[0].loss_increase).abs() < 2e-5);
    let grouped = model.grouped_permutation_importance(&csv, 7, options, &[&["x"]])?;
    assert_eq!(grouped.rows_seen, 400);
    assert_eq!(grouped.baseline, a.baseline);
    assert_eq!(grouped.groups[0].loss_increase, a.features[0].loss_increase);
    assert_eq!(grouped.groups[0].stddev, a.features[0].stddev);
    assert!(
        model
            .permutation_importance(
                &csv,
                1,
                PermutationOptions {
                    repeats: 0,
                    ..options
                }
            )
            .is_err()
    );
    assert!(
        model
            .permutation_importance(
                &csv,
                1,
                PermutationOptions {
                    sample_rows: Some(1),
                    ..options
                }
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn invalid_shuffle_groups_fail_before_opening_the_validation_csv() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let missing = dir.path().join("absent.csv");
    let rejects = |groups: &[&[&str]], message: &str| {
        let err = model
            .grouped_permutation_importance(&missing, 1, Default::default(), groups)
            .unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
    };
    rejects(&[], "shuffle groups");
    rejects(&[&[]], "empty shuffle group");
    rejects(&[&["x", "y"]], "unknown shuffle input");
    rejects(&[&["x", "x"]], "duplicate input");
    rejects(&[&["x"], &["x"]], "duplicate shuffle group");
    rejects(&[&["x"][..]; 1025], "shuffle groups");
    rejects(&[&["x"; 4097]], "total feature names");
    Ok(())
}

#[test]
fn finite_sample_interval_uses_original_units_and_detects_reused_data() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let calibration = dir.path().join("calibration.csv");
    fs::write(&calibration, "x,y\n5,20\n5,10\n5,12\n5,11\n")?;
    assert!(model.calibrate(&calibration, 2, 90).is_err());
    // n=4, 60% requires the third residual: 12 - 10.655067...
    let cutoff = model.calibrate(&calibration, 3, 60)?;
    assert_eq!(cutoff.rows(), 4);
    assert!((cutoff.threshold() - 1.34493273164).abs() < 2e-6);
    let file = dir.path().join("radius.json");
    cutoff.save(&file)?;
    assert!(cutoff.save(&file).is_err());
    let loaded = Calibration::load(&file)?;
    assert_eq!(loaded, cutoff);
    let calibrated = model.calibrated(&loaded)?;
    let Region::Interval {
        prediction,
        lower,
        upper,
    } = calibrated.predict(&[Some(5.)])?
    else {
        panic!("expected interval")
    };
    assert!((upper - 12.).abs() < 2e-6);
    assert!((lower + upper - 2. * prediction).abs() < 1e-12);
    let test = dir.path().join("test.csv");
    fs::copy(&calibration, &test)?;
    assert!(calibrated.evaluate(&test, 2).is_err());
    fs::write(&test, "x,y\n5,8\n5,11\n5,15\n")?;
    let report = calibrated.evaluate(&test, 2)?;
    assert_eq!((report.covered, report.rows), (1, 3));
    assert!((report.mean_width.unwrap() - 2. * cutoff.threshold()).abs() < 1e-12);
    let mut bytes: serde_json::Value = serde_json::from_slice(&fs::read(&file)?)?;
    bytes["parameters"]["threshold"] = 42.into();
    fs::write(&file, serde_json::to_vec(&bytes)?)?;
    assert!(Calibration::load(&file).is_err());
    Ok(())
}

#[test]
fn refuses_damaged_weights_in_both_builds() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let mut bytes = fs::read(&path)?;
    let index = bytes.len() - 4;
    bytes[index] ^= 1;
    fs::write(&path, bytes)?;
    assert!(artifact::inspect(&path).is_err());
    assert!(Predictor::load(&path, Backend::Cpu).is_err());
    Ok(())
}

#[cfg(not(feature = "torch"))]
#[test]
fn standalone_is_shareable_and_never_claims_an_accelerator() -> Result<()> {
    fn shareable<T: Send + Sync>() {}
    shareable::<Predictor>();
    assert_eq!(Backend::Auto.resolve()?, Backend::Cpu);
    assert!(Backend::Mps.resolve().is_err());
    assert!(Backend::Cuda.resolve().is_err());
    Ok(())
}

use super::*;

fn three_classes(path: &Path) -> Result<Predictor> {
    let header = serde_json::json!({"version":1,"progress":null,"profile":{
        "schema":{"task":"multiclass","target":"y","features":["x"],"classes":3},
        "model":{"width":2,"blocks":0},"columns":[{"mean":0.,"std":1.}],
        "target":{"mean":0.,"std":1.}
    }});
    write_layers(
        path,
        &header.to_string(),
        [
            ("model.input.weight", vec![2, 2], vec![0.; 4]),
            ("model.input.bias", vec![2], vec![1., 0.]),
            ("model.output.weight", vec![3, 2], vec![0.; 6]),
            (
                "model.output.bias",
                vec![3],
                [0.2_f32, 0.3, 0.5].map(f32::ln).to_vec(),
            ),
        ],
        None,
    )?;
    Predictor::load(path, Backend::Cpu)
}

fn check(rows: &[Prediction], winner: usize, expected: [f64; 3]) {
    let [
        Prediction::Classification {
            prediction,
            probabilities,
        },
    ] = rows
    else {
        panic!()
    };
    assert_eq!(*prediction, winner);
    assert_eq!(probabilities.len(), 3);
    assert!((probabilities.iter().sum::<f64>() - 1.).abs() < 1e-12);
    for (&p, q) in probabilities.iter().zip(expected) {
        assert!(
            (0.0..=1.).contains(&p) && (p - q).abs() < 1e-7,
            "{p} != {q}"
        );
    }
}

#[test]
fn all_reference_labels_decide_support_even_outside_the_top_k() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model = three_classes(&dir.path().join("model"))?;
    let query = DenseMatrix::from_flat(2, vec![1., 0.])?;
    let direct = model.predict_embeddings(&query)?;
    check(&direct, 2, [0.2, 0.3, 0.5]);
    let rows = [[1., 0.], [4., 3.], [3., 4.], [-1., 0.]];
    let options = NeighborOptions {
        weight: 0.6,
        k: 3,
        ..Default::default()
    };
    for precision in [IndexPrecision::F32, IndexPrecision::Int8] {
        for order in [[0, 1, 2, 3], [2, 3, 1, 0]] {
            for last in [1, 2] {
                let catalog =
                    DenseMatrix::from_flat(2, order.into_iter().flat_map(|i| rows[i]).collect())?;
                let labels = order.map(|i| [0, 0, 1, last][i]).to_vec();
                let site = model.neighbor_classifier_from_embeddings_with_precision(
                    catalog, labels, options, precision,
                )?;
                let hits = site.index().search(&[1., 0.], 3)?;
                assert_eq!(
                    hits.iter().map(|h| order[h.0]).collect::<Vec<_>>(),
                    [0, 1, 2]
                );
                let base = site.predict_embeddings(&query)?;
                check(&base, 0, [0.48, 0.32, 0.20]);
                let site = site.preserve_unrepresented();
                let predictions = site.predict_embeddings(&query)?;
                if last == 2 {
                    assert_eq!(base, predictions);
                } else {
                    check(&predictions, 2, [0.28, 0.22, 0.50]);
                }
                let path = dir.path().join("site.safetensors");
                site.save_index(&path)?;
                assert!(site.save_index(&path).is_err());
                let restored = model.load_neighbor_index(&path, options)?;
                assert_eq!(restored.index_precision(), precision);
                assert_eq!(restored.reference_support(), site.reference_support());
                assert_eq!(restored.reference_labels(), site.reference_labels());
                assert_eq!(restored.index().search(&[1., 0.], 3)?, hits);
                assert_eq!(restored.predict_embeddings(&query)?, predictions);
                assert_eq!(
                    restored.with_rule(2, 0.)?.predict_embeddings(&query)?,
                    direct
                );
                assert_eq!(
                    site.with_search_below(0.4)?.predict_embeddings(&query)?,
                    direct
                );
                fs::remove_file(path)?;
            }
        }
    }
    Ok(())
}

#[test]
fn saved_csv_index_keeps_provenance_routing_and_limits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let model = three_classes(&root.join("model"))?;
    let reference = root.join("reference.csv");
    let query = root.join("query.csv");
    fs::write(&reference, "x,y\n1,0\n2,0\n3,1\n")?;
    fs::write(&query, "x,y\n4,0\n5,1\n6,2\n")?;
    let options = NeighborOptions {
        weight: 0.6,
        batch_size: 2,
        ..Default::default()
    };
    let site = model
        .neighbor_classifier(&reference, options)?
        .preserve_unrepresented();
    let result = site.compare_csv(&query)?;
    assert_eq!(result.searched, 3);
    let expected = -(0.28_f64 * 0.22 * 0.5).ln() / 3.;
    assert!((result.blended.log_loss.unwrap() - expected).abs() < 1e-7);
    let path = root.join("site");
    site.with_search_below(0.4)?.save_index(&path)?;
    let index = model.load_neighbor_index(&path, options)?;
    assert_eq!(index.reference_support().flags(), [true, true, false]);
    assert_eq!(index.compare_csv(&query)?.searched, 0);
    assert!(index.compare_csv(&reference).is_err());
    assert_eq!(index.with_search_below(1.)?.compare_csv(&query)?, result);
    let too_small = NeighborOptions {
        max_index_bytes: 3 * 17 - 1,
        ..options
    };
    assert!(model.load_neighbor_index(&path, too_small).is_err());
    let other = root.join("other");
    binary_fixture(&other)?;
    assert!(
        Predictor::load(&other, Backend::Cpu)?
            .load_neighbor_index(&path, options)
            .is_err()
    );
    let mut bytes = fs::read(&path)?;
    // Change a valid label to another valid model class.
    *bytes.last_mut().unwrap() = 2;
    fs::write(&path, &bytes)?;
    assert!(model.load_neighbor_index(&path, options).is_err());
    fs::write(&path, &bytes[..bytes.len() - 1])?;
    assert!(model.load_neighbor_index(&path, options).is_err());
    fs::write(&path, u64::MAX.to_le_bytes())?;
    assert!(model.load_neighbor_index(&path, options).is_err());
    Ok(())
}

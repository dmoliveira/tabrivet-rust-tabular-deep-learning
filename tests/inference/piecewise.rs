use super::*;
use serde_json::{Value, json};

pub(super) fn mixed() -> Value {
    let scale = json!({"mean":3., "std":2.});
    json!({"version":1,"progress":null,"profile":{
        "schema":{"task":"regression","target":"y","features":["a","b","c"],
            "piecewise_bins":{"a":3,"c":8},"categorical":["code"],
            "hash_buckets":{"code":4},"min_frequency":2},
        "model":{"width":2,"blocks":1},"columns":[scale,scale,scale],
        "piecewise_edges":[{"feature":0,"edges":[0.,2.,6.,10.]},{"feature":2,"edges":[4.]}],
        "vocabularies":[{"levels":{},"width":4,"hash_ids":[0,2,3,1]}],
        "target":{"mean":0.,"std":1.}
    }})
}

fn write(path: &Path, header: &Value) -> Result<()> {
    write_fixture(
        path,
        &header.to_string(),
        (1..=24).map(|i| i as f32 / 32.).collect(),
        None,
    )
}

#[test]
fn audit_ramps_counts_overlapping_rows_once_and_skips_endpoints_and_missing() -> Result<()> {
    use sha2::{Digest, Sha256};
    let dir = tempfile::tempdir()?;
    let model = dir.path().join("rank.safetensors");
    let mut h = mixed();
    h["profile"]["schema"]["task"] = json!("ranking");
    h["profile"]["schema"]["group"] = json!("q");
    write(&model, &h)?;
    let input = dir.path().join("incoming.csv");
    // No query IDs or labels. The very large scalar b is not a ramp.
    let csv =
        "code,c,b,a\nfoo,4,1e20,0\nfoo,4,-1e20,10\nfoo,5,0,-1\nbar,3,0,12\nbar,NA,0,2\nbar,4,0,\n";
    fs::write(&input, csv)?;
    let info = artifact::inspect(&model)?;
    let audit = info.header.profile.audit_ramps(&input)?;
    assert_eq!(audit.input.rows, 6);
    assert_eq!(audit.input.sha256, hex::encode(Sha256::digest(csv)));
    assert_eq!((audit.clipped_rows, audit.clipped_values), (2, 4));
    assert_eq!(
        serde_json::to_value(&audit.columns)?,
        json!([
            {"name":"a","width":3,"train_min":0.0,"train_max":10.0,
             "below_train_min":1,"above_train_max":1,"missing":1},
            {"name":"c","width":1,"train_min":4.0,"train_max":4.0,
             "below_train_min":1,"above_train_max":1,"missing":1}
        ])
    );
    let run = || {
        std::process::Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .env("TABRIVET_DATA_ROOT", dir.path())
            .arg("audit-ramps")
            .arg(&model)
            .arg("@data/incoming.csv")
            .output()
    };
    let out = run()?;
    assert!(out.status.success(), "{out:?}");
    let report: Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(report["content_sha256"], info.content_sha256);
    assert_eq!(report["clipped_rows"], 2);
    assert_eq!(report["input"]["sha256"], audit.input.sha256);
    fs::write(&input, format!("{csv}foo,4,0,inf\n"))?;
    let err = run()?;
    assert!(!err.status.success() && err.stdout.is_empty());
    assert!(String::from_utf8_lossy(&err.stderr).contains("data row 7"));
    Ok(())
}

#[test]
fn audit_ramps_requires_valid_fitted_edges_and_complete_input() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("x.csv");
    let mut profile: tabrivet::data::Profile = serde_json::from_value(mixed()["profile"].clone())?;
    for invalid in [
        "a,b,c,code\n",
        "a,b,c\n1,2,3\n",
        "a,b,c,code\n1,2,3\n",
        "a,b,c,code\n1,2,3,\"unterminated",
        "a,b,c,code\n1,invalid,3,foo\n",
    ] {
        fs::write(&input, invalid)?;
        assert!(profile.audit_ramps(&input).is_err(), "{invalid:?}");
    }
    fs::write(&input, "a,b,c,code\nNA,0,null,foo\n")?;
    let audit = profile.audit_ramps(&input)?;
    assert_eq!(audit.clipped_rows, 0);
    assert!(audit.columns.iter().all(|c| c.missing == 1));
    profile.piecewise_edges[0].edges.clear();
    assert!(profile.audit_ramps(&input).is_err());
    profile.piecewise_edges.clear();
    profile.schema.piecewise_bins.clear();
    assert!(profile.audit_ramps(&input).is_err());
    Ok(())
}

#[test]
fn mixed_ramps_agree_between_rows_csv_csr_and_reused_sessions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("rank.safetensors");
    let mut h = mixed();
    h["profile"]["schema"]["task"] = json!("ranking");
    h["profile"]["schema"]["group"] = json!("q");
    write(&path, &h)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let profile = model.profile();
    assert_eq!(profile.inputs(), 12);
    assert_eq!(profile.parameter_count(), 26 + 6 + 3);
    let spans: Vec<_> = profile
        .numeric_inputs()
        .map(|n| (n.name, n.values, n.missing))
        .collect();
    assert_eq!(spans, [("a", 0..3, 5), ("b", 3..4, 6), ("c", 4..5, 7)]);
    let rows = [
        Row::new(&[Some(3.), Some(1.), Some(4.)], &[Some("ab")]),
        Row::new(&[None, Some(3.), Some(-5.)], &[Some("foo")]),
        Row::new(&[Some(8.), None, None], &[Some("hello")]),
        Row::new(&[Some(10.), Some(3.), None], &[None]),
        Row::new(&[Some(-1.), Some(3.), Some(7.)], &[Some("foo")]),
    ];
    let want = [
        [1., 0.25, 0., -1., 0., 0., 0., 0., 0., 0., 1., 0.],
        [0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.],
        [1., 1., 0.5, 0., 0., 0., 1., 1., 0., 1., 0., 0.],
        [1., 1., 1., 0., 0., 0., 0., 1., 1., 0., 0., 0.],
        [0.; 12],
    ];
    let dense = model.transform_batch(&rows)?;
    assert_eq!(dense.as_flat(), want.as_flattened());
    let csr = model.transform_sparse(&rows, 512)?;
    assert_eq!(csr.to_dense(512)?, dense);
    assert!(
        model
            .transform_sparse(&rows, csr.summary().sparse_bytes - 1)
            .is_err()
    );
    let input = dir.path().join("raw.csv");
    let output = dir.path().join("encoded.csv");
    fs::write(
        &input,
        "code,c,b,a\nab,4,1,3\nfoo,-5,3,NA\nhello,,,8\nnull,,3,10\nfoo,7,3,-1\n",
    )?;
    assert_eq!(model.transform_csv(&input, &output, 2)?, 5);
    let mut csv = csv::Reader::from_path(&output)?;
    assert_eq!(
        csv.headers()?.iter().collect::<Vec<_>>(),
        [
            "ramp_0_a",
            "ramp_1_a",
            "ramp_2_a",
            "value_b",
            "ramp_0_c",
            "missing_a",
            "missing_b",
            "missing_c",
            "category_0_code",
            "category_1_code",
            "category_2_code",
            "category_3_code"
        ]
    );
    let encoded = csv
        .deserialize::<[f32; 12]>()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(encoded, want);
    let embeddings = model.embed_sparse(&csr)?;
    let mut session = model.rank_session(5)?;
    let expected = session.rank_transformed(&dense)?.to_vec();
    assert_eq!(session.rank_sparse(&csr)?, expected);
    assert_eq!(session.rank_embeddings(&embeddings)?, expected);
    assert_eq!(session.rank(&rows)?, expected);
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad = [Some(x), None, None];
        let row = Row::new(&bad, &[None]);
        assert!(model.predict_mixed(row.numeric, row.categorical).is_err());
        assert!(model.transform_sparse(&[row], 512).is_err());
        assert!(session.rank(&[rows[0], row]).is_err());
        assert_eq!(session.rank(&rows)?, expected);
    }
    Ok(())
}

#[test]
fn piecewise_importance_swaps_the_whole_source_including_its_flag() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("reg.safetensors");
    write(&path, &mixed())?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let csv = dir.path().join("input.csv");
    let score = |a, b| -> Result<f64> {
        fs::write(
            &csv,
            format!("a,b,c,code,y\n{a},3,4,foo,2\n{b},3,4,foo,-1\n"),
        )?;
        Ok(model.evaluate(&csv, 1)?.score())
    };
    let masked = score("0", "0")?;
    let swapped = score("", "9")?;
    let original = score("9", "")?;
    assert!((swapped - original).abs() > 1e-3);
    let effects = model.importance(&csv, 1)?;
    let effect = effects.features.iter().find(|e| e.feature == "a").unwrap();
    assert_eq!(effect.loss_increase, masked - original);
    let options = PermutationOptions {
        repeats: 24,
        ..Default::default()
    };
    let groups = model.grouped_permutation_importance(&csv, 1, options, &[&["a", "c"]])?;
    let changes = &groups.groups[0].per_shuffle;
    assert!(changes.contains(&0.) && changes.contains(&(swapped - original)));
    assert!(changes.iter().all(|&x| x == 0. || x == swapped - original));
    Ok(())
}

#[test]
fn piecewise_rejects_invalid_knots_and_equal_width_quantile_mismatches() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    let mut header = mixed();
    let key = "piecewise_edges";
    let mut changed = header["profile"][key].clone();
    changed.as_array_mut().unwrap().reverse();
    for invalid in [
        changed,
        json!([]),
        json!([{"feature":0,"edges":[0.,2.,6.,10.]},{"feature":0,"edges":[4.]}]),
        json!([{"feature":0,"edges":[0.,2.,6.,10.]},{"feature":1,"edges":[4.]}]),
        json!([{"feature":0,"edges":[0.,2.,6.,10.]},{"feature":3,"edges":[4.]}]),
    ] {
        let mut h = header.clone();
        h["profile"][key] = invalid;
        write(&path, &h)?;
        assert!(artifact::inspect(&path).is_err());
    }
    for edges in [
        json!([]),
        json!([0, 1, 2, 3, 4]),
        json!([-1, 2, 2, 4]),
        json!([0, 3, 2, 4]),
        json!([-0., 0., 1., 2.]),
        json!([0, 1, 2, 1e40]),
    ] {
        let mut h = header.clone();
        h["profile"][key][0]["edges"] = edges;
        write(&path, &h)?;
        assert!(Predictor::load(&path, Backend::Cpu).is_err());
    }
    header["profile"]["schema"]["task"] = json!("quantile");
    header["profile"]["schema"]["quantile"] = json!(0.1);
    write(&path, &header)?;
    let lower = Predictor::load(&path, Backend::Cpu)?;
    header["profile"]["schema"]["quantile"] = json!(0.9);
    header["profile"][key][0]["edges"][1] = json!(1.5);
    write(&path, &header)?;
    let upper = Predictor::load(&path, Backend::Cpu)?;
    let err = lower
        .calibrate_quantiles(&upper, &dir.path().join("unopened.csv"), 4, 80)
        .unwrap_err();
    assert!(err.to_string().contains("fitted preprocessing"), "{err}");
    Ok(())
}

#[test]
fn fitted_ramp_width_crosses_the_compact_kernel_boundary() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("wide.safetensors");
    let mut h = mixed();
    let scale = json!({"mean":0.,"std":1.});
    h["profile"]["columns"] = json!([scale, scale, scale, scale]);
    h["profile"].as_object_mut().unwrap().remove("vocabularies");
    for last in [60, 61] {
        h["profile"]["schema"] = json!({"task":"regression","target":"y","features":["a","b","c","d"],
            "piecewise_bins":{"a":64,"b":64,"c":64,"d":last}});
        h["profile"]["piecewise_edges"] = (0..4)
            .map(|feature| {
                let end = if feature == 3 { last } else { 64 };
                json!({"feature":feature, "edges":(0..=end).collect::<Vec<_>>()})
            })
            .collect();
        let width = 3 * 64 + last + 4;
        let mut weights = vec![0.; 2 * width];
        weights[width - 5] = 1.;
        write_fixture(&path, &h.to_string(), weights, None)?;
        let model = Predictor::load(&path, Backend::Cpu)?;
        let numbers = [None, None, None, Some(last as f32)];
        let row = Row::new(&numbers, &[]);
        let dense = model.transform_batch(&[row])?;
        assert_eq!(dense.shape(), (1, width));
        assert_eq!(dense.as_flat()[width - 5..], [1., 1., 1., 1., 0.]);
        let raw = model.predict(&numbers)?;
        let batch = model.predict_transformed(&dense)?;
        let other = dir.path().join("other.safetensors");
        write_fixture(&other, &h.to_string(), vec![0.; 2 * width], None)?;
        let second = Predictor::load(&other, Backend::Cpu)?.predict(&numbers)?;
        let (Prediction::Regression { prediction: x }, Prediction::Regression { prediction: y }) =
            (&raw, second)
        else {
            unreachable!()
        };
        let paths = [&path, &other];
        for mean in [
            tabrivet::Ensemble::load(&paths)?,
            tabrivet::Ensemble::stream(&paths)?,
        ] {
            assert_eq!(
                mean.predict_batch(&[numbers])?,
                [Prediction::Regression {
                    prediction: (x + y) / 2.
                }]
            );
        }
        // At 256 inputs the packed single-row path can round differently
        // from LibTorch's dense operations. At 257 both calls use LibTorch.
        if cfg!(feature = "torch") && width == 256 {
            let (
                Prediction::Regression { prediction: a },
                Prediction::Regression { prediction: b },
            ) = (&raw, &batch[0])
            else {
                anyhow::bail!("expected regression");
            };
            assert!((a - b).abs() < 1e-6);
        } else {
            assert_eq!(raw, batch[0]);
        }
    }
    Ok(())
}

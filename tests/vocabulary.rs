use anyhow::{Context, Result};
use std::{fmt::Write, fs};
use tabrivet::{
    Config, Schema, Task,
    data::{
        self, VocabularyBound, VocabularyBudgetExceeded, VocabularyEncoding, VocabularySize,
        vocabulary_csv,
    },
};

fn schema() -> Schema {
    let mut schema = Schema::new(Task::Binary, "y", vec![]);
    schema.categorical = vec!["lane".into(), "dock".into()];
    schema.min_frequency = Some(3);
    schema
}

#[test]
fn shared_exact_limits_stop_before_inserting_the_next_key() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let train = tmp.path().join("train.csv");
    let comparison = tmp.path().join("comparison.csv");
    fs::write(&comparison, "lane,dock,y\nunseen-lane,unseen-dock,0\n")?;
    for (n, width, bound) in [
        (2048, 6, VocabularyBound::Levels),
        (1024, 128, VocabularyBound::KeyBytes),
        (2048, 64, VocabularyBound::Both),
    ] {
        let mut config = Config::new(schema(), train.clone(), comparison.clone());
        let mut table = String::from("dock,y,lane\n");
        for i in 0..n {
            writeln!(&mut table, "D{i:0w$},{},L{i:0w$}", i % 2, w = width - 1)?;
        }
        fs::write(&train, &table)?;
        let report = vocabulary_csv(&config.schema, &train)?;
        let column_size = VocabularySize {
            levels: n,
            key_bytes: n * width,
        };
        assert_eq!(report.rows, n as u64);
        assert_eq!(
            report.limits,
            VocabularySize {
                levels: 4096,
                key_bytes: 262_144
            }
        );
        assert_eq!(
            report.exact,
            VocabularySize {
                levels: 2 * n,
                key_bytes: 2 * n * width
            }
        );
        let fit = data::inspect(&config)?.profile;
        let describe = data::describe_csv(&config.schema, &train, &comparison, &[])?;
        for (i, column) in report.columns.iter().enumerate() {
            assert_eq!(
                column.encoding,
                VocabularyEncoding::Exact { size: column_size }
            );
            assert_eq!(column.below_min_frequency, n);
            assert_eq!(column.missing_rows, 0);
            assert_eq!(fit.vocabularies[i].observed_levels(), n);
            assert_eq!(fit.vocabularies[i].width(), 2);
            assert_eq!(describe.categorical[i].train_levels, n);
            assert_eq!(describe.categorical[i].comparison_unseen, 1);
        }
        assert_eq!(report, vocabulary_csv(&config.schema, &train)?);

        table.push_str("Z,0,\n");
        fs::write(&train, &table)?;
        for error in [
            vocabulary_csv(&config.schema, &train).unwrap_err(),
            data::inspect(&config).unwrap_err(),
            data::describe_csv(&config.schema, &train, &comparison, &[]).unwrap_err(),
        ] {
            let limit = error
                .downcast_ref::<VocabularyBudgetExceeded>()
                .context("expected a vocabulary budget report")?;
            assert_eq!(limit.exceeded, bound);
            assert_eq!(limit.row, n as u64 + 1);
            assert_eq!(limit.feature, "dock");
            assert_eq!(
                limit.attempted,
                VocabularySize {
                    levels: report.exact.levels + 1,
                    key_bytes: report.exact.key_bytes + 1
                }
            );
            assert_eq!(limit.partial.rows, report.rows);
            assert_eq!(limit.partial.exact, report.exact);
            assert_eq!(limit.partial.columns[0].missing_rows, 1);
            assert_eq!(limit.partial.columns[1], report.columns[1]);
            for ordered in [&limit.largest_by_levels, &limit.largest_by_key_bytes] {
                assert_eq!(
                    (ordered[0].name.as_str(), ordered[1].name.as_str()),
                    ("lane", "dock")
                );
                assert!(ordered.iter().all(|v| v.size == column_size));
            }
            let public = serde_json::to_string(limit)?;
            for key in ["L00000", "D00000", "\"Z\"", "unseen-lane", "unseen-dock"] {
                assert!(!public.contains(key));
                assert!(!format!("{error:#}").contains(key));
            }
        }

        config.schema.hash_buckets.insert("dock".into(), 4096);
        let hashed = vocabulary_csv(&config.schema, &train)?;
        assert_eq!(hashed.exact, column_size);
        assert_eq!(
            (hashed.configured_hash_buckets, hashed.hash_bucket_limit),
            (4096, 4096)
        );
        assert_eq!(hashed.columns[0].missing_rows, 1);
        let fit = data::inspect(&config)?.profile;
        let dock = &fit.vocabularies[1];
        assert_eq!(dock.hash_buckets(), Some(4096));
        assert_eq!(hashed.occupied_hash_buckets, dock.observed_levels());
        assert_eq!(
            hashed.columns[1].encoding,
            VocabularyEncoding::Hashed {
                configured_buckets: 4096,
                occupied_buckets: dock.observed_levels(),
            }
        );
    }
    Ok(())
}

#[test]
fn partial_counts_include_earlier_cells_and_rank_the_two_costs_separately() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("training.csv");
    let mut table = String::from("dock,lane,y\n");
    for i in 0..2048 {
        let lane = if i < 2047 {
            format!("L{i:04}")
        } else {
            String::new()
        };
        writeln!(&mut table, "D{i:063},{lane},{}", i % 2)?;
    }
    // Schema order is lane then dock, regardless of the file's header.
    // The new lane fits exactly and the new dock is rejected.
    table.push_str("Z,new-lane,0\n");
    fs::write(&path, table)?;
    let error = vocabulary_csv(&schema(), &path).unwrap_err();
    let limit = error
        .downcast_ref::<VocabularyBudgetExceeded>()
        .context("expected the level limit")?;
    assert_eq!(limit.exceeded, VocabularyBound::Levels);
    assert_eq!(limit.partial.rows, 2048);
    assert_eq!(limit.partial.exact.levels, 4096);
    assert_eq!(limit.feature, "dock");
    assert_eq!(limit.largest_by_levels[0].name, "lane");
    assert_eq!(
        limit.largest_by_levels[0].size,
        VocabularySize {
            levels: 2048,
            key_bytes: 2047 * 5 + 8
        }
    );
    assert_eq!(limit.largest_by_key_bytes[0].name, "dock");
    assert_eq!(
        limit.largest_by_key_bytes[0].size,
        VocabularySize {
            levels: 2048,
            key_bytes: 2048 * 64
        }
    );
    assert_eq!(limit.partial.columns[0].missing_rows, 1);
    assert_eq!(limit.partial.columns[1].missing_rows, 0);
    Ok(())
}

#[test]
fn raw_keys_are_trimmed_and_counted_in_bytes_or_bucket_hits() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let train = tmp.path().join("train.csv");
    let mut schema = schema();
    schema.hash_buckets.insert("dock".into(), 2);
    let longest = "é".repeat(128);
    assert_eq!(
        data::category_bucket("Ada", 2)?,
        data::category_bucket("Mei", 2)?
    );
    fs::write(
        &train,
        format!(
            "lane,dock,y\n élé,Ada,0\nélé ,Mei,1\nø, NA,0\n ,null,1\nNuLL,,0\nnA, nA,1\n{longest},,1\n"
        ),
    )?;
    let report = vocabulary_csv(&schema, &train)?;
    assert_eq!(
        report.exact,
        VocabularySize {
            levels: 3,
            key_bytes: 263
        }
    );
    assert_eq!(report.columns[0].below_min_frequency, 3);
    assert_eq!(report.columns[0].missing_rows, 3);
    assert_eq!(report.columns[1].missing_rows, 5);
    assert_eq!(
        (report.configured_hash_buckets, report.occupied_hash_buckets),
        (2, 1)
    );
    assert_eq!(report.columns[1].below_min_frequency, 1);
    assert_eq!(
        report.columns[1].encoding,
        VocabularyEncoding::Hashed {
            configured_buckets: 2,
            occupied_buckets: 1,
        }
    );

    for (key, lane) in [
        (format!("{longest}i"), true),
        (format!("{longest}i"), false),
        ("bad\u{1}key".into(), true),
        ("bad\u{1}key".into(), false),
    ] {
        let (a, b) = if lane {
            (key.as_str(), "Ada")
        } else {
            ("élé", key.as_str())
        };
        fs::write(&train, format!("lane,dock,y\n{a},{b},0\n"))?;
        let error = vocabulary_csv(&schema, &train).unwrap_err();
        let text = format!("{error:#}");
        assert!(text.contains("data row 1") && text.contains("256 bytes") && !text.contains(&key));
        assert!(error.downcast_ref::<VocabularyBudgetExceeded>().is_none());
    }
    Ok(())
}

use super::*;

#[test]
fn interleaved_logits_match_separate_reports_including_cross_group_ties() -> Result<()> {
    let rows = [
        ("北", 0, -0.),
        ("02", 1, 1001.),
        ("2", 1, 0.),
        ("02", 0, 1000.),
        ("北", 0, -1.),
        ("2", 1, -0.),
        ("02", 1, -0.),
        ("北", 0, 0.),
    ];
    let budgets = [1, 25, 50, 75, 100];
    let score = |filter: Option<&str>| -> Result<_> {
        let mut scores = ClassificationScores::new(2)?.with_review(&budgets)?;
        for (key, y, z) in rows {
            if filter.is_none_or(|name| name == key) {
                scores.push_logits(y, &[z])?;
            }
        }
        scores.finish()
    };
    let mut grouped = GroupedClassificationScores::new(2)?.with_review(&budgets)?;
    for (key, y, z) in rows {
        grouped.push_logits(key, y, &[z])?;
    }
    let report = grouped.finish()?;
    assert_eq!(report.overall, score(None)?);
    let half = &report.overall.review.as_ref().unwrap().budgets[2];
    assert_eq!(half.tie.unwrap().rows, 5);
    assert_eq!(half.tie.unwrap().positives, 3);
    assert_eq!((half.min_positives, half.max_positives), (1, 3));
    assert_eq!(report.groups.len(), 3);
    for (g, key) in report.groups.iter().zip(["02", "2", "北"]) {
        assert_eq!(g.group, key);
        assert_eq!(g.scores, score(Some(key))?);
    }
    assert_eq!(report.groups[1].scores.roc_auc, None);
    assert_eq!(report.groups[1].scores.average_precision, Some(1.));
    assert_eq!(report.groups[2].scores.average_precision, None);
    Ok(())
}

#[test]
fn exported_multiclass_scores_use_original_order_and_group_denominators() -> Result<()> {
    let mut groups = GroupedClassificationScores::new(3)?;
    let mut pooled = ClassificationScores::new(3)?;
    let mut common = ClassificationScores::new(3)?;
    let mut rare = ClassificationScores::new(3)?;
    for i in 0..101 {
        let p = [0.25000048, 0.375, 0.375];
        let (group, scores, label) = if i == 12 {
            ("rare", &mut rare, 0)
        } else {
            ("common", &mut common, 2)
        };
        groups.push_probabilities(group, label, &p)?;
        scores.push_probabilities(label, &p)?;
        pooled.push_probabilities(label, &p)?;
    }
    let report = groups.finish()?;
    let (common, rare) = (common.finish()?, rare.finish()?);
    assert_eq!(report.overall, pooled.finish()?);
    assert_eq!(report.groups[0].scores, common);
    assert_eq!(report.groups[1].scores, rare);
    assert_eq!(common.top_k_accuracy[1].hits, 100);
    assert_eq!(rare.top_k_accuracy[1].hits, 0);
    assert_eq!(
        report.mean_group_log_loss,
        (common.metrics.score() + rare.metrics.score()) / 2.
    );
    assert!(report.mean_group_log_loss > report.overall.metrics.score());
    Ok(())
}

#[test]
fn bad_rows_never_commit_an_id_or_switch_the_input_mode() -> Result<()> {
    assert!(GroupedClassificationScores::new(1).is_err());
    assert!(GroupedClassificationScores::new(257).is_err());
    assert!(GroupedClassificationScores::new(3)?.finish().is_err());
    assert!(
        GroupedClassificationScores::new(3)?
            .with_review(&[10])
            .is_err()
    );
    assert!(
        GroupedClassificationScores::new(2)?
            .with_review(&[25, 25])
            .is_err()
    );
    let mut grouped = GroupedClassificationScores::new(2)?;
    for key in ["", " a", "a\u{2003}", "a\tb", "a\0b", &"é".repeat(129)] {
        assert!(grouped.push_logits(key, 1, &[0.]).is_err());
    }
    assert!(grouped.push_logits("bad", 0, &[f32::NAN]).is_err());
    assert!(grouped.push_probabilities("bad", 0, &[1.]).is_err());
    assert!(grouped.push_probabilities("bad", 1, &[0., 0.99]).is_err());
    assert!(grouped.push_probabilities("bad", 2, &[0., 1.]).is_err());
    let longest = "é".repeat(128);
    grouped.push_probabilities(&longest, 1, &[1., 0.])?;
    assert!(grouped.push_logits("new", 0, &[1.]).is_err());
    grouped.push_probabilities("é", 0, &[0., 1.])?;
    grouped.push_probabilities("e\u{301}", 0, &[0., 1.])?;
    let report = grouped.finish()?;
    assert_eq!(report.groups.len(), 3);
    assert_eq!(report.groups[2].group, longest);
    assert_eq!(report.overall.metrics.rows(), 3);
    assert_eq!(report.overall.confidence_bins[0].upper, 1.);
    Ok(())
}

#[test]
fn full_reports_reject_new_keys_but_still_accept_existing_ones() -> Result<()> {
    for (classes, limit) in [(2, 1024), (256, 15)] {
        let mut scores = GroupedClassificationScores::new(classes)?;
        let logits = vec![0.; if classes == 2 { 1 } else { classes }];
        for i in 0..limit {
            scores.push_logits(&i.to_string(), 0, &logits)?;
        }
        assert!(scores.push_logits("extra", 1, &logits).is_err());
        scores.push_logits("0", 1, &logits)?;
        let r = scores.finish()?;
        assert_eq!(r.groups.len(), limit);
        assert_eq!(r.overall.metrics.rows(), limit as u64 + 1);
        assert_eq!(r.groups[0].scores.metrics.rows(), 2);
    }
    Ok(())
}

#[test]
fn chart_escapes_ids_and_shows_zero_loss_without_dividing_by_zero() -> Result<()> {
    let mut scores = GroupedClassificationScores::new(2)?;
    scores.push_probabilities("<g>&", 0, &[1., 0.])?;
    scores.push_probabilities("All rows", 0, &[1., 0.])?;
    scores.push_probabilities("one very long identifier", 1, &[0., 1.])?;
    let mut report = scores.finish()?;
    let svg = report.loss_svg()?;
    assert!(svg.contains("&lt;g&gt;&amp;: 1 row,"));
    assert!(!svg.contains("<g>&"));
    assert!(svg.contains("one very long identifier:"));
    assert!(svg.contains(">\"All rows\"</text>"));
    assert!(svg.contains("one ver… #3"));
    assert!(svg.contains("One vote per row: 0 · One vote per group: 0"));
    assert_eq!(svg.matches("width=\"0.000\" height=\"13\"").count(), 4);
    assert!(report.table()?.contains("\"one very long identifier\""));
    report.groups[1].scores.metrics = report.overall.metrics.clone();
    assert!(report.loss_svg().is_err());
    Ok(())
}

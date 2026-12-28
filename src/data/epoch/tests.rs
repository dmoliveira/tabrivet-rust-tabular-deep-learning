use super::*;
use crate::data::{PiecewiseEdges, Scale, categories};
use crate::{Schema, Task};

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_packed_rows_preserve_dense_bits_and_gather_order() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "ShuffleRow.lean"])
        .output()?;
    ensure!(
        out.status.success(),
        "Lean failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout)?;
    let mut lines = text.lines();
    let mut record = || -> Result<Vec<i64>> {
        Ok(lines
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing shuffle fixture"))?
            .split_ascii_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?)
    };
    let scale = Scale { mean: 0., std: 1. };
    for (group, n, c, rows) in [
        (0, 2, 0, 4),
        (1, 0, 2, 20),
        (2, 2, 2, 80),
        (3, 3, 0, 4),
        (4, 3, 2, 80),
    ] {
        let mut schema = Schema::new(
            Task::Regression,
            "y",
            vec!["x".into(), "z".into(), "t".into()][..n].to_vec(),
        );
        schema.categorical = vec!["first".into(), "second".into()][..c].to_vec();
        let mut counts = categories::Counts::new(&schema);
        if c != 0 {
            for row in [
                ["rare", "rare"],
                ["a", "a"],
                ["a", "a"],
                ["a", "b"],
                ["a", "b"],
            ] {
                counts.observe(row.into_iter())?;
            }
        }
        let vocabularies = counts.finish(2);
        let mut profile = Profile {
            schema,
            model: Default::default(),
            target: scale,
            columns: vec![scale; n],
            piecewise_edges: vec![],
            vocabularies,
        };
        if group >= 3 {
            for (feature, edges) in [(0usize, vec![0., 2., 6.]), (2, vec![-2., 0., 2., 6.])] {
                profile
                    .schema
                    .piecewise_bins
                    .insert(profile.schema.features[feature].clone(), edges.len() - 1);
                profile
                    .piecewise_edges
                    .push(PiecewiseEdges { feature, edges });
            }
        }
        profile.validate()?;
        let Shuffle {
            mut block,
            mut batch,
            ..
        } = Shuffle::new(&profile, &Training::default(), rows);
        let check = |b: &Batch, want: &[i64]| {
            assert!(
                b.x.iter()
                    .map(|x| i64::from(x.to_bits()))
                    .eq(want.iter().copied())
            );
        };
        for row in 0..rows as u32 {
            let f = record()?;
            assert_eq!(&f[..4], [0, group, n as i64, c as i64]);
            assert_eq!(&f[4..4 + c], &[3, 4][..c]);
            let ids = f[4 + c..4 + 2 * c].iter().map(|id| match id {
                -1 => Some("unseen"),
                0 => None,
                1 => Some("rare"),
                2 => Some("a"),
                3 => Some("b"),
                _ => panic!("invalid level"),
            });
            let rest = &f[4 + 2 * c..];
            // Push raw inputs only; gather must produce the expected spans and flags.
            let numbers: Vec<_> = (0..n)
                .map(|i| {
                    if rest[n + i] == 1 {
                        f32::NAN
                    } else {
                        f32::from_bits(rest[i] as u32)
                    }
                })
                .collect();
            block.push(&profile, &numbers, ids, row as f32, None);
            assert_eq!(block.values.len(), (row as usize + 1) * n);
            let slots = &block.slots[row as usize * c..];
            assert!(
                slots
                    .iter()
                    .copied()
                    .map(i64::from)
                    .eq(rest[2 * n..2 * n + c].iter().copied())
            );
            batch.x.resize(profile.inputs(), 1.);
            batch.x.fill(1.);
            block.gather(&profile, std::iter::once(row), &mut batch)?;
            check(&batch, &rest[2 * n + c..]);
        }
        let order = [1, 0, rows as u32 - 1, 2, 0];
        for skip in [0, 2, 5, 6] {
            let f = record()?;
            assert_eq!(
                &f[..4],
                [
                    1,
                    group,
                    skip as i64,
                    order.len().saturating_sub(skip) as i64
                ]
            );
            block.gather(&profile, order.into_iter().skip(skip), &mut batch)?;
            assert!(
                batch
                    .y
                    .iter()
                    .copied()
                    .eq(order.into_iter().skip(skip).map(|i| i as f32))
            );
            check(&batch, &f[4..]);
        }
    }
    ensure!(lines.next().is_none(), "extra shuffle fixtures");
    Ok(())
}

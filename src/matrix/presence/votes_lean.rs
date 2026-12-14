use crate::matrix::CsrMatrix;
use anyhow::{Result, ensure};

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_votes_exhaustive_scores_and_truncation_match_rust() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Votes.lean"])
        .output()?;
    ensure!(
        out.status.success(),
        "Lean failed\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout)?;
    ensure!(
        text.lines().count() == 8 * 8 * 8 * 3,
        "invalid fixture size"
    );
    for (index, line) in text.lines().enumerate() {
        let fields = line
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let [a, b, c, source, voters, left, right] = fields[..] else {
            anyhow::bail!("invalid vote fixture: {line}");
        };
        // Check fixture coverage and order, not just its length.
        assert_eq!(
            [a, b, c, source],
            [index / 192, index / 24 % 8, index / 3 % 8, index % 3]
        );
        let x = CsrMatrix::from_sorted_rows(
            3,
            [a, b, c].into_iter().map(|mask| {
                (0..3).map(move |j| {
                    // Nonzero signs and magnitudes must not affect presence.
                    let value = if mask & (1 << j) == 0 {
                        0.
                    } else if j == 1 {
                        -2.
                    } else {
                        3.
                    };
                    (j, value)
                })
            }),
        )?;
        let mut expected = Vec::new();
        for (j, units) in [((source + 1) % 3, left), ((source + 2) % 3, right)] {
            if units != 0 {
                assert!(voters > 0);
                expected.push((j as u32, units as f32 / (2 * voters) as f32));
            }
        }
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for k in 1..=3 {
            let mut kept = expected.clone();
            kept.truncate(k);
            kept.sort_by_key(|entry| entry.0);
            let graph = x.peer_votes(k, 1024)?;
            assert_eq!(graph.row(source)?, kept, "fixture {line}, k={k}");
        }
    }
    Ok(())
}

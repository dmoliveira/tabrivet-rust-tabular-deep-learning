use super::{Channels, Network, RankCache, data};
use anyhow::{Result, ensure};

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_restoring_changed_rows_matches_full_scoring() -> Result<()> {
    let output = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Shuffle.lean"])
        .output()?;
    ensure!(
        output.status.success(),
        "Lean failed\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let cases = std::str::from_utf8(&output.stdout)?;
    ensure!(cases.lines().count() == 9 * 9 * 9 * 6 * 3, "missing cases");

    // One hidden unit: the input layer produces the row ID before SiLU.
    // The nine different encodings therefore have distinct native scores.
    let net = Network::from_weights(&[vec![1., 2., 3., 6.], vec![0.], vec![1.], vec![0.]], None);
    let mut grid = Vec::new();
    for i in 0..9 {
        grid.extend([i % 3 == 1, i % 3 == 2, i / 3 == 1, i / 3 == 2].map(f32::from));
    }
    let scores = net.score(&grid, 9)?;
    assert!(scores.windows(2).all(|p| p[0] < p[1]));
    let columns = [
        Channels::Number {
            start: 0,
            end: 1,
            missing: 1,
        },
        Channels::Category { start: 2, end: 4 },
    ];
    let mut cache = RankCache::default();
    let mut scratch = Vec::new();
    let mut block = data::Batch::default();
    for line in cases.lines() {
        let v = line
            .split_ascii_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let &[a, b, c, i, j, k, mask, changed, x, y, z] = v.as_slice() else {
            anyhow::bail!("invalid shuffle case: {line}");
        };
        let cols = match mask {
            1 => &columns[..1],
            2 => &columns[1..],
            3 => &columns[..],
            _ => anyhow::bail!("invalid mask"),
        };
        block.x.clear();
        block.y.resize(3, 1.);
        cache.original.clear();
        for id in [a, b, c] {
            block.x.extend_from_slice(&grid[id * 4..id * 4 + 4]);
            cache.original.push(scores[id]);
        }
        let donors = [i, j, k];
        let constant = RankCache::constant(&block.x, 4, cols);
        // A three-cycle visits every row, so it leaves the encodings
        // unchanged exactly when the selected fields are constant.
        if donors == [1, 2, 0] {
            assert_eq!(constant, changed == 0, "{line}");
        }
        if constant {
            assert_eq!(changed, 0, "{line}");
        }
        let expected = [x, y, z].map(|id| scores[id]);
        for size in 1..=3 {
            let mut count = 0;
            for (chunk, order) in donors.chunks(size).enumerate() {
                let start = chunk * size;
                let result = cache.shuffled(&net, &mut scratch, &block, start, cols, order)?;
                assert_eq!(result, &expected[start..start + order.len()], "{line}");
                count += cache.positions.len();
            }
            assert_eq!(count, changed, "{line}");
        }
    }
    Ok(())
}

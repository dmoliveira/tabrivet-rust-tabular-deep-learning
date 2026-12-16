use super::{Layer, RowNetwork};

#[test]
fn packed_columns_preserve_output_major_float32_sums() {
    // The large cancelling terms distinguish left-to-right accumulation
    // from a tree reduction. The small terms expose rounded products.
    for width in [1, 15, 16, 17, 31, 32, 33] {
        for inputs in [1, 12, 16, 32, 38, 257] {
            let bias: Vec<_> = (0..width).map(|j| -(j as f32) / 11.).collect();
            let weights: Vec<_> = (0..width * inputs)
                .map(|i| match i % inputs {
                    1 | 3 => 1.,
                    _ => (i as f32 % 31. - 14.) / 13.,
                })
                .collect();
            let layer = Layer::transpose(bias.clone(), weights.iter().copied());
            let values = (0..inputs)
                .map(|i| match i {
                    0 => -0.,
                    1 => 1e20,
                    3 => -1e20,
                    i if i % 5 == 0 => 0.,
                    _ => (i as f32 - 9.) / 7.,
                })
                .collect::<Vec<_>>();
            for row in [vec![0.; inputs], values] {
                let csr: Vec<_> = row
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, x)| x != 0.)
                    .map(|(i, x)| (i as u32, x))
                    .collect();
                let mut dense = vec![f32::NAN; width];
                let mut sparse = dense.clone();
                layer.project(&row, &mut dense);
                layer.sparse(&csr, &mut sparse);
                for (j, w) in weights.chunks_exact(inputs).enumerate() {
                    let mut sum = bias[j];
                    for i in 0..inputs {
                        if row[i] != 0. {
                            sum += w[i] * row[i];
                        }
                    }
                    assert_eq!(
                        dense[j].to_bits(),
                        sum.to_bits(),
                        "{inputs} → {width} at {j}"
                    );
                    assert_eq!(
                        sparse[j].to_bits(),
                        sum.to_bits(),
                        "{inputs} → {width} at {j}"
                    );
                }
            }
        }
    }
}

#[test]
fn active_categories_continue_the_numeric_sum_in_column_order() {
    // A separate reduction of the categorical suffix would lose the
    // final unit. A bias-only projection also has to keep negative zero.
    for width in [1, 15, 16, 17, 31, 32, 33] {
        let weights = (0..width).flat_map(|_| [1e20, 1., 4., -1e20, -6., 1.]);
        let layer = Layer::transpose(vec![-0.; width], weights.collect::<Vec<_>>().into_iter());
        let mut sums = vec![0.; width];
        for (prefix, levels, expected) in [
            (&[1., -0.][..], &[3, 5][..], 1_f32),
            (&[][..], &[0, 3, 5][..], 1.),
            (&[-0., 0.][..], &[][..], -0.),
            (&[][..], &[][..], -0.),
        ] {
            layer.project_mixed(prefix, levels.iter().copied(), &mut sums);
            assert!(sums.iter().all(|x| x.to_bits() == expected.to_bits()));
        }
    }
}

#[test]
fn reject_overflow_in_fixed_width_heads_and_reuse_the_output() {
    for width in [16, 32] {
        let mut weights = vec![1.; width * width];
        weights[(width - 1) * width + 3] = f32::MAX;
        let model = RowNetwork {
            layers: vec![Layer::transpose(vec![0.; width], weights.into_iter())],
            factors: vec![],
            #[cfg(not(feature = "torch"))]
            pool: None,
        };
        let mut logits = vec![0.; width];
        assert!(model.output(&vec![2.; width], &mut logits).is_err());
        model.output(&vec![0.; width], &mut logits).unwrap();
        assert_eq!(logits, vec![0.; width]);
    }
}

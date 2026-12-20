use super::{Layer, RowNetwork};

#[test]
fn residual_blocks_preserve_sequential_sums_and_logits() {
    // Compute one output at a time from the original, unpacked tensors.
    // Cross-route comparisons alone would share the same residual kernel.
    for width in [47, 48, 49, 63, 64, 65] {
        let projection = |outputs: usize, step: usize| {
            let bias = (0..outputs).map(|j| -(j as f32) / 73.).collect::<Vec<_>>();
            let weights = (0..outputs * width)
                .map(|i| match i % width {
                    1 => 1.,
                    3 => -1.,
                    _ => ((i * step % 137) as f32 - 68.) / 271.,
                })
                .collect::<Vec<_>>();
            let layer = Layer::transpose(bias.clone(), weights.iter().copied());
            let reference = move |input: &[f32]| {
                weights
                    .chunks_exact(width)
                    .zip(&bias)
                    .map(|(row, &b)| {
                        let mut sum = b;
                        for (&x, &w) in input.iter().zip(row) {
                            if x != 0. {
                                sum += x * w;
                            }
                        }
                        sum
                    })
                    .collect::<Vec<_>>()
            };
            (layer, reference)
        };
        let (first, a) = projection(width, 17);
        let (second, b) = projection(width, 29);
        let (head, logits) = projection(3, 43);
        let blocks = [first, second];
        let mixed = (0..width)
            .map(|i| match i {
                1 | 3 => 1e20, // equal positive activations, opposite weights
                i if i % 7 == 0 => -0.,
                _ => (i as f32 - 11.) / 19.,
            })
            .collect();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for input in [vec![-0.; width], mixed] {
            let mut expected: Vec<_> = input.iter().copied().map(super::silu).collect();
            for (i, project) in [&a, &b].into_iter().enumerate() {
                let sums = project(&expected);
                for (x, &d) in expected.iter_mut().zip(&sums) {
                    *x += super::silu(d);
                }
                let mut x = input.clone();
                let mut delta = vec![f32::NAN; width];
                RowNetwork::residual(&blocks[..=i], &mut x, &mut delta);
                assert_eq!(bits(&delta), bits(&sums));
                assert_eq!(bits(&x), bits(&expected));
                let mut actual = [f32::NAN; 3];
                head.output(&x, &mut actual).unwrap();
                assert_eq!(bits(&actual), bits(&logits(&expected)));
            }
        }
    }
}

#[test]
fn packed_columns_preserve_output_major_float32_sums() {
    // The large cancelling terms distinguish left-to-right accumulation
    // from a tree reduction. The small terms expose rounded products.
    for width in [1, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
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
    for width in [1, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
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
    for width in [16, 32, 64] {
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

use anyhow::Result;
use tabrivet::matrix::{
    CsrMatrix,
    classifier::{Architecture, Classifier, Shape},
};

#[test]
fn rounded_probabilities_use_the_smallest_class_on_a_tie() -> Result<()> {
    let shape = Shape {
        features: 1,
        classes: 2,
        architecture: Architecture::Logistic,
    };
    // The two f64 logits differ, but their probabilities both round to 0.5f32.
    let model = Classifier::from_parameters(shape, vec![0., 0., 0., 1e-8])?;
    let sparse = CsrMatrix::from_sorted_rows(1, [vec![]])?;
    let dense = sparse.to_dense(4)?;
    let p = model.predict_proba(&sparse, 64)?;
    assert_eq!(p.row(0)?, &[0.5, 0.5]);
    assert_eq!(p, model.predict_proba_dense(&dense, 64)?);
    assert_eq!(model.class(p.row(0)?)?, 0);
    assert_eq!(model.class(&[-0., 0.])?, 0);
    assert!(model.class(&[1.]).is_err());
    assert!(model.class(&[f32::NAN, 0.]).is_err());
    Ok(())
}

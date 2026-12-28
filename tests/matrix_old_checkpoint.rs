use anyhow::Result;
use sha2::{Digest, Sha256};
use tabrivet::matrix::{
    CsrMatrix,
    classifier::{Architecture, Classifier, Shape},
};

// A one-epoch logistic checkpoint written by TabRivet 83467c7 on the synthetic
// issue-54 fixture. Its SafeTensors key order is intentional and valid.
const OLD_V1_HEX: &str = concat!(
    "48010000000000007b225f5f6d657461646174615f5f223a7b2274616272697665745f7370617273655f636c617373696669",
    "6572223a227b5c2276657273696f6e5c223a312c5c22696e707574735c223a342c5c2268696464656e5c223a302c5c22636c",
    "61737365735c223a332c5c2266656174757265735c223a5b5c22615c222c5c22625c222c5c22635c222c5c22645c225d2c5c",
    "226c6162656c735c223a5b5c227a65726f5c222c5c226f6e655c222c5c2274776f5c225d7d222c22736861323536223a2230",
    "6234306139633334393066643237363163343731623630333138646435663834636261383835356434316436393239303334",
    "39326531626634653262623430227d2c22706172616d6574657273223a7b226474797065223a22463332222c227368617065",
    "223a5b31355d2c22646174615f6f666673657473223a5b302c36305d7d7d20202020202021ff813fc02970bf034588bf5037",
    "24bff677303fd19b39bf9a9dc7be52436e3ed4b0d3bd1a549abf671e98bf67609a3fc6eeb8bd61d9abbe4c33523e",
);

#[test]
fn checkpoint_written_by_the_previous_classifier_still_loads() -> Result<()> {
    let bytes = hex::decode(OLD_V1_HEX)?;
    assert_eq!(
        hex::encode(Sha256::digest(&bytes)),
        "c14341bcac4c71718816ade8f46962fc694c623f5a3c7c53987631aed9c2efc6"
    );
    let temp = tempfile::tempdir()?;
    let file = temp.path().join("old.safetensors");
    std::fs::write(&file, bytes)?;
    let info = Classifier::inspect(&file, 1 << 20)?;
    assert_eq!(info.version, 1);
    assert_eq!(
        info.shape,
        Shape {
            features: 4,
            classes: 3,
            architecture: Architecture::Logistic,
        }
    );
    assert_eq!(info.features, ["a", "b", "c", "d"]);
    assert_eq!(info.labels, ["zero", "one", "two"]);
    assert_eq!(
        info.content_sha256,
        "0b40a9c3490fd2761c471b60318dd5f84cba8855d41d692903492e1bf4e2bb40"
    );
    let model = Classifier::load(&file, 1 << 20)?.model;
    assert_eq!(
        model
            .parameters()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        [
            1065484065, 3211798976, 3213378819, 3206821712, 1060141046, 3208223697, 3200753050,
            1047413586, 3184767188, 3214562330, 3214417511, 1067081831, 3183013574, 3198933345,
            1045574476,
        ]
    );
    let rows = CsrMatrix::from_sorted_rows(4, [vec![(0, 1.)], vec![(1, 1.)], vec![(2, 1.)]])?;
    let predictions = model.predict_proba(&rows, 1 << 20)?;
    assert_eq!(predictions.shape(), (3, 3));
    let expected = [
        1061695867_u32,
        1035050672,
        1040607930,
        1044711916,
        1058134265,
        1047761455,
        1047596645,
        1051705687,
        1054324598,
    ];
    for (&observed, bits) in predictions.rows().flatten().zip(expected) {
        assert!((observed - f32::from_bits(bits)).abs() < 1e-6);
    }
    Ok(())
}

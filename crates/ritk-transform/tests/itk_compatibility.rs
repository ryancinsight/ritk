//! Consumer contract for the public five-variant enum and mixed ITK records.
use ritk_transform::{
    CompositeTransform, ItkComposite, ItkDescription, TransformDescription, TransformStep,
};
use tracing::info_span;

#[test]
fn existing_json_and_exhaustive_match_survive_itk_composition() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = info_span!("arrange").entered();
    let original = r#"{"dimensionality":2,"description":"shift","transforms":[{"Translation":{"offset":[-3.0,2.0]}}]}"#;
    let old = CompositeTransform::from_json(original).expect("historical composite");
    let offset = match &old.transforms[0] {
        TransformDescription::Translation { offset } => offset,
        TransformDescription::Affine { .. }
        | TransformDescription::BSpline { .. }
        | TransformDescription::DisplacementField { .. }
        | TransformDescription::Rigid { .. } => panic!("translation expected"),
    };
    let file = tempfile::NamedTempFile::new().expect("temporary file");
    drop(arrange);
    let act = info_span!("act").entered();
    let mut extended: ItkComposite = serde_json::from_str(original).expect("existing JSON");
    let emitted = serde_json::to_string(&extended).expect("compatible JSON");
    let sim = ItkDescription::Similarity2D {
        parameters: vec![2., 0., 1., -1.],
        fixed_parameters: vec![15., -4.],
    };
    extended.transforms.push(TransformStep::Itk(sim.clone()));
    extended.save_json(file.path()).expect("mixed write");
    let roundtrip = ItkComposite::load_json(file.path()).expect("mixed read");
    drop(act);
    let _check = info_span!("assert").entered();
    assert_eq!(offset, &[-3., 2.]);
    assert_eq!(emitted, original);
    assert_eq!(roundtrip, extended);
    assert_eq!(
        roundtrip.transforms[0],
        TransformStep::Standard(old.transforms[0].clone())
    );
    assert_eq!(roundtrip.transforms[1], TransformStep::Itk(sim));
    assert!(roundtrip.validate_dimensionality().is_empty());
    extended.dimensionality = 3;
    assert_eq!(extended.validate_dimensionality(), [0, 1]);
    assert!(CompositeTransform::load_json(file.path()).is_err());
    assert!(
        serde_json::from_str::<ItkComposite>(&original.replace("Translation", "NoSuchStep"))
            .is_err()
    );
}

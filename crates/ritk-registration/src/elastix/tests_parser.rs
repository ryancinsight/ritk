//! Parser and serializer tests for the elastix parameter-map model.

use super::{ParameterMap, ParameterValue};

const AFFINE_FIXTURE: &str = include_str!("fixtures/parameters_affine.txt");
const BSPLINE_FIXTURE: &str = include_str!("fixtures/parameters_bspline.txt");

#[test]
fn parses_the_model_zoo_style_fixtures() {
    let affine = ParameterMap::parse(AFFINE_FIXTURE).expect("affine fixture parses");
    assert_eq!(affine.get_text("Transform"), Some("AffineTransform"));
    assert_eq!(
        affine.get_text("Metric"),
        Some("AdvancedMattesMutualInformation")
    );
    assert_eq!(affine.get_number("NumberOfResolutions"), Some(2.0));
    assert_eq!(
        affine.get_numbers("ImagePyramidSchedule"),
        Some(vec![4.0, 4.0, 4.0, 1.0, 1.0, 1.0])
    );
    assert_eq!(affine.get_number("SP_a"), Some(20.0));

    let bspline = ParameterMap::parse(BSPLINE_FIXTURE).expect("bspline fixture parses");
    assert_eq!(bspline.get_text("Transform"), Some("BSplineTransform"));
    let metric = bspline.get("Metric").expect("metric entry");
    assert_eq!(metric.len(), 2, "multi-metric entry keeps both values");
    assert_eq!(
        bspline.get_numbers("GridSpacingSchedule"),
        Some(vec![2.0, 1.0])
    );
}

#[test]
fn serialization_round_trips_both_fixtures() {
    for fixture in [AFFINE_FIXTURE, BSPLINE_FIXTURE] {
        let map = ParameterMap::parse(fixture).expect("fixture parses");
        let text = map.to_elastix_string();
        let reparsed = ParameterMap::parse(&text).expect("serialized form parses");
        assert_eq!(
            map, reparsed,
            "parse -> serialize -> parse must be lossless"
        );
    }
}

#[test]
fn comments_and_blank_lines_are_ignored() {
    let map = ParameterMap::parse(
        "// leading comment\n\n(Transform \"AffineTransform\") // trailing\n// (Metric \"x\")\n",
    )
    .expect("parses");
    assert_eq!(map.len(), 1);
    assert!(!map.contains("Metric"));
}

#[test]
fn bare_words_and_numbers_keep_their_kinds() {
    let map = ParameterMap::parse("(A true) (B -1.5e2) (C word) (D 250)").expect("parses");
    assert_eq!(
        map.get("A"),
        Some(&[ParameterValue::Text("true".into())][..])
    );
    assert_eq!(map.get_number("B"), Some(-150.0));
    assert_eq!(
        map.get("C"),
        Some(&[ParameterValue::Text("word".into())][..])
    );
    assert_eq!(map.get_number("D"), Some(250.0));
    // A numeric token has no text form; lookups must not invent one.
    assert_eq!(map.get_text("D"), None);
}

#[test]
fn malformed_text_is_a_parse_error_with_a_line() {
    let unterminated = ParameterMap::parse("(Transform \"AffineTransform\"\n")
        .expect_err("unsupported or malformed input must fail");
    assert!(
        unterminated.to_string().contains("line 2"),
        "{unterminated}"
    );

    let stray = ParameterMap::parse("Transform \"AffineTransform\"")
        .expect_err("unsupported or malformed input must fail");
    assert!(stray.to_string().contains("line 1"), "{stray}");

    let unterminated_string = ParameterMap::parse("(Transform \"Affine)")
        .expect_err("unsupported or malformed input must fail");
    assert!(
        unterminated_string
            .to_string()
            .contains("unterminated string"),
        "{unterminated_string}"
    );
}

#[test]
fn set_replaces_and_get_reads_the_first_entry() {
    let mut map = ParameterMap::parse("(A 1) (A 2)").expect("parses");
    assert_eq!(map.get_number("A"), Some(1.0), "first entry wins");
    map.set("A", vec![ParameterValue::Number(3.0)]);
    assert_eq!(map.get_number("A"), Some(3.0));
    map.set("B", vec![ParameterValue::Text("x".into())]);
    assert_eq!(map.get_text("B"), Some("x"));
    assert_eq!(map.len(), 3, "the untouched duplicate stays in the model");
}

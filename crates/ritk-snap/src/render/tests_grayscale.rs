use super::{GrayscalePresentation, GrayscalePresentationError, VoiLutFunction, WindowLevel};
use ritk_io::{
    literal_arraystring, DicomObjectNode, DicomReadMetadata, DicomSliceMetadata, DicomTag,
};

#[test]
fn default_linear_uses_dicom_half_sample_boundaries() {
    let window = WindowLevel::new(4.0, 8.0);
    let values = (0..=8).map(f64::from).collect::<Vec<_>>();
    let actual = values
        .iter()
        .map(|&value| window.apply(value))
        .collect::<Vec<_>>();
    assert_eq!(actual, [0, 36, 73, 109, 146, 182, 219, 255, 255]);
}

#[test]
fn linear_exact_preserves_exact_window_boundaries() {
    let window = WindowLevel::new(4.0, 8.0);
    let values = (0..=8).map(f64::from).collect::<Vec<_>>();
    let actual = values
        .iter()
        .map(|&value| window.apply_linear_exact(value))
        .collect::<Vec<_>>();
    assert_eq!(actual, [0, 32, 64, 96, 128, 159, 191, 223, 255]);
}

#[test]
fn linear_width_one_is_a_step_at_the_half_sample_boundary() {
    let window = WindowLevel::new(5.0, 1.0);
    assert_eq!(window.apply(4.5), 0);
    assert_eq!(window.apply(5.0), 255);
    assert_eq!(window.apply(5.5), 255);
}

#[test]
fn sigmoid_is_monotone_symmetric_and_centred() {
    let window = WindowLevel::new(10.0, 4.0);
    let low = window.apply_with_function(6.0, VoiLutFunction::Sigmoid);
    let centre = window.apply_with_function(10.0, VoiLutFunction::Sigmoid);
    let high = window.apply_with_function(14.0, VoiLutFunction::Sigmoid);
    assert!(low < centre && centre < high);
    assert_eq!(centre, 128);
    assert_eq!(u16::from(low) + u16::from(high), 255);
}

#[test]
fn monochrome1_and_voi_function_are_resolved_from_preserved_tags() {
    let mut metadata = DicomReadMetadata {
        photometric_interpretation: Some(literal_arraystring::<16>("MONOCHROME1")),
        slices: vec![DicomSliceMetadata::default()],
        ..DicomReadMetadata::default()
    };
    metadata.slices[0]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x1056),
            "CS",
            "SIGMOID",
        ));
    let presentation = GrayscalePresentation::from_metadata(&metadata)
        .expect("admitted monochrome metadata must resolve");
    assert_eq!(presentation.voi_function, VoiLutFunction::Sigmoid);
    assert!(presentation.invert);
}

#[test]
fn unsupported_voi_function_fails_with_the_declared_value() {
    let mut metadata = DicomReadMetadata {
        slices: vec![DicomSliceMetadata::default()],
        ..DicomReadMetadata::default()
    };
    metadata.slices[0]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x1056),
            "CS",
            "POLYNOMIAL",
        ));
    let error = GrayscalePresentation::from_metadata(&metadata)
        .expect_err("unsupported VOI function must be rejected");
    assert_eq!(
        error,
        GrayscalePresentationError::UnsupportedVoiFunction {
            value: "POLYNOMIAL".to_owned()
        }
    );
}

#[test]
fn undeclared_slice_does_not_conflict_with_declared_linear_exact() {
    // ritk #1282: a slice that declares no VOI LUT Function (0028,1056) has
    // made no declaration, so it cannot conflict with another slice's
    // explicit LINEAR_EXACT. The single distinct explicit function is the
    // volume function.
    let mut metadata = DicomReadMetadata {
        slices: vec![DicomSliceMetadata::default(), DicomSliceMetadata::default()],
        ..DicomReadMetadata::default()
    };
    metadata.slices[1]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x1056),
            "CS",
            "LINEAR_EXACT",
        ));
    let presentation = GrayscalePresentation::from_metadata(&metadata)
        .expect("an undeclared slice must not conflict with LINEAR_EXACT");
    assert_eq!(presentation.voi_function, VoiLutFunction::LinearExact);
}

#[test]
fn series_function_applies_when_slices_are_undeclared() {
    // ritk #1282: the series preservation object declares SIGMOID and no
    // slice declares anything, so there is no conflict and the declared
    // series function applies to the volume.
    let mut metadata = DicomReadMetadata {
        slices: vec![DicomSliceMetadata::default(), DicomSliceMetadata::default()],
        ..DicomReadMetadata::default()
    };
    metadata.preservation.object.insert(DicomObjectNode::text(
        DicomTag::new(0x0028, 0x1056),
        "CS",
        "SIGMOID",
    ));
    let presentation = GrayscalePresentation::from_metadata(&metadata)
        .expect("a series function must apply when slices are undeclared");
    assert_eq!(presentation.voi_function, VoiLutFunction::Sigmoid);
}

#[test]
fn explicitly_conflicting_functions_resolve_instead_of_failing() {
    // ritk #1282: two explicit declarations that disagree are no longer a
    // series error — each acquired plane is presented with its own
    // declared function. The volume value resolved here is only the
    // default for planes that declare nothing and for whole-volume
    // consumers; with no shared (series) declaration it is the DICOM
    // default Linear. This replaces the Mode 2 guard, which rejected the
    // series outright because a single volume presentation could not
    // honour both declarations.
    let mut metadata = DicomReadMetadata {
        slices: vec![DicomSliceMetadata::default(), DicomSliceMetadata::default()],
        ..DicomReadMetadata::default()
    };
    metadata.slices[0]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x1056),
            "CS",
            "LINEAR",
        ));
    metadata.slices[1]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x1056),
            "CS",
            "SIGMOID",
        ));
    let presentation = GrayscalePresentation::from_metadata(&metadata)
        .expect("mixed declarations resolve per plane instead of failing");
    assert_eq!(presentation.voi_function, VoiLutFunction::Linear);
}

#[test]
fn series_function_is_the_volume_default_when_slices_disagree() {
    // ritk #1282: the shared (series) declaration is the volume default
    // even when slice declarations disagree with each other; each slice
    // still presents with its own declared function per plane.
    let mut metadata = DicomReadMetadata {
        slices: vec![DicomSliceMetadata::default(), DicomSliceMetadata::default()],
        ..DicomReadMetadata::default()
    };
    metadata.slices[0]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x1056),
            "CS",
            "LINEAR",
        ));
    metadata.slices[1]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x1056),
            "CS",
            "LINEAR_EXACT",
        ));
    metadata.preservation.object.insert(DicomObjectNode::text(
        DicomTag::new(0x0028, 0x1056),
        "CS",
        "SIGMOID",
    ));
    let presentation = GrayscalePresentation::from_metadata(&metadata)
        .expect("a series declaration defaults a mixed series");
    assert_eq!(presentation.voi_function, VoiLutFunction::Sigmoid);
}

#[test]
fn unsupported_voi_lut_sequence_fails_before_rendering() {
    let mut metadata = DicomReadMetadata {
        slices: vec![DicomSliceMetadata::default()],
        ..DicomReadMetadata::default()
    };
    metadata.slices[0]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x3010),
            "SQ",
            "table",
        ));
    assert_eq!(
        GrayscalePresentation::from_metadata(&metadata),
        Err(GrayscalePresentationError::UnsupportedVoiLutSequence)
    );
}

#[test]
fn fractional_display_width_uses_exact_mapping_for_default_linear() {
    let _trace = crate::tests::trace();
    let samples = tracing::info_span!("arrange").in_scope(|| [0.25, 0.375, 0.5, 0.625, 0.75]);
    let levels = tracing::info_span!("act")
        .in_scope(|| samples.map(|x| WindowLevel::new(0.5, 0.5).apply(x)));
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(levels, [0, 64, 128, 191, 255]);
    assert_eq!(WindowLevel::new(0.5, 1.0_f64.next_down()).apply(0.5), 128);
    assert_eq!(WindowLevel::new(0.5, 1.0).apply(0.5), 255);
    let window = WindowLevel::new(0.5, 0.5);
    assert_eq!(window.apply(0.0), 0);
    assert_eq!(window.apply(0.125), 0);
    assert_eq!(window.apply_linear_exact(0.375), 64);
    assert_eq!(window.apply_linear_exact(0.625), 191);
    assert_eq!(
        window.apply_with_function(0.375, VoiLutFunction::Sigmoid),
        69
    );
    assert_eq!(
        window.apply_with_function(0.625, VoiLutFunction::Sigmoid),
        186
    );
}

#[test]
fn tiny_linear_exact_window_centres_before_saturation() {
    let center = 1.0_f64;
    let window = WindowLevel::new(center, 1.0e-20);
    let samples = [
        f64::NEG_INFINITY,
        center.next_down(),
        center,
        center.next_up(),
        f64::INFINITY,
        f64::NAN,
    ];
    assert_eq!(
        samples.map(|value| window.apply_linear_exact(value)),
        [0, 0, 128, 255, 255, 0]
    );
}

#[test]
fn voi_lut_table_without_a_window_is_admitted() {
    use ritk_io::DicomSequenceItem;

    let mut metadata = DicomReadMetadata {
        slices: vec![DicomSliceMetadata::default()],
        ..DicomReadMetadata::default()
    };
    let item = DicomSequenceItem::from_elements(vec![
        DicomObjectNode::text(DicomTag::new(0x0028, 0x3002), "US", "2\\0\\8"),
        DicomObjectNode::text(DicomTag::new(0x0028, 0x3006), "US", "0\\255"),
    ]);
    metadata
        .preservation
        .object
        .insert(DicomObjectNode::sequence(
            DicomTag::new(0x0028, 0x3010),
            "SQ",
            vec![item],
        ));
    let presentation = GrayscalePresentation::from_metadata(&metadata).expect("series table");
    assert_eq!(presentation.voi_function, VoiLutFunction::Linear);
}

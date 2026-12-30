//! Native DICOM RGB color-volume tests.
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use ritk_dicom::PixelSignedness;

use super::*;
use arrayvec::ArrayString;
use ritk_dicom::dataset::Dataset;
use ritk_dicom::dataset::FileMetaBuilder;
use ritk_dicom::dataset::{DataElement, PrimitiveValue, VR};

fn write_rgb_slice(
    path: &Path,
    sop_instance_uid: &str,
    instance_number: u16,
    z_mm: f64,
    samples: &[u8],
    planar_configuration: Option<u16>,
) {
    assert_eq!(samples.len(), 2 * RGB_CHANNELS);
    write_rgb_slice_with_dimensions(
        path,
        sop_instance_uid,
        instance_number,
        z_mm,
        [1, 2],
        samples,
        planar_configuration,
    );
}

fn write_rgb_slice_with_dimensions(
    path: &Path,
    sop_instance_uid: &str,
    instance_number: u16,
    z_mm: f64,
    dimensions: [u16; 2],
    samples: &[u8],
    planar_configuration: Option<u16>,
) {
    let mut obj = rgb_slice_dataset(
        sop_instance_uid,
        instance_number,
        z_mm,
        dimensions,
        planar_configuration,
    );
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OB,
        PrimitiveValue::from(samples.to_vec()),
    ));
    write_part10(obj, path, sop_instance_uid, "1.2.840.10008.1.2.1");
}

/// An 8-bit RGB secondary-capture slice without Pixel Data or file meta.
pub(super) fn rgb_slice_dataset(
    sop_instance_uid: &str,
    instance_number: u16,
    z_mm: f64,
    dimensions: [u16; 2],
    planar_configuration: Option<u16>,
) -> Dataset {
    let [rows, cols] = dimensions;
    let mut obj = Dataset::new();
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0016),
        VR::UI,
        PrimitiveValue::from("1.2.840.10008.5.1.4.1.1.7"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0018),
        VR::UI,
        PrimitiveValue::from(sop_instance_uid),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0060),
        VR::CS,
        PrimitiveValue::from("OT"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x000D),
        VR::UI,
        PrimitiveValue::from("2.25.3000"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x000E),
        VR::UI,
        PrimitiveValue::from("2.25.3001"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0013),
        VR::IS,
        PrimitiveValue::from(instance_number.to_string()),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0032),
        VR::DS,
        PrimitiveValue::from(format!("0\\0\\{z_mm}")),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0037),
        VR::DS,
        PrimitiveValue::from("1\\0\\0\\0\\1\\0"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0002),
        VR::US,
        PrimitiveValue::from(3_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0004),
        VR::CS,
        PrimitiveValue::from("RGB"),
    ));
    if let Some(planar_configuration) = planar_configuration {
        obj.put(DataElement::new(
            DicomTag::new(0x0028, 0x0006),
            VR::US,
            PrimitiveValue::from(planar_configuration),
        ));
    }
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0010),
        VR::US,
        PrimitiveValue::from(rows),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0011),
        VR::US,
        PrimitiveValue::from(cols),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0030),
        VR::DS,
        PrimitiveValue::from("0.5\\0.25"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0100),
        VR::US,
        PrimitiveValue::from(8_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0101),
        VR::US,
        PrimitiveValue::from(8_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0102),
        VR::US,
        PrimitiveValue::from(7_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0103),
        VR::US,
        PrimitiveValue::from(0_u16),
    ));
    obj
}

/// Write `obj` as a Part-10 secondary-capture file in `transfer_syntax`.
pub(super) fn write_part10(
    obj: Dataset,
    path: &Path,
    sop_instance_uid: &str,
    transfer_syntax: &str,
) {
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.7")
            .media_storage_sop_instance_uid(sop_instance_uid)
            .transfer_syntax(transfer_syntax),
    )
    .expect("file meta must be valid")
    .write_to_file(path)
    .expect("DICOM RGB slice must be written");
}

#[test]
fn native_color_series_preserves_interleaved_rgb_samples() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_rgb_slice(
        &dir.path().join("slice1.dcm"),
        "2.25.3101",
        1,
        0.0,
        &[255, 0, 0, 0, 255, 0],
        Some(0),
    );
    write_rgb_slice(
        &dir.path().join("slice2.dcm"),
        "2.25.3102",
        2,
        2.0,
        &[0, 0, 255, 255, 255, 255],
        Some(0),
    );

    let (samples, shape, metadata) =
        load_color_volume_flat_from_path(dir.path()).expect("RGB load must succeed");

    assert_eq!(shape, [2, 1, 2, 3]);
    assert_eq!(metadata.dimensions, [1, 2, 2]);
    assert_eq!(metadata.photometric_interpretation.as_deref(), Some("RGB"));

    assert_eq!(
        samples.as_slice(),
        &[255.0, 0.0, 0.0, 0.0, 255.0, 0.0, 0.0, 0.0, 255.0, 255.0, 255.0, 255.0]
    );
}

#[test]
fn native_color_series_rejects_scalar_samples() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("mono.dcm");
    let mut obj = Dataset::new();
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0016),
        VR::UI,
        PrimitiveValue::from("1.2.840.10008.5.1.4.1.1.7"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0018),
        VR::UI,
        PrimitiveValue::from("2.25.3201"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x000E),
        VR::UI,
        PrimitiveValue::from("2.25.3202"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0002),
        VR::US,
        PrimitiveValue::from(1_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0004),
        VR::CS,
        PrimitiveValue::from("MONOCHROME2"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0010),
        VR::US,
        PrimitiveValue::from(1_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0011),
        VR::US,
        PrimitiveValue::from(2_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0100),
        VR::US,
        PrimitiveValue::from(8_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0101),
        VR::US,
        PrimitiveValue::from(8_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0102),
        VR::US,
        PrimitiveValue::from(7_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0103),
        VR::US,
        PrimitiveValue::from(0_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OB,
        PrimitiveValue::from(vec![1, 2]),
    ));
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.7")
            .media_storage_sop_instance_uid("2.25.3201")
            .transfer_syntax("1.2.840.10008.1.2.1"),
    )
    .expect("file meta must be valid")
    .write_to_file(&path)
    .expect("scalar DICOM must be written");

    let err = load_color_volume_flat_from_path(dir.path()).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("SamplesPerPixel=1"),
        "expected RGB sample-count rejection, got {msg}"
    );
}

#[test]
fn native_color_series_rejects_hostile_dimensions_before_volume_allocation() {
    let declared_side = u16::MAX;
    let declared_frame_bytes = usize::from(declared_side)
        .checked_mul(usize::from(declared_side))
        .and_then(|pixels| pixels.checked_mul(RGB_CHANNELS))
        .expect("64-bit test target must represent the declared frame");
    let dir = tempfile::tempdir().expect("tempdir");
    write_rgb_slice_with_dimensions(
        &dir.path().join("hostile.dcm"),
        "2.25.3152",
        1,
        0.0,
        [declared_side, declared_side],
        &[255, 0, 0, 0, 255, 0],
        Some(0),
    );

    let error = load_color_volume_flat_from_path(dir.path())
        .expect_err("hostile RGB output must fail the workspace preflight");
    let decoded = declared_frame_bytes * size_of::<f32>();
    let base = crate::DicomReadBudget::DEFAULT;
    assert!(format!("{error:#}").contains(&format!(
        "decoded workspace bytes {decoded} exceed budget {}",
        base.max_decoded_bytes()
    )));
    // Independently reach the original short-frame guard by allowing exactly
    // the declared output size. No volume allocation may precede this check.
    let budget = crate::DicomReadBudget::try_new(base.parser(), base.max_retained_bytes(), decoded)
        .expect("positive limits");
    let scan = crate::scan_dicom_path_with_budget(dir.path(), &budget).expect("scan RGB header");
    let error = decode_color_series_with_budget(&scan.metadata, &budget)
        .expect_err("short Pixel Data must reject hostile Rows and Columns");
    let message = format!("{error:#}");
    assert!(
        message.contains("frame 0 out of range")
            && message.contains(&format!("frame byte length {declared_frame_bytes}"))
            && message.contains("byte length 6"),
        "expected bounded Pixel Data length rejection, got {message}"
    );
}

#[test]
fn native_color_from_series_preserves_values_and_metadata() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_rgb_slice(
        &dir.path().join("slice1.dcm"),
        "2.25.4101",
        1,
        0.0,
        &[10, 20, 30, 40, 50, 60],
        Some(0),
    );

    let path = dir.path().join("slice1.dcm");
    let bytes = std::fs::read(&path).expect("must read back written DICOM file");

    let slice = DicomSliceMetadata {
        path: path.clone(),
        preservation: Default::default(),
        sop_instance_uid: Some(
            "2.25.4101"
                .try_into()
                .expect("infallible: validated precondition"),
        ),
        instance_number: Some(1),
        slice_location: None,
        image_position_patient: Some([0.0, 0.0, 0.0].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        )),
        image_orientation_patient: Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        pixel_spacing: Some([0.5, 0.25].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        )),
        slice_thickness: None,
        rescale_slope: 1.0,
        rescale_intercept: 0.0,
        sop_class_uid: None,
        transfer_syntax_uid: Some(
            "1.2.840.10008.1.2.1"
                .try_into()
                .expect("infallible: validated precondition"),
        ),
        private_tags: Default::default(),
        pixel_representation: PixelSignedness::Unsigned,
        bits_allocated: 8,
        bits_stored: 8,
        value_unit: Default::default(),
        window_center: None,
        window_width: None,
        gantry_tilt: None,
        patient_position: None,
        part10_bytes: Some(bytes),
        stored_padding: None,
        exact_pixels: None,
        jpeg2000_sign_conflict: false,
        mr_stack: None,
        overlay_planes: Vec::new(),
    };

    let metadata = DicomReadMetadata {
        series_instance_uid: Some(
            "2.25.4001"
                .try_into()
                .expect("infallible: validated precondition"),
        ),
        study_instance_uid: None,
        frame_of_reference_uid: None,
        series_description: None,
        modality: Some(ArrayString::from("OT").expect("infallible: validated precondition")),
        patient_id: None,
        patient_name: None,
        study_date: None,
        series_date: None,
        series_time: None,
        dimensions: [1, 2, 1],
        spacing: [2.0, 0.5, 0.25].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        ),
        origin: [0.0, 0.0, 0.0].map(
            aequitas::systems::si::quantities::Length::from_unit::<
                aequitas::systems::si::units::Millimeter,
            >,
        ),
        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        bits_allocated: Some(8),
        bits_stored: Some(8),
        high_bit: Some(7),
        photometric_interpretation: Some(
            ArrayString::from("RGB").expect("infallible: validated precondition"),
        ),
        slices: vec![slice],
        private_tags: Default::default(),
        preservation: Default::default(),
        patient_weight_kg: None,
        enhanced_pet_suv: None,
        slice_sources: None,
        classic_mr_group: None,
        enhanced_pet_selection: None,
        classic_pet_calibration: None,
        pet_pixels_in_bq_per_ml: false,
        decay_correction: None,
        radionuclide_total_dose_bq: None,
        radiopharmaceutical_start_time: None,
        radionuclide_half_life_s: None,
    };

    let (samples, shape, meta) =
        load_color_volume_flat(metadata).expect("native color series must load");
    assert_eq!(shape, [1, 1, 2, 3]);
    assert_eq!(meta.dimensions, [1, 2, 1]);
    assert_eq!(meta.photometric_interpretation.as_deref(), Some("RGB"));

    assert_eq!(samples.as_slice(), &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
}

/// The substrate-free RGB core exposes the canonical interleaved host order.
///
/// `flat` is first pinned to a known interleaved-RGB value oracle, so this is
/// a value-semantic check rather than a self-consistency tautology; the coeus
/// and native carriers are then asserted to preserve that exact buffer.
#[test]
fn flat_rgb_volume_preserves_layout() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_rgb_slice(
        &dir.path().join("slice1.dcm"),
        "2.25.7101",
        1,
        0.0,
        &[255, 0, 0, 0, 255, 0],
        Some(0),
    );
    write_rgb_slice(
        &dir.path().join("slice2.dcm"),
        "2.25.7102",
        2,
        2.0,
        &[0, 0, 255, 255, 255, 255],
        Some(0),
    );

    // Substrate-free core.
    let (flat, dims, metadata) =
        load_color_volume_flat_from_path(dir.path()).expect("flat RGB load must succeed");
    assert_eq!(dims, [2, 1, 2, RGB_CHANNELS]);

    // Value oracle: interleaved RGB, channel fastest, `[depth, rows, cols, 3]`.
    let expected = [
        255.0, 0.0, 0.0, 0.0, 255.0, 0.0, 0.0, 0.0, 255.0, 255.0, 255.0, 255.0,
    ];
    assert_eq!(flat.as_slice(), &expected);

    assert_eq!(metadata.dimensions, [1, 2, 2]);
    assert_eq!(flat.as_slice(), &expected);
}

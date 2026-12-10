//! File-set selection and batch identity regressions.

use super::super::super::loader::load_dicom_from_series;
use super::super::super::scan::{scan_dicom_files, scan_dicom_part10_bytes, scan_dicom_path};
use super::fixtures::{instance, OTHER, SERIES};
use crate::DicomStudyCatalog;
use crate::{DicomSliceMetadata, DicomTag};
use aequitas::systems::si::{quantities::Length, units::Millimeter};

fn retained_geometry(slice: &DicomSliceMetadata, tag: DicomTag) -> Option<&str> {
    let node = slice.preservation.object.get(tag)?;
    assert_eq!(node.vr.as_deref(), Some("DS"));
    node.value.as_text()
}

#[test]
fn decoded_pixels_are_the_validated_bytes_after_file_replacement() {
    let directory = tempfile::tempdir().expect("directory");
    let path = directory.path().join("selected.dcm");
    let original = instance(Some(SERIES), 1, 43);
    std::fs::write(&path, &original).expect("original instance");
    let snapshots = [
        scan_dicom_files(std::slice::from_ref(&path)).expect("exact members"),
        scan_dicom_path(&path).expect("selected instance"),
    ];

    // Replacing the path is deterministic: it occurs strictly after metadata
    // validation and before pixel decode, without a timing-dependent race.
    std::fs::write(&path, instance(Some(OTHER), 2, 97)).expect("replacement instance");
    let backend = coeus_core::SequentialBackend;
    for snapshot in snapshots {
        assert_eq!(
            snapshot.metadata.slices[0].part10_bytes.as_deref(),
            Some(original.as_slice())
        );
        let (image, metadata) =
            load_dicom_from_series(snapshot, &backend).expect("snapshot decode");
        assert_eq!(metadata.series_instance_uid.as_deref(), Some(SERIES));
        assert_eq!(metadata.origin_mm(), [10.0, 20.0, 2.0]);
        assert_eq!(metadata.spacing_mm(), [2.0, 0.5, 0.5]);
        let [slice] = metadata.slices.as_slice() else {
            panic!("invariant: the snapshot contains one image");
        };
        assert_eq!(
            retained_geometry(slice, DicomTag::new(0x0020, 0x0032)),
            Some("10\\20\\2")
        );
        assert_eq!(
            retained_geometry(slice, DicomTag::new(0x0020, 0x0037)),
            Some("1\\0\\0\\0\\1\\0")
        );
        assert_eq!(
            retained_geometry(slice, DicomTag::new(0x0028, 0x0030)),
            Some("0.5\\0.5")
        );
        assert!(
            metadata
                .slices
                .iter()
                .all(|slice| slice.part10_bytes.is_none()),
            "decoded metadata must not retain the scan payload"
        );
        assert_eq!(image.spacing().to_array(), [2.0, 0.5, 0.5]);
        assert_eq!(
            image
                .data_cow_on(&backend)
                .expect("test tensor is valid")
                .as_ref(),
            &[43.0; 4]
        );
    }
}

#[test]
fn selected_file_and_exact_members_preserve_minority_pixels_and_metadata() {
    let directory = tempfile::tempdir().expect("directory");
    let first = directory.path().join("B1.dcm");
    let second = directory.path().join("B2.dcm");
    std::fs::write(&first, instance(Some(SERIES), 1, 31)).expect("first");
    std::fs::write(&second, instance(Some(SERIES), 2, 37)).expect("second");
    for number in 3..6 {
        std::fs::write(
            directory.path().join(format!("A{number}.dcm")),
            instance(Some(OTHER), number, 99),
        )
        .expect("other acquisition");
    }
    let selected = scan_dicom_path(&first).expect("selected acquisition");
    let exact = scan_dicom_files(&[second, first]).expect("exact acquisition");
    let backend = coeus_core::SequentialBackend;
    for scanned in [selected, exact] {
        assert_eq!(
            scanned.metadata.series_instance_uid.as_deref(),
            Some(SERIES)
        );
        assert_eq!(
            scanned.metadata.series_description.as_deref(),
            Some("Acquisition 31")
        );
        assert_eq!(scanned.metadata.origin_mm(), [10.0, 20.0, 2.0]);
        assert_eq!(scanned.metadata.spacing_mm(), [2.0, 0.5, 0.5]);
        let (image, metadata) =
            load_dicom_from_series(scanned, &backend).expect("decode selected series");
        let retained_positions: Vec<_> = metadata
            .slices
            .iter()
            .map(|slice| retained_geometry(slice, DicomTag::new(0x0020, 0x0032)))
            .collect();
        assert_eq!(retained_positions, [Some("10\\20\\2"), Some("10\\20\\4")]);
        assert_eq!(image.shape(), [2, 2, 2]);
        assert_eq!(
            image
                .data_cow_on(&backend)
                .expect("test tensor is valid")
                .as_ref(),
            &[31.0, 31.0, 31.0, 31.0, 37.0, 37.0, 37.0, 37.0]
        );
    }
}

#[test]
fn study_catalog_exposes_and_loads_each_series_independently() {
    let directory = tempfile::tempdir().expect("directory");
    for (name, uid, number, value) in [
        ("first.dcm", SERIES, 1, 31),
        ("second.dcm", SERIES, 2, 37),
        ("other.dcm", OTHER, 3, 91),
    ] {
        std::fs::write(
            directory.path().join(name),
            instance(Some(uid), number, value),
        )
        .expect("catalog fixture instance");
    }

    let catalog = DicomStudyCatalog::scan(directory.path()).expect("study catalog");
    assert_eq!(catalog.series().len(), 2);
    let first = catalog.select(SERIES).expect("first series");
    assert_eq!(first.instance_count(), 2);
    assert_eq!(first.modality(), "CT");
    assert_eq!(first.series_description, "Acquisition 31");
    let other = catalog.select(OTHER).expect("other series");
    assert_eq!(other.instance_count(), 1);
    assert_eq!(other.series_description, "Acquisition 91");
    let missing = catalog
        .select("2.25.73999")
        .expect_err("unknown series UID must reject");
    assert!(missing.to_string().contains("2.25.73999"));

    let backend = coeus_core::SequentialBackend;
    let (image, metadata) = catalog.load(OTHER, &backend).expect("selected load");
    assert_eq!(metadata.series_instance_uid.as_deref(), Some(OTHER));
    assert_eq!(
        metadata.series_description.as_deref(),
        Some("Acquisition 91")
    );
    assert_eq!(image.shape(), [1, 2, 2]);
    assert_eq!(image.origin().to_array(), [10.0, 20.0, 6.0]);
    assert_eq!(image.spacing().to_array(), [2.0, 0.5, 0.5]);
    assert_eq!(
        metadata.direction,
        [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    );
    assert_eq!(
        image
            .data_cow_on(&backend)
            .expect("test tensor is valid")
            .as_ref(),
        &[91.0; 4]
    );
}

#[test]
fn study_catalog_rejects_selected_member_replaced_by_another_series() {
    let directory = tempfile::tempdir().expect("directory");
    let path = directory.path().join("selected.dcm");
    std::fs::write(&path, instance(Some(OTHER), 1, 91)).expect("catalog instance");
    let catalog = DicomStudyCatalog::scan(directory.path()).expect("study catalog");

    std::fs::write(&path, instance(Some(SERIES), 2, 31)).expect("replacement instance");

    let error = catalog
        .load(OTHER, &coeus_core::SequentialBackend)
        .expect_err("replacement SeriesInstanceUID must reject");
    assert!(
        format!("{error:#}").contains("selected DICOM series changed from"),
        "unexpected replacement error: {error:#}"
    );
}

#[test]
fn mixed_byte_batches_reject_both_ties_and_majorities() {
    let first = instance(Some(SERIES), 1, 11);
    let second = instance(Some(SERIES), 2, 13);
    let other = instance(Some(OTHER), 3, 17);
    for files in [
        vec![("first", first.as_slice()), ("other", other.as_slice())],
        vec![
            ("first", first.as_slice()),
            ("second", second.as_slice()),
            ("other", other.as_slice()),
        ],
    ] {
        let catalog = crate::scan_dicom_part10_catalog(&files).expect("discover both series");
        assert_eq!(catalog.len(), 2);
        for (uid, expected) in [(SERIES, files.len() - 1), (OTHER, 1)] {
            let scan = catalog
                .iter()
                .find(|s| s.metadata.series_instance_uid.as_deref() == Some(uid))
                .expect("group by UID");
            assert_eq!(scan.metadata.slices.len(), expected);
            for slice in &scan.metadata.slices {
                let (_, bytes) = files
                    .iter()
                    .find(|(name, _)| slice.path == std::path::Path::new(name))
                    .expect("selected instance name");
                assert_eq!(slice.part10_bytes.as_deref(), Some(*bytes));
            }
        }
        let error = scan_dicom_part10_bytes(&files).expect_err("explicit identity required");
        assert!(error.to_string().contains("ambiguous"));
    }
}

#[test]
fn missing_invalid_and_malformed_batch_members_never_disappear() {
    let valid = instance(Some(SERIES), 1, 11);
    for invalid in [
        instance(None, 2, 13),
        instance(Some(""), 2, 13),
        instance(Some("2.25.A"), 2, 13),
        instance(Some("2.025.1"), 2, 13),
    ] {
        let error = scan_dicom_part10_bytes(&[("valid", &valid), ("invalid", &invalid)])
            .expect_err("invalid identity");
        assert!(format!("{error:#}").contains("SeriesInstanceUID"));
    }
    let error = scan_dicom_part10_bytes(&[("valid", &valid), ("broken", &[0, 1, 2])])
        .expect_err("malformed member");
    assert!(format!("{error:#}").contains("failed to parse DICOM byte payload"));
}

#[test]
fn named_bytes_and_disk_preserve_identical_values_and_geometry() {
    let directory = tempfile::tempdir().expect("directory");
    let first = instance(Some(SERIES), 1, 11);
    let second = instance(Some(SERIES), 2, 13);
    std::fs::write(directory.path().join("1.dcm"), &first).expect("first");
    std::fs::write(directory.path().join("2.dcm"), &second).expect("second");
    let disk = scan_dicom_path(directory.path()).expect("disk");
    let bytes = scan_dicom_part10_bytes(&[("second", &second), ("first", &first)]).expect("bytes");
    assert_eq!(
        disk.metadata.series_instance_uid,
        bytes.metadata.series_instance_uid
    );
    assert_eq!(disk.metadata.origin, bytes.metadata.origin);
    assert_eq!(disk.metadata.spacing, bytes.metadata.spacing);
    assert_eq!(disk.metadata.direction, bytes.metadata.direction);
    let backend = coeus_core::SequentialBackend;
    let (disk, _) = load_dicom_from_series(disk, &backend).expect("disk decode");
    let (bytes, _) = load_dicom_from_series(bytes, &backend).expect("bytes decode");
    assert_eq!(
        disk.data_cow_on(&backend)
            .expect("test tensor is valid")
            .as_ref(),
        bytes
            .data_cow_on(&backend)
            .expect("test tensor is valid")
            .as_ref()
    );
    assert_eq!(
        disk.data_cow_on(&backend)
            .expect("test tensor is valid")
            .as_ref(),
        &[11.0, 11.0, 11.0, 11.0, 13.0, 13.0, 13.0, 13.0]
    );
}

#[test]
fn owned_series_decodes_sorted_samples_and_patient_grid() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let series = tracing::info_span!("arrange").in_scope(|| {
        let first = instance(Some(SERIES), 1, 11);
        let second = instance(Some(SERIES), 2, 13);
        scan_dicom_part10_bytes(&[("second", &second), ("first", &first)]).expect("scan instances")
    });
    let decoded = tracing::info_span!("act").in_scope(|| {
        crate::decode_dicom_series(series, &crate::DicomReadBudget::DEFAULT).expect("decode series")
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(
            decoded.volume,
            [11.0, 11.0, 11.0, 11.0, 13.0, 13.0, 13.0, 13.0]
        );
        assert_eq!(decoded.shape, [2, 2, 2]);
        assert_eq!(decoded.origin.to_array(), [10.0, 20.0, 2.0]);
        assert_eq!(decoded.spacing.to_array(), [2.0, 0.5, 0.5]);
        assert_eq!(
            decoded.direction.to_row_major(),
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            decoded.metadata.series_instance_uid.as_deref(),
            Some(SERIES)
        );
        assert_eq!(decoded.metadata.slices.len(), 2);
        assert!(decoded
            .metadata
            .slices
            .iter()
            .all(|slice| slice.part10_bytes.is_none()));
    });
}

#[test]
fn source_orientation_survives_effective_gantry_tilt_synthesis() {
    use ritk_dicom::dataset::{DataElement, DicomTag, PrimitiveValue, VR};
    let tag = DicomTag::new(0x0020, 0x0037);
    for original in [Some("1\\0\\0\\0\\1\\0"), None] {
        let bytes = instance(Some(SERIES), 1, 43);
        let mut input = ritk_dicom::dataset::DicomFile::parse(
            bytes.clone().into(),
            &ritk_dicom::ParseBudget::DEFAULT,
        )
        .expect("invariant: generated image is readable");
        assert!(
            input.remove_element(tag).is_some(),
            "fixture contains source orientation"
        );
        if let Some(original) = original {
            input.put(DataElement::new(
                tag,
                VR::DS,
                PrimitiveValue::from(original),
            ));
        }
        input.put(DataElement::new(
            DicomTag::new(0x0018, 0x1120),
            VR::DS,
            PrimitiveValue::from("15"),
        ));
        let mut bytes = Vec::new();
        input
            .write_all(&mut bytes)
            .expect("invariant: generated image is writable");
        let series = scan_dicom_part10_bytes(&[("tilted", bytes.as_slice())])
            .expect("invariant: tilted image is readable");
        let (image, metadata) = load_dicom_from_series(series, &coeus_core::SequentialBackend)
            .expect("invariant: tilted image has four decodable samples");
        assert_eq!(image.shape(), [1, 2, 2]);
        let [slice] = metadata.slices.as_slice() else {
            panic!("invariant: the fixture contains one image");
        };
        assert_eq!(slice.part10_bytes.as_deref(), None);
        assert_eq!(
            retained_geometry(slice, DicomTag::new(0x0020, 0x0037)),
            original
        );
        let effective = slice
            .image_orientation_patient
            .expect("invariant: nonzero gantry tilt synthesizes an effective orientation");
        assert_eq!(&effective[..4], &[1.0, 0.0, 0.0, 0.0]);
        assert_ne!(effective, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    }
}

#[test]
fn malformed_source_geometry_is_retained_as_source_text() {
    use ritk_dicom::dataset::{DataElement, DicomTag, PrimitiveValue, VR};
    let bytes = instance(Some(SERIES), 1, 43);
    let mut input = ritk_dicom::dataset::DicomFile::parse(
        bytes.clone().into(),
        &ritk_dicom::ParseBudget::DEFAULT,
    )
    .expect("invariant: generated image is readable");
    input.put(DataElement::new(
        DicomTag::new(0x0028, 0x0030),
        VR::DS,
        PrimitiveValue::from("3\\bad\\5"),
    ));
    let mut bytes = Vec::new();
    input
        .write_all(&mut bytes)
        .expect("invariant: generated image is writable");
    let series = scan_dicom_part10_bytes(&[("malformed", bytes.as_slice())])
        .expect("invariant: optional geometry does not prevent scanning");
    let [slice] = series.metadata.slices.as_slice() else {
        panic!("invariant: the fixture contains one image");
    };
    assert_eq!(
        retained_geometry(slice, DicomTag::new(0x0028, 0x0030)),
        Some("3\\bad\\5")
    );
}

#[test]
fn regenerated_geometry_wins_over_preserved_source_values() {
    use ritk_dicom::dataset::DicomTag;
    use ritk_spatial::{Direction, Point, Spacing};
    let bytes = instance(Some(SERIES), 1, 43);
    let series = scan_dicom_part10_bytes(&[("source", bytes.as_slice())])
        .expect("invariant: generated image is readable");
    let (image, mut metadata) = load_dicom_from_series(series, &coeus_core::SequentialBackend)
        .expect("invariant: generated image has four decodable samples");
    assert_eq!(
        retained_geometry(&metadata.slices[0], DicomTag::new(0x0028, 0x0030)),
        Some("0.5\\0.5")
    );
    let (pixels, origin, spacing, direction, map) = image.into_parts();
    assert_eq!(origin.to_array(), [10.0, 20.0, 2.0]);
    assert_eq!(spacing.to_array(), [2.0, 0.5, 0.5]);
    assert_eq!(
        direction.axis_directions_array()[0].to_array(),
        [0.0, 0.0, 1.0]
    );
    // Columns map depth to +Z, rows to -X, and columns to +Y.
    let direction = Direction::from_row_major([0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
    let rewritten = ritk_core::image::Image::new(
        pixels,
        Point::new([100.0, 200.0, 300.0]),
        Spacing::try_new([2.0, 7.0, 11.0]).expect("invariant: fixture pitches are positive"),
        direction,
    )
    .and_then(|image| image.with_coordinate_map(map))
    .expect("invariant: rewritten image retains its coordinate map");
    // This writer takes effective output geometry from the supplied metadata.
    metadata.origin = rewritten
        .origin()
        .to_array()
        .map(Length::from_unit::<Millimeter>);
    metadata.spacing = rewritten
        .spacing()
        .to_array()
        .map(Length::from_unit::<Millimeter>);
    metadata.direction = rewritten.direction().to_column_major();
    for tag in [
        DicomTag::new(0x0020, 0x0032),
        DicomTag::new(0x0020, 0x0037),
        DicomTag::new(0x0028, 0x0030),
    ] {
        let original = metadata.slices[0]
            .preservation
            .object
            .get(tag)
            .expect("invariant: scanned image retains its original geometry")
            .clone();
        metadata.preservation.object.insert(original);
    }
    let directory = tempfile::tempdir().expect("invariant: fixture directory is writable");
    super::super::super::super::writer::write_dicom_series_with_metadata(
        directory.path(),
        &rewritten,
        Some(&metadata),
    )
    .expect("invariant: output image satisfies DICOM writer input requirements");
    let output = ritk_dicom::dataset::DicomFile::open(directory.path().join("slice_0000.dcm"))
        .expect("invariant: rewritten image is readable");
    for (tag, expected) in [
        (DicomTag::new(0x0028, 0x0030), vec![7.0, 11.0]),
        (DicomTag::new(0x0020, 0x0032), vec![100.0, 200.0, 300.0]),
        (
            DicomTag::new(0x0020, 0x0037),
            vec![0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        ),
    ] {
        assert_eq!(
            output
                .element(tag)
                .expect("invariant: geometry tag is emitted")
                .to_numbers::<f64>()
                .expect("invariant: emitted geometry is numeric"),
            expected
        );
        assert_eq!(
            output.iter().filter(|element| element.tag() == tag).count(),
            1
        );
    }
}

#[test]
fn classic_echo_and_phase_dicom_bytes_cannot_interleave_as_depth() {
    use super::fixtures::instance_at;
    use crate::{decode_dicom_series, CoincidentSlicePositions, DicomReadBudget};
    for (planes, repeats, step, echo) in [(20_u16, 2_u16, 5_u16, true), (40, 5, 3, false)] {
        let mut frames = Vec::new();
        for z in 0..planes {
            for repeat in 0..repeats {
                let number = z * repeats + repeat + 1;
                frames.push((format!("frame-{number}"), instance_at(
                    Some(SERIES),
                    number,
                    (repeat + 1) * 100 + z,
                    step * z,
                    echo.then_some(repeat + 1),
                    (!echo).then_some(repeat + 1),
                )));
            }
        }
        let mixed: Vec<_> = frames.iter().rev().map(|(name, bytes)| (name.as_str(), bytes.as_slice())).collect();
        let error = scan_dicom_part10_bytes(&mixed).expect_err("ambiguous repeated planes");
        assert!(error.downcast_ref::<CoincidentSlicePositions>().is_some());
        for repeat in 0..repeats {
            let members: Vec<_> = frames.iter().skip(usize::from(repeat)).step_by(usize::from(repeats))
                .map(|(name, bytes)| (name.as_str(), bytes.as_slice())).collect();
            let scan = scan_dicom_part10_bytes(&members).expect("one explicit stack");
            let decoded = decode_dicom_series(scan, &DicomReadBudget::DEFAULT).expect("decode stack");
            assert_eq!(decoded.shape, [usize::from(planes), 2, 2]);
            assert!((decoded.spacing.to_array()[0] - f64::from(step)).abs() < 1e-9);
            for (z, plane) in decoded.volume.chunks_exact(4).enumerate() {
                assert!(plane.iter().all(|&value| value == f32::from((repeat + 1) * 100) + z as f32));
            }
            assert!(decoded.metadata.classic_plane_sources.is_none());
        }
    }
}

#[test]
fn classic_missing_dicom_planes_preserve_source_indices_and_reconstructed_values() {
    use crate::{decode_dicom_series, ClassicPlaneSource, DicomReadBudget};
    let frames: Vec<_> = [1_u16, 2, 5, 6, 7].into_iter().map(|number| {
        (format!("frame-{number}"), instance(Some(SERIES), number, number * 10))
    }).collect();
    let files: Vec<_> = frames.iter().rev().map(|(name, bytes)| (name.as_str(), bytes.as_slice())).collect();
    let scan = scan_dicom_part10_bytes(&files).expect("scan acquired planes");
    let decoded = decode_dicom_series(scan, &DicomReadBudget::DEFAULT).expect("reconstruct gap");
    assert_eq!(decoded.shape, [7, 2, 2]);
    assert_eq!(decoded.metadata.slices.len(), 5);
    assert!((decoded.spacing.to_array()[0] - 2.0).abs() < 1e-9);
    use ClassicPlaneSource::{Acquired, Interpolated};
    assert_eq!(decoded.metadata.classic_plane_sources.as_deref(), Some([
        Acquired(0),
        Acquired(1),
        Interpolated { lower: 1, upper: 2, fraction: 1.0 / 3.0 },
        Interpolated { lower: 1, upper: 2, fraction: 2.0 / 3.0 },
        Acquired(2),
        Acquired(3),
        Acquired(4),
    ].as_slice()));
    for (plane, expected) in decoded.volume.chunks_exact(4).zip([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]) {
        assert!(plane.iter().all(|&value| (value - expected).abs() < 1e-4));
    }
}

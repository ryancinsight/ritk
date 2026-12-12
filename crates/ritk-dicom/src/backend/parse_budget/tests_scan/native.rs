use super::*;

#[test]
fn bare_native_datasets_share_the_scanner_and_preserve_geometry_and_pixels() {
    use crate::dataset::{Dataset, DicomFile, FileMetaBuilder};
    use crate::{scan_native_dataset_attributes, tags};

    const SOP_CLASS: &[u8] = b"1.2.840.10008.5.1.4.1.1.2\0";
    const SOP_INSTANCE: &[u8] = b"2.25.1234600";
    let position = DicomTag::new(0x0020, 0x0032);
    let orientation = DicomTag::new(0x0020, 0x0037);
    let sequence_tag = DicomTag::new(0x0008, 0x1110);
    let nested_tag = DicomTag::new(0x0008, 0x1155);
    let padding = DicomTag::new(0x0028, 0x0120);
    let expected_words = [0xfb, 0xff, 0x01, 0x01];

    for syntax in [
        TransferSyntaxKind::ImplicitVrLittleEndian,
        TransferSyntaxKind::ExplicitVrLittleEndian,
        TransferSyntaxKind::ExplicitVrBigEndian,
    ] {
        let little = syntax != TransferSyntaxKind::ExplicitVrBigEndian;
        let implicit = syntax == TransferSyntaxKind::ImplicitVrLittleEndian;
        let element = |tag, vr, value: &[u8]| {
            if implicit {
                implicit_element(tag, value, little)
            } else {
                explicit_element(tag, vr, value, little)
            }
        };
        let word = |value: u16| {
            if little {
                value.to_le_bytes()
            } else {
                value.to_be_bytes()
            }
        };
        let child = element(nested_tag, *b"UI", b"2.25.42\0");
        let child = item(&child, UNDEFINED_LENGTH, little);
        let mut items = child;
        items.extend_from_slice(&item_delimiter(little));
        items.extend_from_slice(&sequence_delimiter(little));
        let sequence = if implicit {
            implicit_sequence(sequence_tag, &items, UNDEFINED_LENGTH, little)
        } else {
            explicit_sequence(sequence_tag, &items, UNDEFINED_LENGTH, little)
        };

        // Author wire bytes independently of the RITK writer.
        let mut bytes = element(tags::SOP_CLASS_UID, *b"UI", SOP_CLASS);
        bytes.extend(element(tags::SOP_INSTANCE_UID, *b"UI", SOP_INSTANCE));
        bytes.extend(sequence);
        bytes.extend(element(position, *b"DS", b"1\\2\\3.5 "));
        bytes.extend(element(orientation, *b"DS", b"1\\0\\0\\0\\1\\0 "));
        bytes.extend(element(DicomTag::new(0x0028, 0x0030), *b"DS", b"0.5\\0.75"));
        for (tag, value) in [
            (tags::ROWS, 1),
            (tags::COLUMNS, 2),
            (tags::BITS_ALLOCATED, 16),
            (tags::BITS_STORED, 16),
            (DicomTag::new(0x0028, 0x0102), 15),
            (tags::PIXEL_REPRESENTATION, 1),
        ] {
            bytes.extend(element(tag, *b"US", &word(value)));
        }
        let padding_bytes = if little {
            (-7_i16).to_le_bytes()
        } else {
            (-7_i16).to_be_bytes()
        };
        bytes.extend(element(padding, *b"SS", &padding_bytes));
        let stored = if little {
            expected_words
        } else {
            [0xff, 0xfb, 0x01, 0x01]
        };
        bytes.extend(element(PIXEL_DATA, *b"OW", &stored));
        let input = Bytes::from(bytes);
        let budget = ParseBudget::DEFAULT;

        assert!(DicomFile::parse(input.clone(), &budget).is_err());
        let summary = validate_native_dataset(&input, &syntax, &budget).expect("bounded dataset");
        assert_eq!(summary.transfer_syntax, syntax);
        assert_eq!(summary.encoded_bytes, input.len());
        assert_eq!(summary.max_depth, 1);
        let selected = scan_native_dataset_attributes(
            &input,
            &syntax,
            &budget,
            [tags::SOP_CLASS_UID, tags::SOP_INSTANCE_UID, PIXEL_DATA],
        )
        .expect("borrowed native identity and pixel spans");
        assert_eq!(selected.primitive_vr(tags::SOP_CLASS_UID), Some(VR::UI));
        assert_eq!(
            selected.primitive(tags::SOP_CLASS_UID).expect("identity"),
            Some(SOP_CLASS)
        );
        let raw_words = selected
            .primitive(PIXEL_DATA)
            .expect("pixel span")
            .expect("pixels");
        assert_eq!(raw_words, &stored);
        assert!(std::ptr::eq(raw_words, &input[input.len() - 4..]));
        let dataset = Dataset::parse_native(input.clone(), &syntax, &budget).expect("bare dataset");
        assert_eq!(
            dataset
                .element(position)
                .expect("position")
                .to_numbers::<f64>()
                .expect("coordinates"),
            [1.0, 2.0, 3.5]
        );
        assert_eq!(
            dataset
                .element(padding)
                .expect("signed padding")
                .to_num::<i16>()
                .expect("value"),
            -7
        );
        assert_eq!(dataset.element(padding).expect("padding").vr(), VR::SS);
        let nested = dataset
            .element(sequence_tag)
            .expect("sequence")
            .items()
            .expect("items");
        assert_eq!(
            nested[0]
                .element(nested_tag)
                .expect("nested UID")
                .to_str()
                .expect("UID"),
            "2.25.42"
        );
        let words = dataset
            .element(PIXEL_DATA)
            .expect("pixels")
            .to_bytes()
            .expect("words");
        assert_eq!(words.as_ref(), &expected_words);
        if little {
            assert!(std::ptr::eq(words.as_ref(), &input[input.len() - 4..]));
        }
        drop(words);

        let file = dataset
            .with_meta(FileMetaBuilder::new().transfer_syntax(syntax.uid()))
            .expect("known SOP identities");
        let mut encoded = Vec::new();
        file.write_all(&mut encoded).expect("write Part 10 copy");
        let reopened = DicomFile::parse(encoded.into(), &budget).expect("reopen copy");
        assert_eq!(reopened.meta().transfer_syntax(), syntax.uid());
        assert_eq!(
            reopened.meta().media_storage_sop_instance_uid(),
            "2.25.1234600"
        );
        assert_eq!(
            reopened
                .element(PIXEL_DATA)
                .expect("pixels")
                .to_bytes()
                .expect("words")
                .as_ref(),
            &expected_words
        );
        assert_eq!(
            reopened
                .element(position)
                .expect("position")
                .to_numbers::<f64>()
                .expect("coordinates"),
            [1.0, 2.0, 3.5]
        );
        assert!(Dataset::parse_native(input.slice(..input.len() - 1), &syntax, &budget).is_err());
        let limited = ParseBudget::new(input.len() - 1, 100, 8);
        assert!(Dataset::parse_native(input.clone(), &syntax, &limited).is_err());
        let limited = ParseBudget::new(input.len(), 2, 8);
        assert!(Dataset::parse_native(input.clone(), &syntax, &limited).is_err());
        let limited = ParseBudget::new(input.len(), 100, 0);
        assert!(Dataset::parse_native(input, &syntax, &limited).is_err());
    }
}

#[test]
fn bare_native_parser_does_not_guess_or_silently_discard_duplicate_elements() {
    use crate::dataset::Dataset;

    let syntax = TransferSyntaxKind::ExplicitVrLittleEndian;
    let budget = ParseBudget::DEFAULT;
    let scalar = explicit_element(DicomTag::new(0x0010, 0x0010), *b"PN", b"SYNTHETIC ", true);
    assert!(Dataset::parse_native(
        Bytes::copy_from_slice(&scalar),
        &TransferSyntaxKind::JpegBaseline,
        &budget
    )
    .is_err());
    let duplicate = [scalar.as_slice(), scalar.as_slice()].concat();
    let error = crate::scan_native_dataset_attributes(
        &duplicate,
        &syntax,
        &budget,
        [DicomTag::new(0x0010, 0x0010)],
    )
    .expect_err("duplicate selected tags must not become recovery evidence");
    assert_eq!(
        error.downcast_ref::<crate::NativeDatasetError>(),
        Some(&crate::NativeDatasetError::DuplicateElement(DicomTag::new(
            0x0010, 0x0010
        )))
    );
    let error = Dataset::parse_native(duplicate.into(), &syntax, &budget)
        .expect_err("duplicate values cannot be recovered losslessly");
    assert!(error.to_string().contains("duplicate DICOM element"));

    let meta = explicit_element(TRANSFER_SYNTAX_UID, *b"UI", b"1.2.840.10008.1.2.1\0", true);
    assert!(validate_native_dataset(&meta, &syntax, &budget).is_err());

    let mut fragments = item(&[], 0, true);
    fragments.extend(item(b"pixels", 6, true));
    fragments.extend(sequence_delimiter(true));
    let pixel_data = explicit_undefined(PIXEL_DATA, *b"OB", &fragments, true);
    let error = Dataset::parse_native(pixel_data.into(), &syntax, &budget)
        .expect_err("encapsulated data requires an identified codec syntax");
    assert_eq!(
        error.downcast_ref::<crate::NativeDatasetError>(),
        Some(&crate::NativeDatasetError::EncapsulatedPixelData)
    );
}

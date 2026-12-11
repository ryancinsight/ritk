use super::*;

fn put_word(bytes: &mut Vec<u8>, value: u16, little_endian: bool) {
    let encoded = if little_endian {
        value.to_le_bytes()
    } else {
        value.to_be_bytes()
    };
    bytes.extend_from_slice(&encoded);
}

fn put_double_word(bytes: &mut Vec<u8>, value: u32, little_endian: bool) {
    let encoded = if little_endian {
        value.to_le_bytes()
    } else {
        value.to_be_bytes()
    };
    bytes.extend_from_slice(&encoded);
}

fn explicit_element(tag: DicomTag, vr: [u8; 2], value: &[u8], little_endian: bool) -> Vec<u8> {
    let parsed_vr = VR::from_binary(vr).unwrap_or(VR::UN);
    let value_length = u32::try_from(value.len()).expect("test value fits u32");
    let mut bytes = Vec::new();
    put_word(&mut bytes, tag.group, little_endian);
    put_word(&mut bytes, tag.element, little_endian);
    bytes.extend_from_slice(&vr);
    if !parsed_vr.long_length() {
        let short_length = u16::try_from(value_length).expect("test value fits u16");
        put_word(&mut bytes, short_length, little_endian);
    } else {
        bytes.extend_from_slice(&[0, 0]);
        put_double_word(&mut bytes, value_length, little_endian);
    }
    bytes.extend_from_slice(value);
    bytes
}

fn implicit_element(tag: DicomTag, value: &[u8], little_endian: bool) -> Vec<u8> {
    let value_length = u32::try_from(value.len()).expect("test value fits u32");
    let mut bytes = Vec::new();
    put_word(&mut bytes, tag.group, little_endian);
    put_word(&mut bytes, tag.element, little_endian);
    put_double_word(&mut bytes, value_length, little_endian);
    bytes.extend_from_slice(value);
    bytes
}

fn explicit_sequence(tag: DicomTag, body: &[u8], length: u32, little_endian: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_word(&mut bytes, tag.group, little_endian);
    put_word(&mut bytes, tag.element, little_endian);
    bytes.extend_from_slice(b"SQ");
    bytes.extend_from_slice(&[0, 0]);
    put_double_word(&mut bytes, length, little_endian);
    bytes.extend_from_slice(body);
    bytes
}

fn explicit_undefined(tag: DicomTag, vr: [u8; 2], body: &[u8], little_endian: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_word(&mut bytes, tag.group, little_endian);
    put_word(&mut bytes, tag.element, little_endian);
    bytes.extend_from_slice(&vr);
    bytes.extend_from_slice(&[0, 0]);
    put_double_word(&mut bytes, UNDEFINED_LENGTH, little_endian);
    bytes.extend_from_slice(body);
    bytes
}

fn implicit_sequence(tag: DicomTag, body: &[u8], length: u32, little_endian: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_word(&mut bytes, tag.group, little_endian);
    put_word(&mut bytes, tag.element, little_endian);
    put_double_word(&mut bytes, length, little_endian);
    bytes.extend_from_slice(body);
    bytes
}

fn item(body: &[u8], length: u32, little_endian: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_word(&mut bytes, ITEM_GROUP, little_endian);
    put_word(&mut bytes, ITEM_ELEMENT, little_endian);
    put_double_word(&mut bytes, length, little_endian);
    bytes.extend_from_slice(body);
    bytes
}

fn item_delimiter(little_endian: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_word(&mut bytes, ITEM_GROUP, little_endian);
    put_word(&mut bytes, ITEM_DELIMITER_ELEMENT, little_endian);
    put_double_word(&mut bytes, 0, little_endian);
    bytes
}

fn sequence_delimiter(little_endian: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_word(&mut bytes, ITEM_GROUP, little_endian);
    put_word(&mut bytes, SEQUENCE_DELIMITER_ELEMENT, little_endian);
    put_double_word(&mut bytes, 0, little_endian);
    bytes
}

fn part10(dataset: &[u8], transfer_syntax: &str) -> Vec<u8> {
    let mut bytes = vec![0; 128];
    bytes.extend_from_slice(DICM_MAGIC);
    let mut transfer_syntax_value = transfer_syntax.as_bytes().to_vec();
    if !transfer_syntax_value.len().is_multiple_of(2) {
        transfer_syntax_value.push(0);
    }
    let transfer_syntax_element =
        explicit_element(TRANSFER_SYNTAX_UID, *b"UI", &transfer_syntax_value, true);
    let group_length =
        u32::try_from(transfer_syntax_element.len()).expect("test file meta fits u32");
    bytes.extend_from_slice(&explicit_element(
        FILE_META_GROUP_LENGTH,
        *b"UL",
        &group_length.to_le_bytes(),
        true,
    ));
    bytes.extend_from_slice(&transfer_syntax_element);
    bytes.extend_from_slice(dataset);
    bytes
}

#[test]
fn validates_explicit_little_endian_dataset() {
    let dataset = explicit_element(DicomTag::new(0x0010, 0x0010), *b"PN", b"DOE^JOHN", true);
    let data = part10(&dataset, "1.2.840.10008.1.2.1");

    let summary = validate_part10(&data, &ParseBudget::DEFAULT).expect("valid DICOM");

    assert_eq!(
        summary.transfer_syntax,
        TransferSyntaxKind::ExplicitVrLittleEndian
    );
    assert_eq!(summary.elements, 3);
    assert_eq!(summary.max_depth, 0);
    assert_eq!(summary.encoded_bytes, data.len() - 132);
}

#[test]
fn rejects_declared_value_past_input() {
    let mut dataset = explicit_element(DicomTag::new(0x0010, 0x0010), *b"PN", b"AB", true);
    dataset[6..8].copy_from_slice(&4_u16.to_le_bytes());
    let data = part10(&dataset, "1.2.840.10008.1.2.1");

    let error = validate_part10(&data, &ParseBudget::DEFAULT).expect_err("truncated value");

    assert!(error.to_string().contains("exceeds available input"));
}

#[test]
fn rejects_input_over_byte_budget() {
    let dataset = explicit_element(DicomTag::new(0x0010, 0x0010), *b"PN", b"DOE ", true);
    let data = part10(&dataset, "1.2.840.10008.1.2.1");
    let budget = ParseBudget::new(data.len() - 1, 100, 8);

    let error = validate_part10(&data, &budget).expect_err("byte budget must reject input");

    assert!(error.to_string().contains("input exceeds parse budget"));
}

#[test]
fn rejects_element_count_over_budget() {
    let dataset = explicit_element(DicomTag::new(0x0010, 0x0010), *b"PN", b"DOE^JOHN", true);
    let data = part10(&dataset, "1.2.840.10008.1.2.1");
    let budget = ParseBudget::new(data.len(), 2, 8);

    let error = validate_part10(&data, &budget).expect_err("element budget must reject data");

    assert!(error.to_string().contains("count 3 exceeds budget 2"));
}

#[test]
fn rejects_sequence_depth_over_budget() {
    let child = explicit_element(DicomTag::new(0x0010, 0x0010), *b"PN", b"DOE ", true);
    let item_body = item(
        &child,
        u32::try_from(child.len()).expect("item fits u32"),
        true,
    );
    let sequence = explicit_sequence(
        DicomTag::new(0x0008, 0x1110),
        &item_body,
        u32::try_from(item_body.len()).expect("sequence fits u32"),
        true,
    );
    let data = part10(&sequence, "1.2.840.10008.1.2.1");
    let budget = ParseBudget::new(data.len(), 100, 0);

    let error = validate_part10(&data, &budget).expect_err("depth budget must reject sequence");

    assert!(error.to_string().contains("DICOM sequence nesting"));
}

#[test]
fn validates_undefined_sequence_and_item_delimiters() {
    let child = explicit_element(DicomTag::new(0x0010, 0x0010), *b"PN", b"DOE ", true);
    let mut sequence_body = item(&child, UNDEFINED_LENGTH, true);
    sequence_body.extend_from_slice(&item_delimiter(true));
    sequence_body.extend_from_slice(&sequence_delimiter(true));
    let sequence = explicit_sequence(
        DicomTag::new(0x0008, 0x1110),
        &sequence_body,
        UNDEFINED_LENGTH,
        true,
    );
    let data = part10(&sequence, "1.2.840.10008.1.2.1");

    let summary = validate_part10(&data, &ParseBudget::DEFAULT).expect("valid delimiters");

    assert_eq!(
        summary.transfer_syntax,
        TransferSyntaxKind::ExplicitVrLittleEndian
    );
    assert_eq!(summary.max_depth, 1);
    assert_eq!(summary.elements, 7);
}

#[test]
fn validates_implicit_sequence_from_standard_dictionary() {
    let child = implicit_element(DicomTag::new(0x0010, 0x0010), b"DOE ", true);
    let item_body = item(
        &child,
        u32::try_from(child.len()).expect("item fits u32"),
        true,
    );
    let sequence = implicit_sequence(
        DicomTag::new(0x0008, 0x1110),
        &item_body,
        u32::try_from(item_body.len()).expect("sequence fits u32"),
        true,
    );
    let data = part10(&sequence, "1.2.840.10008.1.2");

    let summary = validate_part10(&data, &ParseBudget::DEFAULT).expect("implicit sequence");

    assert_eq!(
        summary.transfer_syntax,
        TransferSyntaxKind::ImplicitVrLittleEndian
    );
    assert_eq!(summary.max_depth, 1);
}

#[test]
fn validates_big_endian_item_headers() {
    let child = explicit_element(DicomTag::new(0x0010, 0x0010), *b"PN", b"DOE ", false);
    let item_body = item(
        &child,
        u32::try_from(child.len()).expect("item fits u32"),
        false,
    );
    let sequence = explicit_sequence(
        DicomTag::new(0x0008, 0x1110),
        &item_body,
        u32::try_from(item_body.len()).expect("sequence fits u32"),
        false,
    );
    let data = part10(&sequence, "1.2.840.10008.1.2.2");

    let summary = validate_part10(&data, &ParseBudget::DEFAULT).expect("big endian sequence");

    assert_eq!(
        summary.transfer_syntax,
        TransferSyntaxKind::ExplicitVrBigEndian
    );
    assert_eq!(summary.max_depth, 1);
}

#[test]
fn validates_encapsulated_pixel_fragments() {
    let fragment = item(b"pixels", 6, true);
    let mut pixel_value = fragment;
    pixel_value.extend_from_slice(&sequence_delimiter(true));
    let pixel_data = explicit_undefined(PIXEL_DATA, *b"OB", &pixel_value, true);
    let data = part10(&pixel_data, "1.2.840.10008.1.2.4.50");

    let summary = validate_part10(&data, &ParseBudget::DEFAULT).expect("encapsulated pixels");

    assert_eq!(summary.max_depth, 1);
    assert_eq!(summary.transfer_syntax, TransferSyntaxKind::JpegBaseline);
}

#[test]
fn rejects_sequence_with_nonzero_delimiter_length() {
    let child = explicit_element(DicomTag::new(0x0010, 0x0010), *b"PN", b"DOE ", true);
    let item_body = item(
        &child,
        u32::try_from(child.len()).expect("item fits u32"),
        true,
    );
    let mut sequence_body = item_body;
    let mut delimiter = sequence_delimiter(true);
    delimiter[4..8].copy_from_slice(&1_u32.to_le_bytes());
    sequence_body.extend_from_slice(&delimiter);
    let sequence = explicit_sequence(
        DicomTag::new(0x0008, 0x1110),
        &sequence_body,
        UNDEFINED_LENGTH,
        true,
    );
    let data = part10(&sequence, "1.2.840.10008.1.2.1");

    let error = validate_part10(&data, &ParseBudget::DEFAULT).expect_err("bad delimiter");

    assert!(error
        .to_string()
        .contains("sequence delimiter length must be zero"));
}

#[test]
fn rejects_truncated_deflated_dataset() {
    let data = part10(&[], "1.2.840.10008.1.2.1.99");

    let error = validate_part10(&data, &ParseBudget::DEFAULT)
        .expect_err("deflated dataset ends before the DEFLATE end marker");

    assert!(error
        .to_string()
        .contains("deflated DICOM dataset is truncated"));
}

#[test]
fn selected_primitives_borrow_original_bytes_and_ignore_nested_tags() {
    use crate::scan_part10_attributes;
    let scalar = DicomTag::new(0x0028, 0x0010);
    let nested_only = DicomTag::new(0x0028, 0x0011);
    let sequence_tag = DicomTag::new(0x5200, 0x9229);

    for (syntax, little) in [
        ("1.2.840.10008.1.2.1", true),
        ("1.2.840.10008.1.2.2", false),
        ("1.2.840.10008.1.2", true),
    ] {
        let order = if little {
            71_u16.to_le_bytes()
        } else {
            71_u16.to_be_bytes()
        };
        let implicit = syntax == "1.2.840.10008.1.2";
        let encode = |tag, value| {
            if implicit {
                implicit_element(tag, value, little)
            } else {
                explicit_element(tag, *b"US", value, little)
            }
        };
        let nested = encode(nested_only, &order);
        let item = item(
            &nested,
            u32::try_from(nested.len()).expect("short item"),
            little,
        );
        let length = u32::try_from(item.len()).expect("short sequence");
        let sequence = if implicit {
            implicit_sequence(sequence_tag, &item, length, little)
        } else {
            explicit_sequence(sequence_tag, &item, length, little)
        };
        let mut dataset = encode(scalar, &order);
        dataset.extend_from_slice(&sequence);
        let encoded = part10(&dataset, syntax);
        let request = [scalar, nested_only, sequence_tag];
        let parsed = scan_part10_attributes(&encoded, &ParseBudget::DEFAULT, request)
            .expect("bounded part 10");
        let borrowed = parsed
            .primitive(scalar)
            .expect("scalar")
            .expect("selected rows");
        let expected = &encoded[encoded.len() - dataset.len() + 8..][..2];
        assert_eq!(parsed.transfer_syntax().uid(), syntax);
        assert_eq!(borrowed, &order);
        assert!(core::ptr::eq(borrowed, expected));
        assert_eq!(parsed.primitive(nested_only).expect("absent"), None);
        assert!(parsed.primitive(sequence_tag).is_err());
        assert!(scan_part10_attributes(
            &encoded[..encoded.len() - 1],
            &ParseBudget::DEFAULT,
            request
        )
        .is_err());
    }
}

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
        bytes.extend(element(padding, *b"SS", &word((-7_i16) as u16)));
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

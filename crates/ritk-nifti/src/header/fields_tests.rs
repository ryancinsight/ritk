//! Every NIfTI-1 / NIfTI-2 header field, extensions and every rank through
//! the one generic parser and encoder (issues #1636, #1637, #1638).

use super::{HeaderVersion, NiftiHeader};
use crate::metadata::{NiftiDimInfo, NiftiExtension, NiftiSliceOrder, NiftiUnits};
use crate::test_fixture::{fixture_extensions, header_bytes, Fixture, DESCRIP};

#[test]
fn every_header_field_and_extension_round_trips_bit_exact() {
    for version in [1, 2] {
        let source = header_bytes(&Fixture::new(version));
        let header = NiftiHeader::parse(&source).expect("fixture header parses");
        let encoded = header.encode_prefix().expect("parsed header re-encodes");
        assert_eq!(encoded, source, "NIfTI-{version} header bytes changed");
    }
}

#[test]
fn every_header_field_decodes_to_its_typed_value() {
    for version in [1, 2] {
        let header = NiftiHeader::parse(&header_bytes(&Fixture::new(version)))
            .expect("fixture header parses");
        let notes = &header.annotations;
        assert_eq!(notes.intent.code, 3);
        assert_eq!(notes.intent.parameters, [12.5, -3.25, 0.125]);
        assert_eq!(notes.intent.name.text(), "t-stat");
        assert_eq!(&notes.descrip.as_bytes()[..DESCRIP.len()], DESCRIP);
        assert_eq!(notes.descrip.text(), "every field: ritk nifti round trip");
        assert_eq!(notes.aux_file.text(), "lut.txt");
        assert_eq!((notes.cal_min, notes.cal_max), (-100.0, 900.0));
        assert_eq!(notes.dim_info, NiftiDimInfo::new(1, 2, 3));
        assert_eq!(notes.dim_info.slice(), Some(3));
        let timing = notes.slice_timing;
        assert_eq!((timing.start, timing.end, timing.duration), (1, 2, 0.0625));
        assert_eq!(timing.order(), Some(NiftiSliceOrder::AlternatingIncreasing));
        assert_eq!(notes.toffset, 1.5);
        assert_eq!((header.qform_code, header.sform_code), (1, 2));
        assert_eq!(header.quatern_d, 1.0);
        assert_eq!(header.pixdim, [1.0, 2.0, 3.0, 4.0, 2.5, 0.5, 0.25, 0.125]);
        let units = NiftiUnits(header.xyzt_units);
        assert_eq!(units, NiftiUnits(10), "millimetres and seconds");
        let extensions: Vec<_> = fixture_extensions()
            .into_iter()
            .map(|(code, data)| NiftiExtension::new(code, data))
            .collect();
        assert_eq!(header.extensions, extensions);
    }
}

#[test]
fn big_endian_header_decodes_like_little_endian_and_encodes_little_endian() {
    for version in [1, 2] {
        let little = Fixture::new(version);
        let big = Fixture {
            big_endian: true,
            ..little
        };
        let from_little = NiftiHeader::parse(&header_bytes(&little)).expect("little parses");
        let from_big = NiftiHeader::parse(&header_bytes(&big)).expect("big parses");
        assert_eq!(from_big.annotations, from_little.annotations);
        assert_eq!(from_big.extensions, from_little.extensions);
        assert_eq!(from_big.reserved, from_little.reserved);
        assert_eq!(
            from_big.encode_prefix().expect("encodes"),
            header_bytes(&little)
        );
    }
}

#[test]
fn every_rank_from_one_to_seven_parses_and_round_trips() {
    for version in [1, 2] {
        for rank in 1..=7_i64 {
            let mut dim = [rank, 2, 3, 4, 2, 3, 2, 2];
            for slot in dim.iter_mut().skip(rank as usize + 1) {
                *slot = 1;
            }
            let bytes = header_bytes(&Fixture {
                dim,
                ..Fixture::new(version)
            });
            let header = NiftiHeader::parse(&bytes)
                .unwrap_or_else(|error| panic!("rank {rank} parses: {error:#}"));
            assert_eq!(header.dim[0], rank as usize);
            let expected_volumes: usize = dim[4..=7].iter().product::<i64>() as usize;
            assert_eq!(header.volume_count(), expected_volumes, "rank {rank}");
            assert_eq!(header.encode_prefix().expect("encodes"), bytes);
        }
    }
}

#[test]
fn axes_past_the_rank_have_unit_extent_whatever_the_field_holds() {
    let bytes = header_bytes(&Fixture {
        dim: [2, 5, 6, 0, -3, 9, 9, 9],
        ..Fixture::new(1)
    });
    let header = NiftiHeader::parse(&bytes).expect("unused dims are ignored");
    assert_eq!(header.grid_xyz(), [5, 6, 1]);
    assert_eq!(header.volume_count(), 1);
}

#[test]
fn ranks_outside_one_to_seven_and_empty_declared_axes_are_rejected() {
    for dim in [[0, 2, 3, 4, 1, 1, 1, 1], [8, 2, 3, 4, 1, 1, 1, 1]] {
        let error = NiftiHeader::parse(&header_bytes(&Fixture {
            dim,
            ..Fixture::new(2)
        }))
        .expect_err("rank outside 1..=7");
        assert!(error.to_string().contains("outside 1..=7"), "{error}");
    }
    let error = NiftiHeader::parse(&header_bytes(&Fixture {
        dim: [5, 2, 3, 4, 1, 0, 1, 1],
        ..Fixture::new(1)
    }))
    .expect_err("declared empty axis");
    assert!(
        error.to_string().contains("dim[5] must be positive"),
        "{error}"
    );
}

#[test]
fn a_malformed_extension_ends_the_list_and_keeps_earlier_blocks() {
    let mut bytes = header_bytes(&Fixture::new(1));
    // The third block's esize (at 348 + 4 + 48 + 16) now runs past vox_offset.
    bytes[416..420].copy_from_slice(&4096_i32.to_le_bytes());
    let header = NiftiHeader::parse(&bytes).expect("header still parses");
    assert_eq!(header.extensions.len(), 2);
    assert_eq!(header.extensions[1].code, NiftiExtension::COMMENT);
}

#[test]
fn extensions_require_the_bytes_up_to_vox_offset() {
    let bytes = header_bytes(&Fixture::new(2));
    let error = NiftiHeader::parse(&bytes[..600]).expect_err("truncated extensions");
    assert!(
        error.to_string().contains("beyond the 600 bytes"),
        "{error}"
    );
    let fixed = NiftiHeader::parse_fixed(&bytes[..544]).expect("fixed header alone");
    assert_eq!(fixed.version, HeaderVersion::Two);
    assert!(fixed.extensions.is_empty());
}

#[test]
fn set_extensions_moves_vox_offset_past_padded_blocks() {
    let mut header = NiftiHeader::parse(&header_bytes(&Fixture {
        extensions: false,
        ..Fixture::new(1)
    }))
    .expect("parses");
    assert_eq!(header.vox_offset, 352);
    header
        .set_extensions(vec![NiftiExtension::new(
            NiftiExtension::COMMENT,
            vec![b'x'; 9],
        )])
        .expect("fits");
    assert_eq!(header.vox_offset, 352 + 32);
    let prefix = header.encode_prefix().expect("encodes");
    assert_eq!(&prefix[348..360], &[1, 0, 0, 0, 32, 0, 0, 0, 6, 0, 0, 0]);
    assert_eq!(&prefix[369..384], &[0; 15], "zero padding to 16 bytes");
}

#[test]
fn nifti1_narrowing_of_wide_fields_is_reported() {
    let mut header = NiftiHeader::parse(&header_bytes(&Fixture::new(1))).expect("parses");
    header.annotations.slice_timing.start = i64::from(i16::MAX) + 1;
    let error = header
        .encode_prefix()
        .expect_err("slice_start exceeds short");
    assert!(error.to_string().contains("slice_start"), "{error}");
    header.annotations.slice_timing.start = 0;
    header.annotations.slice_timing.code = 256;
    let error = header.encode_prefix().expect_err("slice_code exceeds char");
    assert!(error.to_string().contains("slice_code"), "{error}");
}

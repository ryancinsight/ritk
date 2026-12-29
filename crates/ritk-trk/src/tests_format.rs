#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
//! TrackVis format rules the reader and writer must honour: an unstored
//! streamline count (#1661), an unrecorded `vox_to_ras` (#1662) and the byte
//! order `hdr_size` declares (#1663).

use super::parse::{encode_header, IDENTITY_AFFINE};
use super::tests::{default_header, write_trk_bytes};
use super::*;

/// The `n_count` field of an encoded header, read little-endian.
fn stored_n_count(bytes: &[u8]) -> i32 {
    i32::from_le_bytes(bytes[988..992].try_into().unwrap())
}

/// Assert `actual` is within `1e-5` of each component of `expected`.
fn assert_point(actual: &gaia::domain::core::scalar::Point3r, expected: [f64; 3]) {
    let got = [actual.x, actual.y, actual.z];
    for (axis, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() < 1e-5,
            "axis {axis}: got {got:?}, expected {expected:?}"
        );
    }
}

fn polyline(points: &[[f64; 3]]) -> gaia::Polyline<f64> {
    gaia::Polyline::new(
        points
            .iter()
            .map(|&[x, y, z]| gaia::domain::core::scalar::Point3r::new(x, y, z))
            .collect(),
    )
    .unwrap()
}

fn tractogram(header: &TrkHeader, streamlines: &[&[[f64; 3]]]) -> TrkTractogram {
    TrkTractogram {
        header: *header,
        streamlines: streamlines.iter().map(|s| polyline(s)).collect(),
        scalars: Vec::new(),
        properties: Vec::new(),
    }
}

// --- #1661: n_count ---------------------------------------------------------

/// Writing with the default header (`n_count == 0`) stores the real count and
/// reads back every streamline.
#[test]
fn write_with_default_header_stores_the_streamline_count() {
    let trk = tractogram(&default_header(), &[&[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]]);
    assert_eq!(trk.header.n_count, 0);

    let mut out = Vec::new();
    trk.write(&mut out).unwrap();
    assert_eq!(stored_n_count(&out), 1);

    let reread = TrkTractogram::read(&mut out.as_slice()).unwrap();
    assert_eq!(reread.header.n_count, 1);
    assert_eq!(reread.streamlines.len(), 1);
    assert_point(&reread.streamlines[0].points()[1], [1.0, 2.0, 3.0]);
}

/// A stale header count is replaced by the real one rather than written as-is.
#[test]
fn write_replaces_a_stale_header_count() {
    let header = TrkHeader {
        n_count: 3,
        ..default_header()
    };
    let trk = tractogram(&header, &[&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]);

    let mut out = Vec::new();
    trk.write(&mut out).unwrap();
    assert_eq!(stored_n_count(&out), 1);

    let reread = TrkTractogram::read(&mut out.as_slice()).unwrap();
    assert_eq!(reread.streamlines.len(), 1);
    assert_point(&reread.streamlines[0].points()[1], [1.0, 0.0, 0.0]);
}

/// `n_count == 0` means "not stored": records are read to the end of input.
#[test]
fn an_unstored_count_reads_every_record_to_the_end() {
    let header = default_header();
    assert_eq!(header.n_count, 0);
    let bytes = write_trk_bytes(
        &header,
        &[
            vec![[0.5, 0.5, 0.5], [2.5, 0.5, 0.5]],
            vec![[1.5, 3.5, 0.5], [1.5, 4.5, 0.5], [1.5, 5.5, 0.5]],
        ],
    );

    let trk = TrkTractogram::read(&mut bytes.as_slice()).unwrap();
    assert_eq!(trk.header.n_count, 0, "the declared count is kept as read");
    assert_eq!(trk.streamlines.len(), 2);
    assert_eq!(trk.streamlines[0].points().len(), 2);
    assert_eq!(trk.streamlines[1].points().len(), 3);
    // 1 mm voxels: index = voxmm - 0.5, identity affine.
    assert_point(&trk.streamlines[0].points()[1], [2.0, 0.0, 0.0]);
    assert_point(&trk.streamlines[1].points()[2], [1.0, 5.0, 0.0]);
}

/// With an unstored count, a record cut short is still an error, whether the
/// cut falls inside the point data or inside the next point count.
#[test]
fn an_unstored_count_rejects_a_partial_record() {
    let bytes = write_trk_bytes(
        &default_header(),
        &[
            vec![[0.5, 0.5, 0.5], [2.5, 0.5, 0.5]],
            vec![[0.5, 0.5, 0.5], [2.5, 0.5, 0.5]],
        ],
    );
    let second_record = 1000 + 4 + 6 * 4;

    let cut_points = &bytes[..bytes.len() - 4];
    let err = TrkTractogram::read(&mut &cut_points[..]).unwrap_err();
    assert!(
        matches!(err, TrkError::UnexpectedEof { offset } if offset == second_record + 4),
        "got {err:?}"
    );

    let cut_count = &bytes[..second_record + 2];
    let err = TrkTractogram::read(&mut &cut_count[..]).unwrap_err();
    assert!(
        matches!(err, TrkError::UnexpectedEof { offset } if offset == second_record),
        "got {err:?}"
    );
}

/// Per-streamline arrays that disagree with the streamlines or header counts
/// are reported by value, with nothing written.
#[test]
fn the_writer_rejects_mismatched_scalars_and_properties() {
    let header = TrkHeader {
        n_scalars: 1,
        ..default_header()
    };
    let two_points: &[[f64; 3]] = &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let mut trk = tractogram(&header, &[two_points, two_points]);

    // One scalar entry for two streamlines (this used to panic).
    trk.scalars = vec![vec![1.0, 2.0].into_boxed_slice()];
    let mut out = Vec::new();
    let err = trk.write(&mut out).unwrap_err();
    assert!(
        matches!(
            err,
            TrkError::PerStreamlineCountMismatch {
                field: "scalars",
                expected: 2,
                actual: 1
            }
        ),
        "got {err:?}"
    );
    assert!(out.is_empty());

    // Second streamline's scalars are one value short of 2 points × 1 scalar.
    trk.scalars = vec![
        vec![1.0, 2.0].into_boxed_slice(),
        vec![3.0].into_boxed_slice(),
    ];
    let err = trk.write(&mut out).unwrap_err();
    assert!(
        matches!(
            err,
            TrkError::PerStreamlineLengthMismatch {
                field: "scalars",
                index: 1,
                expected: 2,
                actual: 1
            }
        ),
        "got {err:?}"
    );
    assert!(out.is_empty());

    // Properties present while the header declares none would be dropped.
    trk.scalars = vec![
        vec![1.0, 2.0].into_boxed_slice(),
        vec![3.0, 4.0].into_boxed_slice(),
    ];
    trk.properties = vec![vec![9.0].into_boxed_slice(); 2];
    let err = trk.write(&mut out).unwrap_err();
    assert!(
        matches!(
            err,
            TrkError::PerStreamlineCountMismatch {
                field: "properties",
                expected: 0,
                actual: 2
            }
        ),
        "got {err:?}"
    );
    assert!(out.is_empty());

    // Consistent arrays write and read back exactly.
    trk.header.n_properties = 1;
    trk.write(&mut out).unwrap();
    let reread = TrkTractogram::read(&mut out.as_slice()).unwrap();
    assert_eq!(&*reread.scalars[1], &[3.0, 4.0]);
    assert_eq!(&*reread.properties[0], &[9.0]);
}

// --- #1662: unrecorded vox_to_ras -------------------------------------------

/// A version-1 header has no `vox_to_ras` (`[3][3] == 0`): the identity is
/// used, and the returned header carries it.
#[test]
fn a_version_1_file_without_vox_to_ras_reads_with_the_identity() {
    let header = TrkHeader {
        version: 1,
        vox_to_ras: [[0.0; 4]; 4],
        n_count: 1,
        ..default_header()
    };
    let bytes = write_trk_bytes(&header, &[vec![[0.5, 0.5, 0.5], [2.5, 0.5, 0.5]]]);

    let trk = TrkTractogram::read(&mut bytes.as_slice()).unwrap();
    assert_point(&trk.streamlines[0].points()[0], [0.0, 0.0, 0.0]);
    assert_point(&trk.streamlines[0].points()[1], [2.0, 0.0, 0.0]);
    assert_eq!(trk.header.vox_to_ras, IDENTITY_AFFINE);
    assert_eq!(trk.header.version, 1);
}

/// A version-1 file has no matrix even when its reserved bytes are non-zero:
/// the identity is used whatever those bytes hold, as nibabel does, so a
/// singular leftover matrix is not an error either.
#[test]
fn a_version_1_file_ignores_whatever_its_reserved_matrix_bytes_hold() {
    for leftover in [
        [
            [3.0, 0.0, 0.0, 100.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 7.0],
        ],
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    ] {
        let header = TrkHeader {
            version: 1,
            vox_to_ras: leftover,
            n_count: 1,
            ..default_header()
        };
        let bytes = write_trk_bytes(&header, &[vec![[0.5, 0.5, 0.5], [2.5, 0.5, 0.5]]]);

        let trk = TrkTractogram::read(&mut bytes.as_slice()).unwrap();
        assert_point(&trk.streamlines[0].points()[0], [0.0, 0.0, 0.0]);
        assert_point(&trk.streamlines[0].points()[1], [2.0, 0.0, 0.0]);
        assert_eq!(trk.header.vox_to_ras, IDENTITY_AFFINE);
    }
}

/// The writer reads an unrecorded matrix the same way, so the two agree.
#[test]
fn the_writer_applies_an_unrecorded_vox_to_ras_as_the_identity() {
    let header = TrkHeader {
        vox_to_ras: [[0.0; 4]; 4],
        ..default_header()
    };
    let trk = tractogram(&header, &[&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]);
    let mut out = Vec::new();
    trk.write(&mut out).unwrap();

    // Stored voxmm is index + 0.5 at 1 mm voxels.
    let x1 = f32::from_le_bytes(out[1000 + 4 + 12..1000 + 4 + 16].try_into().unwrap());
    assert!((x1 - 2.5).abs() < 1e-6, "stored voxmm x = {x1}");

    let reread = TrkTractogram::read(&mut out.as_slice()).unwrap();
    assert_point(&reread.streamlines[0].points()[1], [2.0, 0.0, 0.0]);
}

/// A recorded matrix that cannot be inverted is an error on both sides
/// instead of collapsing points (reader) or silently becoming the identity
/// (writer).
#[test]
fn a_recorded_singular_vox_to_ras_is_rejected_by_reader_and_writer() {
    let mut singular = [[0.0f32; 4]; 4];
    singular[3][3] = 1.0;
    let header = TrkHeader {
        vox_to_ras: singular,
        n_count: 1,
        ..default_header()
    };

    let bytes = write_trk_bytes(&header, &[vec![[0.5, 0.5, 0.5], [2.5, 0.5, 0.5]]]);
    let err = TrkTractogram::read(&mut bytes.as_slice()).unwrap_err();
    assert!(
        matches!(err, TrkError::InvalidVoxToRas { vox_to_ras } if vox_to_ras == singular),
        "got {err:?}"
    );

    let trk = tractogram(&header, &[&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]);
    let mut out = Vec::new();
    let err = trk.write(&mut out).unwrap_err();
    assert!(
        matches!(err, TrkError::InvalidVoxToRas { .. }),
        "got {err:?}"
    );
    assert!(out.is_empty());

    let mut non_finite = IDENTITY_AFFINE;
    non_finite[1][3] = f32::NAN;
    let bytes = write_trk_bytes(
        &TrkHeader {
            vox_to_ras: non_finite,
            n_count: 1,
            ..default_header()
        },
        &[vec![[0.5, 0.5, 0.5], [2.5, 0.5, 0.5]]],
    );
    let err = TrkTractogram::read(&mut bytes.as_slice()).unwrap_err();
    assert!(
        matches!(err, TrkError::InvalidVoxToRas { .. }),
        "got {err:?}"
    );
}

// --- #1663: byte order ------------------------------------------------------

/// Byte offset and width of every multi-byte numeric field in the header.
///
/// Written out from the TrackVis layout, independently of the decoder, so a
/// wrong offset in the decoder cannot be mirrored here.
fn header_numeric_fields() -> Vec<(usize, usize)> {
    let mut fields = vec![(6, 2), (8, 2), (10, 2)]; // dim
    fields.extend((12..36).step_by(4).map(|o| (o, 4))); // voxel_size, origin
    fields.push((36, 2)); // n_scalars
    fields.push((238, 2)); // n_properties
    fields.extend((440..504).step_by(4).map(|o| (o, 4))); // vox_to_ras
    fields.extend((956..980).step_by(4).map(|o| (o, 4))); // image_orientation_patient
    fields.extend([(988, 4), (992, 4), (996, 4)]); // n_count, version, hdr_size
    fields
}

/// One record word: a point count or an `f32` value, both four bytes.
enum Word {
    Count(i32),
    Value(f32),
}

impl Word {
    fn le(&self) -> [u8; 4] {
        match self {
            Word::Count(n) => n.to_le_bytes(),
            Word::Value(v) => v.to_le_bytes(),
        }
    }
}

/// A big-endian file — header and records byte-swapped field by field — reads
/// to the same values as its little-endian twin.
#[test]
fn a_big_endian_file_with_scalars_and_properties_is_byte_swapped() {
    let header = TrkHeader {
        dim: [20, 30, 40],
        voxel_size: [2.0, 2.0, 2.0],
        n_scalars: 2,
        n_properties: 1,
        vox_to_ras: [
            [2.0, 0.0, 0.0, -10.0],
            [0.0, 2.0, 0.0, -20.0],
            [0.0, 0.0, 2.0, -30.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        image_orientation_patient: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        n_count: 2,
        ..default_header()
    };
    use Word::{Count, Value};
    #[rustfmt::skip]
    let records = [
        Count(2),
        Value(1.0), Value(1.0), Value(1.0), Value(0.25), Value(-1.0),
        Value(5.0), Value(1.0), Value(1.0), Value(1.25), Value(-2.0),
        Value(7.5),
        Count(2),
        Value(3.0), Value(3.0), Value(3.0), Value(2.25), Value(-3.0),
        Value(3.0), Value(5.0), Value(3.0), Value(3.25), Value(-4.0),
        Value(8.5),
    ];

    let mut little = encode_header(&header);
    let mut big = little.clone();
    for (offset, width) in header_numeric_fields() {
        big[offset..offset + width].reverse();
    }
    for word in &records {
        let le = word.le();
        little.extend_from_slice(&le);
        big.extend(le.iter().rev());
    }
    assert_eq!(&big[996..1000], &1000i32.to_be_bytes());

    let from_big = TrkTractogram::read(&mut big.as_slice()).unwrap();
    let from_little = TrkTractogram::read(&mut little.as_slice()).unwrap();

    assert_eq!(from_big.header, from_little.header);
    assert_eq!(from_big.header.hdr_size, 1000);
    assert_eq!(from_big.header.dim, [20, 30, 40]);
    assert_eq!(from_big.header.n_count, 2);
    assert_eq!(from_big.header.version, 2);
    assert_eq!(from_big.header.vox_to_ras, header.vox_to_ras);

    assert_eq!(from_big.streamlines.len(), 2);
    // 2 mm voxels: index = voxmm / 2 - 0.5, then the affine.
    assert_point(&from_big.streamlines[0].points()[0], [-10.0, -20.0, -30.0]);
    assert_point(&from_big.streamlines[0].points()[1], [-6.0, -20.0, -30.0]);
    assert_point(&from_big.streamlines[1].points()[0], [-8.0, -18.0, -28.0]);
    assert_point(&from_big.streamlines[1].points()[1], [-8.0, -16.0, -28.0]);
    for (b, l) in from_big.streamlines.iter().zip(&from_little.streamlines) {
        assert_eq!(b.points(), l.points());
    }

    assert_eq!(&*from_big.scalars[0], &[0.25, -1.0, 1.25, -2.0]);
    assert_eq!(&*from_big.scalars[1], &[2.25, -3.0, 3.25, -4.0]);
    assert_eq!(&*from_big.properties[0], &[7.5]);
    assert_eq!(&*from_big.properties[1], &[8.5]);
    assert_eq!(from_big.scalars, from_little.scalars);
    assert_eq!(from_big.properties, from_little.properties);

    // The writer stores little-endian; the re-written file is the twin.
    let mut out = Vec::new();
    from_big.write(&mut out).unwrap();
    assert_eq!(&out[996..1000], &1000i32.to_le_bytes());
    let reread = TrkTractogram::read(&mut out.as_slice()).unwrap();
    assert_eq!(reread.properties, from_big.properties);
    assert_eq!(reread.scalars, from_big.scalars);
}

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
fn assert_point(actual: &leto::geometry::Point3<f64>, expected: [f64; 3]) {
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
            .map(|&[x, y, z]| leto::geometry::Point3::new(x, y, z))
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


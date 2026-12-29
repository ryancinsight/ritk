#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
//! TrackVis voxmm point coordinates against nibabel (issue #1182), and the
//! voxel sizes the voxmm scaling cannot divide by.

use super::tests::{default_header, write_trk_bytes};
use super::*;

/// The 2 mm MNI-like geometry nibabel 5.5 wrote for issue #1182: its voxel
/// centres `(10,20,30)`, `(11,20,30)`, `(12,21,30)` are stored as voxmm
/// `(index + 0.5) * 2`.
fn nibabel_2mm_header() -> TrkHeader {
    TrkHeader {
        dim: [91, 109, 91],
        voxel_size: [2.0, 2.0, 2.0],
        vox_to_ras: [
            [2.0, 0.0, 0.0, -90.0],
            [0.0, 2.0, 0.0, -126.0],
            [0.0, 0.0, 2.0, -72.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        n_count: 1,
        ..default_header()
    }
}

const NIBABEL_VOXMM: [[f32; 3]; 3] = [[21.0, 41.0, 61.0], [23.0, 41.0, 61.0], [25.0, 43.0, 61.0]];
const NIBABEL_RAS: [[f64; 3]; 3] = [
    [-70.0, -86.0, -12.0],
    [-68.0, -86.0, -12.0],
    [-66.0, -84.0, -12.0],
];

#[test]
fn reads_nibabel_voxmm_points_at_their_ras_position() {
    let bytes = write_trk_bytes(&nibabel_2mm_header(), &[NIBABEL_VOXMM.to_vec()]);
    let tractogram = TrkTractogram::read(&mut bytes.as_slice()).expect("valid .trk");
    let points = tractogram.streamlines[0].points();
    for (point, expected) in points.iter().zip(NIBABEL_RAS) {
        assert!(
            (point.x - expected[0]).abs() < 1e-4,
            "{point:?} vs {expected:?}"
        );
        assert!(
            (point.y - expected[1]).abs() < 1e-4,
            "{point:?} vs {expected:?}"
        );
        assert!(
            (point.z - expected[2]).abs() < 1e-4,
            "{point:?} vs {expected:?}"
        );
    }
}

#[test]
fn writes_ras_points_as_nibabel_voxmm() {
    let points = NIBABEL_RAS
        .iter()
        .map(|p| gaia::domain::core::scalar::Point3r::new(p[0], p[1], p[2]))
        .collect();
    let tractogram = TrkTractogram {
        header: nibabel_2mm_header(),
        streamlines: vec![gaia::Polyline::new(points).expect("valid polyline")],
        scalars: Vec::new(),
        properties: Vec::new(),
    };
    let mut out = Vec::new();
    tractogram.write(&mut out).expect("write");
    let expected = write_trk_bytes(&nibabel_2mm_header(), &[NIBABEL_VOXMM.to_vec()]);
    assert_eq!(
        out, expected,
        "written bytes must match nibabel's voxmm layout"
    );
}

#[test]
fn rejects_zero_voxel_size() {
    let mut header = default_header();
    header.n_count = 1;
    header.voxel_size = [1.0, 0.0, 1.0];
    let bytes = write_trk_bytes(&header, &[vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]);
    let err = TrkTractogram::read(&mut bytes.as_slice()).unwrap_err();
    assert!(matches!(err, TrkError::InvalidVoxelSize { .. }), "{err:?}");
}

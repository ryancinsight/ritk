//! SPM originator encoding and decoding for header-only geometry.

use crate::frame::FILE_AXIS_SIGN;
use ritk_spatial::Point;

/// World origin of voxel 0 from the SPM `originator` field.
///
/// SPM, FSL/MRIcron and nibabel's `Spm99AnalyzeHeader` store `originator` as
/// the **1-based** voxel coordinate of world `(0, 0, 0)`. nibabel's
/// `get_origin_affine` puts voxel 0 at RAS `-(originator - 1) * zooms` with
/// zooms `(-sx, sy, sz)`, which is LPS
/// `(-(o1 - 1)·sx, +(o2 - 1)·sy, -(o3 - 1)·sz)` (#1675). An all-zero field
/// means "unset" and yields a zero origin. No component is `-0.0`.
pub(super) fn origin_from_originator(originator: [i16; 3], spacing: [f64; 3]) -> Point<3> {
    if originator == [0; 3] {
        return Point::new([0.0; 3]);
    }
    // `(1 - o) · step`, plus `+0.0` so a zero component is `+0.0` on every
    // axis, as the sidecar path gives it.
    Point::new(std::array::from_fn(|axis| {
        (1.0 - f64::from(originator[axis])) * spacing[axis] * FILE_AXIS_SIGN[axis] + 0.0
    }))
}

/// The SPM `originator` nearest a world-space `origin`: per file axis the
/// 1-based voxel coordinate of world zero, `round(-origin / step) + 1`, where
/// `step` is the axis's signed LPS step (`-sy` for file Y).
///
/// The field holds whole voxels, so an origin between voxels or beyond the
/// `i16` range is rounded or saturated here; the SPM `.mat` sidecar carries
/// the exact affine. All zeros reads as "unset", so when every axis rounds to
/// zero the axis whose world zero lies furthest from voxel 0 moves one voxel
/// toward it, the smallest change a header-only reader can see.
pub(super) fn originator(origin: [f64; 3], spacing: [f64; 3]) -> [i16; 3] {
    let continuous: [f64; 3] =
        std::array::from_fn(|axis| -origin[axis] / (spacing[axis] * FILE_AXIS_SIGN[axis]));
    let mut voxel = continuous
        .map(|value| (value.round() + 1.0).clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
    if voxel == [0; 3] {
        let axis = (0..3)
            .max_by(|&a, &b| {
                (continuous[a] + 1.0)
                    .abs()
                    .total_cmp(&(continuous[b] + 1.0).abs())
            })
            .expect("invariant: three axes");
        voxel[axis] = if continuous[axis] + 1.0 < 0.0 { -1 } else { 1 };
    }
    voxel
}

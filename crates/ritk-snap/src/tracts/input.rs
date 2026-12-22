//! Decode scanner RAS millimetres once, discarding ancillary scalar arrays.
use crate::geometry::affine::AffineTransform;
use anyhow::{bail, ensure, Context, Result};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

const MAX_BYTES: u64 = 128 * 1024 * 1024;

pub(super) fn read(path: &Path) -> Result<(Vec<gaia::Polyline<f64>>, Correction)> {
    let source = File::open(path).context("Opening tractogram")?;
    let metadata = source.metadata()?;
    ensure!(
        metadata.is_file() && metadata.len() <= MAX_BYTES,
        "Expected a tractogram file of at most 128 MiB"
    );
    let source = source.take(metadata.len());
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    if ext.eq_ignore_ascii_case("trk") {
        let mut reader = BufReader::new(source);
        let trk = ritk_trk::TrkTractogram::read(&mut reader)?;
        ensure!(
            reader.read(&mut [0])? == 0,
            "TRK has uncounted streamline data"
        );
        Ok((trk.streamlines, Correction::new(&trk.header)?))
    } else if ext.eq_ignore_ascii_case("tck") {
        let tck = ritk_tck::TckTractogram::read(source)?;
        if let Some(count) = tck.header.count {
            ensure!(
                count == tck.streamlines.len() as i64,
                "TCK streamline count mismatch"
            );
        }
        Ok((tck.streamlines, Correction(None)))
    } else {
        bail!("Choose a TrackVis .trk or MRtrix .tck file")
    }
}

/// TrackVis voxel order may reverse an axis relative to vox_to_ras.
/// Apply the reversal around (dim - 1)/2 in voxel-centre coordinates.
/// Reject permutations and ambiguous oblique order rather than guessing.
pub(super) struct Correction(Option<(AffineTransform, [Option<f64>; 3])>);

impl Correction {
    fn new(header: &ritk_trk::TrkHeader) -> Result<Self> {
        let m = header.vox_to_ras;
        ensure!(
            m[3] == [0., 0., 0., 1.],
            "Missing or invalid TrackVis affine"
        );
        let affine = AffineTransform::from_parts(
            std::array::from_fn(|i| m[i][3].into()),
            std::array::from_fn(|i| m[i / 3][i % 3].into()),
            [1.; 3],
        )?;
        let mut flips = [None; 3];
        let mut seen = [false; 3];
        for (i, flip) in flips.iter_mut().enumerate() {
            let dir = affine.axis_direction(i).context("Invalid TRK direction")?;
            let axis = dir
                .iter()
                .position(|v| v.abs() > std::f64::consts::FRAC_1_SQRT_2)
                .context("Ambiguous TrackVis voxel order")?;
            let order = header.voxel_order[i].to_ascii_uppercase();
            ensure!(
                !seen[axis] && [b"RAS"[axis], b"LPI"[axis]].contains(&order),
                "Unsupported TrackVis voxel order"
            );
            seen[axis] = true;
            if (order == b"RAS"[axis]) != (dir[axis] > 0.) {
                ensure!(header.dim[i] > 0, "Missing TrackVis flip dimensions");
                *flip = Some(f64::from(header.dim[i] - 1));
            }
        }
        Ok(Self(
            flips.iter().any(Option::is_some).then_some((affine, flips)),
        ))
    }

    pub(super) fn apply(&self, ras: [f64; 3]) -> [f64; 3] {
        let Some((affine, flips)) = &self.0 else {
            return ras;
        };
        let mut voxel = affine.patient_to_voxel(ras);
        for (x, end) in voxel.iter_mut().zip(flips) {
            if let Some(end) = end {
                *x = end - *x;
            }
        }
        affine.voxel_to_patient(voxel)
    }
}

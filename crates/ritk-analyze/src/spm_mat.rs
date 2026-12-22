//! SPM `.mat` sidecar: the exact voxel-to-world affine of an Analyze pair.
//!
//! The Analyze header holds geometry only as whole-voxel `originator`
//! indices, `pixdim` spacings and no direction. SPM99/SPM2 and nibabel's
//! `Spm99AnalyzeImage`/`Spm2AnalyzeImage` therefore keep the full 4 × 4
//! affine in `<name>.mat` beside `<name>.hdr`, and a reader that finds it uses
//! it instead of the header.
//!
//! # Variables
//!
//! nibabel's `to_file_map` writes two variables with
//! `scipy.io.savemat(..., format='4')`, a Level 4 MAT-file:
//!
//! * `mat`, the RAS affine shifted for MATLAB's 1-based voxel indices,
//!   `affine · from_111`, where `from_111` translates every voxel axis by −1;
//! * `M`, the same matrix before SPM's default left-right flip,
//!   `diag(-1, 1, 1, 1) · mat`.
//!
//! On read, nibabel's `from_file_map` takes `mat` when present ("this
//! overrides a 'M', and includes any flip"), otherwise `M` with the flip
//! applied, and converts back with `to_111`; SPM12 (`@nifti/nifti.m`) takes
//! `mat`'s first 4 × 4 page. An empty `.mat` leaves the header geometry in
//! force; a `.mat` with neither variable is an error. The sidecar affine
//! replaces the header's spacing and origin outright: nibabel does not
//! reconcile it with `pixdim`, and neither does this crate.
//!
//! # Exact origin
//!
//! `mat` and `M` hold the 1-based translation `t − Σ columns`. Rounding it
//! loses the low bits of an origin smaller than one voxel step, so
//! `[-0.4, …]` mm at 1.5 mm spacing reads back one binary64 step away. The
//! writers therefore add a third variable, `ritk_affine`: the 0-based RAS
//! affine nibabel reports as `img.affine`. SPM and nibabel ignore it. This
//! crate uses it only while converting it to 1-based gives the chosen `mat`
//! or `M` bit for bit, so a sidecar another tool rewrote is read from its
//! `mat` as SPM reads it.
//!
//! # Frame
//!
//! The sidecar's affines are RAS; RITK's world is LPS, so this module
//! converts with `diag(-1, -1, 1)` exactly as ritk-nifti converts a sform
//! (see `crate::frame`). A header-only pair reads in the same SPM default
//! frame, so a pair reads the same with or without its `.mat`, and the same
//! as that image saved as NIfTI by nibabel. The sidecar holds no `-0.0`: each
//! negation keeps a zero `+0.0`, as nibabel's `np.dot` does, so the bytes
//! match nibabel's for the same affine.

use anyhow::{bail, ensure, Context, Result};
use ritk_codecs::{read_mat, write_mat4, ByteOrder, MatArray};
use ritk_image::{file_axes_affine, metadata_from_file_axes_affine, FileAxesAffine, ImageMetadata};
use ritk_spatial::{Point, Spacing, Vector};
use std::io::{ErrorKind, Read};
use std::path::Path;

use crate::frame::{analyze_direction, negate, swap_lps_ras, FILE_AXIS_SIGN};

/// The largest sidecar read. A 4 × 4 × N `mat` for N volumes takes
/// 128·N bytes, so this admits millions of volumes and rejects a stray file.
const SIDECAR_READ_LIMIT: u64 = 64 << 20;

/// What an Analyze pair stores for one grid on the file axes.
pub(crate) struct PairGeometry {
    /// Header `pixdim` source, per tensor axis: each voxel column's length.
    pub(crate) spacing: Spacing<3>,
    /// The origin a header-only reader should reconstruct: voxel 0's world
    /// point when the grid is not rotated, otherwise the point that puts world
    /// zero at the voxel the rotated grid puts it at.
    pub(crate) header_origin: Point<3>,
    /// The sidecar's exact `0`-based affine in RITK's LPS world.
    pub(crate) affine: FileAxesAffine,
}

impl PairGeometry {
    /// Derives the header approximation and the exact affine of `metadata`.
    ///
    /// # Errors
    ///
    /// Returns an error when the geometry has a non-finite value, a voxel
    /// column of zero length, or a singular direction.
    pub(crate) fn new(metadata: &ImageMetadata<3>) -> Result<Self> {
        for (axis, value) in ["x", "y", "z"]
            .into_iter()
            .zip(metadata.origin().to_array())
        {
            ensure!(
                value.is_finite(),
                "Analyze: origin[{axis}] must be finite, found {value}"
            );
        }
        let affine = file_axes_affine(metadata);
        let exact = metadata_from_file_axes_affine(&affine)
            .context("Analyze: the image geometry has no voxel-to-world affine")?;
        if *metadata.direction() == analyze_direction() {
            return Ok(Self {
                spacing: *metadata.spacing(),
                header_origin: *metadata.origin(),
                affine,
            });
        }
        let inverse = exact
            .direction()
            .try_inverse()
            .context("Analyze: the image direction is singular")?;
        let to_zero = inverse * Vector::new(exact.origin().to_array().map(|value| -value));
        let spacing = *exact.spacing();
        // The continuous index of world zero, per file axis `[x, y, z]`, and
        // the header-frame origin that puts world zero at the same index.
        let index = [2, 1, 0].map(|axis| to_zero[axis] / spacing[axis]);
        let header_origin = Point::new([0, 1, 2].map(|file_axis| {
            -index[file_axis] * spacing[2 - file_axis] * FILE_AXIS_SIGN[file_axis]
        }));
        Ok(Self {
            spacing,
            header_origin,
            affine,
        })
    }
}

/// Name of the exact 0-based RAS affine this crate adds beside `M` and `mat`.
const EXACT_AFFINE: &str = "ritk_affine";

/// Encodes the sidecar for a `0`-based affine in RITK's LPS world: `M` and
/// `mat` as nibabel writes them, then `ritk_affine`, little-endian Level 4.
pub(crate) fn encode(affine: &FileAxesAffine) -> Vec<u8> {
    let ras = swap_lps_ras(affine);
    let variable = |name: &str, rows: &FileAxesAffine| {
        MatArray::matrix(name, 4, 4, column_major(rows))
            .expect("invariant: a named 4 x 4 matrix has 16 values")
    };
    write_mat4(
        &[
            variable("M", &one_based(&flip_x(&ras))),
            variable("mat", &one_based(&ras)),
            variable(EXACT_AFFINE, &ras),
        ],
        ByteOrder::LeastSignificantByteFirst,
    )
    .expect("invariant: 4 x 4 matrices fit the Level 4 header")
}

/// Decodes a sidecar's affine in RITK's LPS world, `None` when it is empty.
///
/// # Errors
///
/// Returns an error when the file is not a readable MAT-file, holds neither
/// `mat` nor `M`, or the chosen variable is not a 4 × 4 affine.
pub(crate) fn decode(bytes: &[u8]) -> Result<Option<FileAxesAffine>> {
    if bytes.is_empty() {
        return Ok(None);
    }
    let arrays = read_mat(bytes)?;
    // scipy's loadmat returns a dict, so a repeated name keeps its last
    // value; nibabel and SPM read that one.
    let find = |name: &str| arrays.iter().rev().find(|array| array.name() == name);
    let mat = if let Some(mat) = find("mat") {
        affine_rows(mat)?
    } else if let Some(m) = find("M") {
        flip_x(&affine_rows(m)?)
    } else {
        bail!("the SPM .mat sidecar holds neither a real `mat` nor a real `M` variable");
    };
    // `ritk_affine` counts only while it is the exact form of `mat`; a
    // malformed one, or one another tool left beside a new `mat`, is ignored.
    let exact = find(EXACT_AFFINE)
        .and_then(|array| affine_rows(array).ok())
        .filter(|exact| one_based(exact) == mat);
    let ras = exact.unwrap_or_else(|| zero_based(&mat));
    Ok(Some(swap_lps_ras(&ras)))
}

/// Reads the sidecar at `path` into RITK geometry, `None` when the file does
/// not exist or is empty.
///
/// # Errors
///
/// Returns an error when the file cannot be read, exceeds the read limit, or
/// does not decode to a usable affine.
pub(crate) fn read(path: &Path) -> Result<Option<ImageMetadata<3>>> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).context("Cannot open the SPM .mat sidecar"),
    };
    let mut bytes = Vec::new();
    file.take(SIDECAR_READ_LIMIT + 1)
        .read_to_end(&mut bytes)
        .context("Cannot read the SPM .mat sidecar")?;
    ensure!(
        bytes.len() as u64 <= SIDECAR_READ_LIMIT,
        "the SPM .mat sidecar exceeds {SIDECAR_READ_LIMIT} bytes"
    );
    let Some(affine) = decode(&bytes).context("Invalid SPM .mat sidecar")? else {
        return Ok(None);
    };
    metadata_from_file_axes_affine(&affine)
        .map(Some)
        .context("The SPM .mat sidecar affine has no image geometry")
}

/// The first 4 × 4 page of `array`, as rows without the constant last row.
fn affine_rows(array: &MatArray) -> Result<FileAxesAffine> {
    let name = array.name();
    ensure!(
        matches!(array.dims(), [4, 4, ..]) && !array.values().is_empty(),
        "SPM .mat variable `{name}` is {:?}, not 4 x 4",
        array.dims()
    );
    let entry = |row: usize, col: usize| {
        array
            .get(row, col)
            .expect("invariant: a 4 x 4 page holds every entry")
    };
    let last_row = [0, 1, 2, 3].map(|col| entry(3, col));
    ensure!(
        last_row == [0.0, 0.0, 0.0, 1.0],
        "SPM .mat variable `{name}` is not affine: its last row is {last_row:?}"
    );
    Ok(std::array::from_fn(|row| {
        [0, 1, 2, 3].map(|col| entry(row, col))
    }))
}

/// The world shift of one step along every voxel axis, summed in one fixed
/// order for [`one_based`] and [`zero_based`].
fn voxel_diagonal(row: &[f64; 4]) -> f64 {
    (row[0] + row[1]) + row[2]
}

/// `affine · from_111`: voxel `(1, 1, 1)` maps where voxel 0 did.
fn one_based(affine: &FileAxesAffine) -> FileAxesAffine {
    affine.map(|row| [row[0], row[1], row[2], row[3] - voxel_diagonal(&row)])
}

/// `affine · to_111`, the inverse of [`one_based`].
fn zero_based(affine: &FileAxesAffine) -> FileAxesAffine {
    affine.map(|row| [row[0], row[1], row[2], row[3] + voxel_diagonal(&row)])
}

/// `diag(-1, 1, 1) · affine`: between nibabel's `M` and `mat`, keeping
/// `+0.0` as nibabel's `np.dot` does.
fn flip_x(affine: &FileAxesAffine) -> FileAxesAffine {
    let mut flipped = *affine;
    flipped[0] = affine[0].map(negate);
    flipped
}

/// A 4 × 4 affine in MATLAB's column-major order, constant row included.
fn column_major(rows: &FileAxesAffine) -> Vec<f64> {
    (0..4)
        .flat_map(|col| {
            [
                rows[0][col],
                rows[1][col],
                rows[2][col],
                if col == 3 { 1.0 } else { 0.0 },
            ]
        })
        .collect()
}

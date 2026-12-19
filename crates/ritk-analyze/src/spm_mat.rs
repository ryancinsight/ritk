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
//! Without a sidecar, this crate reads voxel 0 at `-(originator - 1) ·
//! pixdim` with each file axis advancing its world axis. That is nibabel's
//! header affine (`Spm99AnalyzeHeader.get_origin_affine`) with its default
//! x-flip undone, which is SPM's unflipped `M` frame. The sidecar is read and
//! written in the same frame so that a pair reads the same with or without its
//! `.mat`: RITK's Analyze world is `diag(-1, 1, 1) · RAS`, `M` maps 1-based
//! voxels into it directly, and `mat` is `M` with its first row negated.

use anyhow::{bail, ensure, Context, Result};
use ritk_codecs::{read_mat, MatArray};
use ritk_image::{metadata_from_file_axes_affine, FileAxesAffine, ImageMetadata};
use std::io::{ErrorKind, Read};
use std::path::Path;

/// The largest sidecar read. A 4 × 4 × N `mat` for N volumes takes
/// 128·N bytes, so this admits millions of volumes and rejects a stray file.
const SIDECAR_READ_LIMIT: u64 = 64 << 20;

/// Name of the exact 0-based RAS affine this crate adds beside `M` and `mat`.
const EXACT_AFFINE: &str = "ritk_affine";

/// Decodes a sidecar's affine, `None` when it is empty.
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
    let find = |name: &str| arrays.iter().find(|array| array.name() == name);
    let m = if let Some(mat) = find("mat") {
        flip_x(&affine_rows(mat)?)
    } else if let Some(m) = find("M") {
        affine_rows(m)?
    } else {
        bail!("the SPM .mat sidecar holds neither a real `mat` nor a real `M` variable");
    };
    let exact = find(EXACT_AFFINE)
        .and_then(|array| affine_rows(array).ok())
        .map(|rows| flip_x(&rows))
        .filter(|exact| one_based(exact) == m);
    Ok(Some(exact.unwrap_or_else(|| zero_based(&m))))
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

/// `diag(-1, 1, 1) · affine`: between RITK's Analyze frame and RAS, and
/// between `M` and `mat`.
fn flip_x(affine: &FileAxesAffine) -> FileAxesAffine {
    let mut flipped = *affine;
    flipped[0] = affine[0].map(|value| -value);
    flipped
}

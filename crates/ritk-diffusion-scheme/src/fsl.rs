//! FSL `.bval` and `.bvec` companion metadata.

use ritk_spatial::{Direction, Vector};

use crate::{
    DiffusionWeighting, GradientDirection, GradientFrame, GradientScheme, GradientSchemeError,
};

/// Maximum unit-norm error introduced by five-decimal FSL sidecars.
///
/// Each of three components may be rounded by at most `0.5e-5`, so the
/// Euclidean perturbation is bounded by `sqrt(3) * 0.5e-5 < 1e-5`.
///
/// Five decimals rather than six because that is what the sidecars in the wild
/// carry: the Stanford HARDI scheme's worst direction has a norm error of
/// `7.7e-6`, which is inside this bound and an order of magnitude outside the
/// `sqrt(3) * 0.5e-6 < 1e-6` a six-decimal file would give. A six-decimal
/// sidecar is therefore admitted too, with a wide margin.
///
/// Public because it is part of [`read_fsl_scheme`]'s contract: it is the line
/// between a direction the reader silently renormalises and one it rejects as
/// materially non-unit, which a caller writing or validating a sidecar needs to
/// know rather than discover.
pub const FSL_UNIT_ROUNDING_TOLERANCE: f64 = 1.0e-5;

/// How the x axis of a `.bvec` file relates to the first voxel axis of its image.
///
/// FSL states b-vectors along the axes of a *radiological* image. Where the affine
/// of a NIfTI image has a positive determinant, FSL's x axis runs opposite to the
/// first voxel axis. Leaving that out mirrors every fibre direction along x, while
/// anisotropy and diffusivities stay right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FslAxes {
    /// Components are along the voxel axes: an image whose affine has a negative
    /// determinant, or a file that does not follow FSL's convention.
    Voxel,
    /// The x component is along the reversed first voxel axis.
    ReversedX,
}

impl FslAxes {
    /// FSL's convention for an image with this direction.
    ///
    /// The columns of a RITK direction belong to the depth, row and column axes,
    /// the reverse of NIfTI's order, so its determinant has the opposite sign of
    /// the affine's. The change between RAS and LPS keeps the sign.
    #[must_use]
    pub fn of_image(direction: &Direction<3>) -> Self {
        if direction.determinant() < 0.0 {
            Self::ReversedX
        } else {
            Self::Voxel
        }
    }

    /// Convert between file and voxel components. The same change goes both ways.
    fn convert(self, vector: Vector<3>) -> Vector<3> {
        match self {
            Self::Voxel => vector,
            Self::ReversedX => {
                let [x, y, z] = vector.to_array();
                // Not `-0`, which a writer would print.
                Vector::new([0.0 - x, y, z])
            }
        }
    }
}

/// Parse whitespace-separated FSL b-values in s/mm².
///
/// # Errors
///
/// Returns a typed error for empty input, a non-numeric token, or a negative
/// or non-finite weighting.
pub fn parse_fsl_bval(contents: &str) -> Result<Vec<DiffusionWeighting>, GradientSchemeError> {
    let tokens = contents.split_whitespace().collect::<Vec<_>>();
    if tokens.is_empty() {
        return Err(GradientSchemeError::Empty);
    }
    tokens
        .into_iter()
        .enumerate()
        .map(|(index, token)| {
            let value = token
                .parse::<f64>()
                .map_err(|_| GradientSchemeError::InvalidToken {
                    field: "FSL b-value",
                    token: token.to_owned(),
                })?;
            DiffusionWeighting::at_index(value, index)
        })
        .collect()
}

/// Parse a three-row FSL b-vector table.
///
/// # Errors
///
/// Returns a typed error unless there are exactly three nonempty rows with
/// equal finite component counts.
pub fn parse_fsl_bvec(contents: &str) -> Result<Vec<Vector<3>>, GradientSchemeError> {
    let lines = contents
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect::<Vec<_>>();
    if lines.len() != 3 {
        return Err(GradientSchemeError::InvalidBVectorTable(format!(
            "expected three rows, got {}",
            lines.len()
        )));
    }
    let rows = lines
        .iter()
        .map(|line| {
            line.split_whitespace()
                .map(|token| {
                    let value =
                        token
                            .parse::<f64>()
                            .map_err(|_| GradientSchemeError::InvalidToken {
                                field: "FSL b-vector component",
                                token: token.to_owned(),
                            })?;
                    if !value.is_finite() {
                        return Err(GradientSchemeError::InvalidToken {
                            field: "FSL b-vector component",
                            token: token.to_owned(),
                        });
                    }
                    Ok(value)
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let count = rows[0].len();
    if count == 0 || rows[1].len() != count || rows[2].len() != count {
        return Err(GradientSchemeError::InvalidBVectorTable(format!(
            "row lengths are {}, {}, and {}",
            rows[0].len(),
            rows[1].len(),
            rows[2].len()
        )));
    }
    Ok((0..count)
        .map(|index| Vector::new([rows[0][index], rows[1][index], rows[2][index]]))
        .collect())
}

/// Parse paired FSL b-value and b-vector contents.
///
/// The returned directions use [`GradientFrame::ImageAxis`], which means voxel axes.
/// `axes` says how the file relates to them: [`FslAxes::of_image`] for a file that
/// follows FSL's convention.
///
/// FSL sidecars commonly store five or six decimal places, which leaves a
/// written direction fractionally off unit length. A weighted direction whose norm
/// differs from one by at most [`FSL_UNIT_ROUNDING_TOLERANCE`] is normalised
/// before construction; this removes the textual rounding error without
/// accepting a materially non-unit vector, which stays an error.
///
/// # Errors
///
/// Returns the first parse, count, weighting, or direction validation error.
pub fn read_fsl_scheme(
    bval_contents: &str,
    bvec_contents: &str,
    axes: FslAxes,
) -> Result<GradientScheme, GradientSchemeError> {
    let weightings = parse_fsl_bval(bval_contents)?;
    let directions = parse_fsl_bvec(bvec_contents)?;
    from_fsl_parts(weightings, directions, axes)
}

/// Construct an image-axis scheme from typed FSL-style weightings and vectors.
///
/// Applies the same representable rounding correction as the text codec.
/// # Errors
/// Count mismatch or an invalid acquisition entry.
pub fn from_fsl_parts(
    weightings: Vec<DiffusionWeighting>,
    directions: Vec<Vector<3>>,
    axes: FslAxes,
) -> Result<GradientScheme, GradientSchemeError> {
    if weightings.len() != directions.len() {
        return Err(GradientSchemeError::LengthMismatch {
            weightings: weightings.len(),
            directions: directions.len(),
        });
    }
    let entries = weightings
        .into_iter()
        .zip(directions)
        .enumerate()
        .map(|(index, (weighting, direction))| {
            let direction = axes.convert(direction);
            let norm = direction.norm();
            let direction = if !weighting.is_unweighted()
                && norm > 0.0
                && (norm - 1.0).abs() <= FSL_UNIT_ROUNDING_TOLERANCE
            {
                direction / norm
            } else {
                direction
            };
            GradientDirection::at_index(weighting, direction, index)
        })
        .collect::<Result<Vec<_>, _>>()?;
    GradientScheme::new(entries, GradientFrame::ImageAxis)
}

/// Serialise a gradient scheme to FSL `.bval` / `.bvec` companion strings.
///
/// Returns `(bval, bvec)` where bval is a single line of space-separated
/// s/mm² values and bvec is a three-line table of direction components, stated as
/// `axes` says. The scheme must be in [`GradientFrame::ImageAxis`]; this does not
/// convert patient coordinates (#1196).
pub fn write_fsl_scheme(scheme: &GradientScheme, axes: FslAxes) -> (String, String) {
    let mut bval_parts = Vec::with_capacity(scheme.len());
    let mut bvec_x = Vec::with_capacity(scheme.len());
    let mut bvec_y = Vec::with_capacity(scheme.len());
    let mut bvec_z = Vec::with_capacity(scheme.len());

    for entry in scheme.directions() {
        let b = entry.weighting().seconds_per_square_millimeter();
        bval_parts.push(format!("{b}"));
        let [x, y, z] = axes.convert(entry.direction()).to_array();
        bvec_x.push(format!("{x}"));
        bvec_y.push(format!("{y}"));
        bvec_z.push(format!("{z}"));
    }

    let bval = bval_parts.join(" ");
    let bvec = format!(
        "{}\n{}\n{}",
        bvec_x.join(" "),
        bvec_y.join(" "),
        bvec_z.join(" ")
    );
    (bval, bvec)
}

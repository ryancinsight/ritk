//! ITK record layouts and physical-to-tensor axis conversion.
use super::{
    io::TransformDescription as Record,
    itk::{invalid, ItkBlock},
    tfm::{check_finite, check_len, parse_block, parse_transform_header, TfmError},
};
use eunomia::{convert::IntegerTarget, FloatElement};
use ritk_spatial::{CartesianGridGeometry, CoordinateMap, Direction, Point, Spacing};
use std::array::from_fn;

fn axes<const D: usize>(b: &ItkBlock, cubic: bool) -> Result<Direction<D>, TfmError> {
    let f = &b.fixed_parameters;
    let mut count = D;
    for &x in &f[..D] {
        if x.fract() != 0. || x < if cubic { 4. } else { 1. } {
            return Err(invalid("invalid lattice extent"));
        }
        count = count
            .checked_mul(usize::from_truncated(x))
            .ok_or_else(|| invalid("lattice overflow"))?;
    }
    check_len(&b.name, "Parameters", count, b.parameters.len())?;
    let dir = Direction::from_rows(from_fn(|i| from_fn(|j| f[3 * D + i * D + D - 1 - j])));
    let spacing =
        Spacing::try_new(from_fn(|i| f[3 * D - 1 - i])).map_err(|_| invalid("invalid spacing"))?;
    CartesianGridGeometry::new(
        &Point::new(from_fn(|i| f[D + i])),
        &spacing,
        &dir,
        &CoordinateMap::Cartesian,
    )
    .map_err(|_| invalid("invalid lattice orientation"))?;
    Ok(dir)
}

pub(super) fn validate(b: &ItkBlock, kind: &str, d: usize) -> Result<(), TfmError> {
    let f = &b.fixed_parameters;
    check_finite(&b.name, "Parameters", &b.parameters)?;
    check_finite(&b.name, "FixedParameters", f)?;
    let (n, m) = match kind {
        "CompositeTransform" | "IdentityTransform" => (0, 0),
        "TranslationTransform" => (d, 0),
        "AffineTransform" | "MatrixOffsetTransformBase" => {
            (d * (d + 1), if f.is_empty() { 0 } else { d })
        }
        "Euler2DTransform" | "Rigid2DTransform" if d == 2 => (3, 2),
        "Euler3DTransform" if d == 3 => {
            if f.len() == 4 && ![0., 1.].contains(&f[3]) {
                return Err(invalid("invalid Euler rotation order"));
            }
            (6, if f.len() == 3 { 3 } else { 4 })
        }
        "VersorRigid3DTransform" if d == 3 => {
            if b.parameters.iter().take(3).map(|x| x * x).sum::<f64>() > 1. + 1e-12 {
                return Err(invalid("invalid versor"));
            }
            (6, 3)
        }
        "ScaleTransform" => (d, d),
        "DisplacementFieldTransform" | "BSplineTransform" => {
            check_len(&b.name, "FixedParameters", d * (d + 3), f.len())?;
            let cubic = kind == "BSplineTransform";
            match d {
                2 => {
                    axes::<2>(b, cubic)?;
                }
                _ => {
                    axes::<3>(b, cubic)?;
                }
            }
            return Ok(());
        }
        _ => return Err(TfmError::UnsupportedTransform(b.name.clone())),
    };
    check_len(&b.name, "Parameters", n, b.parameters.len())?;
    check_len(&b.name, "FixedParameters", m, f.len())
}

fn rotation(kind: &str, p: &[f64], zyx: bool) -> Vec<f64> {
    if p.len() == 3 {
        let (s, c) = p[0].sin_cos();
        return vec![c, -s, s, c];
    }
    let (x, y, z) = (p[0], p[1], p[2]);
    if kind == "VersorRigid3DTransform" {
        let w = (1. - (x * x + y * y + z * z)).max(0.).sqrt();
        return vec![
            1. - 2. * (y * y + z * z),
            2. * (x * y - z * w),
            2. * (x * z + y * w),
            2. * (x * y + z * w),
            1. - 2. * (x * x + z * z),
            2. * (y * z - x * w),
            2. * (x * z - y * w),
            2. * (y * z + x * w),
            1. - 2. * (x * x + y * y),
        ];
    }
    let (sx, cx) = x.sin_cos();
    let (sy, cy) = y.sin_cos();
    let (sz, cz) = z.sin_cos();
    let rx = Direction::from_rows([[1., 0., 0.], [0., cx, -sx], [0., sx, cx]]);
    let ry = Direction::from_rows([[cy, 0., sy], [0., 1., 0.], [-sy, 0., cy]]);
    let rz = Direction::from_rows([[cz, -sz, 0.], [sz, cz, 0.], [0., 0., 1.]]);
    let r = if zyx { rz * ry * rx } else { rz * rx * ry };
    r.iter().copied().collect()
}

type Decoded<const D: usize> = (Record, Option<Direction<D>>);

pub(super) fn decode<const D: usize>(mut b: ItkBlock) -> Result<Decoded<D>, TfmError> {
    let (kind, _) = parse_transform_header(&b.name)?;
    match kind {
        "DisplacementFieldTransform" | "BSplineTransform" => {
            let cubic = kind == "BSplineTransform";
            let direction = axes::<D>(&b, cubic)?;
            let f = b.fixed_parameters;
            let dims = f[..D]
                .iter()
                .rev()
                .copied()
                .map(usize::from_truncated)
                .collect();
            let origin = f[D..2 * D].to_vec();
            let spacing = f[2 * D..3 * D].iter().rev().copied().collect();
            let n = b.parameters.len() / D;
            let components = (0..D)
                .rev()
                .map(|i| {
                    if cubic {
                        b.parameters[i * n..(i + 1) * n].to_vec()
                    } else {
                        b.parameters[i..].iter().step_by(D).copied().collect()
                    }
                })
                .collect();
            let record = if cubic {
                Record::BSpline {
                    grid_dims: dims,
                    grid_origin: origin,
                    grid_spacing: spacing,
                    components,
                }
            } else {
                Record::DisplacementField {
                    dims,
                    origin,
                    spacing,
                    components,
                }
            };
            return Ok((record, Some(direction)));
        }
        "ScaleTransform" => {
            let mut a = vec![0.; D * (D + 1)];
            for i in 0..D {
                a[i * D + i] = b.parameters[i];
            }
            b.parameters = a;
            b.name = format!("AffineTransform_double_{D}_{D}");
        }
        "Euler2DTransform" | "Euler3DTransform" | "Rigid2DTransform" | "VersorRigid3DTransform" => {
            let mut a = rotation(kind, &b.parameters, b.fixed_parameters.get(3) == Some(&1.));
            a.extend_from_slice(&b.parameters[b.parameters.len() - D..]);
            b.parameters = a;
            b.fixed_parameters.truncate(D);
            b.name = format!("AffineTransform_double_{D}_{D}");
        }
        _ => {}
    }
    Ok((parse_block(b)?.1, None))
}

pub(super) fn encode<const D: usize>(
    r: &Record,
    dir: Option<Direction<D>>,
) -> Result<ItkBlock, TfmError> {
    let grid = crate::transform::live::prepare::<D>(r, dir).map_err(invalid)?;
    let mut p = Vec::new();
    let mut f = Vec::new();
    let kind = match r {
        Record::Translation { offset } => {
            p.extend_from_slice(offset);
            "TranslationTransform"
        }
        Record::Rigid {
            rotation,
            translation,
        } => {
            p.extend_from_slice(rotation);
            p.extend_from_slice(translation);
            f.resize(D, 0.);
            "AffineTransform"
        }
        Record::Affine { matrix } => {
            for row in matrix.chunks_exact(D + 1).take(D) {
                p.extend_from_slice(&row[..D]);
            }
            p.extend(matrix.chunks_exact(D + 1).take(D).map(|row| row[D]));
            f.resize(D, 0.);
            "AffineTransform"
        }
        Record::DisplacementField {
            dims,
            origin,
            spacing,
            components,
        }
        | Record::BSpline {
            grid_dims: dims,
            grid_origin: origin,
            grid_spacing: spacing,
            components,
        } => {
            let grid = grid.ok_or_else(|| invalid("missing lattice"))?;
            f.extend(dims.iter().rev().copied().map(f64::from_count));
            f.extend_from_slice(origin);
            f.extend(spacing.iter().rev().copied());
            for i in 0..D {
                for j in (0..D).rev() {
                    f.push(grid.direction()[(i, j)]);
                }
            }
            p.reserve_exact(D * components[0].len());
            if matches!(r, Record::BSpline { .. }) {
                for plane in components.iter().rev() {
                    p.extend_from_slice(plane);
                }
                "BSplineTransform"
            } else {
                for i in 0..components[0].len() {
                    p.extend(components.iter().rev().map(|v| v[i]));
                }
                "DisplacementFieldTransform"
            }
        }
    };
    Ok(ItkBlock {
        name: format!("{kind}_double_{D}_{D}"),
        parameters: p,
        fixed_parameters: f,
    })
}

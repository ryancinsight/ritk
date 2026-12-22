//! Exact Grunert P3P quartic solver and real polynomial root-finding.

use super::Camera;
use leto::{Array2, FixedMatrix, Vector3};
use leto_ops::svd_decompose;

/// Proper rigid Kabsch alignment mapping `src[i] -> dst[i]`.
pub(super) fn kabsch_rigid(src: &[[f64; 3]], dst: &[[f64; 3]]) -> Option<Camera> {
    let n = src.len();
    if n < 3 || n != dst.len() {
        return None;
    }
    let inv_n = 1.0 / n as f64;
    let cs = src
        .iter()
        .fold(Vector3::zeros(), |acc, &p| acc + Vector3::from(p))
        * inv_n;
    let cd = dst
        .iter()
        .fold(Vector3::zeros(), |acc, &p| acc + Vector3::from(p))
        * inv_n;
    let mut cov = FixedMatrix::<f64, 3, 3>::zeros();
    for (&ps, &pd) in src.iter().zip(dst.iter()) {
        cov += FixedMatrix::outer_product(Vector3::from(ps) - cs, Vector3::from(pd) - cd);
    }
    let cov_arr = Array2::from_shape_vec([3, 3], cov.iter().copied().collect()).ok()?;
    let svd = svd_decompose(&cov_arr.view()).ok()?;
    let u: FixedMatrix<f64, 3, 3> = FixedMatrix::from_rows(std::array::from_fn(|r| {
        std::array::from_fn(|c| svd.left_singular_vectors[[r, c]])
    }));
    let v: FixedMatrix<f64, 3, 3> = FixedMatrix::from_rows(std::array::from_fn(|r| {
        std::array::from_fn(|c| svd.right_singular_vectors[[r, c]])
    }));
    let mut r = v * u.transpose();
    if r.determinant() < 0.0 {
        let mut diag = FixedMatrix::<f64, 3, 3>::identity();
        diag[(2, 2)] = -1.0;
        r = v * diag * u.transpose();
    }
    let t = cd - r * cs;
    if !r.iter().all(|x| x.is_finite()) || !t.as_array().iter().all(|x| x.is_finite()) {
        return None;
    }
    Some(Camera { r, t })
}

/// Solve real roots of `a x^3 + b x^2 + c x + d = 0`.
pub(super) fn solve_cubic_real(a: f64, b: f64, c: f64, d: f64) -> Vec<f64> {
    if a.abs() < 1e-14 {
        if b.abs() < 1e-14 {
            if c.abs() < 1e-14 {
                return Vec::new();
            }
            return vec![-d / c];
        }
        let disc = c * c - 4.0 * b * d;
        if disc < 0.0 {
            return Vec::new();
        }
        let sd = disc.sqrt();
        return vec![(-c - sd) / (2.0 * b), (-c + sd) / (2.0 * b)];
    }

    let inv_a = 1.0 / a;
    let p_c = b * inv_a;
    let q_c = c * inv_a;
    let r_c = d * inv_a;

    let p = q_c - p_c * p_c / 3.0;
    let q = (2.0 * p_c * p_c * p_c - 9.0 * p_c * q_c + 27.0 * r_c) / 27.0;
    let shift = -p_c / 3.0;
    let disc = 0.25 * q * q + (p * p * p) / 27.0;

    if disc > 1e-15 {
        let sd = disc.sqrt();
        let u = (-0.5 * q + sd).cbrt();
        let v = (-0.5 * q - sd).cbrt();
        vec![u + v + shift]
    } else if disc.abs() <= 1e-15 {
        let u = (-0.5 * q).cbrt();
        vec![2.0 * u + shift, -u + shift]
    } else {
        let r = (-p / 3.0).max(0.0).sqrt();
        let arg = (-q / (2.0 * r * r * r).max(1e-30)).clamp(-1.0, 1.0);
        let phi = arg.acos() / 3.0;
        let tau = std::f64::consts::TAU / 3.0;
        vec![
            2.0 * r * phi.cos() + shift,
            2.0 * r * (phi + tau).cos() + shift,
            2.0 * r * (phi + 2.0 * tau).cos() + shift,
        ]
    }
}

fn eval_poly4(c: [f64; 5], x: f64) -> (f64, f64) {
    let f = (((c[0] * x + c[1]) * x + c[2]) * x + c[3]) * x + c[4];
    let df = ((4.0 * c[0] * x + 3.0 * c[1]) * x + 2.0 * c[2]) * x + c[3];
    (f, df)
}

/// Solve real roots of `a4 x^4 + a3 x^3 + a2 x^2 + a1 x + a0 = 0` via Ferrari's method + Newton polish.
pub(super) fn solve_quartic_real(a4: f64, a3: f64, a2: f64, a1: f64, a0: f64) -> Vec<f64> {
    if !a4.is_finite() || !a3.is_finite() || !a2.is_finite() || !a1.is_finite() || !a0.is_finite() {
        return Vec::new();
    }
    if a4.abs() < 1e-14 {
        return solve_cubic_real(a3, a2, a1, a0);
    }

    let orig = [a4, a3, a2, a1, a0];
    let b = a3 / a4;
    let c = a2 / a4;
    let d = a1 / a4;
    let e = a0 / a4;

    let b2 = b * b;
    let p = c - 0.375 * b2;
    let q = d - 0.5 * b * c + 0.125 * b2 * b;
    let r = e - 0.25 * b * d + (1.0 / 16.0) * b2 * c - (3.0 / 256.0) * b2 * b2;
    let shift = -0.25 * b;

    let mut roots = Vec::with_capacity(4);
    if q.abs() < 1e-13 {
        let disc = p * p - 4.0 * r;
        if disc >= -1e-12 {
            let sd = disc.max(0.0).sqrt();
            for y2 in [0.5 * (-p - sd), 0.5 * (-p + sd)] {
                if y2 >= -1e-12 {
                    let y = y2.max(0.0).sqrt();
                    roots.push(y + shift);
                    if y > 1e-12 {
                        roots.push(-y + shift);
                    }
                }
            }
        }
    } else {
        // Resolvent cubic: 8 m^3 + 8 p m^2 + (2 p^2 - 8 r) m - q^2 = 0.
        let m_roots = solve_cubic_real(8.0, 8.0 * p, 2.0 * p * p - 8.0 * r, -q * q);
        let Some(m) = m_roots
            .into_iter()
            .filter(|m| m.is_finite())
            .max_by(f64::total_cmp)
        else {
            return Vec::new();
        };
        // Here the resolvent variable is half the square of the linear
        // coefficient. The two constants must sum to p + s^2.
        let s = (2.0 * m).max(0.).sqrt();
        if s > 1e-12 {
            let d_plus = m + p * 0.5 + q / (2.0 * s);
            let d_minus = m + p * 0.5 - q / (2.0 * s);
            for (lin, cst) in [(-s, d_plus), (s, d_minus)] {
                let disc = lin * lin - 4.0 * cst;
                if disc >= -1e-12 {
                    let sd = disc.max(0.0).sqrt();
                    roots.push(0.5 * (-lin - sd) + shift);
                    if sd > 1e-12 {
                        roots.push(0.5 * (-lin + sd) + shift);
                    }
                }
            }
        }
    }

    let mut polished = Vec::with_capacity(roots.len());
    for mut x in roots {
        for _ in 0..5 {
            let (f, df) = eval_poly4(orig, x);
            if df.abs() < 1e-14 {
                break;
            }
            let step = f / df;
            if !step.is_finite() {
                break;
            }
            x -= step;
            if step.abs() < 1e-13 {
                break;
            }
        }
        if x.is_finite()
            && !polished
                .iter()
                .any(|&p: &f64| (p - x).abs() < 1e-9 * (1.0 + x.abs()))
        {
            polished.push(x);
        }
    }
    polished
}

fn poly_mul3_2(p: [f64; 3], q: [f64; 2]) -> [f64; 4] {
    let mut out = [0.0; 4];
    for i in 0..3 {
        for j in 0..2 {
            out[i + j] += p[i] * q[j];
        }
    }
    out
}

fn poly_mul3_3(p: [f64; 3], q: [f64; 3]) -> [f64; 5] {
    let mut out = [0.0; 5];
    for i in 0..3 {
        for j in 0..3 {
            out[i + j] += p[i] * q[j];
        }
    }
    out
}

fn poly_mul2_2(p: [f64; 2], q: [f64; 2]) -> [f64; 3] {
    [p[0] * q[0], p[0] * q[1] + p[1] * q[0], p[1] * q[1]]
}

/// Exact Grunert P3P: returns up to 4 candidate world-to-camera poses from 3 `(X, bearing)` pairs.
pub(super) fn p3p_grunert(world: [[f64; 3]; 3], bearings: [Vector3<f64>; 3]) -> Vec<Camera> {
    let x1 = Vector3::<f64>::from(world[0]);
    let x2 = Vector3::<f64>::from(world[1]);
    let x3 = Vector3::<f64>::from(world[2]);
    let a = (x2 - x3).norm();
    let b = (x1 - x3).norm();
    let c = (x1 - x2).norm();
    if a < 1e-7 || b < 1e-7 || c < 1e-7 {
        return Vec::new();
    }
    let area = (x2 - x1).cross(x3 - x1).norm();
    if area < 1e-6 * a.max(b).max(c).powi(2) {
        return Vec::new();
    }

    let [f1, f2, f3] = bearings;
    let alpha = f2.dot(f3).clamp(-1.0, 1.0);
    let beta = f1.dot(f3).clamp(-1.0, 1.0);
    let gamma = f1.dot(f2).clamp(-1.0, 1.0);

    let b2 = b * b;
    let k1 = (a * a) / b2;
    let k2 = (c * c) / b2;

    // P(v) = p2 v^2 + p1 v + p0, Q(v) = q1 v + q0, R(v) = r2 v^2 + r1 v + r0.
    let p_poly = [1.0 - k1 + k2, 2.0 * (k1 - k2) * beta, k2 - k1 - 1.0];
    let q_poly = [-2.0 * alpha, 2.0 * gamma];
    let r_poly = [-k2, 2.0 * k2 * beta, 1.0 - k2];

    let pp = poly_mul3_3(p_poly, p_poly);
    let pq = poly_mul3_2(p_poly, q_poly);
    let qq = poly_mul2_2(q_poly, q_poly);
    let qqr = poly_mul3_3(qq, r_poly);

    let mut quartic = [0.0; 5];
    for i in 0..5 {
        quartic[i] = pp[i] + qqr[i];
    }
    for i in 0..4 {
        quartic[i + 1] += 2.0 * gamma * pq[i];
    }

    let v_roots = solve_quartic_real(quartic[0], quartic[1], quartic[2], quartic[3], quartic[4]);
    let mut poses = Vec::with_capacity(4);
    for v in v_roots {
        if !v.is_finite() || v <= 1e-8 {
            continue;
        }
        let q_val = q_poly[0] * v + q_poly[1];
        let p_val = (p_poly[0] * v + p_poly[1]) * v + p_poly[2];
        let r_val = (r_poly[0] * v + r_poly[1]) * v + r_poly[2];
        let mut u_cands = Vec::with_capacity(2);
        if q_val.abs() > 1e-9 {
            let u = -p_val / q_val;
            if u.is_finite() && u > 1e-8 {
                u_cands.push(u);
            }
        } else if p_val.abs() < 1e-6 {
            let disc = 4.0 * gamma * gamma - 4.0 * r_val;
            if disc >= 0.0 {
                let sd = disc.sqrt();
                for u in [0.5 * (2.0 * gamma - sd), 0.5 * (2.0 * gamma + sd)] {
                    if u.is_finite() && u > 1e-8 {
                        u_cands.push(u);
                    }
                }
            }
        }
        let denom = 1.0 + v * v - 2.0 * beta * v;
        if !denom.is_finite() || denom <= 1e-12 {
            continue;
        }
        let s1 = b / denom.sqrt();
        if !s1.is_finite() || s1 <= 1e-8 {
            continue;
        }
        for u in u_cands {
            let s2 = u * s1;
            let s3 = v * s1;
            let cam_pts = [
                [f1.x * s1, f1.y * s1, f1.z * s1],
                [f2.x * s2, f2.y * s2, f2.z * s2],
                [f3.x * s3, f3.y * s3, f3.z * s3],
            ];
            let Some(cam) = kabsch_rigid(&world, &cam_pts) else {
                continue;
            };
            let forward = world
                .iter()
                .all(|&p| (cam.r * Vector3::from(p) + cam.t).z > 1e-6);
            if forward {
                poses.push(cam);
            }
        }
    }
    poses
}

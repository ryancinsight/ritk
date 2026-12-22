//! Metric pose estimates for a curved array of bright dots. The input is an
//! unordered cluster. The search uses distances to the nearest image peak,
//! then switches to unique correspondences for subpixel pose refinement.
use crate::sfm::Camera;
use leto::{FixedMatrix, FixedVector, Vector2, Vector3};
type P = [f64; 3];
type Pixel = [f64; 2];
/// Pinhole camera intrinsics with a single radial distortion term.
#[derive(Clone, Copy, Debug)]
pub struct Lens {
    /// Principal point `[cx, cy]` in pixels.
    pub center: Pixel,
    /// Focal length in pixels.
    pub focal: f64,
    /// First radial distortion coefficient.
    pub k1: f64,
}
impl Lens {
    /// Project a 3D camera-frame point into distorted pixel coordinates.
    pub fn project(self, v: Vector3<f64>) -> Pixel {
        let x = v.x / v.z;
        let y = v.y / v.z;
        let f = self.focal * (1. + self.k1 * (x * x + y * y));
        [x * f + self.center[0], y * f + self.center[1]]
    }
    /// Back-project a pixel into a world-space ray `(origin, unit_dir)`.
    pub fn ray(self, c: &Camera, uv: Pixel) -> (P, P) {
        let x = (uv[0] - self.center[0]) / self.focal;
        let y = (uv[1] - self.center[1]) / self.focal;
        let mut s = 1.;
        for _ in 0..6 {
            s = 1. / (1. + self.k1 * (x * x + y * y) * s * s);
        }
        let rt = c.rotation_leto().transpose();
        let t = c.translation_leto();
        (
            (-(rt * t)).into(),
            (rt * Vector3::new(s * x, s * y, 1.)).normalize().into(),
        )
    }
}

/// Match detected image peaks to projected pattern points within `radius` pixels.
pub fn correspondences(
    cam: &Camera,
    pattern: &[P],
    peaks: &[Pixel],
    lens: Lens,
    radius: f64,
) -> Vec<(usize, Pixel)> {
    let mut owner = vec![(radius * radius, usize::MAX); peaks.len()];
    let r = cam.rotation_leto();
    let t = cam.translation_leto();
    for (i, &p) in pattern.iter().enumerate() {
        let pos = r * Vector3::from(p) + t;
        if pos.z <= 0. {
            continue;
        }
        let [x, y] = lens.project(pos);
        let mut best = (radius * radius, usize::MAX);
        for (j, [a, b]) in peaks.iter().enumerate() {
            let d = (a - x).powi(2) + (b - y).powi(2);
            if d < best.0 {
                best = (d, j);
            }
        }
        if best.1 != usize::MAX && owner[best.1].0 > best.0 {
            owner[best.1] = (best.0, i);
        }
    }
    owner
        .into_iter()
        .zip(peaks)
        .filter_map(|((_, i), &p)| (i != usize::MAX).then_some((i, p)))
        .collect()
}
/// Refine a camera pose against matched marker observations, returning RMS error.
pub fn polish(c: &mut Camera, pattern: &[P], pairs: &[(usize, Pixel)], lens: Lens) -> Option<f64> {
    if pairs.len() < 12 {
        return None;
    }
    let mut cost = 0.;
    for _ in 0..12 {
        let r = c.rotation_leto();
        let t = c.translation_leto();
        let mut h = FixedMatrix::<f64, 6, 6>::zeros();
        let mut rhs = FixedVector::<f64, 6>::zeros();
        cost = 0.;
        for &(id, [u, v]) in pairs {
            let p = r * Vector3::from(*pattern.get(id)?);
            let q = p + t;
            if q.z <= 0. {
                return None;
            }
            let [x, y] = lens.project(q);
            let mut j = FixedMatrix::<f64, 2, 3>::zeros();
            for k in 0..3 {
                let mut z = q;
                z[k] += 0.00001;
                let [a, b] = lens.project(z);
                j[(0, k)] = (a - x) * 1e5;
                j[(1, k)] = (b - y) * 1e5;
            }
            let neg_j_px = -(j * FixedMatrix::cross_matrix(p));
            let mut a = FixedMatrix::<f64, 2, 6>::zeros();
            for row in 0..2 {
                for col in 0..3 {
                    a[(row, col)] = neg_j_px[(row, col)];
                    a[(row, col + 3)] = j[(row, col)];
                }
            }
            let d = FixedVector::new([u - x, v - y]);
            let w = 1. / d.norm().max(1.);
            let at = a.transpose();
            h += (at * a) * w;
            rhs += at * (d * w);
            cost += d.norm_squared();
        }
        let dx = h.solve_cholesky(&rhs)?;
        if !dx.norm().is_finite() || dx.norm() > 50. {
            return None;
        }
        let new_r = FixedMatrix::from_rotation_vector(Vector3::new(dx[0], dx[1], dx[2])) * r;
        let new_t = t + Vector3::new(dx[3], dx[4], dx[5]);
        c.set_leto(new_r, new_t);
        if dx.norm() < 1e-6 {
            break;
        }
    }
    Some((cost / pairs.len() as f64).sqrt())
}

/// Calibrated lens parameters and hold-out triangulation errors.
pub struct Calibration {
    /// Refined camera lens intrinsics.
    pub lens: Lens,
    /// Number of views matching the calibration rig.
    pub matched_views: usize,
    /// Sorted triangulation errors in millimeters on held-out dots.
    pub check_errors_mm: Vec<f64>,
}
/// Reserve a spatially distributed fifth of the dot IDs before fitting the
/// metric rig. The initial index assignments are hypotheses only.
pub fn calibrate(
    pattern: &[P],
    clusters: &[Vec<Pixel>],
    cams: &mut [Option<Camera>],
    tracks: &[crate::features::Track],
    mut lens: Lens,
    cancel: &dyn Fn() -> bool,
) -> Result<Calibration, String> {
    let mut matched = propagate(pattern, clusters, cams, tracks, lens, cancel)?;
    let fit = |i: usize| !i.is_multiple_of(5);
    for m in &mut matched {
        m.retain(|&(i, _)| fit(i));
    }
    let f0 = lens.focal;
    for _ in 0..9 {
        if cancel() {
            return Err("Cancelled".into());
        }
        let mut h = FixedMatrix::<f64, 2, 2>::zeros();
        let mut b = FixedVector::<f64, 2>::zeros();
        // Profile out each camera's six extrinsics before computing the common
        // focal/radial update. Only training observations contribute.
        for (slot, pairs) in cams.iter_mut().zip(&matched) {
            let Some(c) = slot else { continue };
            let Some(rms) = polish(c, pattern, pairs, lens) else {
                *slot = None;
                continue;
            };
            if rms > 1.4 {
                *slot = None;
                continue;
            }
            let l1 = Lens {
                focal: lens.focal + 0.5,
                ..lens
            };
            let l2 = Lens {
                k1: lens.k1 + 0.0005,
                ..lens
            };
            let mut c1 = c.clone();
            let mut c2 = c.clone();
            if polish(&mut c1, pattern, pairs, l1).is_none()
                || polish(&mut c2, pattern, pairs, l2).is_none()
            {
                continue;
            }
            let (rc, tc) = (c.rotation_leto(), c.translation_leto());
            let (r1, t1) = (c1.rotation_leto(), c1.translation_leto());
            let (r2, t2) = (c2.rotation_leto(), c2.translation_leto());
            for &(i, p) in pairs {
                let v = Vector3::from(pattern[i]);
                let q = lens.project(rc * v + tc);
                let r = l1.project(r1 * v + t1);
                let s = l2.project(r2 * v + t2);
                for j in 0..2 {
                    let a = FixedVector::new([(r[j] - q[j]) * 2., (s[j] - q[j]) * 2000.]);
                    let d = p[j] - q[j];
                    let w = 0.5 / d.abs().max(0.5);
                    h += FixedMatrix::outer(a, a) * w;
                    b += a * (w * d);
                }
            }
        }
        let Some(delta) = h.solve_cholesky(&b) else {
            return Err("Insufficient overlapping observations of the Rev2 marker".into());
        };
        let delta_v = Vector2::new(delta[0], delta[1]);
        lens.focal = (lens.focal + delta_v.x).clamp(0.75 * f0, 1.35 * f0);
        lens.k1 = (lens.k1 + delta_v.y).clamp(-0.25, 0.25);
        if delta_v.x.abs() < 0.01 && delta_v.y.abs() < 0.0001 {
            break;
        }
    }
    let mut rays = vec![vec![]; pattern.len()];
    for ((slot, peaks), pairs) in cams.iter_mut().zip(clusters).zip(&matched) {
        let Some(c) = slot else { continue };
        if polish(c, pattern, pairs, lens).is_none_or(|r| r > 1.05) {
            *slot = None;
            continue;
        }
        for (i, p) in correspondences(c, pattern, peaks, lens, 2.) {
            if !fit(i) {
                rays[i].push(lens.ray(c, p));
            }
        }
    }
    let matched_views = cams.iter().flatten().count();
    let mut errors = vec![];
    for (p, observations) in pattern.iter().zip(rays) {
        if let Some((q, used)) = crate::rays::intersect_rays(&observations, 9., 1.5)
            && used.len() >= 4
        {
            errors.push((Vector3::<f64>::from(q) - Vector3::<f64>::from(*p)).norm());
        }
    }
    errors.sort_by(f64::total_cmp);
    Ok(Calibration {
        lens,
        matched_views,
        check_errors_mm: errors,
    })
}
fn intersect_panel(lens: Lens, c: &Camera, p: Pixel) -> Option<P> {
    let (o, d) = lens.ray(c, p);
    let o = Vector3::<f64>::from(o);
    let d = Vector3::<f64>::from(d);
    // The veneer has a 150 mm radius of curvature along its long axis.
    let a = d.x * d.x + d.z * d.z;
    let b = o.x * d.x + (o.z + 150.) * d.z;
    let k = o.x * o.x + (o.z + 150.).powi(2) - 150. * 150.;
    let t = (-b - (b * b - a * k).sqrt()) / a;
    let v = o + d * t;
    (t > 0. && v.x.abs() < 75. && v.y.abs() < 41.).then_some(v.into())
}
/// Transfer calibration between overlapping panel views. The cylindrical
/// surface provides depth only for the seed. Each target pose must then
/// explain hundreds of unique independently detected image peaks.
pub fn propagate(
    pattern: &[P],
    clusters: &[Vec<Pixel>],
    seeds: &mut [Option<Camera>],
    tracks: &[crate::features::Track],
    lens: Lens,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<Vec<(usize, Pixel)>>, String> {
    if seeds.len() != clusters.len() {
        return Err("Invalid observation grid".into());
    }
    let mut tried = std::collections::BTreeSet::new();
    let mut links = vec![vec![]; clusters.len()];
    for t in tracks {
        for &(i, p) in t {
            if i < seeds.len() {
                links[i].push((t, p));
            }
        }
    }
    let mut matches = vec![vec![]; seeds.len()];
    for i in 0..seeds.len() {
        if let Some(ref cam) = seeds[i] {
            matches[i] = correspondences(cam, pattern, &clusters[i], lens, 2.);
        }
    }
    loop {
        let mut growth = 0;
        for i in 0..seeds.len() {
            if cancel() {
                return Err("Cancelled".into());
            }
            let Some(ref cam) = seeds[i] else { continue };
            let mut pairs = vec![(Vec::new(), Vec::new()); seeds.len()];
            for &(track, p) in &links[i] {
                if let Some(v) = intersect_panel(lens, cam, p) {
                    for &(j, q) in track {
                        if j < seeds.len() && seeds[j].is_none() && clusters[j].len() > 200 {
                            pairs[j].0.push(v);
                            pairs[j].1.push(q);
                        }
                    }
                }
            }
            for (j, (xyz, uv)) in pairs.into_iter().enumerate() {
                if xyz.len() < 10 || !tried.insert((i, j)) {
                    continue;
                }
                let Some(mut c) =
                    crate::sfm::resect(&xyz, &uv, lens.center, lens.focal, lens.k1, 4.)
                else {
                    continue;
                };
                for radius in [4., 3., 2.5, 2., 2.] {
                    let obs = correspondences(&c, pattern, &clusters[j], lens, radius);
                    if obs.len() < 180 {
                        break;
                    }
                    if polish(&mut c, pattern, &obs, lens).is_none() {
                        break;
                    }
                }
                let obs = correspondences(&c, pattern, &clusters[j], lens, 2.);
                if obs.len() >= 200
                    && obs.len() * 2 >= clusters[j].len()
                    && c.rotation_leto()[(2, 2)] < 0.
                    && polish(&mut c, pattern, &obs, lens).is_some_and(|v| v < 1.1)
                {
                    seeds[j] = Some(c);
                    matches[j] = obs;
                    growth += 1;
                }
            }
        }
        if growth == 0 {
            break;
        }
    }
    Ok(matches)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn curved_rig_tracks_independent_dots_and_recovers_calibration() {
        let lens = Lens {
            center: [600., 800.],
            focal: 1100.,
            k1: 0.03,
        };
        let points: Vec<_> = (-6..=6)
            .flat_map(|x| {
                (-5..=5).map(move |y| {
                    let u = x as f64 * 8.;
                    [u, y as f64 * 6., (150. * 150. - u * u).sqrt() - 150.]
                })
            })
            .collect();
        let mut cameras: Vec<_> = (-4..=4)
            .map(|i| {
                let r = FixedMatrix::from_euler_xyz(std::f64::consts::PI, i as f64 * 0.104, 0.1);
                Some(Camera::from_leto(r, Vector3::new(5., 2., 265.)))
            })
            .collect();
        let peaks: Vec<_> = cameras
            .iter()
            .flatten()
            .map(|c| {
                let r = c.rotation_leto();
                let t = c.translation_leto();
                points
                    .iter()
                    .map(|&p| lens.project(r * Vector3::from(p) + t))
                    .collect()
            })
            .collect();
        let cal = calibrate(
            &points,
            &peaks,
            &mut cameras,
            &[],
            Lens {
                focal: 1097.,
                ..lens
            },
            &|| false,
        )
        .expect("marker calibration succeeds");
        assert_eq!(cal.matched_views, 9);
        assert!((cal.lens.focal - lens.focal).abs() < 0.01);
        assert_eq!(cal.check_errors_mm.len(), points.len().div_ceil(5));
        assert!(cal.check_errors_mm.iter().all(|&e| e < 0.01));
        assert!(calibrate(&points, &peaks, &mut cameras, &[], lens, &|| true).is_err());
    }
}

//! Robust support-plane detection in metric orbit reconstructions.
use crate::{sfm::Solution, Dense};
use leto::{FixedMatrix, Vector3};
use ritk_spatial::symmetric_eigen_3x3;
/// Lower, broad planar surface below the object. Points on the opposite
/// side of this plane are excluded from anatomical registration.
#[derive(Debug, Clone, Copy)]
pub struct SupportPlane {
    /// Unit downward normal pointing toward the support surface.
    pub down: Vector3<f64>,
    /// Signed plane offset in millimeters along `down`.
    pub offset_mm: f64,
}

impl SupportPlane {
    /// Signed height of `p` above the support plane in millimeters.
    pub fn height(&self, p: Vector3<f64>) -> f64 {
        self.offset_mm - self.down.dot(p)
    }
}
/// Detect a broad horizontal support plane beneath the reconstructed subject.
pub fn support_plane(m: &Dense, sol: &Solution) -> Option<SupportPlane> {
    let down = sol
        .cameras
        .iter()
        .flatten()
        .map(|c| c.rotation_leto().row_vector(1))
        .sum::<Vector3<f64>>()
        .try_normalize(1e-6)?;
    let samples: Vec<_> = m
        .vertices
        .iter()
        .step_by(m.vertices.len().div_ceil(12000).max(1))
        .copied()
        .map(Vector3::from)
        .collect();
    if samples.len() < 128 {
        return None;
    }
    let center = samples.iter().copied().sum::<Vector3<f64>>() / samples.len() as f64;
    let lower: Vec<_> = samples
        .iter()
        .copied()
        .filter(|p| (*p - center).dot(down) > 35.)
        .collect();
    if lower.len() < 64 {
        return None;
    }
    let seed = tyche_core::Seed::new(39);
    let mut step = 0_u64;
    let mut sample = || {
        let word = tyche_core::Counter::<tyche_core::UserDomain<1>, tyche_core::SplitMix64>::word(
            seed, step, 0,
        );
        step = step.wrapping_add(1);
        lower[(word >> 32) as usize % lower.len()]
    };
    let mut best = None;
    let mut score = 0;
    for _ in 0..1024 {
        let a = sample();
        let b = sample();
        let c = sample();
        let Some(mut normal) = (b - a).cross(c - a).try_normalize(1600.) else {
            continue;
        };
        if normal.dot(down) < 0. {
            normal = -normal;
        }
        if normal.dot(down) < 0.8 {
            continue;
        }
        let candidate = SupportPlane {
            down: normal,
            offset_mm: normal.dot(a),
        };
        if candidate.height(center) < 60. {
            continue;
        }
        let mut count = 0;
        let mut below = 0;
        for &p in &lower {
            let h = candidate.height(p);
            if h.abs() < 2.5 {
                count += 1;
            }
            if h < -5. {
                below += 1;
            }
        }
        // The lower rim and fragments of the tablecloth may sit below the
        // support. They must not outweigh the consensus for the top plane.
        if below > count * 2 || count <= score {
            continue;
        }
        score = count;
        best = Some(candidate);
    }
    let plane = best?;
    if score * 30 < samples.len() {
        return None;
    }
    // Require a broad 2D footprint. Avoid mistaking a narrow strap or band
    // on the subject for a turntable.
    let pts: Vec<_> = lower
        .into_iter()
        .filter(|p| plane.height(*p).abs() < 3.)
        .collect();
    let mean = pts.iter().copied().sum::<Vector3<f64>>() / pts.len() as f64;
    let cov = pts
        .iter()
        .map(|p| FixedMatrix::outer_product(*p - mean, *p - mean))
        .sum::<FixedMatrix<f64, 3, 3>>()
        / pts.len() as f64;
    // `ritk_spatial::symmetric_eigen_3x3` stays accurate for repeated planar
    // eigenvalues (isotropic circular/square footprints) and returns values in
    // ascending order `[λ_min, λ_mid, λ_max]`.
    let eig = symmetric_eigen_3x3([
        [cov[(0, 0)], cov[(0, 1)], cov[(0, 2)]],
        [cov[(1, 0)], cov[(1, 1)], cov[(1, 2)]],
        [cov[(2, 0)], cov[(2, 1)], cov[(2, 2)]],
    ]);
    (eig.values[1] > 24. * 24.).then_some(plane)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfm::Camera;
    #[test]
    fn horizontal_table_but_not_a_narrow_ledge() {
        let rig = Solution {
            cameras: vec![Some(Camera::from_leto(
                FixedMatrix::<f64, 3, 3>::identity(),
                Vector3::zeros(),
            ))],
            points: vec![],
            focal: 400.,
            k1: 0.,
            median_px: 0.,
        };
        let mut m = Dense {
            vertices: vec![],
            colors: vec![],
            support: vec![],
            faces: vec![],
            stereo_pairs: 0,
        };
        for x in -10..=10 {
            for z in -10..=10 {
                m.vertices.push([x as f64 * 8., 120., z as f64 * 8.]);
                m.vertices.push([x as f64 * 7., -30., z as f64 * 3.]);
                m.vertices.push([x as f64 * 8., -10., z as f64 * 6.]);
            }
        }
        let table = support_plane(&m, &rig).expect("support plane found");
        assert!((table.height(Vector3::zeros()) - 120.).abs() < 0.01);
        for p in &mut m.vertices {
            p[2] *= 0.03;
        }
        assert!(support_plane(&m, &rig).is_none());
    }

    #[test]
    fn isotropic_circular_footprint_with_repeated_eigenvalues_is_detected() {
        let rig = Solution {
            cameras: vec![Some(Camera::from_leto(
                FixedMatrix::<f64, 3, 3>::identity(),
                Vector3::zeros(),
            ))],
            points: vec![],
            focal: 400.,
            k1: 0.,
            median_px: 0.,
        };
        let mut m = Dense {
            vertices: vec![],
            colors: vec![],
            support: vec![],
            faces: vec![],
            stereo_pairs: 0,
        };
        // Concentric circular rings yield exact repeated in-plane covariance eigenvalues (λ1 == λ2).
        for ring in 1..=6 {
            let r = ring as f64 * 12.0;
            for k in 0..36 {
                let th = (k as f64) * std::f64::consts::TAU / 36.0;
                m.vertices.push([r * th.cos(), 120.0, r * th.sin()]);
            }
        }
        // Subject points well above the support plane (enough mass so centroid sits >= 60 mm above).
        for i in -9..=9 {
            for j in -9..=9 {
                m.vertices.push([i as f64 * 6.0, -30.0, j as f64 * 6.0]);
            }
        }
        let table = support_plane(&m, &rig).expect("isotropic circular support plane detected");
        assert!((table.height(Vector3::zeros()) - 120.0).abs() < 0.01);
    }
}

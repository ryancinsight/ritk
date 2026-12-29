use gaia::domain::core::scalar::Point3r;
use gaia::Aabb;

use super::super::robust_rigid::{fit_indices, RigidCorrespondence};
use super::super::spatial::transform_point;
use super::SurfaceRegistrationError;
use crate::types::AffineTransform;

pub(super) type Point = [f64; 3];

fn point(p: Point) -> Point3r {
    Point3r::new(p[0], p[1], p[2])
}

pub(super) fn point_box(p: Point) -> Aabb {
    Aabb::new(point(p), point(p))
}

fn query_box(p: Point, radius: f64) -> Aabb {
    Aabb::new(point(p.map(|v| v - radius)), point(p.map(|v| v + radius)))
}

pub(super) fn distance_squared(a: Point, b: Point) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

/// Reuse the ADR 0025 Kabsch fitting and rank checks directly; the symmetric
/// LTS log mean is neither a triangle solver nor valid at an absolute half turn.
pub(super) fn fit(
    scan: &[Point],
    reference: &[Point],
    pairs: &[(usize, usize)],
) -> Result<AffineTransform, SurfaceRegistrationError> {
    let correspondences: Vec<_> = pairs
        .iter()
        .map(|&(i, j)| RigidCorrespondence {
            source_mm: scan[i],
            target_mm: reference[j],
        })
        .collect();
    let indices: Vec<_> = (0..pairs.len()).collect();
    let transform = fit_indices(&correspondences, &indices).map_err(|err| match err {
        super::super::error::RegistrationError::InvalidInput(_) => {
            SurfaceRegistrationError::InsufficientOverlap
        }
        _ => SurfaceRegistrationError::NumericalFailure,
    })?;
    let m = transform.as_array();
    let rotation = ritk_spatial::Direction::<3>::from_row_major([
        m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10],
    ]);
    if !rotation.is_proper_rotation() {
        return Err(SurfaceRegistrationError::NumericalFailure);
    }
    Ok(transform)
}

#[derive(Debug)]
pub(super) struct Matches {
    pub(super) pairs: Vec<(usize, usize)>,
    pub(super) rms: f64,
}

impl Matches {
    pub(super) fn better_than(&self, other: &Self) -> bool {
        self.pairs.len() > other.pairs.len()
            || (self.pairs.len() == other.pairs.len() && self.rms < other.rms)
    }
}

fn update_nearest(nearest: &mut Option<(usize, f64)>, index: usize, squared: f64) {
    if nearest.is_none_or(|(old_index, old_squared)| {
        squared < old_squared || (squared == old_squared && index < old_index)
    }) {
        *nearest = Some((index, squared));
    }
}

/// Reusable scratch buffers for [`reciprocal`] matching across hypotheses.
pub(super) struct MatchScratch {
    forward: Vec<Option<(usize, f64)>>,
    reverse: Vec<Option<(usize, f64)>>,
    hits: Vec<usize>,
}

impl MatchScratch {
    pub(super) fn new(scan_len: usize, reference_len: usize) -> Self {
        Self {
            forward: vec![None; scan_len],
            reverse: vec![None; reference_len],
            hits: Vec::new(),
        }
    }
}

/// Query the reference BVH once per mapped scan point. Each radius hit
/// contributes to BOTH nearest schedules, so reciprocity needs no second
/// tree or dense distance matrix. Canonical indices resolve exact ties.
pub(super) fn reciprocal(
    scan: &[Point],
    reference: &[Point],
    transform: &AffineTransform,
    radius: f64,
    query: &mut impl FnMut(&Aabb, &mut Vec<usize>),
    scratch: &mut MatchScratch,
) -> Matches {
    scratch.forward.clear();
    scratch.forward.resize(scan.len(), None);
    scratch.reverse.clear();
    scratch.reverse.resize(reference.len(), None);
    let radius_squared = radius * radius;
    for (i, p) in scan.iter().enumerate() {
        let mapped = transform_point(p, transform);
        scratch.hits.clear();
        query(&query_box(mapped, radius), &mut scratch.hits);
        for &j in &scratch.hits {
            let squared = distance_squared(mapped, reference[j]);
            if squared <= radius_squared {
                update_nearest(&mut scratch.forward[i], j, squared);
                update_nearest(&mut scratch.reverse[j], i, squared);
            }
        }
    }
    let mut pairs = Vec::new();
    let mut sum = 0.0;
    for (i, &nearest) in scratch.forward.iter().enumerate() {
        if let Some((j, squared)) = nearest
            && scratch.reverse[j].is_some_and(|(back, _)| i == back)
        {
            pairs.push((i, j));
            sum += squared;
        }
    }
    let rms = if pairs.is_empty() {
        f64::INFINITY
    } else {
        (sum / pairs.len() as f64).sqrt()
    };
    Matches { pairs, rms }
}

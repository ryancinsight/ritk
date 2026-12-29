use gaia::Aabb;

use super::super::spatial::transform_point;
use super::matching::{distance_squared, fit, reciprocal, MatchScratch, Matches, Point};
use super::{SurfaceRegistration, SurfaceRegistrationConfig, SurfaceRegistrationError as Error};
use crate::types::AffineTransform;

// Bounds checking even degenerate or incompatible candidate triples, which
// would otherwise consume time without using the hypothesis allowance.
const MAX_TRIANGLE_CHECKS: usize = 10_000_000;
const MAX_POTENTIAL_DISTANCE_CHECKS: usize = 100_000_000;

#[derive(Clone, Copy)]
struct Edge {
    from: usize,
    to: usize,
    length: f64,
}

#[derive(Clone, Copy)]
struct Candidate {
    transform: AffineTransform,
    count: usize,
    rms: f64,
}

impl Candidate {
    fn admissible(self, config: &SurfaceRegistrationConfig, n: usize, m: usize) -> bool {
        admissible(self.count, self.rms, config, n, m)
    }
}

fn admissible(
    count: usize,
    rms: f64,
    config: &SurfaceRegistrationConfig,
    n: usize,
    m: usize,
) -> bool {
    count >= 4
        && count as f64 / n as f64 >= config.min_scan_overlap
        && count as f64 / m as f64 >= config.min_reference_overlap
        && rms <= config.max_rms_mm
}

fn score(
    scan: &[Point],
    reference: &[Point],
    transform: &AffineTransform,
    radius: f64,
    query: &mut impl FnMut(&Aabb, &mut Vec<usize>),
    scratch: &mut MatchScratch,
    work: &mut usize,
) -> Result<Matches, Error> {
    // Charge the worst case even when the BVH prunes almost all candidates.
    // This keeps the bound independent of a particular fixture or BVH shape.
    *work += scan.len() * reference.len();
    if *work > MAX_POTENTIAL_DISTANCE_CHECKS {
        return Err(Error::SearchExhausted);
    }
    Ok(reciprocal(
        scan, reference, transform, radius, query, scratch,
    ))
}

fn ordered_edges(points: &[Point]) -> Vec<Edge> {
    let mut edges = Vec::new();
    for i in 0..points.len() {
        for j in (i + 1)..points.len() {
            let length = distance_squared(points[i], points[j]).sqrt();
            edges.push(Edge {
                from: i,
                to: j,
                length,
            });
            edges.push(Edge {
                from: j,
                to: i,
                length,
            });
        }
    }
    edges.sort_by(|a, b| {
        a.length
            .total_cmp(&b.length)
            .then_with(|| a.from.cmp(&b.from))
            .then_with(|| a.to.cmp(&b.to))
    });
    edges
}

// Use the longest edge as baseline for the altitude and edge search. A
// triangle narrower than twice the sample gate is not a stable metric anchor.
fn stable_triangle(
    points: &[Point],
    i: usize,
    j: usize,
    k: usize,
    radius: f64,
) -> Option<([usize; 3], [f64; 3])> {
    let a = distance_squared(points[i], points[j]);
    let b = distance_squared(points[i], points[k]);
    let c = distance_squared(points[j], points[k]);
    let (indices, [base, side, opposite]) = if a >= b && a >= c {
        ([i, j, k], [a, b, c])
    } else if b >= c {
        ([i, k, j], [b, a, c])
    } else {
        ([j, k, i], [c, a, b])
    };
    let projection_squared = (base + side - opposite).powi(2) / (4.0 * base);
    if base <= 0.0 || side - projection_squared <= (2.0 * radius).powi(2) {
        return None;
    }
    Some((indices, [base.sqrt(), side.sqrt(), opposite.sqrt()]))
}

fn refine(
    scan: &[Point],
    reference: &[Point],
    seed: AffineTransform,
    config: &SurfaceRegistrationConfig,
    query: &mut impl FnMut(&Aabb, &mut Vec<usize>),
    scratch: &mut MatchScratch,
    work: &mut usize,
) -> Result<Option<Candidate>, Error> {
    let mut matches = score(
        scan,
        reference,
        &seed,
        config.match_radius_mm,
        query,
        scratch,
        work,
    )?;
    for _ in 0..config.max_refinement_iterations {
        if matches.pairs.len() < 4 {
            return Ok(None);
        }
        // Also rank-check the actual consensus, not just the seed triangle.
        let updated = match fit(scan, reference, &matches.pairs) {
            Ok(updated) => updated,
            Err(Error::InsufficientOverlap) => return Ok(None),
            Err(err) => return Err(err),
        };
        let next = score(
            scan,
            reference,
            &updated,
            config.match_radius_mm,
            query,
            scratch,
            work,
        )?;
        if next.pairs == matches.pairs {
            // Fit of the final correspondence set. Re-evaluate its residual
            // against the returned transform, not a stale seed score.
            return Ok(Some(Candidate {
                transform: updated,
                count: next.pairs.len(),
                rms: next.rms,
            }));
        }
        if !next.better_than(&matches) {
            return unresolved_transition(&matches, &next, config, scan.len(), reference.len());
        }
        matches = next;
    }
    // A potentially admissible candidate remains unresolved at the work cap.
    // A weak candidate cannot itself be accepted; nevertheless, it might
    // improve with more iterations, so do not silently certify uniqueness.
    Err(Error::SearchExhausted)
}

// Neither side of a non-improving transition may conceal an admissible
// basin. In particular a lower-count, lower-RMS update can become admissible
// even if the old higher-count candidate was above the RMS limit.
fn unresolved_transition(
    previous: &Matches,
    next: &Matches,
    config: &SurfaceRegistrationConfig,
    n: usize,
    m: usize,
) -> Result<Option<Candidate>, Error> {
    if [previous, next]
        .iter()
        .any(|matches| admissible(matches.pairs.len(), matches.rms, config, n, m))
    {
        Err(Error::SearchExhausted)
    } else {
        Ok(None)
    }
}

fn centroid(points: &[Point]) -> Point {
    let mut result = [0.0; 3];
    for p in points {
        for (sum, value) in result.iter_mut().zip(p) {
            *sum += value;
        }
    }
    result.map(|v| v / points.len() as f64)
}

fn distinct(
    a: AffineTransform,
    b: AffineTransform,
    center: Point,
    config: &SurfaceRegistrationConfig,
) -> bool {
    let relative: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| a[(k, i)] * b[(k, j)]).sum())
    });
    let skew_squared = (relative[2][1] - relative[1][2]).powi(2)
        + (relative[0][2] - relative[2][0]).powi(2)
        + (relative[1][0] - relative[0][1]).powi(2);
    let trace = relative[0][0] + relative[1][1] + relative[2][2];
    let angle = skew_squared.sqrt().atan2(trace - 1.0).to_degrees();
    angle > config.ambiguity_rotation_deg
        || distance_squared(transform_point(&center, &a), transform_point(&center, &b))
            > config.ambiguity_translation_mm.powi(2)
}

pub(super) fn search(
    scan: &[Point],
    reference: &[Point],
    config: &SurfaceRegistrationConfig,
    mut query: impl FnMut(&Aabb, &mut Vec<usize>),
) -> Result<SurfaceRegistration, Error> {
    let edges = ordered_edges(reference);
    let tolerance = 2.0 * config.match_radius_mm;
    let mut checks = 0;
    let mut hypotheses = 0;
    let mut distance_work = 0;
    let mut scratch = MatchScratch::new(scan.len(), reference.len());
    let mut candidates = Vec::new();
    for i in 0..scan.len() {
        for j in (i + 1)..scan.len() {
            for k in (j + 1)..scan.len() {
                let Some((source, lengths)) =
                    stable_triangle(scan, i, j, k, config.match_radius_mm)
                else {
                    continue;
                };
                // The reverse orientation is explicitly in the edge index.
                // Test every compatible third endpoint, not just one nearest
                // edge signature (which would hide repeated motifs).
                let start = edges.partition_point(|e| e.length < lengths[0] - tolerance);
                let end = edges.partition_point(|e| e.length <= lengths[0] + tolerance);
                for edge in &edges[start..end] {
                    for last in 0..reference.len() {
                        checks += 1;
                        if checks > MAX_TRIANGLE_CHECKS {
                            return Err(Error::SearchExhausted);
                        }
                        if last == edge.from || last == edge.to {
                            continue;
                        }
                        let d1 = distance_squared(reference[edge.from], reference[last]).sqrt();
                        let d2 = distance_squared(reference[edge.to], reference[last]).sqrt();
                        if (d1 - lengths[1]).abs() > tolerance
                            || (d2 - lengths[2]).abs() > tolerance
                        {
                            continue;
                        }
                        if hypotheses == config.max_hypotheses {
                            return Err(Error::SearchExhausted);
                        }
                        hypotheses += 1;
                        let seed_pairs = [
                            (source[0], edge.from),
                            (source[1], edge.to),
                            (source[2], last),
                        ];
                        let seed = match fit(scan, reference, &seed_pairs) {
                            Ok(seed) => seed,
                            Err(Error::InsufficientOverlap) => continue,
                            Err(err) => return Err(err),
                        };
                        if let Some(candidate) = refine(
                            scan,
                            reference,
                            seed,
                            config,
                            &mut query,
                            &mut scratch,
                            &mut distance_work,
                        )? && candidate.admissible(config, scan.len(), reference.len())
                        {
                            candidates.push(candidate);
                        }
                    }
                }
            }
        }
    }
    // Lexicographic support then fit residual; retain ALL admissible candidates
    // until the search completes, so a later better solution cannot erase an
    // earlier distinct alternative.
    let best = candidates
        .iter()
        .copied()
        .min_by(|a, b| b.count.cmp(&a.count).then_with(|| a.rms.total_cmp(&b.rms)))
        .ok_or(Error::InsufficientOverlap)?;
    let center = centroid(scan);
    if candidates.iter().any(|other| {
        best.count.saturating_sub(other.count) <= config.ambiguity_overlap_count
            && other.rms <= best.rms + config.ambiguity_rms_mm
            && distinct(best.transform, other.transform, center, config)
    }) {
        return Err(Error::Ambiguous);
    }
    Ok(SurfaceRegistration {
        scan_to_reference: best.transform,
        scan_overlap: best.count as f64 / scan.len() as f64,
        reference_overlap: best.count as f64 / reference.len() as f64,
        inlier_count: best.count,
        inlier_rms_mm: best.rms,
        evaluated_hypotheses: hypotheses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(count: usize, rms: f64) -> Matches {
        Matches {
            pairs: (0..count).map(|index| (index, index)).collect(),
            rms,
        }
    }

    #[test]
    fn nonimproving_transition_cannot_discard_an_admissible_basin() {
        let config = SurfaceRegistrationConfig::default();
        let high_count_bad_rms = matches(10, 0.4);
        let lower_count_good_rms = matches(9, 0.1);
        let low_count = matches(3, 0.1);
        let cases = [
            (&high_count_bad_rms, &lower_count_good_rms),
            (&lower_count_good_rms, &low_count),
        ];
        for (before, after) in cases {
            assert!(!after.better_than(before));
            assert!(matches!(
                unresolved_transition(before, after, &config, 10, 10),
                Err(Error::SearchExhausted)
            ));
        }
        assert!(matches!(
            unresolved_transition(&high_count_bad_rms, &low_count, &config, 10, 10),
            Ok(None)
        ));
    }

    #[test]
    fn reciprocal_work_budget_is_checked_before_querying() {
        let points = [[0.0, 0.0, 0.0]; 4];
        let mut work = MAX_POTENTIAL_DISTANCE_CHECKS - 1;
        let mut scratch = MatchScratch::new(points.len(), points.len());
        let result = score(
            &points,
            &points,
            &AffineTransform::IDENTITY,
            0.5,
            &mut |_, _| panic!("exhausted budget must not query the BVH"),
            &mut scratch,
            &mut work,
        );
        assert!(matches!(result, Err(Error::SearchExhausted)));
    }
}

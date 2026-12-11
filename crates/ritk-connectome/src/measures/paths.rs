//! Shortest paths, and the efficiency measures derived from them.
//!
//! # Weight to distance
//!
//! MeanLength weights are already distances in millimetres. Strength-based
//! weights use `length = 1/weight` as a cost proxy, so a strong connection is a
//! short step. Both path algorithms use the same weighting-owned conversion.
//! A zero weight marks an absent edge.
//!
//! # Why Dijkstra rather than Floyd-Warshall
//!
//! A whole-brain connectome has of order a hundred nodes but is far from
//! complete: a typical density is a few tenths, so a node has tens of neighbours
//! rather than hundreds. Dijkstra from every source costs `O(n·m·log n)` against
//! Floyd-Warshall's `O(n³)`, and the sparser the graph the wider the gap. All
//! weights are nonnegative — a streamline count cannot be negative — so
//! Dijkstra's precondition holds by construction.
//!
//! # Efficiency
//!
//! Global efficiency is the mean of `1/d` over ordered node pairs. Its value
//! over path length is that it stays defined when the graph is disconnected: an
//! unreachable pair has `d = ∞` and contributes zero, rather than making the
//! mean infinite. That makes it the summary to reach for on real connectomes,
//! which are frequently fragmented.
//!
//! Local efficiency is the same quantity computed on the subgraph induced by one
//! node's neighbours, with that node removed. It measures how well a node's
//! neighbourhood still communicates without it — the fault-tolerance reading of
//! clustering, and the reason it is reported alongside the clustering
//! coefficient rather than instead of it.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use aequitas::systems::si::quantities::{Length, ReciprocalLength};
use aequitas::systems::si::units::{Meter, Millimeter, PerMeter};
use aequitas::unit::LinearUnit;

use crate::{ConnectivityMatrix, ConnectomeError, EdgeWeighting};

/// A node awaiting expansion, ordered by ascending tentative distance.
///
/// `BinaryHeap` is a max-heap, so the ordering is reversed. `total_cmp` is used
/// rather than `partial_cmp`: distances are finite positive reals here — a NaN
/// would mean a NaN weight, which construction cannot produce — and `total_cmp`
/// makes the ordering total without an unwrap that would panic if one ever did.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Frontier {
    distance: f64,
    node: usize,
}

impl Eq for Frontier {}

impl Ord for Frontier {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for Frontier {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Shortest-path distances from every node to every other, row-major `n × n`.
///
/// MeanLength uses millimetres; strength weightings use reciprocal-weight
/// proxy units. The diagonal is zero and unreachable paths use infinity.
///
/// # Errors
///
/// Returns [`ConnectomeError::PhysicalPathRange`] if a MeanLength path cannot
/// be represented in millimetres. Use [`mean_length_path_measures`] for SI values.
pub fn all_pairs_shortest_paths(matrix: &ConnectivityMatrix) -> Result<Vec<f64>, ConnectomeError> {
    let n = matrix.region_count();
    let mut distances = vec![f64::INFINITY; n * n];
    let scale = checked_cost_scale(matrix)?;
    for source in 0..n {
        let row = dijkstra(matrix, source, None, scale);
        for (out, distance) in distances[source * n..(source + 1) * n].iter_mut().zip(row) {
            *out = distance / scale;
            if distance.is_finite() && !out.is_finite() {
                return Err(ConnectomeError::PhysicalPathRange);
            }
        }
    }
    Ok(distances)
}

/// Shortest-path distances from `source`, optionally restricted to `subset`.
///
/// `subset` is a membership mask over the node indices; when supplied, only
/// nodes it admits may be visited. That is what lets the local-efficiency
/// computation run on a neighbourhood without materialising a subgraph.
fn dijkstra(
    matrix: &ConnectivityMatrix,
    source: usize,
    subset: Option<&[bool]>,
    cost_scale: f64,
) -> Vec<f64> {
    let n = matrix.region_count();
    let mut distances = vec![f64::INFINITY; n];
    if subset.is_some_and(|mask| !mask[source]) {
        return distances;
    }
    distances[source] = 0.0;

    let mut heap = BinaryHeap::new();
    heap.push(Frontier {
        distance: 0.0,
        node: source,
    });

    while let Some(Frontier { distance, node }) = heap.pop() {
        // A node can be pushed more than once; the first pop is the settled
        // distance and any later one is stale.
        if distance > distances[node] {
            continue;
        }
        for (neighbour, weight) in matrix.row(node).iter().enumerate() {
            if neighbour == node || *weight <= 0.0 {
                continue;
            }
            if subset.is_some_and(|mask| !mask[neighbour]) {
                continue;
            }
            let step = distance + matrix.weighting().path_cost(*weight) * cost_scale;
            if step < distances[neighbour] {
                distances[neighbour] = step;
                heap.push(Frontier {
                    distance: step,
                    node: neighbour,
                });
            }
        }
    }
    distances
}

/// Whole-graph summaries derived from an all-pairs distance matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathSummary {
    /// Mean distance over reachable ordered pairs, or `None` when none is.
    pub characteristic_path_length: Option<f64>,
    /// Fraction of ordered node pairs that are reachable.
    pub reachable_pair_fraction: f64,
    /// Mean reciprocal distance over ordered pairs, unreachable counted as zero.
    pub global_efficiency: f64,
}

/// Dimensioned path measures for a connectome of physical length costs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeanLengthPathMeasures {
    /// Mean length over reachable ordered region pairs.
    pub characteristic_path_length: Option<Length>,
    /// Fraction of ordered region pairs with a path.
    pub reachable_pair_fraction: f64,
    /// Mean reciprocal path length, with unreachable pairs contributing zero.
    pub global_efficiency: ReciprocalLength,
}

/// Compute typed path length and efficiency from MeanLength edge costs.
///
/// Traversal stores one row, and changes the internal length scale by an exact
/// power of two only when a simple path could otherwise overflow in millimetres.
///
/// # Errors
///
/// Returns [`ConnectomeError::NotMeanLength`] for strength-based weights or
/// [`ConnectomeError::PhysicalPathRange`] when an extreme range of positive
/// costs cannot be scaled exactly or the reported SI values cannot be represented.
pub fn mean_length_path_measures(
    matrix: &ConnectivityMatrix,
) -> Result<MeanLengthPathMeasures, ConnectomeError> {
    if matrix.weighting() != EdgeWeighting::MeanLength {
        return Err(ConnectomeError::NotMeanLength);
    }
    let n = matrix.region_count();
    let pairs = n.saturating_sub(1) * n;
    let (scale, smallest) = physical_cost_scale(matrix)?;
    if pairs == 0 || smallest.is_infinite() {
        return Ok(MeanLengthPathMeasures {
            characteristic_path_length: None,
            reachable_pair_fraction: 0.0,
            global_efficiency: ReciprocalLength::from_unit::<PerMeter>(0.0),
        });
    }
    let mut reachable = 0;
    let mut mean_distance = 0.0;
    let mut inverse_sum = 0.0;
    for i in 0..n {
        let row = dijkstra(matrix, i, None, scale);
        for (j, d) in row.into_iter().enumerate() {
            if i != j && d.is_finite() {
                reachable += 1;
                // The difference of two nonnegative distances is representable;
                // a sum of those distances need not be.
                mean_distance += (d - mean_distance) / pair_count_as_f64(reachable);
                // At least two terms have value 1 for the shortest edge of an
                // undirected graph. No individual reciprocal can overflow.
                inverse_sum += smallest / d;
            }
        }
    }
    let pair_count = pair_count_as_f64(pairs);
    let metres_per_scaled_unit = Millimeter::SCALE / scale;
    let mean_metres = mean_distance * metres_per_scaled_unit;
    let efficiency_per_metre = ((inverse_sum / pair_count) / metres_per_scaled_unit) / smallest;
    if !mean_metres.is_finite()
        || mean_metres == 0.0
        || !efficiency_per_metre.is_finite()
        || efficiency_per_metre == 0.0
    {
        return Err(ConnectomeError::PhysicalPathRange);
    }
    Ok(MeanLengthPathMeasures {
        characteristic_path_length: Some(Length::from_unit::<Meter>(mean_metres)),
        reachable_pair_fraction: pair_count_as_f64(reachable) / pair_count,
        global_efficiency: ReciprocalLength::from_unit::<PerMeter>(efficiency_per_metre),
    })
}

pub(super) fn checked_cost_scale(matrix: &ConnectivityMatrix) -> Result<f64, ConnectomeError> {
    if matrix.weighting().is_strength() {
        Ok(1.0)
    } else {
        physical_cost_scale(matrix).map(|(scale, _)| scale)
    }
}

fn physical_cost_scale(matrix: &ConnectivityMatrix) -> Result<(f64, f64), ConnectomeError> {
    let n = matrix.region_count();
    let mut minimum = f64::INFINITY;
    let mut maximum: f64 = 0.0;
    for i in 0..n {
        for (j, &weight) in matrix.row(i).iter().enumerate() {
            if i != j && weight > 0.0 {
                minimum = minimum.min(weight);
                maximum = maximum.max(weight);
            }
        }
    }
    // Keep a spare exponent so the last relaxation also fits: a path with
    // n-1 edges may be extended with one more edge before being discarded.
    let span = pair_count_as_f64(n.next_power_of_two()) * 2.0;
    let scale = if maximum > f64::MAX / span {
        span.recip()
    } else {
        1.0
    };
    let smallest = minimum * scale;
    if scale != 1.0 && !smallest.is_normal() {
        return Err(ConnectomeError::PhysicalPathRange);
    }
    Ok((scale, smallest))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "an allocatable dense matrix has fewer than 2^53 pairs in practice"
)]
fn pair_count_as_f64(count: usize) -> f64 {
    count as f64
}

/// Summarise an all-pairs distance matrix from [`all_pairs_shortest_paths`].
#[must_use]
pub fn summarise(distances: &[f64]) -> PathSummary {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "the matrix is square by construction, so its side is an exact integer square root"
    )]
    let n = (distances.len() as f64).sqrt().round() as usize;
    let pairs = n.saturating_sub(1) * n;
    if pairs == 0 {
        return PathSummary {
            characteristic_path_length: None,
            reachable_pair_fraction: 0.0,
            global_efficiency: 0.0,
        };
    }

    let mut reachable = 0_usize;
    let mut distance_total = 0.0;
    let mut reciprocal_total = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let distance = distances[i * n + j];
            if distance.is_finite() {
                reachable += 1;
                distance_total += distance;
                reciprocal_total += 1.0 / distance;
            }
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "pair counts stay far below f64's exact-integer range"
    )]
    let pair_count = pairs as f64;
    #[expect(
        clippy::cast_precision_loss,
        reason = "pair counts stay far below f64's exact-integer range"
    )]
    let reachable_count = reachable as f64;

    PathSummary {
        characteristic_path_length: (reachable > 0).then(|| distance_total / reachable_count),
        reachable_pair_fraction: reachable_count / pair_count,
        global_efficiency: reciprocal_total / pair_count,
    }
}

/// Local efficiency per node, in matrix-index order.
/// MeanLength results are in inverse millimetres; for strengths the result is
/// in the original weighting's units.
///
/// For node `i`, the global efficiency of the subgraph induced on `i`'s
/// neighbours with `i` itself removed. A node with fewer than two neighbours has
/// no pairs in its neighbourhood and therefore an efficiency of zero, which is
/// the limiting value rather than a missing one.
///
/// # Errors
///
/// Returns [`ConnectomeError::PhysicalPathRange`] if MeanLength costs or the
/// nonzero efficiency cannot be represented in the working or output scale.
pub fn local_efficiency(matrix: &ConnectivityMatrix) -> Result<Box<[f64]>, ConnectomeError> {
    let n = matrix.region_count();
    let scale = checked_cost_scale(matrix)?;
    (0..n)
        .map(|node| {
            let mut mask = vec![false; n];
            let mut neighbours = Vec::new();
            for (candidate, weight) in matrix.row(node).iter().enumerate() {
                if candidate != node && *weight > 0.0 {
                    mask[candidate] = true;
                    neighbours.push(candidate);
                }
            }
            if neighbours.len() < 2 {
                return Ok(0.0);
            }
            // The node itself is excluded from its own neighbourhood, so paths
            // between its neighbours must route around it. Including it would
            // make every neighbourhood trivially efficient — the node connects
            // to all of them by definition.
            let mut shortest = f64::INFINITY;
            let mut inverse_sum = 0.0;
            for source in &neighbours {
                let distances = dijkstra(matrix, *source, Some(&mask), scale);
                for target in &neighbours {
                    if source == target {
                        continue;
                    }
                    let distance = distances[*target];
                    if distance.is_finite() {
                        // Store reciprocal terms relative to the shortest path
                        // seen so far, so computing their average cannot overflow
                        // merely because an unnormalised reciprocal sum would.
                        if distance < shortest {
                            inverse_sum = inverse_sum * (distance / shortest) + 1.0;
                            shortest = distance;
                        } else {
                            inverse_sum += shortest / distance;
                        }
                    }
                }
            }
            let pairs = pair_count_as_f64(neighbours.len() * (neighbours.len() - 1));
            let value = ((inverse_sum / pairs) * scale) / shortest;
            if matrix.weighting() == EdgeWeighting::MeanLength
                && inverse_sum > 0.0
                && (!value.is_finite() || value == 0.0)
            {
                return Err(ConnectomeError::PhysicalPathRange);
            }
            Ok(value)
        })
        .collect()
}

/// Sizes of the graph's connected components, descending.
///
/// Computed by breadth-first traversal over the binary topology: whether two
/// nodes are in the same component depends on which edges exist, not on how
/// heavy they are.
#[must_use]
pub fn component_sizes(matrix: &ConnectivityMatrix) -> Box<[usize]> {
    let n = matrix.region_count();
    let mut visited = vec![false; n];
    let mut sizes = Vec::new();

    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut stack = vec![start];
        let mut size = 0_usize;
        while let Some(node) = stack.pop() {
            size += 1;
            for (neighbour, weight) in matrix.row(node).iter().enumerate() {
                if neighbour != node && *weight > 0.0 && !visited[neighbour] {
                    visited[neighbour] = true;
                    stack.push(neighbour);
                }
            }
        }
        sizes.push(size);
    }
    sizes.sort_unstable_by(|left, right| right.cmp(left));
    sizes.into_boxed_slice()
}

#[cfg(test)]
mod tests;

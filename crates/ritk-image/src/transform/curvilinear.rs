//! Shared outer-axis transform for a curvilinear image. The angular and radial
//! pair are already in physical space; only the outer rows use image affine.
use anyhow::{anyhow, Result};
use coeus_core::{ComputeBackend, Scalar};
use ritk_spatial::{Direction, Point};

use crate::types::Image;

impl<T: Scalar, B: ComputeBackend, const D: usize> Image<T, B, D> {
    pub(super) fn curvilinear_outer_weights(&self) -> [[f64; D]; D] {
        let mut weights = [[0.0; D]; D];
        for (c, row) in weights.iter_mut().enumerate().take(D - 2) {
            for (a, weight) in row.iter_mut().enumerate() {
                *weight = self.direction()[(c, a)] * self.spacing()[a];
            }
        }
        weights
    }

    pub(super) fn curvilinear_outer_forward(
        &self,
        weights: &[[f64; D]; D],
        index: &[f64; D],
        world: &mut [f64; D],
    ) {
        for (c, output) in world.iter_mut().enumerate().take(D - 2) {
            let displacement = weights[c]
                .iter()
                .zip(index)
                .map(|(w, i)| w * i)
                .sum::<f64>();
            *output = self.origin()[c] + displacement;
        }
    }

    pub(super) fn curvilinear_outer_inverse(&self) -> Result<Direction<D>> {
        let mut outer = Direction::identity();
        for r in 0..D - 2 {
            for c in 0..D - 2 {
                outer[(r, c)] = self.direction()[(r, c)];
            }
        }
        outer
            .try_inverse()
            .ok_or_else(|| anyhow!("curvilinear image outer direction is singular"))
    }

    /// The two innermost entries of `index` must already contain the polar
    /// indices. Solve for the physical outer displacements first, then divide
    /// by spacing so a small valid spacing does not affect the direction solve.
    pub(super) fn curvilinear_outer_recover(
        &self,
        weights: &[[f64; D]; D],
        inverse: &Direction<D>,
        world: &[f64; D],
        index: &mut [f64; D],
    ) {
        let outer = D - 2;
        let mut rhs = Point::<D>::origin();
        for c in 0..outer {
            rhs[c] = world[c] - self.origin()[c];
            for (a, &i) in index.iter().enumerate().skip(outer) {
                rhs[c] -= weights[c][a] * i;
            }
        }
        for c in 0..outer {
            index[c] =
                (0..outer).map(|a| inverse[(c, a)] * rhs[a]).sum::<f64>() / self.spacing()[c];
        }
    }
}

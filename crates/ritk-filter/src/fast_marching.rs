//! Fast-marching arrival-time solver (Eikonal equation).
//!
//! # Mathematical Specification
//!
//! Ports `itk::FastMarchingImageFilter`. Given a non-negative speed image `F`
//! and a set of trial (seed) points with initial arrival times, it solves the
//! Eikonal equation `‖∇T‖·F = 1` by ordered upwind propagation: a min-heap pops
//! the smallest tentative arrival time (which is then final), marks it *alive*,
//! and re-solves each non-alive neighbour.
//!
//! At a voxel the upwind quadratic is solved over the per-axis smallest alive
//! neighbour `u_a`, taken in increasing order while the running solution exceeds
//! `u_a`:
//!
//! ```text
//! Σ_a (1/spacing_a²)·(T − u_a)² = (normalization_factor / F)²
//! ```
//!
//! Because the popped value is final, heap tie-ordering cannot change the
//! result, so the arrival-time field is deterministic.
//! Internal arithmetic is `f64` (ITK's solver precision).
//! Voxels never reached keep the large sentinel value.

use ritk_image::tensor::Backend;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use ritk_image::Image;
use ritk_tensor_ops::{extract_vec_infallible, rebuild};

/// Sentinel for unreached / not-yet-computed voxels (ITK `m_LargeValue`).
const LARGE_VALUE: f64 = f32::MAX as f64;

use coeus_spatial::arrival;

/// Fast-marching arrival-time filter (`itk::FastMarchingImageFilter`).
#[derive(Debug, Clone)]
pub struct FastMarchingFilter {
    /// Trial (seed) points as `[z, y, x]` indices.
    pub trial_points: Vec<[usize; 3]>,
    /// Initial arrival time per trial point; empty ⇒ all `0.0`.
    pub initial_trial_values: Vec<f64>,
    /// Speed normalization factor (ITK default `1.0`).
    pub normalization_factor: f64,
    /// Stop once the smallest tentative arrival time exceeds this (ITK default ∞).
    pub stopping_value: f64,
}

impl Default for FastMarchingFilter {
    fn default() -> Self {
        Self {
            trial_points: Vec::new(),
            initial_trial_values: Vec::new(),
            normalization_factor: 1.0,
            stopping_value: f64::MAX / 2.0,
        }
    }
}

impl FastMarchingFilter {
    /// Construct with trial points (other fields default).
    pub fn new(trial_points: Vec<[usize; 3]>) -> Self {
        Self {
            trial_points,
            ..Self::default()
        }
    }

    /// Solve the arrival-time field for the given speed image.
    pub fn apply<B: Backend>(&self, speed: &Image<f32, B, 3>) -> Image<f32, B, 3> {
        let (spd, dims) = extract_vec_infallible(speed);
        rebuild(
            self.propagate(&spd, dims, speed.spacing().to_array()),
            dims,
            speed,
        )
    }

    /// Coeus-native counterpart to the legacy application method.
    pub fn apply_native<B>(
        &self,
        speed: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let (spd, dims) = ritk_tensor_ops::native::extract_image_vec(speed)?;
        let out = self.propagate(&spd, dims, speed.spacing().to_array());
        crate::native_support::rebuild_image(out, dims, speed, backend)
    }

    pub(super) fn propagate(&self, spd: &[f32], dims: [usize; 3], sp: [f64; 3]) -> Vec<f32> {
        let [nz, ny, nx] = dims;
        let n = nz * ny * nx;
        let nf = self.normalization_factor;

        let idx = |z: usize, y: usize, x: usize| (z * ny + y) * nx + x;
        let coords = |i: usize| {
            let z = i / (ny * nx);
            let r = i % (ny * nx);
            [z, r / nx, r % nx]
        };

        // 0 = far, 1 = trial, 2 = alive.
        let mut label = vec![0u8; n];
        let mut t = vec![LARGE_VALUE; n];
        // Min-heap on (arrival-time bits, index); arrival times are ≥ 0 so the
        // f64 bit pattern is monotonic, giving a correct min-heap via Reverse.
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();

        for (k, &[z, y, x]) in self.trial_points.iter().enumerate() {
            if z >= nz || y >= ny || x >= nx {
                continue;
            }
            let v = self.initial_trial_values.get(k).copied().unwrap_or(0.0);
            let i = idx(z, y, x);
            t[i] = v;
            label[i] = 1;
            heap.push(Reverse((v.to_bits(), i)));
        }

        // Only accepted samples participate in the local upwind equation.
        // An absent axis contributes no term, even at a singleton boundary.
        let solve = |i: usize, t: &[f64], label: &[u8]| {
            let speed = f64::from(spd[i]) / nf;
            if speed == 0.0 {
                return None;
            }
            let nodes = neighbours(coords(i), dims).map(|pair| {
                pair.into_iter()
                    .flatten()
                    .filter(|&j| label[j] == 2)
                    .map(|j| t[j])
                    .reduce(f64::min)
            });
            arrival(nodes, sp, speed)
        };

        while let Some(Reverse((bits, i))) = heap.pop() {
            if label[i] == 2 {
                continue; // outdated heap entry
            }
            let val = f64::from_bits(bits);
            if val > self.stopping_value {
                break;
            }
            label[i] = 2; // alive — `t[i]` is now final
            for ni in neighbours(coords(i), dims).into_iter().flatten().flatten() {
                if label[ni] == 2 {
                    continue;
                }
                if let Some(nv) = solve(ni, &t, &label).filter(|&nv| nv < t[ni]) {
                    t[ni] = nv;
                    label[ni] = 1;
                    heap.push(Reverse((nv.to_bits(), ni)));
                }
            }
        }
        // ITK solves in double precision and stores times in the input
        // sample format. Round once when constructing the output image.
        t.into_iter().map(|v| v as f32).collect()
    }
}

/// Return both neighbours on each axis in storage order. Map to a flat
/// index only after checking the corresponding coordinate.
#[inline]
pub(super) fn neighbours(p: [usize; 3], dims: [usize; 3]) -> [[Option<usize>; 2]; 3] {
    std::array::from_fn(|axis| {
        [-1, 1].map(|offset| {
            let mut q = p;
            q[axis] = q[axis].checked_add_signed(offset)?;
            (q[axis] < dims[axis]).then(|| (q[0] * dims[1] + q[1]) * dims[2] + q[2])
        })
    })
}

#[cfg(test)]
#[path = "tests_fast_marching.rs"]
mod tests_fast_marching;

//! Truncated SDF fusion, watertight 6-tetrahedra surface extraction, component filtering,
//! and visibility-checked full-resolution vertex color fusion.

use super::stereo::{in_subject_mask, DepthMap, SubjectRoi, WorkView};
use leto::Vector3;
use moirai_parallel::{for_each_chunk_triple_mut_enumerated_with, Parallel};
use std::collections::BTreeMap;

type GridCorner = (usize, usize, usize);
type EdgeMap = BTreeMap<(GridCorner, GridCorner), usize>;

/// Hard cap on TSDF voxel count to keep peak memory well under 2 GB.
const MAX_VOXELS: usize = 5_000_000;

/// Six congruent Kuhn tetrahedra partitioning a unit cube along main diagonal `(0, 6)`.
const TETS: [[usize; 4]; 6] = [
    [0, 5, 1, 6],
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
];

const CUBE_OFFSETS: [(usize, usize, usize); 8] = [
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
];

/// Truncated signed distance field integrated from consistent multi-view depth maps.
pub(super) struct TsdfVolume {
    pub origin: [f64; 3],
    pub voxel_mm: f64,
    pub dims: [usize; 3],
    pub tsdf: Vec<f32>,
    pub weight: Vec<f32>,
    pub support: Vec<u16>,
}

use super::tsdf_color::sample_depth_nearest_valid;
pub(super) use super::tsdf_color::{compact_mesh, filter_components, fuse_vertex_colors};

impl TsdfVolume {
    /// Allocate and integrate consistent multi-view depth maps into a bounded TSDF grid.
    pub(super) fn integrate(
        roi: &SubjectRoi,
        views: &[WorkView],
        depths: &[DepthMap],
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<Self, String> {
        let ext = [
            (roi.max[0] - roi.min[0]).max(10.0),
            (roi.max[1] - roi.min[1]).max(10.0),
            (roi.max[2] - roi.min[2]).max(10.0),
        ];
        let max_ext = ext[0].max(ext[1]).max(ext[2]);
        let mut voxel_mm = (max_ext / 160.0).clamp(1.5, 3.0);
        let mut dims = [
            (ext[0] / voxel_mm).ceil() as usize + 2,
            (ext[1] / voxel_mm).ceil() as usize + 2,
            (ext[2] / voxel_mm).ceil() as usize + 2,
        ];
        while dims[0] * dims[1] * dims[2] > MAX_VOXELS {
            voxel_mm *= 1.1;
            dims = [
                (ext[0] / voxel_mm).ceil() as usize + 2,
                (ext[1] / voxel_mm).ceil() as usize + 2,
                (ext[2] / voxel_mm).ceil() as usize + 2,
            ];
        }
        let origin = [
            roi.min[0] - voxel_mm,
            roi.min[1] - voxel_mm,
            roi.min[2] - voxel_mm,
        ];
        let trunc_mm = 3.5 * voxel_mm;
        let [nx, ny, nz] = dims;
        let slice_len = nx * ny;

        let total = slice_len * nz;
        let mut tsdf = vec![1.0f32; total];
        let mut weight = vec![0.0f32; total];
        let mut support = vec![0u16; total];
        let cancelled = std::sync::atomic::AtomicBool::new(false);

        // Preallocate once and fill each Z-slice directly (avoids 2× TSDF peak RAM).
        for_each_chunk_triple_mut_enumerated_with::<Parallel, _, _, _, _>(
            &mut tsdf,
            &mut weight,
            &mut support,
            slice_len,
            |iz, s_tsdf, s_weight, s_sup| {
                if cancelled.load(std::sync::atomic::Ordering::Relaxed) || cancel() {
                    cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                let wz = origin[2] + (iz as f64 + 0.5) * voxel_mm;
                for iy in 0..ny {
                    let wy = origin[1] + (iy as f64 + 0.5) * voxel_mm;
                    for ix in 0..nx {
                        let wx = origin[0] + (ix as f64 + 0.5) * voxel_mm;
                        let x_w = Vector3::new(wx, wy, wz);
                        let mut tsdf_sum = 0.0f64;
                        let mut w_sum = 0.0f64;
                        let mut sup = 0u16;
                        for (vi, view) in views.iter().enumerate() {
                            let pc = view.r * x_w + view.t;
                            if pc.z <= 10.0 {
                                continue;
                            }
                            let Some(uv) = view.intr.project(pc) else {
                                continue;
                            };
                            if !in_subject_mask(uv[0], uv[1], view.width as f64, view.height as f64)
                            {
                                continue;
                            }
                            let Some((z_meas, conf)) =
                                sample_depth_nearest_valid(&depths[vi], uv[0], uv[1])
                            else {
                                continue;
                            };
                            let sdf = z_meas as f64 - pc.z;
                            if sdf >= -trunc_mm {
                                let t_val = (sdf / trunc_mm).clamp(-1.0, 1.0);
                                let w = (conf as f64).max(0.25);
                                tsdf_sum += t_val * w;
                                w_sum += w;
                                if sdf.abs() <= trunc_mm {
                                    sup = sup.saturating_add(1);
                                }
                            }
                        }
                        if w_sum > 0.0 {
                            let idx = iy * nx + ix;
                            s_tsdf[idx] = (tsdf_sum / w_sum) as f32;
                            s_weight[idx] = w_sum as f32;
                            s_sup[idx] = sup;
                        }
                    }
                }
            },
        );
        if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("cancelled".into());
        }

        Ok(Self {
            origin,
            voxel_mm,
            dims,
            tsdf,
            weight,
            support,
        })
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.dims[1] + y) * self.dims[0] + x
    }

    #[inline]
    fn voxel_pos(&self, x: usize, y: usize, z: usize) -> [f64; 3] {
        [
            self.origin[0] + (x as f64 + 0.5) * self.voxel_mm,
            self.origin[1] + (y as f64 + 0.5) * self.voxel_mm,
            self.origin[2] + (z as f64 + 0.5) * self.voxel_mm,
        ]
    }

    /// Trilinear TSDF gradient (points from interior `< 0` toward exterior `> 0`).
    fn sample_tsdf(&self, p: [f64; 3]) -> Option<f64> {
        let fx = (p[0] - self.origin[0]) / self.voxel_mm - 0.5;
        let fy = (p[1] - self.origin[1]) / self.voxel_mm - 0.5;
        let fz = (p[2] - self.origin[2]) / self.voxel_mm - 0.5;
        if fx < 0.0
            || fy < 0.0
            || fz < 0.0
            || fx >= (self.dims[0].saturating_sub(1)) as f64
            || fy >= (self.dims[1].saturating_sub(1)) as f64
            || fz >= (self.dims[2].saturating_sub(1)) as f64
        {
            return None;
        }
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let z0 = fz.floor() as usize;
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let tz = fz - z0 as f64;
        let v =
            |dx: usize, dy: usize, dz: usize| self.tsdf[self.idx(x0 + dx, y0 + dy, z0 + dz)] as f64;
        let c00 = v(0, 0, 0) * (1.0 - tx) + v(1, 0, 0) * tx;
        let c10 = v(0, 1, 0) * (1.0 - tx) + v(1, 1, 0) * tx;
        let c01 = v(0, 0, 1) * (1.0 - tx) + v(1, 0, 1) * tx;
        let c11 = v(0, 1, 1) * (1.0 - tx) + v(1, 1, 1) * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        Some(c0 * (1.0 - tz) + c1 * tz)
    }

    fn outward_gradient(&self, p: [f64; 3]) -> Option<Vector3<f64>> {
        let h = 0.5 * self.voxel_mm;
        let gx =
            self.sample_tsdf([p[0] + h, p[1], p[2]])? - self.sample_tsdf([p[0] - h, p[1], p[2]])?;
        let gy =
            self.sample_tsdf([p[0], p[1] + h, p[2]])? - self.sample_tsdf([p[0], p[1] - h, p[2]])?;
        let gz =
            self.sample_tsdf([p[0], p[1], p[2] + h])? - self.sample_tsdf([p[0], p[1], p[2] - h])?;
        let g = Vector3::new(gx, gy, gz);
        (g.norm_squared() > 1e-12).then_some(g)
    }

    /// Extract watertight, outward-oriented, supported-only triangles via 6-tetrahedra
    /// Kuhn decomposition of the TSDF volume.
    pub(super) fn extract_supported_mesh(
        &self,
        min_support: usize,
    ) -> (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>) {
        let [nx, ny, nz] = self.dims;
        if nx < 2 || ny < 2 || nz < 2 {
            return (Vec::new(), Vec::new(), Vec::new());
        }

        let mut vertices: Vec<[f64; 3]> = Vec::new();
        let mut support: Vec<usize> = Vec::new();
        let mut faces: Vec<[usize; 3]> = Vec::new();
        let mut edge_map: EdgeMap = BTreeMap::new();

        for iz in 0..(nz - 1) {
            for iy in 0..(ny - 1) {
                for ix in 0..(nx - 1) {
                    let mut corners = [(0usize, 0usize, 0usize); 8];
                    let mut vals = [0.0f32; 8];
                    let mut measured = true;
                    for (k, &(dx, dy, dz)) in CUBE_OFFSETS.iter().enumerate() {
                        let c = (ix + dx, iy + dy, iz + dz);
                        let i = self.idx(c.0, c.1, c.2);
                        if self.weight[i] <= 0.0 {
                            measured = false;
                            break;
                        }
                        corners[k] = c;
                        vals[k] = self.tsdf[i];
                    }
                    if !measured {
                        continue;
                    }

                    for tet in &TETS {
                        let mut ins = [0usize; 4];
                        let mut outs = [0usize; 4];
                        let mut n_in = 0usize;
                        let mut n_out = 0usize;
                        for &ci in tet {
                            if vals[ci] < 0.0 {
                                ins[n_in] = ci;
                                n_in += 1;
                            } else {
                                outs[n_out] = ci;
                                n_out += 1;
                            }
                        }
                        if n_in == 0 || n_out == 0 {
                            continue;
                        }
                        if n_in == 1 {
                            let i0 = corners[ins[0]];
                            let a = self.edge_vertex(
                                i0,
                                corners[outs[0]],
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            let b = self.edge_vertex(
                                i0,
                                corners[outs[1]],
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            let c = self.edge_vertex(
                                i0,
                                corners[outs[2]],
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            self.push_oriented_tri(
                                a,
                                b,
                                c,
                                min_support,
                                &vertices,
                                &support,
                                &mut faces,
                            );
                        } else if n_in == 3 {
                            let o0 = corners[outs[0]];
                            let a = self.edge_vertex(
                                o0,
                                corners[ins[0]],
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            let b = self.edge_vertex(
                                o0,
                                corners[ins[1]],
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            let c = self.edge_vertex(
                                o0,
                                corners[ins[2]],
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            self.push_oriented_tri(
                                a,
                                b,
                                c,
                                min_support,
                                &vertices,
                                &support,
                                &mut faces,
                            );
                        } else {
                            let i0 = corners[ins[0]];
                            let i1 = corners[ins[1]];
                            let o0 = corners[outs[0]];
                            let o1 = corners[outs[1]];
                            let v00 = self.edge_vertex(
                                i0,
                                o0,
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            let v01 = self.edge_vertex(
                                i0,
                                o1,
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            let v11 = self.edge_vertex(
                                i1,
                                o1,
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            let v10 = self.edge_vertex(
                                i1,
                                o0,
                                &mut vertices,
                                &mut support,
                                &mut edge_map,
                            );
                            self.push_oriented_tri(
                                v00,
                                v01,
                                v11,
                                min_support,
                                &vertices,
                                &support,
                                &mut faces,
                            );
                            self.push_oriented_tri(
                                v00,
                                v11,
                                v10,
                                min_support,
                                &vertices,
                                &support,
                                &mut faces,
                            );
                        }
                    }
                }
            }
        }

        // Compact unreferenced vertices (e.g., dropped due to insufficient support).
        compact_mesh(vertices, faces, support)
    }

    fn edge_vertex(
        &self,
        c0: (usize, usize, usize),
        c1: (usize, usize, usize),
        vertices: &mut Vec<[f64; 3]>,
        support: &mut Vec<usize>,
        edge_map: &mut EdgeMap,
    ) -> usize {
        let key = if c0 < c1 { (c0, c1) } else { (c1, c0) };
        if let Some(&vid) = edge_map.get(&key) {
            return vid;
        }
        let i0 = self.idx(key.0 .0, key.0 .1, key.0 .2);
        let i1 = self.idx(key.1 .0, key.1 .1, key.1 .2);
        let v0 = self.tsdf[i0] as f64;
        let v1 = self.tsdf[i1] as f64;
        let denom = v0 - v1;
        let t = if denom.abs() > 1e-9 {
            (v0 / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let p0 = self.voxel_pos(key.0 .0, key.0 .1, key.0 .2);
        let p1 = self.voxel_pos(key.1 .0, key.1 .1, key.1 .2);
        let pos = [
            p0[0] + (p1[0] - p0[0]) * t,
            p0[1] + (p1[1] - p0[1]) * t,
            p0[2] + (p1[2] - p0[2]) * t,
        ];
        let s0 = self.support[i0] as f64;
        let s1 = self.support[i1] as f64;
        let sup = (s0 * (1.0 - t) + s1 * t).floor().max(0.0) as usize;
        let vid = vertices.len();
        vertices.push(pos);
        support.push(sup);
        edge_map.insert(key, vid);
        vid
    }

    fn push_oriented_tri(
        &self,
        a: usize,
        b: usize,
        c: usize,
        min_support: usize,
        vertices: &[[f64; 3]],
        support: &[usize],
        faces: &mut Vec<[usize; 3]>,
    ) {
        if a == b || b == c || a == c {
            return;
        }
        if support[a] < min_support || support[b] < min_support || support[c] < min_support {
            return;
        }
        let pa = Vector3::from(vertices[a]);
        let pb = Vector3::from(vertices[b]);
        let pc = Vector3::from(vertices[c]);
        let n = (pb - pa).cross(pc - pa);
        if n.norm_squared() <= 1e-12 {
            return;
        }
        let mid = (pa + pb + pc) / 3.0;
        let mut bb = b;
        let mut cc = c;
        if let Some(g) = self.outward_gradient([mid.x, mid.y, mid.z])
            && n.dot(g) < 0.0
        {
            std::mem::swap(&mut bb, &mut cc);
        }
        faces.push([a, bb, cc]);
    }
}

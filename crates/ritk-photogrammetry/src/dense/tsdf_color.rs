//! Mesh compaction, component filtering, normal computation, and vertex color fusion.

use super::stereo::{in_subject_mask, CameraModel, DepthMap, WorkView};
use crate::raster::RgbImage;
use crate::Dense;
use leto::Vector3;
use moirai_parallel::{map_collect_index_with_state, Parallel};

pub(super) fn sample_depth_nearest_valid(dm: &DepthMap, u: f64, v: f64) -> Option<(f32, f32)> {
    let px = u - 0.5;
    let py = v - 0.5;
    if px < 0.0
        || py < 0.0
        || px > (dm.width.saturating_sub(1)) as f64
        || py > (dm.height.saturating_sub(1)) as f64
    {
        return None;
    }
    let x0 = px.floor() as usize;
    let y0 = py.floor() as usize;
    let x1 = (x0 + 1).min(dm.width - 1);
    let y1 = (y0 + 1).min(dm.height - 1);
    let mut best: Option<(f64, f32, f32)> = None;
    for (sx, sy) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
        let i = sy * dm.width + sx;
        let z = dm.depth_z[i];
        if z <= 0.0 {
            continue;
        }
        let d2 = (sx as f64 - px).powi(2) + (sy as f64 - py).powi(2);
        if best.is_none_or(|(bd, _, _)| d2 < bd) {
            best = Some((d2, z, dm.conf[i]));
        }
    }
    best.map(|(_, z, c)| (z, c))
}

pub(super) fn compact_mesh(
    vertices: Vec<[f64; 3]>,
    faces: Vec<[usize; 3]>,
    support: Vec<usize>,
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>) {
    let mut remap = vec![usize::MAX; vertices.len()];
    let mut new_v = Vec::new();
    let mut new_s = Vec::new();
    let mut new_f = Vec::with_capacity(faces.len());
    for tri in faces {
        let mut out = [0usize; 3];
        for k in 0..3 {
            let old = tri[k];
            if remap[old] == usize::MAX {
                remap[old] = new_v.len();
                new_v.push(vertices[old]);
                new_s.push(support[old]);
            }
            out[k] = remap[old];
        }
        new_f.push(out);
    }
    (new_v, new_f, new_s)
}

/// Keep the largest connected surface component and substantial secondary components
/// (`>= 10%` of largest and `>= 16` triangles), removing isolated floating fragments.
pub(super) fn filter_components(
    vertices: Vec<[f64; 3]>,
    faces: Vec<[usize; 3]>,
    support: Vec<usize>,
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>) {
    let nv = vertices.len();
    if faces.is_empty() || nv == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut parent: Vec<usize> = (0..nv).collect();
    let find = |p: &mut [usize], mut x: usize| -> usize {
        while p[x] != x {
            let g = p[p[x]];
            p[x] = g;
            x = g;
        }
        x
    };
    for tri in &faces {
        let ra = find(&mut parent, tri[0]);
        let rb = find(&mut parent, tri[1]);
        if ra != rb {
            parent[rb] = ra;
        }
        let r1 = find(&mut parent, tri[0]);
        let rc = find(&mut parent, tri[2]);
        if r1 != rc {
            parent[rc] = r1;
        }
    }
    let mut counts = vec![0usize; nv];
    for tri in &faces {
        let r = find(&mut parent, tri[0]);
        counts[r] += 1;
    }
    let largest = counts.iter().copied().max().unwrap_or(0);
    let min_keep = (largest / 10).max(16).min(largest);
    let kept_faces: Vec<[usize; 3]> = faces
        .into_iter()
        .filter(|tri| counts[find(&mut parent, tri[0])] >= min_keep)
        .collect();
    compact_mesh(vertices, kept_faces, support)
}

fn sample_rgb_bilinear(img: &RgbImage, u: f64, v: f64) -> Option<[f32; 3]> {
    let px = u - 0.5;
    let py = v - 0.5;
    let w = img.width() as usize;
    let h = img.height() as usize;
    if w == 0
        || h == 0
        || !px.is_finite()
        || !py.is_finite()
        || px < 0.0
        || py < 0.0
        || px > (w - 1) as f64
        || py > (h - 1) as f64
    {
        return None;
    }
    let x0 = px.floor() as usize;
    let y0 = py.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (px - x0 as f64) as f32;
    let fy = (py - y0 as f64) as f32;
    let raw = img.as_raw();
    let get = |x: usize, y: usize| -> [f32; 3] {
        let off = (y * w + x) * 3;
        [raw[off] as f32, raw[off + 1] as f32, raw[off + 2] as f32]
    };
    let c00 = get(x0, y0);
    let c10 = get(x1, y0);
    let c01 = get(x0, y1);
    let c11 = get(x1, y1);
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let top = c00[ch] + (c10[ch] - c00[ch]) * fx;
        let bot = c01[ch] + (c11[ch] - c01[ch]) * fx;
        out[ch] = top + (bot - top) * fy;
    }
    Some(out)
}

fn compute_vertex_normals(vertices: &[[f64; 3]], faces: &[[usize; 3]]) -> Vec<Vector3<f64>> {
    let mut normals = vec![Vector3::zeros(); vertices.len()];
    for tri in faces {
        let pa = Vector3::from(vertices[tri[0]]);
        let pb = Vector3::from(vertices[tri[1]]);
        let pc = Vector3::from(vertices[tri[2]]);
        let n = (pb - pa).cross(pc - pa);
        normals[tri[0]] += n;
        normals[tri[1]] += n;
        normals[tri[2]] += n;
    }
    for n in &mut normals {
        let len = n.norm();
        if len > 1e-12 {
            *n /= len;
        }
    }
    normals
}

/// Fuse full-resolution vertex colors from visible, unoccluded camera views with MAD outlier rejection.
pub(super) fn fuse_vertex_colors(
    vertices: &[[f64; 3]],
    faces: &[[usize; 3]],
    support: Vec<usize>,
    images: &[RgbImage],
    views: &[WorkView],
    depths: &[DepthMap],
    full_intr: CameraModel,
    voxel_mm: f64,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Dense, String> {
    let normals = compute_vertex_normals(vertices, faces);
    let occ_tol = 2.5 * voxel_mm;

    let colors_res: Vec<Result<[u8; 3], String>> =
        map_collect_index_with_state::<Parallel, _, _, _, _>(
            vertices.len(),
            || {
                (
                    Vec::<([f32; 3], f32, f32)>::new(),
                    Vec::<bool>::new(),
                    Vec::<f32>::new(),
                    Vec::<f32>::new(),
                )
            },
            |(samples, use_mask, lumas, devs), vi| {
                let pos = vertices[vi];
                let nrm = normals[vi];
                if cancel() {
                    return Err("cancelled".into());
                }
                let x_w = Vector3::from(pos);
                samples.clear();
                for (vi, view) in views.iter().enumerate() {
                    let to_cam = view.center - x_w;
                    let dist = to_cam.norm();
                    if dist <= 1e-6 {
                        continue;
                    }
                    let cos_theta = nrm.dot(to_cam / dist);
                    if cos_theta <= 0.25 {
                        continue;
                    }
                    let pc = view.r * x_w + view.t;
                    if pc.z <= 10.0 {
                        continue;
                    }
                    let Some(uv_full) = full_intr.project(pc) else {
                        continue;
                    };
                    let full_img = &images[view.orig_index];
                    if !in_subject_mask(
                        uv_full[0],
                        uv_full[1],
                        full_img.width() as f64,
                        full_img.height() as f64,
                    ) {
                        continue;
                    }
                    // Check occlusion against working depth map.
                    if let Some(uv_w) = view.intr.project(pc)
                        && let Some((z_map, _)) =
                            sample_depth_nearest_valid(&depths[vi], uv_w[0], uv_w[1])
                        && pc.z > z_map as f64 + occ_tol
                    {
                        continue;
                    }
                    if let Some(rgb) = sample_rgb_bilinear(full_img, uv_full[0], uv_full[1]) {
                        let luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
                        let weight = (cos_theta * cos_theta) as f32;
                        samples.push((rgb, luma, weight));
                    }
                }

                if samples.is_empty() {
                    return Ok([140, 140, 140]);
                }

                use_mask.clear();
                use_mask.resize(samples.len(), true);
                if samples.len() >= 3 {
                    lumas.clear();
                    lumas.extend(samples.iter().map(|s| s.1));
                    lumas.sort_by(f32::total_cmp);
                    let med = lumas[lumas.len() / 2];
                    devs.clear();
                    devs.extend(lumas.iter().map(|&l| (l - med).abs()));
                    devs.sort_by(f32::total_cmp);
                    let mad = devs[devs.len() / 2];
                    let tol = (2.0 * mad).max(25.0);
                    for (i, &(_, l, _)) in samples.iter().enumerate() {
                        use_mask[i] = (l - med).abs() <= tol;
                    }
                    if !use_mask.iter().any(|&v| v) {
                        use_mask.fill(true);
                    }
                }

                let mut r_sum = 0.0f32;
                let mut g_sum = 0.0f32;
                let mut b_sum = 0.0f32;
                let mut w_sum = 0.0f32;
                for (i, &(rgb, _, w)) in samples.iter().enumerate() {
                    if use_mask[i] {
                        r_sum += rgb[0] * w;
                        g_sum += rgb[1] * w;
                        b_sum += rgb[2] * w;
                        w_sum += w;
                    }
                }
                if w_sum <= 1e-6 {
                    return Ok([140, 140, 140]);
                }
                Ok([
                    (r_sum / w_sum).round().clamp(0.0, 255.0) as u8,
                    (g_sum / w_sum).round().clamp(0.0, 255.0) as u8,
                    (b_sum / w_sum).round().clamp(0.0, 255.0) as u8,
                ])
            },
        );

    let colors: Vec<[u8; 3]> = colors_res.into_iter().collect::<Result<Vec<_>, _>>()?;
    Ok(Dense {
        stereo_pairs: 0,
        vertices: vertices.to_vec(),
        faces: faces.to_vec(),
        colors,
        support,
    })
}

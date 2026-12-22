//! Multiview dense patch stereo, geometric consistency filtering, TSDF fusion,
//! watertight supported-only surface extraction, and full-resolution vertex color fusion.

mod stereo;
mod stereo_filter;
mod stereo_match;
mod tsdf;
mod tsdf_color;

use crate::raster::RgbImage;
use crate::sfm::Solution;
use stereo::{
    build_gamma_lut, estimate_depth_maps, filter_consistent_depths, select_neighbors, CameraModel,
    SubjectRoi, WorkView,
};
use tsdf::{filter_components, fuse_vertex_colors, TsdfVolume};

/// Reconstructed dense metric surface mesh with per-vertex colors and view support counts.
#[derive(Debug, Clone)]
pub struct Dense {
    /// Number of calibrated stereo pairs used in depth estimation.
    pub stereo_pairs: usize,
    /// Reconstructed mesh vertices in world millimeters.
    pub vertices: Vec<[f64; 3]>,
    /// Outward-oriented triangle vertex index triples.
    pub faces: Vec<[usize; 3]>,
    /// Fused per-vertex RGB colors.
    pub colors: Vec<[u8; 3]>,
    /// Per-vertex multi-view support counts.
    pub support: Vec<usize>,
}

/// Reconstruct and color-fuse a dense metric surface from calibrated RGB photographs.
///
/// Expects `solution` to already be scaled into millimeters with world-to-camera poses
/// aligned to `images`. Rejects featureless background sheets, bottom hand clutter,
/// inconsistent depths, and unsupported boundary triangles.
pub fn fuse(
    images: &[RgbImage],
    solution: &Solution,
    center: [f64; 2],
    cancel: &(dyn Fn() -> bool + Sync),
    progress: &dyn Fn(&str),
) -> Result<Dense, String> {
    if cancel() {
        return Err("cancelled".into());
    }
    if images.len() != solution.cameras.len() {
        return Err(format!(
            "Image count ({}) does not match solution camera count ({})",
            images.len(),
            solution.cameras.len()
        ));
    }
    if !solution.focal.is_finite() || solution.focal <= 1.0 {
        return Err("Solution focal length must be finite and > 1.0 px".into());
    }
    if !solution.k1.is_finite() || solution.k1.abs() > 0.45 {
        return Err("Solution radial distortion k1 is out of valid range".into());
    }
    if !center[0].is_finite() || !center[1].is_finite() {
        return Err("Principal point center must be finite".into());
    }
    if images.is_empty() {
        return Err("Dense reconstruction requires non-empty images".into());
    }

    let first_dims = images[0].dimensions();
    if first_dims.0 < 16 || first_dims.1 < 16 {
        return Err("Input images are too small for patch stereo".into());
    }
    if images.iter().any(|im| im.dimensions() != first_dims) {
        return Err("All input images must share identical dimensions".into());
    }

    let full_intr = CameraModel {
        focal: solution.focal,
        k1: solution.k1,
        cx: center[0],
        cy: center[1],
    };

    let roi = SubjectRoi::from_solution(solution)?;
    let gamma_lut = build_gamma_lut();

    progress("Preparing working stereo views");
    let mut views = Vec::new();
    for (idx, (img, cam_opt)) in images.iter().zip(solution.cameras.iter()).enumerate() {
        if cancel() {
            return Err("cancelled".into());
        }
        if let Some(cam) = cam_opt.as_ref() {
            views.push(WorkView::from_rgb(idx, img, cam, full_intr, &gamma_lut));
        }
    }
    if views.len() < 2 {
        return Err("Dense reconstruction requires at least 2 registered cameras".into());
    }

    progress("Selecting calibrated stereo neighbors");
    let neighbors = select_neighbors(&views, roi.center);

    progress("Estimating multi-view ZNCC depth maps");
    let raw_depths = estimate_depth_maps(&views, &neighbors, &roi, cancel)?;

    progress("Filtering geometrically consistent depths");
    let consistent_depths = filter_consistent_depths(&views, &neighbors, &raw_depths, cancel)?;
    // Retire two full f32 maps per view before allocating the volume.
    drop(raw_depths);

    progress("Integrating truncated SDF volume");
    let volume = TsdfVolume::integrate(&roi, &views, &consistent_depths, cancel)?;

    progress("Extracting supported surface triangles");
    let min_support = if views.len() >= 6 { 3 } else { 2 };
    let (raw_v, raw_f, raw_s) = volume.extract_supported_mesh(min_support);
    let voxel_mm = volume.voxel_mm;
    drop(volume);
    let (vertices, faces, support) = filter_components(raw_v, raw_f, raw_s);
    if vertices.is_empty() || faces.is_empty() {
        return Err("No supported dense surface geometry recovered".into());
    }

    progress("Fusing full-resolution vertex colors");
    let mut dense = fuse_vertex_colors(
        &vertices,
        &faces,
        support,
        images,
        &views,
        &consistent_depths,
        full_intr,
        voxel_mm,
        cancel,
    )?;
    dense.stereo_pairs = neighbors
        .iter()
        .enumerate()
        .flat_map(|(i, js)| js.iter().map(move |&j| (i.min(j), i.max(j))))
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    Ok(dense)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfm::Camera;
    use leto::{FixedMatrix, Vector3};

    fn look_at(eye: Vector3<f64>, target: Vector3<f64>) -> Camera {
        let z = (target - eye).normalize();
        let x = z.cross(Vector3::z()).normalize();
        let y = z.cross(x).normalize();
        let r = FixedMatrix::from_rows([x.into_array(), y.into_array(), z.into_array()]);
        Camera::from_leto(r, -(r * eye))
    }

    fn sphere_albedo(n: Vector3<f64>) -> [u8; 3] {
        // Textured light cream head, dark equatorial fabric band, and gray side patch.
        let checker = (((n.x * 16.0).sin() * (n.y * 16.0).sin() * (n.z * 16.0).sin()) > 0.0) as i32;
        let mod_tex = (checker * 2 - 1) * 24;
        let base = if n.z.abs() < 0.22 {
            [38, 38, 42] // dark fabric band
        } else if n.x > 0.45 {
            [140, 144, 148] // gray housing-like patch
        } else {
            [218, 204, 184] // light cream head
        };
        [
            (base[0] + mod_tex).clamp(0, 255) as u8,
            (base[1] + mod_tex).clamp(0, 255) as u8,
            (base[2] + mod_tex).clamp(0, 255) as u8,
        ]
    }

    fn render_synthetic_sphere(
        w: u32,
        h: u32,
        cam: &Camera,
        intr: CameraModel,
        radius: f64,
        view_seed: usize,
    ) -> RgbImage {
        let r_t = cam.rotation_leto().transpose();
        let eye = -(r_t * cam.translation_leto());
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let fy = y as f64 / h as f64;
                if fy >= 0.72 {
                    // Bottom hand clutter.
                    img.put_pixel(x, y, [195, 130, 105]);
                    continue;
                }
                let px = x as f64 + 0.5;
                let py = y as f64 + 0.5;
                let Some(ray_cam) = intr.unproject_ray_cam([px, py]) else {
                    continue;
                };
                let dir = (r_t * ray_cam).normalize();
                let b = eye.dot(dir);
                let c = eye.dot(eye) - radius * radius;
                let disc = b * b - c;
                if disc >= 0.0 {
                    let t = -b - disc.sqrt();
                    if t > 10.0 {
                        let hit = eye + dir * t;
                        let n = hit.normalize();
                        img.put_pixel(x, y, sphere_albedo(n));
                        continue;
                    }
                }
                // Changing white-sheet cluttered background per view.
                let stripe =
                    ((x as usize + view_seed * 17) / 14 + (y as usize + view_seed * 9) / 18) % 2;
                let bg = if stripe == 0 {
                    [242, 240, 236]
                } else {
                    [224, 226, 230]
                };
                img.put_pixel(x, y, bg);
            }
        }
        img
    }

    #[test]
    fn reconstructs_textured_sphere_with_moving_background_and_hand_clutter() {
        let w = 240u32;
        let h = 320u32;
        let center = [120.0, 160.0];
        let focal = 360.0;
        let radius = 90.0;
        let intr = CameraModel {
            focal,
            k1: 0.0,
            cx: center[0],
            cy: center[1],
        };

        let n_views = 12usize;
        let mut cameras = Vec::with_capacity(n_views);
        let mut images = Vec::with_capacity(n_views);
        for i in 0..n_views {
            let az = (i as f64 / n_views as f64) * std::f64::consts::TAU;
            let el = (12.0 * (az * 2.0).sin()).to_radians();
            let eye = Vector3::new(
                420.0 * el.cos() * az.cos(),
                420.0 * el.cos() * az.sin(),
                420.0 * el.sin() - 25.0,
            );
            let cam = look_at(eye, Vector3::new(0.0, 0.0, -15.0));
            images.push(render_synthetic_sphere(w, h, &cam, intr, radius, i));
            cameras.push(Some(cam));
        }

        let mut points = Vec::new();
        for i in 0..48usize {
            let z = -radius * 0.8 + (i as f64 / 47.0) * (1.6 * radius);
            let r_xy = (radius * radius - z * z).max(0.0).sqrt();
            let ang = i as f64 * 2.399_963;
            points.push(Some([r_xy * ang.cos(), r_xy * ang.sin(), z]));
        }

        let solution = Solution {
            cameras,
            points,
            focal,
            k1: 0.0,
            median_px: 0.3,
        };
        let Ok(dense) = fuse(&images, &solution, center, &|| false, &|_| {}) else {
            panic!("expected dense reconstruction of synthetic sphere");
        };
        assert!(!dense.vertices.is_empty());
        assert!(!dense.faces.is_empty());
        assert_eq!(dense.vertices.len(), dense.colors.len());
        assert_eq!(dense.vertices.len(), dense.support.len());

        let mut rad_errs: Vec<f64> = dense
            .vertices
            .iter()
            .map(|&p| (Vector3::<f64>::from(p).norm() - radius).abs())
            .collect();
        rad_errs.sort_by(f64::total_cmp);
        assert!(
            rad_errs[rad_errs.len() / 2] < 6.0,
            "median radial error={}",
            rad_errs[rad_errs.len() / 2]
        );
        let max_r = dense
            .vertices
            .iter()
            .map(|&p| Vector3::<f64>::from(p).norm())
            .fold(0.0f64, f64::max);
        assert!(max_r < 120.0, "background/hand leaked: max_r={max_r}");

        let mut outward = 0usize;
        for tri in &dense.faces {
            let pa = Vector3::<f64>::from(dense.vertices[tri[0]]);
            let pb = Vector3::<f64>::from(dense.vertices[tri[1]]);
            let pc = Vector3::<f64>::from(dense.vertices[tri[2]]);
            let n = (pb - pa).cross(pc - pa);
            let mid = (pa + pb + pc) / 3.0;
            if n.dot(mid) > 0.0 {
                outward += 1;
            }
        }
        assert!(
            outward * 100 >= dense.faces.len() * 90,
            "outward faces={outward}/{}",
            dense.faces.len()
        );

        let mut top_luma = Vec::new();
        let mut band_luma = Vec::new();
        for (&p, &c) in dense.vertices.iter().zip(dense.colors.iter()) {
            let l = 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64;
            let n = Vector3::<f64>::from(p).normalize();
            if n.z > 0.55 {
                top_luma.push(l);
            } else if n.z.abs() < 0.15 {
                band_luma.push(l);
            }
        }
        if !top_luma.is_empty() && !band_luma.is_empty() {
            let mt = top_luma.iter().sum::<f64>() / top_luma.len() as f64;
            let mb = band_luma.iter().sum::<f64>() / band_luma.len() as f64;
            assert!(
                mt > mb + 50.0,
                "expected bright top ({mt}) > dark band ({mb})"
            );
        }
    }

    #[test]
    fn marching_tetrahedra_emits_only_supported_outward_triangles() {
        let dims = [20usize, 20, 20];
        let total = dims[0] * dims[1] * dims[2];
        let voxel_mm = 2.0;
        let origin = [-20.0, -20.0, -20.0];
        let mut tsdf = vec![1.0f32; total];
        let mut weight = vec![1.0f32; total];
        let mut support = vec![0u16; total];
        let radius = 10.0;

        for iz in 0..dims[2] {
            for iy in 0..dims[1] {
                for ix in 0..dims[0] {
                    let i = (iz * dims[1] + iy) * dims[0] + ix;
                    let x = origin[0] + (ix as f64 + 0.5) * voxel_mm;
                    let y = origin[1] + (iy as f64 + 0.5) * voxel_mm;
                    let z = origin[2] + (iz as f64 + 0.5) * voxel_mm;
                    let r = (x * x + y * y + z * z).sqrt();
                    tsdf[i] = ((r - radius) / 6.0).clamp(-1.0, 1.0) as f32;
                    if z >= 0.0 {
                        support[i] = 4;
                    } else {
                        support[i] = 0;
                        weight[i] = 0.0;
                    }
                }
            }
        }
        let vol = TsdfVolume {
            origin,
            voxel_mm,
            dims,
            tsdf,
            weight,
            support,
        };
        let (v, f, s) = vol.extract_supported_mesh(3);
        assert!(!v.is_empty() && !f.is_empty());
        assert!(s.iter().all(|&c| c >= 3));
        assert!(v.iter().all(|p| p[2] >= -voxel_mm));
        for tri in &f {
            let pa = Vector3::<f64>::from(v[tri[0]]);
            let pb = Vector3::<f64>::from(v[tri[1]]);
            let pc = Vector3::<f64>::from(v[tri[2]]);
            let n = (pb - pa).cross(pc - pa);
            let mid = (pa + pb + pc) / 3.0;
            assert!(n.dot(mid) > 0.0);
        }
    }

    #[test]
    fn rejects_invalid_inputs_and_respects_cancellation() {
        let img = RgbImage::new(32, 32);
        let sol = Solution {
            cameras: vec![None, None],
            points: Vec::new(),
            focal: 100.0,
            k1: 0.0,
            median_px: 0.0,
        };
        assert!(fuse(
            &[img.clone(), img.clone()],
            &sol,
            [16.0, 16.0],
            &|| true,
            &|_| {}
        )
        .is_err());
        assert!(fuse(
            std::slice::from_ref(&img),
            &sol,
            [16.0, 16.0],
            &|| false,
            &|_| {}
        )
        .is_err());
        assert!(fuse(&[img.clone(), img], &sol, [16.0, 16.0], &|| false, &|_| {}).is_err());
    }
}

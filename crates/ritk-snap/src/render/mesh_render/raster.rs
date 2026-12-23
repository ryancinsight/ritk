//! CPU triangle projection and depth-tested rasterization.

use super::{compute_face_normal, phong_shade, DirectionalLight, MeshCamera, PhongMaterial};
use crate::render::U8_MAX_F32;

/// Transform a world-space point into homogeneous clip space.
fn clip_point(p: [f32; 3], mvp: &[f32; 16]) -> [f32; 4] {
    let x = mvp[0] * p[0] + mvp[4] * p[1] + mvp[8] * p[2] + mvp[12];
    let y = mvp[1] * p[0] + mvp[5] * p[1] + mvp[9] * p[2] + mvp[13];
    let z = mvp[2] * p[0] + mvp[6] * p[1] + mvp[10] * p[2] + mvp[14];
    let w = mvp[3] * p[0] + mvp[7] * p[1] + mvp[11] * p[2] + mvp[15];
    [x, y, z, w]
}

fn project([x, y, z, w]: [f32; 4]) -> (f32, f32, f32, f32) {
    if w.abs() < 1e-10 {
        return (x, y, z, w);
    }
    (x / w, y / w, z / w, w)
}

/// Rasterize one triangle into the color/z buffers.
#[expect(clippy::too_many_arguments, reason = "ratchet RITK-LINT-1")]
#[inline(always)]
pub(super) fn rasterize_triangle(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    mvp: &[f32; 16],
    camera: &MeshCamera,
    material: &PhongMaterial,
    lights: &[DirectionalLight],
    w: usize,
    h: usize,
    color_buf: &mut [u8],
    z_buf: &mut [f32],
    double_sided: bool,
) {
    let clip = [
        clip_point(p0, mvp),
        clip_point(p1, mvp),
        clip_point(p2, mvp),
    ];
    // Fixed triangle arity keeps all three projections in the hot path.
    // Both paths use the original world positions for the face normal.
    let mut draw = |[a, b, c]: [[f32; 4]; 3]| {
        rasterize_projected(
            [p0, p1, p2],
            [project(a), project(b), project(c)],
            camera,
            material,
            lights,
            w,
            h,
            color_buf,
            z_buf,
            double_sided,
        );
    };
    if clip.iter().all(|point| point[3] > 0.0) {
        draw(clip);
    } else {
        clip_crossing(clip, draw);
    }
}

#[cold]
fn clip_crossing(clip: [[f32; 4]; 3], mut draw: impl FnMut([[f32; 4]; 3])) {
    // A triangle crossing the eye must be clipped before perspective division.
    // Clip to the near plane in homogeneous coordinates; it implies positive
    // w for a valid perspective camera. A triangle produces at most four vertices.
    if clip.iter().flatten().any(|value| !value.is_finite()) {
        return;
    }
    let mut polygon = [[0.0; 4]; 4];
    let mut count = 0;
    let distance = |point: [f32; 4]| f64::from(point[2]) + f64::from(point[3]);
    for i in 0..3 {
        let previous = clip[(i + 2) % 3];
        let current = clip[i];
        let a = distance(previous);
        let b = distance(current);
        if (a >= 0.0) != (b >= 0.0) {
            let t = a / (a - b);
            let mut intersection = std::array::from_fn(|axis| {
                let from = f64::from(previous[axis]);
                let to = f64::from(current[axis]);
                (from + t * (to - from)) as f32
            });
            intersection[2] = -intersection[3];
            polygon[count] = intersection;
            count += 1;
        }
        if b >= 0.0 {
            polygon[count] = current;
            count += 1;
        }
    }
    if count < 3 || polygon[..count].iter().any(|point| point[3] <= 0.0) {
        return;
    }
    for i in 1..count - 1 {
        draw([polygon[0], polygon[i], polygon[i + 1]]);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared triangle rasterization contract"
)]
fn rasterize_projected(
    [p0, mut p1, mut p2]: [[f32; 3]; 3],
    projected: [(f32, f32, f32, f32); 3],
    camera: &MeshCamera,
    material: &PhongMaterial,
    lights: &[DirectionalLight],
    w: usize,
    h: usize,
    color_buf: &mut [u8],
    z_buf: &mut [f32],
    double_sided: bool,
) {
    let [(x0, y0, z0, _), (mut x1, mut y1, mut z1, _), (mut x2, mut y2, mut z2, _)] = projected;
    // OpenGL NDC depth lies in [-1, 1]. Reject wholly clipped triangles
    // before shading; a crossing triangle needs per-fragment clipping.
    let depths = [z0, z1, z2];
    if depths.iter().all(|&z| z < -1.0) || depths.iter().all(|&z| z > 1.0) {
        return;
    }
    let clip_depth = depths.iter().any(|z| !(-1.0..=1.0).contains(z));

    // Back-face culling in NDC (y-up): CCW triangles (cross_z > 0) are front-facing.
    // Cull when cross_z <= 0 (CW = back-facing).
    let cross_z = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if cross_z <= 0.0 {
        if !double_sided || cross_z == 0.0 {
            return;
        }
        // The old double-winding preview would cull this triangle and
        // render (p0, p2, p1) instead. Preserve that winding and arithmetic,
        // including the face normal and barycentric evaluation order.
        std::mem::swap(&mut p1, &mut p2);
        std::mem::swap(&mut x1, &mut x2);
        std::mem::swap(&mut y1, &mut y2);
        std::mem::swap(&mut z1, &mut z2);
    }

    // NDC → screen coordinates (integer pixel centers)
    let to_screen = |xn: f32, yn: f32| -> (f32, f32) {
        ((xn * 0.5 + 0.5) * w as f32, (0.5 - yn * 0.5) * h as f32)
    };

    let (sx0, sy0) = to_screen(x0, y0);
    let (sx1, sy1) = to_screen(x1, y1);
    let (sx2, sy2) = to_screen(x2, y2);

    // Bounding box scan-line rasterization with Z-buffer
    let min_x = (sx0.min(sx1).min(sx2).floor() as i32).max(0);
    let max_x = (sx0.max(sx1).max(sx2).ceil() as i32).min(w as i32 - 1);
    let min_y = (sy0.min(sy1).min(sy2).floor() as i32).max(0);
    let max_y = (sy0.max(sy1).max(sy2).ceil() as i32).min(h as i32 - 1);

    if min_x > max_x || min_y > max_y {
        return;
    }
    // Evaluate once per triangle. Retain both divisions below because
    // multiplying by a rounded reciprocal can change a boundary pixel.
    let denom = (sy1 - sy2) * (sx0 - sx2) + (sx2 - sx1) * (sy0 - sy2);
    if denom.abs() < 1e-10 {
        return;
    }
    let face_normal = compute_face_normal(p0, p1, p2);
    // Float-to-byte casts truncate, saturate outside [0, 255] and map NaN
    // to zero. An explicit clamp before the conversion gives the same byte.
    let [red, green, blue] = phong_shade(face_normal, camera.eye, p0, material, lights);
    let rgba = [red, green, blue, material.opacity].map(|c| (c * U8_MAX_F32) as u8);

    // Nonempty bounds are nonnegative i32 values. Their exclusive ends
    // fit in u32 even at i32::MAX. The converted pixel centers are unchanged.
    let left = min_x as u32;
    let right = max_x as u32 + 1;
    // Choose once for the entire bounding box. Inlining keeps the short
    // scan free of per-row span checks and clipping calls.
    let mut scan = |trim: bool| {
        for py in min_y as u32..max_y as u32 + 1 {
            let fy = py as f32 + 0.5;
            let dy = fy - sy2;
            let row0 = (sx2 - sx1) * dy;
            let row1 = (sx0 - sx2) * dy;
            let weights = |px: u32| {
                let dx = (px as f32 + 0.5) - sx2;
                let b0 = ((sy1 - sy2) * dx + row0) / denom;
                let b1 = ((sy2 - sy0) * dx + row1) / denom;
                (b0, b1)
            };
            let (start, end) = if trim {
                trim_row(left, right, weights)
            } else {
                (left, right)
            };
            for px in start..end {
                let (b0, b1) = weights(px);
                let b2 = 1.0 - b0 - b1;

                // Test all three edges independently. An unordered weight
                // still fails the strict negative test, as in the scalar scan.
                let outside = [b0, b1, b2].map(|weight| weight < 0.0);
                if outside.contains(&true) {
                    continue;
                }

                // Interpolated z depth (NDC z)
                let z = b0 * z0 + b1 * z1 + b2 * z2;
                if clip_depth && !(-1.0..=1.0).contains(&z) {
                    continue;
                }

                let idx = py as usize * w + px as usize;
                if z < z_buf[idx] {
                    z_buf[idx] = z;
                    let base = idx * 4;
                    color_buf[base..base + 4].copy_from_slice(&rgba);
                }
            }
        }
    };
    if right - left >= SPAN_PIXELS {
        scan(true);
    } else {
        scan(false);
    }
}

// One 64-byte span of RGBA pixels. Short spans retain the scalar scan.
const SPAN_PIXELS: u32 = 16;

/// Along a row, each of the first two weights is a rounded affine function
/// divided by a fixed nonzero denominator. Each operation is monotone in its
/// single variable, including center conversion and subtraction. Thus its
/// minimum and maximum are attained at the endpoints. Subtracting the two
/// independent minima gives an upper bound for the third coordinate in
/// exactly the same rounding order as the fragment test. Skip only when
/// one upper bound is strictly negative. Leave nonfinite endpoints intact.
/// The fixed outer endpoints bound a superset of each successive span.
/// Keep this loop out of the hot path for small triangles.
#[inline(never)]
fn trim_row(mut start: u32, mut end: u32, weights: impl Fn(u32) -> (f32, f32)) -> (u32, u32) {
    let outside = |a: (f32, f32), b: (f32, f32)| {
        if !(a.0.is_finite() && a.1.is_finite() && b.0.is_finite() && b.1.is_finite()) {
            return false;
        }
        a.0.max(b.0) < 0.0 || a.1.max(b.1) < 0.0 || 1.0 - a.0.min(b.0) - a.1.min(b.1) < 0.0
    };
    let left = weights(start);
    let right = weights(end - 1);
    while end - start >= SPAN_PIXELS && outside(left, weights(start + SPAN_PIXELS - 1)) {
        start += SPAN_PIXELS;
    }
    while end - start >= SPAN_PIXELS && outside(weights(end - SPAN_PIXELS), right) {
        end -= SPAN_PIXELS;
    }
    (start, end)
}

#[cfg(test)]
#[path = "raster/tests.rs"]
mod tests;

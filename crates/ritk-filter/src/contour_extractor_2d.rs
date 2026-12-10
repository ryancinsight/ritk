//! Marching-squares iso-contour extraction from a 2-D scalar image.
//!
//! # Mathematical Specification
//!
//! Given a 2-D scalar image I(y, x) and a contour value c, extracts all line
//! segments forming the iso-contour `{(y, x) : I(y, x) = c}` using the
//! marching-squares algorithm.
//!
//! ## Cell and corner convention
//!
//! For each 2×2 pixel cell at grid position (y, x):
//! ```text
//! v0 = I[y  ][x  ]   (top-left,     TL)  bit 0
//! v1 = I[y  ][x+1]   (top-right,    TR)  bit 1
//! v2 = I[y+1][x+1]   (bottom-right, BR)  bit 2
//! v3 = I[y+1][x  ]   (bottom-left,  BL)  bit 3
//! ```
//!
//! Case index = (v0>c)·2⁰ + (v1>c)·2¹ + (v2>c)·2² + (v3>c)·2³  → 16 cases.
//!
//! ## Edge numbering
//!
//! ```text
//! Edge 0 (top):    TL@(y,  x  ) → TR@(y,  x+1)   y constant,   x interpolated
//! Edge 1 (right):  TR@(y,  x+1) → BR@(y+1,x+1)   x constant,   y interpolated
//! Edge 2 (bottom): BR@(y+1,x+1) → BL@(y+1,x  )   y+1 constant, x interpolated
//! Edge 3 (left):   BL@(y+1,x  ) → TL@(y,  x  )   x constant,   y interpolated
//! ```
//!
//! Crossing positions use linear interpolation
//! `t = (c − a) / (b − a)` clamped to [0, 1], always taken from the edge's
//! lower-index endpoint `a` (left end of a horizontal edge, upper end of a
//! vertical edge) regardless of the edge's traversal direction above.
//!
//! ## Ambiguous cases 5 and 10
//!
//! Resolved by splitting into two segments that maintain two isolated interior
//! sub-regions (asymptotic-decider convention):
//! - Case 5 (TL+BR above): segments (edge3→edge0) and (edge1→edge2).
//! - Case 10 (TR+BL above): segments (edge0→edge1) and (edge2→edge3).
//!
//! ## Polyline assembly
//!
//! Segments are chained greedily into polylines via a
//! `HashMap<(u32, u32), Vec<usize>>` keyed on bit-exact f32 endpoint
//! coordinates. Each shared-edge crossing is interpolated in one canonical
//! orientation (from the edge's lower-index endpoint), so both cells sharing
//! the edge produce the bit-identical point and equality holds without
//! rounding.
//!
//! ## Input convention
//!
//! The image must have shape `[1, ny, nx]` (z = 0 slice of a 3-D volume).
//! The z = 0 layer is extracted and treated as the 2-D input plane.
//!
//! ## References
//! - Lorensen, W.E. & Cline, H.E. (1987). "Marching cubes: A high-resolution 3D
//!   surface construction algorithm." *SIGGRAPH '87*, pp. 163–169.
//! - Maple, C. (2003). "Geometric design and space planning using the marching
//!   squares and marching cube algorithms." *Proc. ICCGM 2003*.

use std::collections::HashMap;

use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::extract_vec_infallible;

// ── Public types ──────────────────────────────────────────────────────────────

/// A 2-D point `(y, x)` in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContourPoint {
    /// Row coordinate (y axis).
    pub y: f32,
    /// Column coordinate (x axis).
    pub x: f32,
}

/// A closed or open polyline contour as an ordered sequence of [`ContourPoint`]s.
///
/// For a **closed** loop the first and last point are equal. For an **open**
/// polyline they differ. In both cases `len() >= 2`.
pub type Contour = Vec<ContourPoint>;

// ── Filter ────────────────────────────────────────────────────────────────────

/// Marching-squares iso-contour extractor for a 2-D image.
///
/// Operates on a 3-D image where `nz = 1`; the z = 0 slice is treated as the
/// 2-D input plane.
///
/// # Default
/// - `contour_value = 0.5`
#[derive(Debug, Clone)]
pub struct ContourExtractor2DImageFilter {
    /// Iso-contour value. Voxels with value > `contour_value` are "inside".
    pub contour_value: f32,
}

impl Default for ContourExtractor2DImageFilter {
    fn default() -> Self {
        Self { contour_value: 0.5 }
    }
}

impl ContourExtractor2DImageFilter {
    /// Extract iso-contours at `contour_value` from a 2-D image.
    ///
    /// `image` must have shape `[1, ny, nx]`. Returns a list of polyline contours
    /// in pixel coordinates (y, x). Closed loops have equal first and last points.
    ///
    /// # Panics
    /// Panics if the backend tensor cannot be converted to `f32`.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> Vec<Contour> {
        let (vals, dims) = extract_vec_infallible(image);
        let [_nz, ny, nx] = dims;
        debug_assert_eq!(_nz, 1, "ContourExtractor2DImageFilter requires nz = 1");

        // The z = 0 slice as a flat [ny × nx] row-major buffer.
        assemble_polylines(extract_segments(
            &vals[..ny * nx],
            ny,
            nx,
            self.contour_value,
        ))
    }

    /// Coeus-native counterpart to the legacy application method.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        _backend: &B,
    ) -> anyhow::Result<Vec<Contour>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let (vals, dims) = ritk_tensor_ops::native::extract_image_vec(image)?;
        let [_nz, ny, nx] = dims;
        debug_assert_eq!(_nz, 1, "ContourExtractor2DImageFilter requires nz = 1");

        Ok(assemble_polylines(extract_segments(
            &vals[..ny * nx],
            ny,
            nx,
            self.contour_value,
        )))
    }
}

// ── Segment extraction ────────────────────────────────────────────────────────

/// Marching-squares segments of the iso-line `I = c` on a row-major
/// `[ny × nx]` slice. Single source of truth for [`ContourExtractor2DImageFilter::apply`]
/// and [`ContourExtractor2DImageFilter::apply_native`].
///
/// Every edge crossing is computed in a **canonical orientation** — from the
/// edge's lower-index endpoint (left end of a horizontal edge, upper end of a
/// vertical edge) — so the two cells sharing an edge evaluate the identical
/// expression `base + interp(lower, upper, c)` and produce bit-identical
/// points. (Interpolating `t` from one side and `1 − t′` from the other agrees
/// only in exact arithmetic and splits contours at the bit-exact assembly.)
fn extract_segments(slice: &[f32], ny: usize, nx: usize, c: f32) -> Vec<[ContourPoint; 2]> {
    let get = |y: usize, x: usize| -> f32 { slice[y * nx + x] };
    let mut segments: Vec<[ContourPoint; 2]> = Vec::new();

    for y in 0..ny.saturating_sub(1) {
        for x in 0..nx.saturating_sub(1) {
            let v0 = get(y, x); // TL
            let v1 = get(y, x + 1); // TR
            let v2 = get(y + 1, x + 1); // BR
            let v3 = get(y + 1, x); // BL

            let case_idx = ((v0 > c) as u8)
                | (((v1 > c) as u8) << 1)
                | (((v2 > c) as u8) << 2)
                | (((v3 > c) as u8) << 3);

            // Cases 0 and 15 produce no crossings.
            if case_idx == 0 || case_idx == 15 {
                continue;
            }

            let (fy, fx) = (y as f32, x as f32);
            let (fy1, fx1) = ((y + 1) as f32, (x + 1) as f32);

            let edge_pt = |edge: u8| -> ContourPoint {
                match edge {
                    // Edge 0 (top, row y): from TL towards TR.
                    0 => ContourPoint {
                        y: fy,
                        x: fx + interp(v0, v1, c),
                    },
                    // Edge 1 (right, column x+1): from TR down towards BR.
                    1 => ContourPoint {
                        y: fy + interp(v1, v2, c),
                        x: fx1,
                    },
                    // Edge 2 (bottom, row y+1): from BL towards BR.
                    2 => ContourPoint {
                        y: fy1,
                        x: fx + interp(v3, v2, c),
                    },
                    // Edge 3 (left, column x): from TL down towards BL.
                    _ => ContourPoint {
                        y: fy + interp(v0, v3, c),
                        x: fx,
                    },
                }
            };

            for &[ea, eb] in CASE_TABLE[case_idx as usize] {
                segments.push([edge_pt(ea), edge_pt(eb)]);
            }
        }
    }
    segments
}

// ── Case table ────────────────────────────────────────────────────────────────

/// Marching-squares 16-case edge-pair table.
///
/// Each entry is a slice of `[edge_a, edge_b]` pairs. Each pair defines one
/// line segment whose endpoints are the crossing positions on `edge_a` and
/// `edge_b`. Cases 0 and 15 (no crossing) are handled before the table lookup.
///
/// Edge numbering: 0 = top, 1 = right, 2 = bottom, 3 = left.
/// Case bit encoding: bit0 = TL, bit1 = TR, bit2 = BR, bit3 = BL.
///
/// Ambiguous cases 5 (TL+BR) and 10 (TR+BL) are resolved by splitting into two
/// independent segments (asymptotic-decider / two-isolated-sub-regions resolution).
static CASE_TABLE: &[&[[u8; 2]]] = &[
    &[],               // 0:  no crossing (handled before table)
    &[[0, 3]],         // 1:  TL         → top ∩ left
    &[[0, 1]],         // 2:  TR         → top ∩ right
    &[[1, 3]],         // 3:  TL + TR    → right ∩ left
    &[[1, 2]],         // 4:  BR         → right ∩ bottom
    &[[3, 0], [1, 2]], // 5:  TL + BR    → (left ∩ top) + (right ∩ bottom)
    &[[0, 2]],         // 6:  TR + BR    → top ∩ bottom
    &[[2, 3]],         // 7:  TL+TR+BR   → bottom ∩ left
    &[[2, 3]],         // 8:  BL         → bottom ∩ left
    &[[0, 2]],         // 9:  TL + BL    → top ∩ bottom
    &[[0, 1], [2, 3]], // 10: TR + BL    → (top ∩ right) + (bottom ∩ left)
    &[[1, 2]],         // 11: TL+TR+BL   → right ∩ bottom
    &[[1, 3]],         // 12: BR + BL    → right ∩ left
    &[[0, 1]],         // 13: TL+BR+BL   → top ∩ right
    &[[0, 3]],         // 14: TR+BR+BL   → top ∩ left
    &[],               // 15: all inside (handled before table)
];

// ── Linear interpolation helper ───────────────────────────────────────────────

/// Fractional crossing position along an edge from value `a` to value `b`.
///
/// Returns `t ∈ [0, 1]` such that `a + t·(b − a) = c`. Clamped to [0, 1] to
/// guard against values numerically equal to the contour level.
#[inline]
fn interp(a: f32, b: f32, c: f32) -> f32 {
    let denom = b - a;
    if denom.abs() < f32::EPSILON {
        return 0.5;
    }
    ((c - a) / denom).clamp(0.0, 1.0)
}

// ── Polyline assembly ─────────────────────────────────────────────────────────

/// Chain raw segments into polylines by greedily matching shared endpoints.
///
/// A `HashMap<(u32, u32), Vec<usize>>` maps bit-exact f32 endpoint keys to
/// segment indices so that floating-point equality holds without rounding
/// (crossing points on a shared cell edge are computed identically from both sides).
///
/// For each unvisited seed segment the algorithm extends the chain forward from
/// its tail and then backward from its head, marking each consumed segment as
/// used. Produces one entry per connected component.
fn assemble_polylines(segments: Vec<[ContourPoint; 2]>) -> Vec<Contour> {
    if segments.is_empty() {
        return Vec::new();
    }

    type Key = (u32, u32);
    let to_key = |p: ContourPoint| -> Key { (p.y.to_bits(), p.x.to_bits()) };

    let n = segments.len();
    let mut used = vec![false; n];

    // Build adjacency: endpoint key → list of segment indices sharing that endpoint.
    let mut adj: HashMap<Key, Vec<usize>> = HashMap::with_capacity(2 * n);
    for (i, seg) in segments.iter().enumerate() {
        adj.entry(to_key(seg[0])).or_default().push(i);
        adj.entry(to_key(seg[1])).or_default().push(i);
    }

    let mut polylines: Vec<Contour> = Vec::new();

    for seed in 0..n {
        if used[seed] {
            continue;
        }
        used[seed] = true;
        let mut pts: Vec<ContourPoint> = vec![segments[seed][0], segments[seed][1]];

        // Extend forward from pts.last().
        loop {
            let tip = *pts.last().expect("infallible: validated precondition");
            let tip_key = to_key(tip);
            let next = adj
                .get(&tip_key)
                .and_then(|nbrs| nbrs.iter().find(|&&si| !used[si]).copied());
            match next {
                None => break,
                Some(si) => {
                    used[si] = true;
                    let [p0, p1] = segments[si];
                    // Append the far end of the matched segment.
                    pts.push(if to_key(p0) == tip_key { p1 } else { p0 });
                }
            }
        }

        // Extend backward from pts[0].
        loop {
            let head = pts[0];
            let head_key = to_key(head);
            let prev = adj
                .get(&head_key)
                .and_then(|nbrs| nbrs.iter().find(|&&si| !used[si]).copied());
            match prev {
                None => break,
                Some(si) => {
                    used[si] = true;
                    let [p0, p1] = segments[si];
                    // Prepend the far end of the matched segment.
                    pts.insert(0, if to_key(p1) == head_key { p0 } else { p1 });
                }
            }
        }

        polylines.push(pts);
    }

    polylines
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    use ritk_image::test_support as ts;
    use std::collections::HashSet;

    type B = coeus_core::SequentialBackend;

    /// A 5×5 step image: columns 0–1 = 0.0, columns 2–4 = 2.0.
    ///
    /// At contour value 1.0 the iso-contour is the vertical line x = 1.5.
    /// Cells at (y=0..3, x=1) each contribute one segment (y, 1.5)→(y+1, 1.5),
    /// which chains into a single open polyline with 5 points, all at x = 1.5.
    ///
    /// # Derivation
    /// Case 6 (TR+BR above, TL+BL below) fires for every cell column x=1:
    /// edges 0 (top) and 2 (bottom) are crossed at t=0.5 → x = 1 + 0.5 = 1.5.
    #[test]
    fn step_image_produces_one_vertical_contour() {
        let ny = 5usize;
        let nx = 5usize;
        // Columns 0,1 → 0.0; columns 2,3,4 → 2.0.
        let data: Vec<f32> = (0..ny)
            .flat_map(|_y| (0..nx).map(move |x| if x < 2 { 0.0_f32 } else { 2.0_f32 }))
            .collect();

        let image = ts::make_image::<f32, B, 3>(data, [1, ny, nx]);
        let filter = ContourExtractor2DImageFilter { contour_value: 1.0 };
        let contours = filter.apply(&image);

        assert_eq!(
            contours.len(),
            1,
            "expected exactly one contour, got {}",
            contours.len()
        );

        let pts = &contours[0];
        assert!(
            pts.len() >= 2,
            "contour must have at least 2 points, got {}",
            pts.len()
        );

        for p in pts {
            assert!(
                (p.x - 1.5).abs() < 1e-5,
                "all x coordinates must be 1.5, got x = {} at y = {}",
                p.x,
                p.y
            );
        }
    }

    /// A 4×4 image with a 2×2 square of 1.0 in the centre, surrounded by 0.0.
    ///
    /// At contour value 0.5, marching squares produces 8 crossing segments that
    /// chain into one closed loop of 8 unique vertices (9 points with first == last).
    ///
    /// # Derivation (verified analytically)
    /// Cell (0,0) case 4  → segment (0.5,1)→(1,0.5)
    /// Cell (0,1) case 12 → segment (0.5,2)→(0.5,1)
    /// Cell (0,2) case 8  → segment (1,2.5)→(0.5,2)
    /// Cell (1,0) case 6  → segment (1,0.5)→(2,0.5)
    /// Cell (1,2) case 9  → segment (1,2.5)→(2,2.5)
    /// Cell (2,0) case 2  → segment (2,0.5)→(2.5,1)
    /// Cell (2,1) case 3  → segment (2.5,2)→(2.5,1)
    /// Cell (2,2) case 1  → segment (2,2.5)→(2.5,2)
    /// All 8 segments chain into the closed loop:
    /// (0.5,1)→(1,0.5)→(2,0.5)→(2.5,1)→(2.5,2)→(2,2.5)→(1,2.5)→(0.5,2)→(0.5,1)
    #[test]
    fn square_block_produces_one_closed_loop() {
        #[rustfmt::skip]
        let data = vec![
            0.0_f32, 0.0, 0.0, 0.0,
            0.0,     1.0, 1.0, 0.0,
            0.0,     1.0, 1.0, 0.0,
            0.0,     0.0, 0.0, 0.0,
        ];

        let image = ts::make_image::<f32, B, 3>(data, [1, 4, 4]);
        let filter = ContourExtractor2DImageFilter { contour_value: 0.5 };
        let contours = filter.apply(&image);

        assert_eq!(
            contours.len(),
            1,
            "expected one closed loop, got {}",
            contours.len()
        );

        let pts = &contours[0];
        // Deduplicate to count geometrically distinct vertices.
        let unique: HashSet<(u32, u32)> =
            pts.iter().map(|p| (p.y.to_bits(), p.x.to_bits())).collect();
        assert!(
            unique.len() >= 4,
            "expected >= 4 unique vertices, got {} (total points = {})",
            unique.len(),
            pts.len()
        );
    }

    /// Count open-polyline ends that are not on the image border. Every
    /// interior edge crossing is shared by two cells, so a correct assembly
    /// never ends a polyline in the interior.
    fn interior_dangling_ends(contours: &[Contour], ny: usize, nx: usize) -> usize {
        let on_border = |p: &ContourPoint| {
            p.y == 0.0 || p.x == 0.0 || p.y == (ny - 1) as f32 || p.x == (nx - 1) as f32
        };
        contours
            .iter()
            .filter(|c| c.first() != c.last())
            .flat_map(|c| [c[0], c[c.len() - 1]])
            .filter(|p| !on_border(p))
            .count()
    }

    /// Regression (#1234): a single smooth blob, scaled so that `t` and
    /// `1 − t′` round differently in f32, must give one closed contour at
    /// every level.
    #[test]
    fn scaled_blob_gives_one_closed_contour_at_every_level() {
        let n = 64usize;
        let data: Vec<f32> = (0..n * n)
            .map(|i| {
                let (y, x) = ((i / n) as f64, (i % n) as f64);
                let g = (-((x - 31.3).powi(2) + (y - 30.7).powi(2)) / (2.0 * 144.0)).exp();
                (g * 1000.0 + 0.123) as f32
            })
            .collect();
        let image = ts::make_image::<f32, B, 3>(data, [1, n, n]);
        for level in [0.1_f32, 0.37, 0.5, 0.9] {
            let filter = ContourExtractor2DImageFilter {
                contour_value: level * 1000.0 + 0.123,
            };
            let contours = filter.apply(&image);
            assert_eq!(
                contours.len(),
                1,
                "level {level}: {} pieces",
                contours.len()
            );
            let c = &contours[0];
            assert_eq!(c.first(), c.last(), "level {level}: contour must be closed");
            let native = filter
                .apply_native(&image, &B::default())
                .expect("native contour");
            assert_eq!(native, contours, "level {level}: native path differs");
        }
    }

    /// Regression (#1234): on noisy data no polyline may end in the interior.
    #[test]
    fn noisy_image_has_no_interior_dangling_ends() {
        let n = 64usize;
        // Deterministic LCG noise in [63, 137).
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let data: Vec<f32> = (0..n * n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (state >> 40) as f64 / (1u64 << 24) as f64;
                (63.0 + 74.0 * u) as f32
            })
            .collect();
        let image = ts::make_image::<f32, B, 3>(data, [1, n, n]);
        let contours = ContourExtractor2DImageFilter {
            contour_value: 100.3,
        }
        .apply(&image);
        assert!(!contours.is_empty());
        assert_eq!(interior_dangling_ends(&contours, n, n), 0);
    }
}

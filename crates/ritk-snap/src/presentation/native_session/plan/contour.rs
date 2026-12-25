//! Rasterize closed outlines in the fixed image, then expand in millimetres.
use super::*;
use crate::label::{default_label_table, LabelEditor};
use ritk_annotation::LabelImage;
use ritk_filter::distance::DistanceTransformImageFilter;
#[cfg(test)]
mod tests;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Segmentation {
    pub margin_mm: f64,
    reviewed_reference: PathBuf,
    outlines: Vec<Contour>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Contour {
    z: usize,
    xy: Vec<[usize; 2]>,
}

fn coordinates(i: usize, [_, h, w]: [usize; 3]) -> [usize; 3] {
    [i / w / h, i / w % h, i % w]
}

// Integer determinant for a closed polygon. Count a ray crossing only on
// a half-open y interval so a shared vertex contributes once. On-edge
// centres are foreground, including the horizontal edges.
fn contains(points: &[[usize; 2]], x: usize, y: usize) -> bool {
    let mut parity = false;
    for (&[a, b], &[c, d]) in points.iter().zip(points.iter().cycle().skip(1)) {
        let det = (c as i128 - a as i128) * (y as i128 - b as i128)
            - (d as i128 - b as i128) * (x as i128 - a as i128);
        if det == 0 && (a.min(c)..=a.max(c)).contains(&x) && (b.min(d)..=b.max(d)).contains(&y) {
            return true;
        }
        if (b > y) != (d > y) && (det > 0) == (d > b) {
            parity = !parity;
        }
    }
    parity
}
fn rasterize(shape: [usize; 3], outlines: &[Contour]) -> Result<Vec<u32>> {
    let [depth, h, w] = shape;
    ensure!(!outlines.is_empty(), "empty contour set");
    let mut data = vec![0; depth * h * w];
    for Contour { z, xy } in outlines {
        ensure!(
            *z < depth && xy.len() >= 3 && xy.iter().all(|&[x, y]| x < w && y < h),
            "invalid polygon"
        );
        let [a, b] = xy[0];
        ensure!(
            xy.windows(2).any(
                |s| (s[0][0] as i128 - a as i128) * (s[1][1] as i128 - b as i128)
                    != (s[1][0] as i128 - a as i128) * (s[0][1] as i128 - b as i128)
            ),
            "degenerate polygon"
        );
        let bounds = |i: usize| {
            xy.iter().map(|p| p[i]).min().unwrap_or(0)..=xy.iter().map(|p| p[i]).max().unwrap_or(0)
        };
        for y in bounds(1) {
            for x in bounds(0) {
                if contains(xy, x, y) {
                    data[(z * h + y) * w + x] = 1;
                }
            }
        }
    }
    Ok(data)
}

fn expand(
    data: &[u32],
    shape: [usize; 3],
    spacing: [f64; 3],
    direction: [f64; 9],
    radius: f64,
) -> Result<Vec<u32>> {
    ensure!(
        radius.is_finite() && radius > 0. && data.contains(&1),
        "positive radius and foreground required"
    );
    let mut low = shape;
    let mut high = [0; 3];
    for (i, _) in data.iter().enumerate().filter(|(_, id)| **id == 1) {
        let p = coordinates(i, shape);
        for a in 0..3 {
            low[a] = low[a].min(p[a]);
            high[a] = high[a].max(p[a]);
        }
    }
    // The Gram matrix bounds the error incurred by using a separable EDT.
    // The spectral radius of G-I cannot exceed its maximum absolute row sum.
    // Directions are decimal IOP values; compute the verification kernel
    // using the actual columns even for small rounding discrepancies.
    let mut defect = 0_f64;
    for a in 0..3 {
        let mut row = 0.;
        for b in 0..3 {
            let dot = (0..3)
                .map(|i| direction[3 * i + a] * direction[3 * i + b])
                .sum::<f64>();
            row += (dot - f64::from(a == b)).abs();
        }
        defect = defect.max(row);
    }
    // Bound each direction component by half a unit in the sixth decimal
    // place (and twice this for a normal formed from two rounded vectors).
    let unit = 1e-6_f64;
    ensure!(
        defect <= 3. * (6. * unit + 3. * unit * unit),
        "margin requires orthonormal patient axes"
    );
    let upper = radius / (1. - defect).sqrt();
    let pad = spacing.map(|step| (upper / step).ceil() as usize);
    for a in 0..3 {
        ensure!(pad[a] <= shape[a], "margin exceeds image extent");
        low[a] = low[a].saturating_sub(pad[a]);
        high[a] = (high[a] + pad[a]).min(shape[a] - 1);
    }
    let size = std::array::from_fn(|i| high[i] + 1 - low[i]);
    let index = |[z, y, x]: [usize; 3]| (z * shape[1] + y) * shape[2] + x;
    let src = |i| {
        let p = coordinates(i, size);
        index(std::array::from_fn(|a| low[a] + p[a]))
    };
    let input = (0..size.iter().product())
        .map(|i| if data[src(i)] == 1 { 1. } else { 0. })
        .collect();
    let image = ritk_image::Image::<f32, SequentialBackend, 3>::from_flat(
        input,
        size,
        Point::new([0.; 3]),
        Spacing::new(spacing),
        Direction::identity(),
    )?;
    let distances = DistanceTransformImageFilter::new().apply_native(&image, &SequentialBackend)?;
    // For each (dz,dy), the preimage of a ball on the x-axis is an
    // interval by convexity. The Minkowski sum with each foreground run
    // therefore has exactly the two summed endpoints.
    let mut runs = Vec::new();
    let [pz, py, px] = pad.map(|n| n as isize);
    for dz in -pz..=pz {
        for dy in -py..=py {
            let inside = |dx: &isize| {
                let delta = [dz, dy, *dx];
                let squared = (0..3)
                    .map(|row| {
                        (0..3)
                            .map(|a| direction[row * 3 + a] * (delta[a] as f64 * spacing[a]))
                            .sum::<f64>()
                            .powi(2)
                    })
                    .sum::<f64>();
                squared <= radius.powi(2)
            };
            let mut range = (-px..=px).filter(inside);
            if let Some(left) = range.next() {
                runs.push((dz, dy, left, range.next_back().unwrap_or(left)));
            }
        }
    }
    let mut expanded = vec![0; data.len()];
    for (row, line) in data.chunks_exact(shape[2]).enumerate() {
        let mut x = 0;
        while x < line.len() {
            if line[x] == 0 {
                x += 1;
                continue;
            }
            let first = x;
            while x < line.len() && line[x] != 0 {
                x += 1;
            }
            let (z, y) = (row / shape[1], row % shape[1]);
            for &(dz, dy, left, right) in &runs {
                let offset = |i: usize, d: isize, bound: usize| {
                    i.checked_add_signed(d)
                        .filter(|&v| v < bound)
                        .context("margin extends outside the image")
                };
                let k = offset(z, dz, shape[0])?;
                let j = offset(y, dy, shape[1])?;
                let start = index([k, j, offset(first, left, shape[2])?]);
                let end = index([k, j, offset(x - 1, right, shape[2])?]);
                expanded[start..=end].fill(1);
            }
        }
    }
    // The physical test decides any point ambiguous at binary32 precision.
    // The adjacent represented distances enclose the unrounded EDT value.
    for (i, &d) in distances.data_slice()?.iter().enumerate() {
        ensure!(d.is_finite(), "nonfinite distance");
        let inside = expanded[src(i)] == 1;
        let lo = f64::from(d.next_down()) * (1. - defect).sqrt();
        let hi = f64::from(d.next_up()) * (1. + defect).sqrt();
        ensure!(
            if inside { lo <= radius } else { hi > radius },
            "physical ball and distance field disagree"
        );
    }
    Ok(expanded)
}

pub(super) fn verify_reference(v: &LoadedVolume, s: &Segmentation) -> Result<()> {
    let reference = crate::dicom::loader::load_nifti_volume(&s.reviewed_reference)?;
    confirm_grid(v, &reference)?;
    ensure!(
        v.data == reference.data,
        "outlines belong to a different reference image"
    );
    Ok(())
}

pub(super) fn segment(dir: Option<&Path>, v: &LoadedVolume, s: &Segmentation) -> Result<()> {
    let core = rasterize(v.shape, &s.outlines)?;
    let editor = LabelEditor::from_label_map(
        LabelImage::from_data(v.shape, core, default_label_table()).map_err(anyhow::Error::msg)?,
    );
    let mask = editor.current_map().as_slice();
    let mut target = expand(mask, v.shape, v.spacing, v.direction, s.margin_mm)?;
    let Some(dir) = dir else { return Ok(()) };
    let save = |name: &str, values: &[u32]| -> Result<()> {
        let path = dir.join(format!("{name}.nii.gz"));
        ritk_nifti::write_nifti_labels(
            &path,
            values,
            v.shape,
            v.origin.map(|n| n as f32),
            v.spacing.map(|n| n as f32),
            v.direction.map(|n| n as f32),
        )?;
        let check = crate::app::segmentation::nifti::read(&path, v)?;
        ensure!(values == check.as_slice(), "label roundtrip failed");
        Ok(())
    };
    save("lesion", mask)?;
    save("expanded", &target)?;
    let counts = [mask.iter().sum::<u32>(), target.iter().sum::<u32>()];
    for (id, &original) in target.iter_mut().zip(mask) {
        *id = 2 * (*id) - original;
    }
    save("overlay", &target)?;
    let [a, b, c, d, e, f, g, h, i] = v.direction;
    let determinant = (a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)).abs();
    // |det(D diag(spacing))| is in mm³. One cm³ contains 10³ mm³.
    let [lesion, expanded] =
        counts.map(|n| f64::from(n) * determinant * v.spacing.iter().product::<f64>() / 1000.);
    let report = serde_json::json!({
        "draft":true,
        "margin_mm":s.margin_mm,
        "voxels":counts,
        "volume_cm3":{"lesion":lesion,"expanded":expanded},
        "overlay":["background","lesion","margin only"],
        "distance_check":"patient-space ball union with voxelwise EDT bounds"
    });
    fs::write(
        dir.join("measurements.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    tracing::info!("{report}");
    Ok(())
}

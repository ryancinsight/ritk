//! Correct narrow direction-cosine rounding on export only.
use anyhow::{ensure, Result};

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn columns(matrix: [f64; 9]) -> Result<[[f64; 3]; 3]> {
    let mut axes: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| matrix[3 * j + i]));
    // Keep the DICOM row direction first, then the column, then the signed
    // depth axis. Six decimal places permit 0.5e-6 per component, hence
    // at most 3e-6 plus second-order terms in a three-component dot product.
    for i in (0..3).rev() {
        let mut v = axes[i];
        for &other in &axes[i + 1..] {
            let projection = dot(v, other);
            v = std::array::from_fn(|j| v[j] - projection * other[j]);
        }
        let norm = dot(v, v).sqrt();
        let unit = v.map(|x| x / norm);
        ensure!(
            unit.iter().zip(axes[i]).all(|(x, y)| (x - y).abs() <= 4e-6),
            "Direction exceeds rounding tolerance"
        );
        axes[i] = unit;
    }
    Ok(axes)
}

#[test]
fn rounded_oblique_directions_keep_depth_sign_and_refuse_shear() {
    let c = 707107. / 1_000_000.;
    let mut m = [0., -c, c, 0., c, c, -1., 0., 0.];
    let [z, y, x] = columns(m).expect("rounded oblique");
    assert_eq!(z, [0., 0., -1.]);
    assert!((dot(x, x) - 1.).abs() < 1e-14 && dot(x, y).abs() < 1e-14);
    m[0] = 0.01;
    assert!(columns(m).is_err());
}

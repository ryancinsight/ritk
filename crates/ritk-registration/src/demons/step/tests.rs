use super::super::{
    DemonsConfig, DemonsResult, DiffeomorphicDemonsRegistration, InverseConsistentDemonsConfig,
    InverseConsistentDiffeomorphicDemonsRegistration, LevelSetMotionRegistration,
    SymmetricDemonsRegistration, ThirionDemonsRegistration,
};

/// A Gaussian blob on 14³ voxels, 2.5 voxels wide, and the blob moved.
fn pair() -> (Vec<f32>, Vec<f32>) {
    let blob = |centre: [f64; 3]| {
        let index = |i: usize| [i / 196, i / 14 % 14, i % 14].map(|v| v as f64);
        let distance = |i| {
            (0..3)
                .map(|a| (index(i)[a] - centre[a]).powi(2))
                .sum::<f64>()
        };
        (0..14 * 14 * 14)
            .map(|i| (100.0 * (-distance(i) / 12.5).exp()) as f32)
            .collect()
    };
    (blob([6.5; 3]), blob([7.3, 6.5, 5.9]))
}

/// One step without smoothing, on 3 × 0.5 × 0.8 mm voxels, against
/// `sitk.DemonsRegistrationFilter` 2.6.0 with its millimetres divided by the
/// spacing. A gradient taken per voxel misses that field by up to 1.1 mm.
#[test]
fn one_step_matches_itk_on_uneven_voxels() {
    let (dims, spacing) = ([6, 7, 8], [3.0, 0.5, 0.8]);
    let image = |centre: [f64; 3]| -> Vec<f32> {
        (0..6 * 7 * 8)
            .map(|i| {
                let index = [i / 56, i / 8 % 7, i % 8].map(|v| v as f64);
                let exponent: f64 = (0..3)
                    .map(|a| {
                        let offset = (index[a] - centre[a]) * spacing[a];
                        offset * offset / [18.0, 2.0, 4.0][a]
                    })
                    .sum();
                (100.0 * (-exponent).exp() + 10.0 * index[0] + 3.0 * index[2]) as f32
            })
            .collect()
    };
    let result = ThirionDemonsRegistration::new(DemonsConfig {
        max_iterations: 1,
        sigma_diffusion: None,
        sigma_fluid: None,
        max_step_length: 1.0,
    })
    .register(
        &image([2.5, 3.0, 3.5]),
        &image([2.9, 3.6, 2.8]),
        dims,
        spacing,
    )
    .expect("matching images");
    for (voxel, expected) in [
        ([1, 1, 1], [0.032456, 0.201096, 0.200016]),
        ([2, 3, 2], [0.00918526, 0.0, 0.127863]),
        ([3, 5, 4], [0.00315001, 0.428817, 0.0286268]),
        ([4, 2, 6], [-0.0175982, 0.412122, -0.340964]),
        ([2, 1, 5], [0.0350566, 0.994048, -0.290959]),
    ] {
        let i = (voxel[0] * 7 + voxel[1]) * 8 + voxel[2];
        let got = [result.disp_z[i], result.disp_y[i], result.disp_x[i]];
        for (got, expected) in got.iter().zip(expected) {
            assert!(
                (f64::from(*got) - expected).abs() < 1e-5,
                "voxel {voxel:?}: {got} for {expected}"
            );
        }
    }
}

/// Every variant on the same pair of images at one spacing.
fn every_variant(spacing: [f64; 3]) -> Vec<(&'static str, DemonsResult)> {
    let dims = [14; 3];
    let (fixed, moving) = pair();
    let config = DemonsConfig {
        max_iterations: 30,
        ..Default::default()
    };
    let inverse =
        InverseConsistentDiffeomorphicDemonsRegistration::new(InverseConsistentDemonsConfig {
            demons: config.clone(),
            ..Default::default()
        })
        .register(&fixed, &moving, dims, spacing)
        .expect("inverse-consistent");
    vec![
        (
            "thirion",
            ThirionDemonsRegistration::new(config.clone())
                .register(&fixed, &moving, dims, spacing)
                .expect("thirion"),
        ),
        (
            "symmetric",
            SymmetricDemonsRegistration::new(config.clone())
                .register(&fixed, &moving, dims, spacing)
                .expect("symmetric"),
        ),
        (
            "diffeomorphic",
            DiffeomorphicDemonsRegistration::new(config)
                .register(&fixed, &moving, dims, spacing)
                .expect("diffeomorphic"),
        ),
        (
            "level-set motion",
            LevelSetMotionRegistration::default()
                .register(&fixed, &moving, dims, spacing)
                .expect("level-set motion"),
        ),
        (
            "inverse-consistent",
            DemonsResult {
                warped: inverse.warped,
                disp_z: inverse.disp_z,
                disp_y: inverse.disp_y,
                disp_x: inverse.disp_x,
                vel_z: None,
                vel_y: None,
                vel_x: None,
                final_mse: inverse.final_mse,
                num_iterations: inverse.num_iterations,
            },
        ),
    ]
}

/// The blob moved by (0.8, 0, −0.6) voxels. Millimetre steps used to be added to
/// a voxel displacement, so coarse voxels overshot by their spacing, and uneven
/// ones by a different factor along each axis (#1177).
#[test]
fn a_known_shift_is_recovered_at_any_spacing() {
    let centre = (7 * 14 + 7) * 14 + 7;
    let shift = |result: &DemonsResult| {
        [
            result.disp_z[centre],
            result.disp_y[centre],
            result.disp_x[centre],
        ]
    };
    let unit = every_variant([1.0; 3]);
    // Even voxels only change the unit of length, so not the result in voxels.
    for ((name, coarse), (_, unit)) in every_variant([4.0; 3]).iter().zip(&unit) {
        for (got, expected) in shift(coarse).iter().zip(shift(unit)) {
            assert!(
                (got - expected).abs() < 2e-3,
                "{name}: {got} for {expected}"
            );
        }
    }
    let start = {
        let (fixed, moving) = pair();
        let squares = fixed.iter().zip(&moving).map(|(f, m)| (f - m) * (f - m));
        f64::from(squares.sum::<f32>()) / fixed.len() as f64
    };
    for spacing in [[3.0, 1.0, 1.0], [1.0, 1.0, 3.0]] {
        for (name, result) in every_variant(spacing) {
            let [z, y, x] = shift(&result);
            assert!(
                (0.3..0.9).contains(&z) && y.abs() < 0.1 && (-0.7..-0.3).contains(&x),
                "{name} at {spacing:?}: moved by {z}, {y}, {x}"
            );
            assert!(
                result.final_mse < 0.1 * start,
                "{name} at {spacing:?}: residual {} from {start}",
                result.final_mse
            );
        }
    }
}

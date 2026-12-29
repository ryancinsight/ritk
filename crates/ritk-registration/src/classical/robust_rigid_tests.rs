use super::*;

fn transformed(point: [f64; 3]) -> [f64; 3] {
    let angle = 20.0_f64.to_radians();
    let (sine, cosine) = angle.sin_cos();
    [
        cosine * point[0] - sine * point[1] + 4.0,
        sine * point[0] + cosine * point[1] - 3.0,
        point[2] + 2.0,
    ]
}

fn clean_pairs() -> Vec<FixedToMovingCorrespondence> {
    [
        [-2.0, -1.0, 0.0],
        [3.0, -1.0, 1.0],
        [-1.0, 4.0, 2.0],
        [2.0, 3.0, -2.0],
        [-3.0, 1.0, 4.0],
        [4.0, 2.0, 3.0],
    ]
    .into_iter()
    .map(|fixed| {
        FixedToMovingCorrespondence::try_new(fixed, transformed(fixed)).expect("finite fixture")
    })
    .collect()
}

fn assert_maps_fixture(transform: &AffineTransform) {
    let gamma_512 = 512.0 * f64::EPSILON / (1.0 - 512.0 * f64::EPSILON);
    for pair in clean_pairs() {
        let correspondence = RigidCorrespondence {
            source_mm: pair.fixed_mm(),
            target_mm: pair.moving_mm(),
        };
        let residual = squared_residual(transform, &correspondence).sqrt();
        let scale = pair
            .moving_mm()
            .into_iter()
            .map(f64::abs)
            .fold(1.0, f64::max);
        assert!(
            residual <= gamma_512 * scale,
            "rigid residual {residual} exceeds derived floating-point bound"
        );
    }
}

#[test]
fn symmetric_trim_recovers_rigid_pose_with_sub_half_outliers() {
    let clean = clean_pairs();
    let mut forward = clean.clone();
    let mut reverse: Vec<_> = clean
        .iter()
        .map(|pair| {
            MovingToFixedCorrespondence::try_new(pair.moving_mm(), pair.fixed_mm())
                .expect("finite reverse")
        })
        .collect();
    for index in 0..4 {
        let fixed = [50.0 + index as f64, -80.0, 20.0];
        let moving = [-70.0, 40.0 + index as f64, -30.0];
        forward.push(FixedToMovingCorrespondence::try_new(fixed, moving).expect("finite outlier"));
        reverse.push(
            MovingToFixedCorrespondence::try_new(moving, fixed).expect("finite reverse outlier"),
        );
    }

    let result = fit_symmetric_trimmed_rigid(&forward, &reverse).expect("robust rigid fit");

    assert_eq!(result.correspondence_count, 20);
    assert_eq!(result.inlier_count, 10);
    assert_maps_fixture(&result.transform);
}

#[test]
fn swapping_directions_returns_the_inverse_pose() {
    let forward = clean_pairs();
    let reverse: Vec<_> = forward
        .iter()
        .map(|pair| {
            MovingToFixedCorrespondence::try_new(pair.moving_mm(), pair.fixed_mm())
                .expect("finite reverse")
        })
        .collect();
    let direct = fit_symmetric_trimmed_rigid(&forward, &reverse).expect("direct fit");
    let swapped_forward: Vec<_> = reverse
        .iter()
        .map(|pair| {
            FixedToMovingCorrespondence::try_new(pair.moving_mm(), pair.fixed_mm())
                .expect("finite swapped forward")
        })
        .collect();
    let swapped_reverse: Vec<_> = forward
        .iter()
        .map(|pair| {
            MovingToFixedCorrespondence::try_new(pair.fixed_mm(), pair.moving_mm())
                .expect("finite swapped reverse")
        })
        .collect();
    let swapped =
        fit_symmetric_trimmed_rigid(&swapped_forward, &swapped_reverse).expect("swapped fit");
    let product = multiply(direct.transform.as_array(), swapped.transform.as_array());
    let gamma_1024 = 1024.0 * f64::EPSILON / (1.0 - 1024.0 * f64::EPSILON);
    for (actual, expected) in product.into_iter().zip(AffineTransform::IDENTITY.0) {
        assert!((actual - expected).abs() <= gamma_1024);
    }
}

#[test]
fn correspondence_order_does_not_change_the_fit() {
    let forward = clean_pairs();
    let reverse: Vec<_> = forward
        .iter()
        .map(|pair| {
            MovingToFixedCorrespondence::try_new(pair.moving_mm(), pair.fixed_mm())
                .expect("finite reverse")
        })
        .collect();
    let expected = fit_symmetric_trimmed_rigid(&forward, &reverse).expect("ordered fit");
    let mut permuted_forward = forward;
    permuted_forward.rotate_left(2);
    let mut permuted_reverse = reverse;
    permuted_reverse.reverse();

    let actual =
        fit_symmetric_trimmed_rigid(&permuted_forward, &permuted_reverse).expect("permuted fit");

    assert_eq!(actual, expected);
}

#[test]
fn sampled_candidate_schedule_recovers_large_consensus() {
    let mut forward = Vec::new();
    let mut reverse = Vec::new();
    for index in 0_u32..30 {
        let layer = f64::from(index / 10);
        let fixed = [
            f64::from(index % 5) - 2.0,
            f64::from((index / 5) % 2) * 3.0 - 1.5,
            layer * 2.0 - 2.0,
        ];
        let moving = transformed(fixed);
        forward.push(FixedToMovingCorrespondence::try_new(fixed, moving).expect("finite fixture"));
        reverse.push(
            MovingToFixedCorrespondence::try_new(moving, fixed).expect("finite reverse fixture"),
        );
    }
    for index in 0_u32..20 {
        let offset = f64::from(index);
        let fixed = [70.0 + offset, -30.0 + offset * 0.5, 40.0];
        let moving = [-50.0, 60.0 + offset, -20.0 + offset * 0.25];
        forward.push(FixedToMovingCorrespondence::try_new(fixed, moving).expect("finite outlier"));
        reverse.push(
            MovingToFixedCorrespondence::try_new(moving, fixed).expect("finite reverse outlier"),
        );
    }

    let result = fit_symmetric_trimmed_rigid(&forward, &reverse).expect("sampled robust fit");

    assert_eq!(result.correspondence_count, 100);
    assert_eq!(result.inlier_count, 50);
    assert_maps_fixture(&result.transform);
}

#[test]
fn sampled_candidate_schedule_is_symmetric_for_independent_directions() {
    let mut forward = Vec::new();
    for index in 0_u32..40 {
        let fixed = [
            f64::from(index % 7) - 3.0,
            f64::from((index / 7) % 3) * 2.5 - 2.5,
            f64::from(index / 21) * 4.0 - 2.0 + f64::from(index % 2) * 0.25,
        ];
        forward.push(
            FixedToMovingCorrespondence::try_new(fixed, transformed(fixed))
                .expect("finite forward fixture"),
        );
    }
    let mut reverse = Vec::new();
    for index in 0_u32..41 {
        let fixed = [
            f64::from(index % 5) * 1.75 - 3.5,
            f64::from((index / 5) % 4) * 2.0 - 3.0,
            f64::from(index / 20) * 3.5 - 1.75 + f64::from(index % 3) * 0.2,
        ];
        let moving = transformed(fixed);
        reverse.push(
            MovingToFixedCorrespondence::try_new(moving, fixed).expect("finite reverse fixture"),
        );
    }
    for index in 0_u32..18 {
        let offset = f64::from(index);
        forward.push(
            FixedToMovingCorrespondence::try_new(
                [100.0 + offset, -70.0 + 0.3 * offset, 35.0],
                [-80.0 + 0.2 * offset, 65.0 + offset, -40.0],
            )
            .expect("finite independent forward outlier"),
        );
    }
    for index in 0_u32..19 {
        let offset = f64::from(index);
        reverse.push(
            MovingToFixedCorrespondence::try_new(
                [210.0 + 0.4 * offset, 55.0 - offset, -90.0],
                [-120.0, 95.0 + 0.6 * offset, 70.0 + offset],
            )
            .expect("finite independent reverse outlier"),
        );
    }
    let collision_a = [310.0, -15.0, 44.0];
    let collision_b = [-75.0, 125.0, 83.0];
    forward.push(
        FixedToMovingCorrespondence::try_new(collision_a, collision_b)
            .expect("finite conflicting forward pair"),
    );
    reverse.push(
        MovingToFixedCorrespondence::try_new(collision_a, collision_b)
            .expect("finite conflicting reverse pair"),
    );
    forward.rotate_left(11);
    reverse.reverse();

    let direct = fit_symmetric_trimmed_rigid(&forward, &reverse).expect("sampled direct fit");
    assert_eq!(direct.correspondence_count, 118);
    let swapped_forward: Vec<_> = reverse
        .iter()
        .map(|pair| {
            FixedToMovingCorrespondence::try_new(pair.moving_mm(), pair.fixed_mm())
                .expect("finite swapped forward")
        })
        .collect();
    let swapped_reverse: Vec<_> = forward
        .iter()
        .map(|pair| {
            MovingToFixedCorrespondence::try_new(pair.fixed_mm(), pair.moving_mm())
                .expect("finite swapped reverse")
        })
        .collect();
    let swapped = fit_symmetric_trimmed_rigid(&swapped_forward, &swapped_reverse)
        .expect("sampled swapped fit");
    // Exchanging the fixed and moving roles exchanges the two direction
    // schedules exactly. `forward_correspondences` orients a pair as
    // source = fixed, target = moving; `reverse_correspondences` orients it as
    // source = moving, target = fixed. So feeding the swapped inputs to one
    // direction must reproduce the other direction's schedule term for term.
    // The predecessor of this check sampled index triplets out of a single
    // combined schedule; splitting the fit into per-direction schedules makes
    // the same symmetry exact rather than sampled.
    let schedules = |forward: &[FixedToMovingCorrespondence],
                     reverse: &[MovingToFixedCorrespondence]| {
        let mut forward = forward_correspondences(forward).expect("forward schedule");
        let mut reverse = reverse_correspondences(reverse).expect("reverse schedule");
        discard_conflicting_endpoint_pairs(&mut forward, &mut reverse);
        (forward, reverse)
    };
    let (direct_forward, direct_reverse) = schedules(&forward, &reverse);
    let (swapped_forward_schedule, swapped_reverse_schedule) =
        schedules(&swapped_forward, &swapped_reverse);
    assert_eq!(
        direct_forward.len() + direct_reverse.len(),
        118,
        "the fixture supplies 120 pairs and one conflicting endpoint pair leaves both directions"
    );
    assert_eq!(swapped_forward_schedule, direct_reverse);
    assert_eq!(swapped_reverse_schedule, direct_forward);
    let product = multiply(direct.transform.as_array(), swapped.transform.as_array());
    let gamma_2048 = 2048.0 * f64::EPSILON / (1.0 - 2048.0 * f64::EPSILON);
    for (actual, expected) in product.into_iter().zip(AffineTransform::IDENTITY.0) {
        assert!((actual - expected).abs() <= gamma_2048);
    }
}

#[test]
fn conflicting_endpoint_directions_are_discarded_symmetrically() {
    let mut forward = clean_pairs();
    let mut reverse: Vec<_> = forward
        .iter()
        .map(|pair| {
            MovingToFixedCorrespondence::try_new(pair.moving_mm(), pair.fixed_mm())
                .expect("finite reverse fixture")
        })
        .collect();
    let first = [200.0, -10.0, 30.0];
    let second = [-50.0, 80.0, 60.0];
    forward.push(
        FixedToMovingCorrespondence::try_new(first, second)
            .expect("finite conflicting forward pair"),
    );
    reverse.push(
        MovingToFixedCorrespondence::try_new(first, second)
            .expect("finite conflicting reverse pair"),
    );

    let direct = fit_symmetric_trimmed_rigid(&forward, &reverse).expect("direct fit");
    assert_eq!(direct.correspondence_count, 12);
    assert_maps_fixture(&direct.transform);

    let swapped_forward: Vec<_> = reverse
        .iter()
        .map(|pair| {
            FixedToMovingCorrespondence::try_new(pair.moving_mm(), pair.fixed_mm())
                .expect("finite swapped forward")
        })
        .collect();
    let swapped_reverse: Vec<_> = forward
        .iter()
        .map(|pair| {
            MovingToFixedCorrespondence::try_new(pair.fixed_mm(), pair.moving_mm())
                .expect("finite swapped reverse")
        })
        .collect();
    let swapped =
        fit_symmetric_trimmed_rigid(&swapped_forward, &swapped_reverse).expect("swapped fit");
    assert_eq!(swapped.correspondence_count, 12);
    let product = multiply(direct.transform.as_array(), swapped.transform.as_array());
    let gamma_1024 = 1024.0 * f64::EPSILON / (1.0 - 1024.0 * f64::EPSILON);
    for (actual, expected) in product.into_iter().zip(AffineTransform::IDENTITY.0) {
        assert!((actual - expected).abs() <= gamma_1024);
    }
}

#[test]
fn invalid_and_rank_deficient_inputs_fail_closed() {
    let nonfinite = FixedToMovingCorrespondence::try_new([f64::NAN, 0.0, 0.0], [0.0; 3])
        .expect_err("non-finite coordinates must fail");
    assert!(matches!(nonfinite, RegistrationError::InvalidInput(_)));

    // Six per direction is the documented arity floor for the symmetric fit,
    // so a shorter fixture would fail on arity and never reach the property
    // under test: that collinear inputs fail closed on collinearity.
    let line: Vec<_> = (0..6)
        .map(|index| {
            let point = [index as f64, 0.0, 0.0];
            FixedToMovingCorrespondence::try_new(point, point).expect("finite line")
        })
        .collect();
    let reverse_line: Vec<_> = line
        .iter()
        .map(|pair| {
            MovingToFixedCorrespondence::try_new(pair.moving_mm(), pair.fixed_mm())
                .expect("finite reverse line")
        })
        .collect();
    let error = fit_symmetric_trimmed_rigid(&line, &reverse_line)
        .expect_err("collinear correspondences cannot determine a rigid pose");
    assert!(
        matches!(error, RegistrationError::InvalidInput(message) if message == "rigid correspondences contain no non-collinear elemental subset")
    );
}

fn multiply(left: &[f64; 16], right: &[f64; 16]) -> [f64; 16] {
    std::array::from_fn(|index| {
        let row = index / 4;
        let column = index % 4;
        (0..4)
            .map(|inner| left[row * 4 + inner] * right[inner * 4 + column])
            .sum()
    })
}

#[test]
fn symmetric_mean_preserves_half_turn_exclusion() {
    let at = |delta: f64| {
        let (s, c) = (std::f64::consts::PI - delta).sin_cos();
        AffineTransform([c, -s, 0., 1., s, c, 0., 2., 0., 0., 1., 3., 0., 0., 0., 1.])
    };
    let id = AffineTransform::IDENTITY;
    for d in [0., limits::ROTATION_LOG_BRANCH_TOLERANCE * 0.5] {
        assert!(matches!(
            lie::symmetric_mean(&at(d), &id),
            Err(RegistrationError::NumericalFailure(_))
        ));
        assert!(lie::symmetric_mean(&id, &at(d)).is_err());
    }
    assert!(lie::symmetric_mean(&id, &at(2. * limits::ROTATION_LOG_BRANCH_TOLERANCE)).is_ok());
    assert!(lie::symmetric_mean(&id, &at(f64::NAN)).is_err());
}

#[test]
fn symmetric_mean_of_noncommuting_motions() {
    // Independent scipy.linalg.expm of the angular-first twist matrices
    // F = (0.2,-0.4,0.1,4,-2,1), B = (0.6,0.5,-0.1,1,2,3)
    // and (F-B)/2. Neither translation is parallel to its rotation axis.
    let forward = AffineTransform([
        0.9164771264559104,
        -0.13584144845272259,
        -0.3763200467227112,
        3.8192751002332384,
        0.0572316851171089,
        0.9754344489576207,
        -0.2127255744037349,
        -1.9446183975410507,
        0.3959724875566146,
        0.17342069273592803,
        0.9017377958304829,
        1.5829762093693234,
        0.0,
        0.0,
        0.0,
        1.0,
    ]);
    let reverse = AffineTransform([
        0.876579381855314,
        0.23239071731242164,
        0.4214298776939927,
        1.8328330634738266,
        0.052426093790699756,
        0.8243629664864085,
        -0.5636286048237593,
        1.0027504842848678,
        -0.47839323991461696,
        0.5161591363065722,
        0.71043624204516,
        3.0107508022672973,
        0.0,
        0.0,
        0.0,
        1.0,
    ]);
    let expected = AffineTransform([
        0.8959669447412459,
        -0.051783419881021434,
        -0.4410914999821046,
        1.7394284253659464,
        0.1399055372766719,
        0.9755216340567637,
        0.1696584278087807,
        -1.9783973363225262,
        0.4215088072275155,
        -0.2137194865066059,
        0.8812799251753042,
        -0.42393116271947495,
        0.0,
        0.0,
        0.0,
        1.0,
    ]);
    let got = lie::symmetric_mean(&forward, &reverse).expect("well-defined mean");
    for (actual, reference) in got.0.into_iter().zip(expected.0) {
        assert!((actual - reference).abs() < 128.0 * f64::EPSILON);
    }
}

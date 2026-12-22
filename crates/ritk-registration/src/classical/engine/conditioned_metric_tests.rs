use std::num::NonZeroU8;

use super::*;

fn metric() -> MutualInformationMetric {
    MutualInformationMetric::with_ranges(
        2,
        IntensityRange::try_new(0.0, 1.0).expect("valid fixed range"),
        IntensityRange::try_new(0.0, 1.0).expect("valid moving range"),
        NmiNormalization::MeanEntropy,
        HistogramEstimator::Discrete,
    )
    .expect("valid metric")
}

#[test]
fn spatial_conditioning_resolves_a_global_histogram_ambiguity() {
    let fixed = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0];
    let aligned = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    let mixed = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let regions = [0, 0, 0, 0, 1, 1, 1, 1];
    let base = metric();
    let global_aligned = base
        .compute_masked_samples(&fixed, &aligned, None)
        .expect("finite samples");
    let global_mixed = base
        .compute_masked_samples(&fixed, &mixed, None)
        .expect("finite samples");
    assert_eq!(global_aligned, global_mixed);

    let mut conditioned = SpatiallyConditionedMutualInformationMetric::try_new(
        base,
        NonZeroU8::new(2).expect("two is nonzero"),
    )
    .expect("valid conditioned metric");
    let conditioned_aligned = conditioned
        .compute_masked_samples(&fixed, &aligned, &regions, None)
        .expect("finite samples");
    let conditioned_mixed = conditioned
        .compute_masked_samples(&fixed, &mixed, &regions, None)
        .expect("finite samples");
    assert_eq!(conditioned_aligned, 1.0);
    assert_eq!(conditioned_mixed, 0.0);
}

#[test]
fn workspace_clears_histograms_between_evaluations() {
    let fixed = [0.0, 0.0, 1.0, 1.0];
    let aligned = [0.0, 0.0, 1.0, 1.0];
    let mixed = [0.0, 1.0, 0.0, 1.0];
    let regions = [0, 0, 0, 0];
    let mut conditioned = SpatiallyConditionedMutualInformationMetric::try_new(
        metric(),
        NonZeroU8::new(1).expect("one is nonzero"),
    )
    .expect("valid conditioned metric");
    let aligned_score = conditioned
        .compute_masked_samples(&fixed, &aligned, &regions, None)
        .expect("finite samples");
    let mixed_score = conditioned
        .compute_masked_samples(&fixed, &mixed, &regions, None)
        .expect("finite samples");
    assert_eq!(aligned_score, 1.0);
    assert_eq!(mixed_score, 0.0);
}

#[test]
fn invalid_region_inputs_are_typed_errors() {
    let mut conditioned = SpatiallyConditionedMutualInformationMetric::try_new(
        metric(),
        NonZeroU8::new(2).expect("two is nonzero"),
    )
    .expect("valid conditioned metric");
    let error = conditioned
        .compute_masked_samples(&[0.0], &[0.0], &[], None)
        .expect_err("mismatched region lengths must be rejected");
    assert!(matches!(
        error,
        RegistrationError::InvalidInput(message)
            if message == "conditioned mutual-information lengths differ: fixed=1, moving=1, regions=0"
    ));
    let error = conditioned
        .compute_masked_samples(&[0.0], &[0.0], &[2], None)
        .expect_err("out-of-range region labels must be rejected");
    assert!(matches!(
        error,
        RegistrationError::InvalidInput(message)
            if message == "spatial-region label 2 at sample 0 exceeds region count 2"
    ));
    let error = conditioned
        .compute_masked_samples(&[0.0], &[0.0], &[0], Some(&[]))
        .expect_err("mismatched mask length must be rejected");
    assert!(matches!(
        error,
        RegistrationError::InvalidInput(message)
            if message == "mutual-information mask length 0 differs from sample length 1"
    ));
}

#[test]
fn derived_mattes_ranges_are_replaced_when_reusing_a_region() {
    let base = MutualInformationMetric::default();
    let mut conditioned = SpatiallyConditionedMutualInformationMetric::try_new(
        base.clone(),
        NonZeroU8::new(2).expect("region count"),
    )
    .expect("conditioned");
    for offset in [0.0, 1000.0] {
        let fixed = [0.0, 0.25, 0.5, 1.0].map(|v| offset + v);
        let moving = [0.5, 0.75, 0.0, 1.0].map(|v| v - offset);
        let expected = base
            .compute_masked_samples(&fixed, &moving, None)
            .expect("global");
        let actual = conditioned
            .compute_masked_samples(&fixed, &moving, &[1; 4], None)
            .expect("region 0 is empty");
        assert!(expected > 0.0);
        assert_eq!(actual, expected);
    }
}

#[test]
fn region_weights_use_only_accepted_pairs() {
    let mut conditioned = SpatiallyConditionedMutualInformationMetric::try_new(
        metric().excluding_out_of_range(),
        NonZeroU8::new(2).expect("region count"),
    )
    .expect("conditioned");
    // Region 0 has two perfectly aligned samples and region 1 has four
    // independent pairs. Both have identical marginal entropies.
    let score = conditioned
        .compute_masked_samples(
            &[0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            &[0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0],
            &[0, 0, 0, 0, 1, 1, 1, 1],
            None,
        )
        .expect("valid pairs");
    assert!((score - 1.0 / 3.0).abs() < 1e-14);
    assert!(conditioned
        .compute_masked_samples(&[2.0], &[0.0], &[0], None)
        .is_err());
}

#[test]
fn joint_cell_budget_covers_all_regions() {
    let base = MutualInformationMetric::new(2048, 0.0, 1.0).expect("one grid fits");
    let regions = NonZeroU8::new(2).expect("region count");
    assert!(SpatiallyConditionedMutualInformationMetric::try_new(base, regions).is_err());
}

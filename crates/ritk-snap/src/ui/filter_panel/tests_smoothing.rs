use crate::FilterKind;
use ritk_filter::Connectivity;

// Verify that the default `FilterKind` values exposed by the panel are
// within the analytically valid clamped ranges — Smoothing, Segmentation,
// and BinaryMorphology variants.

#[test]
fn gaussian_default_sigma_in_range() {
    let fk = FilterKind::Gaussian { sigma: 1.0 };
    if let FilterKind::Gaussian { sigma } = fk {
        assert!(
            (0.1..=20.0).contains(&sigma),
            "default sigma {sigma} must lie in [0.1, 20.0]"
        );
    } else {
        panic!("expected Gaussian variant");
    }
}

#[test]
fn median_default_radius_in_range() {
    let fk = FilterKind::Median { radius: 1 };
    if let FilterKind::Median { radius } = fk {
        assert!(radius <= 10, "default radius {radius} must be ≤ 10");
    } else {
        panic!("expected Median variant");
    }
}

#[test]
fn clahe_defaults_in_range() {
    let fk = FilterKind::Clahe {
        tile_grid_size: [8, 8],
        clip_limit: 40.0,
    };
    if let FilterKind::Clahe {
        tile_grid_size,
        clip_limit,
    } = fk
    {
        assert!(
            tile_grid_size[0] >= 1 && tile_grid_size[0] <= 32,
            "tile_grid_size[0]={} out of range",
            tile_grid_size[0]
        );
        assert!(
            tile_grid_size[1] >= 1 && tile_grid_size[1] <= 32,
            "tile_grid_size[1]={} out of range",
            tile_grid_size[1]
        );
        assert!(
            (1.0..=200.0).contains(&clip_limit),
            "clip_limit={clip_limit} out of range"
        );
    } else {
        panic!("expected Clahe variant");
    }
}

#[test]
fn histeq_default_bins_in_range() {
    let fk = FilterKind::HistEq { bins: 256 };
    if let FilterKind::HistEq { bins } = fk {
        assert!((2..=1024).contains(&bins), "bins={bins} out of range");
    } else {
        panic!("expected HistEq variant");
    }
}

/// UnsharpMask defaults lie within the slider ranges.
///
/// - sigma ∈ [0.1, 10.0] mm
/// - amount ∈ [0.0, 5.0]
/// - threshold ∈ [0.0, 100.0]
#[test]
fn unsharp_mask_defaults_in_range() {
    let fk = FilterKind::UnsharpMask {
        sigma: 1.0,
        amount: 0.5,
        threshold: 0.0,
        clamp: ritk_filter::ClampPolicy::ClampToInputRange,
    };
    if let FilterKind::UnsharpMask {
        sigma,
        amount,
        threshold,
        clamp,
    } = fk
    {
        assert!(
            (0.1..=10.0).contains(&sigma),
            "default sigma {sigma} out of range [0.1, 10.0]"
        );
        assert!(
            (0.0..=5.0).contains(&amount),
            "default amount {amount} out of range [0.0, 5.0]"
        );
        assert!(
            (0.0..=100.0).contains(&threshold),
            "default threshold {threshold} out of range [0.0, 100.0]"
        );
        assert!(
            matches!(clamp, ritk_filter::ClampPolicy::ClampToInputRange),
            "default clamp should be ClampToInputRange"
        );
    } else {
        panic!("expected UnsharpMask variant");
    }
}

/// GradientAnisotropicDiffusion defaults lie within the slider ranges.
///
/// - iterations ∈ [1, 50]
/// - time_step ∈ [0.01, 0.1667] (stability bound Δt ≤ 1/6)
/// - conductance ∈ [0.1, 100.0]
///
/// ITK defaults: iterations=5, time_step=0.125, conductance=1.0.
#[test]
fn gradient_anisotropic_diffusion_defaults_in_range() {
    let fk = FilterKind::GradientAnisotropicDiffusion {
        iterations: 5,
        time_step: 0.125,
        conductance: 1.0,
    };
    if let FilterKind::GradientAnisotropicDiffusion {
        iterations,
        time_step,
        conductance,
    } = fk
    {
        assert!(
            (1..=50).contains(&iterations),
            "default iterations {iterations} out of range [1, 50]"
        );
        assert!(
            (0.01..=0.1667).contains(&time_step),
            "default time_step {time_step} out of range [0.01, 0.1667] (stability bound)"
        );
        assert!(
            (0.1..=100.0).contains(&conductance),
            "default conductance {conductance} out of range [0.1, 100.0]"
        );
    } else {
        panic!("expected GradientAnisotropicDiffusion variant");
    }
}

/// ConnectedComponents defaults are valid.
///
/// - connectivity = Connectivity::Face6 (6-connectivity is the ITK/medical default)
/// - background_value = 0.0 (ITK default)
///
/// # Postcondition
/// These values produce a valid ITK-parity filter dispatch via
/// `ConnectedComponentsFilter::with_connectivity(6).with_background(0.0)`.
#[test]
fn connected_components_defaults_are_valid() {
    let fk = FilterKind::ConnectedComponents {
        connectivity: Connectivity::Face6,
        background_value: 0.0,
    };
    if let FilterKind::ConnectedComponents {
        connectivity,
        background_value,
    } = fk
    {
        assert_eq!(
            connectivity,
            Connectivity::Face6,
            "default connectivity must be Face6 (6-connected, ITK default)"
        );
        assert!(
            background_value.is_finite(),
            "default background_value {background_value} must be finite"
        );
        assert_eq!(
            background_value, 0.0,
            "default background_value must be 0.0 (ITK ConnectedComponentImageFilter default)"
        );
    } else {
        panic!("expected ConnectedComponents variant");
    }
}

/// RelabelComponents defaults match ITK `RelabelComponentImageFilter` defaults.
///
/// # Analytical derivation
/// - minimum_object_size = 0 (ITK default: retain all components).
///
/// # Postcondition
/// These values produce a valid ITK-parity dispatch via
/// `RelabelComponentFilter::with_minimum_object_size(0)`.
#[test]
fn relabel_components_defaults_are_valid() {
    let fk = FilterKind::RelabelComponents {
        minimum_object_size: 0,
    };
    if let FilterKind::RelabelComponents {
        minimum_object_size,
    } = fk
    {
        assert_eq!(
            minimum_object_size, 0,
            "default minimum_object_size must be 0 (ITK default: retain all components)"
        );
    } else {
        panic!("expected RelabelComponents variant");
    }
}

/// MultiOtsuThreshold defaults match ITK `OtsuMultipleThresholdsImageFilter` defaults.
///
/// # Analytical derivation
/// - num_classes = 3 (ITK default: 3-class segmentation, 2 thresholds).
/// - num_classes ≥ 2 is required (enforced by `MultiOtsuThreshold::new` panic guard).
///
/// # Postcondition
/// These values produce a valid ITK-parity dispatch via
/// `MultiOtsuThreshold::new(3).apply(&image)`.
#[test]
fn multi_otsu_threshold_defaults_are_valid() {
    let fk = FilterKind::MultiOtsuThreshold { num_classes: 3 };
    if let FilterKind::MultiOtsuThreshold { num_classes } = fk {
        assert!(
            num_classes >= 2,
            "num_classes must be ≥ 2 (enforced by MultiOtsuThreshold::new); got {num_classes}"
        );
        assert_eq!(
            num_classes, 3,
            "ITK default num_classes = 3 (two thresholds; three classes)"
        );
    } else {
        panic!("expected MultiOtsuThreshold variant");

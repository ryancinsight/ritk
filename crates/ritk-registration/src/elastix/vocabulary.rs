//! The elastix parameter vocabulary: which parameters ritk recognizes,
//! and what happens to each one.
//!
//! [`fidelity_report`] accounts for *every* entry of a map with one of
//! three dispositions:
//!
//! - [`Disposition::Applied`] — execution consumes the parameter with
//!   its elastix semantics (for component selectors such as
//!   `Transform`, the named component is the one that runs).
//! - [`Disposition::RecognizedNotApplied`] — a standard elastix
//!   parameter that ritk understands but does not act on in this
//!   slice, with the reason recorded. The parameter stays in the
//!   model; it is never silently dropped.
//! - [`Disposition::RefusedByName`] — the parameter (or the value it
//!   carries) names a capability ritk does not have. Registration
//!   refuses to run while a map carries one, naming it, instead of
//!   substituting something else. The resampling trio
//!   (`ResampleInterpolator`, `FinalBSplineInterpolationOrder`,
//!   `DefaultPixelValue`) is exempt at registration time: those
//!   parameters govern final resampling, are carried into the output
//!   transform map, and are enforced by [`super::transformix()`].

use super::parameter_map::{ParameterMap, ParameterValue};

/// What execution does with one parameter entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Disposition {
    /// Consumed by execution with its elastix semantics.
    Applied,
    /// Standard elastix vocabulary, understood but not acted on.
    RecognizedNotApplied {
        /// Why the parameter has no effect in this slice.
        reason: &'static str,
    },
    /// Names a capability ritk does not have.
    RefusedByName {
        /// Why ritk cannot honour it.
        reason: &'static str,
    },
}

/// The accounting for one entry of a parameter map.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterAssessment {
    /// Parameter name, exactly as written.
    pub name: String,
    /// The entry's values.
    pub values: Vec<ParameterValue>,
    /// What execution does with this entry.
    pub disposition: Disposition,
}

/// The full accounting of one parameter map: one assessment per entry,
/// in file order. By construction every entry is accounted for.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FidelityReport {
    /// One assessment per map entry, in file order.
    pub assessments: Vec<ParameterAssessment>,
}

impl FidelityReport {
    /// Assessments whose disposition is a refusal.
    pub fn refused(&self) -> impl Iterator<Item = &ParameterAssessment> {
        self.assessments
            .iter()
            .filter(|a| matches!(a.disposition, Disposition::RefusedByName { .. }))
    }

    /// Number of refused entries.
    #[must_use]
    pub fn refused_count(&self) -> usize {
        self.refused().count()
    }

    /// Number of applied entries.
    #[must_use]
    pub fn applied_count(&self) -> usize {
        self.assessments
            .iter()
            .filter(|a| a.disposition == Disposition::Applied)
            .count()
    }

    /// The first refusal, if any — the one registration would name.
    #[must_use]
    pub fn first_refusal(&self) -> Option<&ParameterAssessment> {
        self.refused().next()
    }
}

/// Parameters that govern final resampling rather than optimization.
/// Registration carries them into the output transform map instead of
/// refusing on them; [`super::transformix()`] enforces them.
pub(super) const RESAMPLE_TRIO: [&str; 3] = [
    "ResampleInterpolator",
    "FinalBSplineInterpolationOrder",
    "DefaultPixelValue",
];

/// Account for every entry of `map`.
#[must_use]
pub fn fidelity_report(map: &ParameterMap) -> FidelityReport {
    let stage = Stage::of(map);
    let selected = super::controls::selected(map);
    // Count borrowed names once, preserving order and both copies in the report.
    let mut counts = std::collections::HashMap::with_capacity(map.len());
    for (name, _) in map.entries() {
        *counts.entry(name).or_insert(0usize) += 1;
    }
    FidelityReport {
        assessments: map
            .entries()
            .map(|(name, values)| ParameterAssessment {
                name: name.to_string(),
                values: values.to_vec(),
                disposition: if counts[name] > 1 {
                    Disposition::RefusedByName {
                        reason: "duplicate parameter entries are ambiguous",
                    }
                } else {
                    classify(map, stage, selected, name, values)
                },
            })
            .collect(),
    }
}

/// The transform family a map drives; metric support differs by stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stage {
    /// Translation / Euler / Affine (the classical engine).
    AffineFamily,
    /// B-spline FFD.
    BSpline,
}

impl Stage {
    pub(super) fn of(map: &ParameterMap) -> Self {
        match map.get_text("Transform") {
            Some("BSplineTransform") => Self::BSpline,
            _ => Self::AffineFamily,
        }
    }
}

const SAMPLER_REASON: &str =
    "the classical engine always samples every voxel; sampled metric estimates are not reproduced";
const OPTIMIZER_DETAIL_REASON: &str =
    "a detail of the named ITK optimizer; the realizing engine has no equivalent knob";
const OUTPUT_REASON: &str =
    "registration returns the transform map in memory; image output is the caller's concern";
const RESAMPLE_REASON: &str =
    "governs final resampling, not optimization; carried into the output map and enforced by transformix";

fn classify(
    map: &ParameterMap,
    stage: Stage,
    selected: bool,
    name: &str,
    values: &[ParameterValue],
) -> Disposition {
    if let Some(disposition) = super::controls::classify(map, selected, name, values) {
        return disposition;
    }
    match name {
        // Component selectors and execution inputs.
        "Transform" => classify_transform(values),
        "Metric" => classify_metric(stage, values),
        "Optimizer" => classify_optimizer(map, values),
        "Interpolator" => classify_interpolator(map, values),
        "ResampleInterpolator" => classify_resample_interpolator(map, values),
        "Resampler" => match first_text(values) {
            Some("DefaultResampler") => Disposition::RecognizedNotApplied {
                reason: RESAMPLE_REASON,
            },
            Some(_) => Disposition::RefusedByName {
                reason: "only the DefaultResampler exists in ritk",
            },
            None => invalid(),
        },
        "HowToCombineTransforms" => match first_text(values) {
            Some("Compose") => Disposition::Applied,
            Some("Add") => Disposition::RefusedByName {
                reason: "only transform composition is implemented, not addition",
            },
            _ => invalid(),
        },
        "TransformParameters" | "CenterOfRotationPoint" | "GridSize" | "GridSpacing"
        | "GridOrigin" | "GridIndex" | "NumberOfResolutions" | "MaximumNumberOfIterations"
        | "NumberOfHistogramBins" | "BSplineInterpolationOrder"
        | "FinalBSplineInterpolationOrder" | "DefaultPixelValue" => Disposition::Applied,
        "FinalGridSpacingInPhysicalUnits" | "FinalGridSpacingInVoxels" => match stage {
            Stage::BSpline => Disposition::Applied,
            Stage::AffineFamily => Disposition::RecognizedNotApplied {
                reason: "only B-spline stages consume a control-grid spacing",
            },
        },
        "GridSpacingSchedule" => match stage {
            Stage::BSpline => {
                if grid_schedule_is_halving(map) {
                    Disposition::Applied
                } else {
                    Disposition::RecognizedNotApplied {
                        reason: "the FFD engine refines its grid by halving; only the first schedule entry sets the initial spacing",
                    }
                }
            }
            Stage::AffineFamily => Disposition::RecognizedNotApplied {
                reason: "only B-spline stages consume a control-grid spacing",
            },
        },
        "GridDirection" => {
            let identity: Vec<f64> = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            match numbers(values) {
                Some(d) if d == identity => Disposition::Applied,
                Some(_) => Disposition::RefusedByName {
                    reason: "non-identity grid directions belong to the physical-frame conversion in classical::native",
                },
                None => invalid(),
            }
        }
        "BSplineTransformSplineOrder" => match numbers(values).as_deref() {
            Some([order]) if *order == 3.0 => Disposition::Applied,
            Some(_) => Disposition::RefusedByName {
                reason: "only cubic (order 3) B-spline transforms are supported",
            },
            None => invalid(),
        },
        "ImagePyramidSchedule" | "FixedImagePyramidSchedule" | "MovingImagePyramidSchedule" => {
            match stage {
                Stage::AffineFamily => Disposition::Applied,
                Stage::BSpline => Disposition::RecognizedNotApplied {
                    reason: "the FFD engine refines its control grid instead of downsampling the images",
                },
            }
        }
        "InitialTransformParametersFileName" => match first_text(values) {
            Some("NoInitialTransform") => Disposition::Applied,
            Some(_) => Disposition::RefusedByName {
                reason: "chained transform files are not loaded; pass the maps to register in order",
            },
            None => invalid(),
        },
        // Sampling.
        "ImageSampler" => match first_text(values) {
            Some("Full") => Disposition::Applied,
            Some(_) => Disposition::RecognizedNotApplied { reason: SAMPLER_REASON },
            None => invalid(),
        },
        "NumberOfSpatialSamples" | "NewSamplesEveryIteration" => {
            Disposition::RecognizedNotApplied { reason: SAMPLER_REASON }
        }
        // Optimizer details of the named ITK optimizers.
        "SP_a" | "SP_alpha" | "SP_A" | "AutomaticParameterEstimation"
        | "AutomaticScalesEstimation" | "UseJacobianPreconditioning" | "MaximumStepLength"
        | "MinimumStepLength" | "GradientMagnitudeTolerance" | "RelaxationFactor" | "Scales" => {
            Disposition::RecognizedNotApplied {
                reason: OPTIMIZER_DETAIL_REASON,
            }
        }
        // Pyramids: the smoothing itself is not reproduced; the
        // schedule factors are what execution consumes.
        "FixedImagePyramid" | "MovingImagePyramid" | "ImagePyramid" => {
            Disposition::RecognizedNotApplied {
                reason: "pyramid smoothing is not reproduced; schedule factors are applied by box downsampling",
            }
        }
        // Initialization.
        "AutomaticTransformInitialization" | "AutomaticTransformInitializationMethod" => {
            Disposition::RecognizedNotApplied {
                reason: "registration starts from the identity or the map's TransformParameters; automatic centering is not reproduced",
            }
        }
        // Output writing.
        "WriteResultImage" | "WriteResultImageAfterEachResolution"
        | "WriteResultImageAfterEachIteration" | "ResultImageFormat" | "ResultImagePixelType"
        | "CompressResultImage" => Disposition::RecognizedNotApplied { reason: OUTPUT_REASON },
        // Frame declarations.
        "FixedImageDimension" | "MovingImageDimension" => match numbers(values).as_deref() {
            Some([d]) if *d == 3.0 => Disposition::RecognizedNotApplied {
                reason: "the dimension is implied by the input volumes",
            },
            Some(_) => Disposition::RefusedByName {
                reason: "this surface is 3-D only",
            },
            None => invalid(),
        },
        "FixedInternalImagePixelType" | "MovingInternalImagePixelType" => {
            Disposition::RecognizedNotApplied {
                reason: "volumes are f64 on this surface",
            }
        }
        "UseDirectionCosines" => Disposition::RecognizedNotApplied {
            reason: "index-space surface; direction cosines belong to the physical-frame conversion in classical::native",
        },
        // Masks.
        "ErodeMask" | "ErodeFixedMask" | "ErodeMovingMask" => {
            Disposition::RecognizedNotApplied {
                reason: "mask erosion is not reproduced; the engine guards overlap by support count",
            }
        }
        // Metric combination weights and diagnostics.
        "Metric0Weight" | "Metric1Weight" | "Metric2Weight" => {
            Disposition::RecognizedNotApplied {
                reason: "metric weights are not reproduced; a penalty metric contributes through the engine's own regularization only",
            }
        }
        "ShowExactMetricValue" | "CheckNumberOfSamples" | "RequiredRatioOfValidSamples"
        | "NumberOfSamplesForExactGradient" => Disposition::RecognizedNotApplied {
            reason: "an engine diagnostic switch with no ritk counterpart",
        },
        "Registration" => Disposition::RecognizedNotApplied {
            reason: "execution is per-map; multi-map chains are composed by register",
        },
        _ => Disposition::RefusedByName {
            reason: "not part of the recognized elastix parameter vocabulary; preserved in the model and reported, never dropped",
        },
    }
}

/// Whether a `GridSpacingSchedule` follows the halving ladder the FFD
/// engine refines by: entry `r` (scalar per resolution, or per-axis)
/// must equal entry 0 divided by `2^r`.
fn grid_schedule_is_halving(map: &ParameterMap) -> bool {
    let Some(schedule) = map.get_numbers("GridSpacingSchedule") else {
        return false;
    };
    let resolutions = map.get_number("NumberOfResolutions").unwrap_or(1.0) as usize;
    if resolutions == 0 || schedule.is_empty() || schedule.len() % resolutions != 0 {
        return false;
    }
    let per = schedule.len() / resolutions;
    (0..resolutions).all(|r| {
        (0..per).all(|a| {
            let expected = schedule[a] / (1u32 << r) as f64;
            let actual = schedule[r * per + a];
            (actual - expected).abs() <= 1e-6 * expected.abs().max(1.0)
        })
    })
}

fn invalid() -> Disposition {
    Disposition::RefusedByName {
        reason: "the entry is malformed for its role (missing or wrongly typed value)",
    }
}

fn first_text(values: &[ParameterValue]) -> Option<&str> {
    values.first().and_then(ParameterValue::as_text)
}

fn numbers(values: &[ParameterValue]) -> Option<Vec<f64>> {
    values.iter().map(ParameterValue::as_number).collect()
}

fn classify_transform(values: &[ParameterValue]) -> Disposition {
    match first_text(values) {
        Some("TranslationTransform" | "EulerTransform" | "AffineTransform" | "BSplineTransform") => {
            Disposition::Applied
        }
        Some("SimilarityTransform") => Disposition::RefusedByName {
            reason: "no similarity-constrained optimizer exists; the affine engine does not stay on the similarity manifold",
        },
        Some(_) => Disposition::RefusedByName {
            reason: "no ritk counterpart for this transform type",
        },
        None => invalid(),
    }
}

fn classify_metric(stage: Stage, values: &[ParameterValue]) -> Disposition {
    let mut worst = Disposition::Applied;
    for value in values {
        let disposition = match value.as_text() {
            Some("AdvancedMattesMutualInformation" | "NormalizedMutualInformation") => match stage {
                Stage::AffineFamily => Disposition::Applied,
                Stage::BSpline => Disposition::RefusedByName {
                    reason: "the B-spline FFD engine optimizes normalized cross-correlation; an MI-driven FFD variant does not exist yet",
                },
            },
            Some("AdvancedNormalizedCorrelation" | "NormalizedCorrelation") => match stage {
                Stage::BSpline => Disposition::Applied,
                Stage::AffineFamily => Disposition::RefusedByName {
                    reason: "the classical engine optimizes mutual information only; NCC drives the B-spline FFD engine, not this stage",
                },
            },
            Some("TransformBendingEnergyPenalty" | "TransformRigidityPenalty"
                | "DistancePreservingRigidityPenalty") => Disposition::RecognizedNotApplied {
                reason: "penalty metrics are not separately weighted; the engines apply their own regularization",
            },
            Some("AdvancedMeanSquares") => Disposition::RefusedByName {
                reason: "MSE exists on the autodiff path (metric::autodiff) but is not wired to these engines in this slice",
            },
            Some(_) => Disposition::RefusedByName {
                reason: "no ritk counterpart for this metric",
            },
            None => invalid(),
        };
        worst = worst.join(disposition);
    }
    worst
}

fn classify_optimizer(map: &ParameterMap, values: &[ParameterValue]) -> Disposition {
    if values.len() != 1 {
        return invalid();
    }
    match first_text(values) {
        Some(
            "AdaptiveStochasticGradientDescent" | "StandardGradientDescent" | "GradientDescent"
            | "RegularStepGradientDescent",
        ) => Disposition::RecognizedNotApplied {
            reason: "the stage runs its existing engine, not the named elastix descent algorithm",
        },
        Some("QuasiNewtonLBFGS") if super::controls::supported(map) => Disposition::Applied,
        Some("QuasiNewtonLBFGS") => Disposition::RefusedByName {
            reason: "Daedalus requires translation or affine and a single differentiable Mattes MI metric",
        },
        Some("FullSearch") => Disposition::RefusedByName {
            reason: "exhaustive search exists only for rigid pose seeding (classical::rigid_search), not as a stage optimizer",
        },
        Some("Simplex") => Disposition::RefusedByName {
            reason: "Nelder-Mead exists only as the rigid-search polish, not as a stage optimizer",
        },
        Some(_) => Disposition::RefusedByName {
            reason: "no ritk counterpart for this optimizer",
        },
        None => invalid(),
    }
}

fn classify_interpolator(map: &ParameterMap, values: &[ParameterValue]) -> Disposition {
    match first_text(values) {
        Some("LinearInterpolator") => Disposition::Applied,
        Some("BSplineInterpolator") => {
            let order = map.get_number("BSplineInterpolationOrder").unwrap_or(3.0);
            if order <= 1.0 {
                Disposition::Applied
            } else {
                Disposition::RefusedByName {
                    reason: "the classical engine samples trilinearly; B-spline sampling above order 1 is not reproduced",
                }
            }
        }
        Some("NearestNeighborInterpolator") => Disposition::RefusedByName {
            reason:
                "the classical engine does not sample with nearest-neighbour during optimization",
        },
        Some(_) => Disposition::RefusedByName {
            reason: "no ritk counterpart for this interpolator",
        },
        None => invalid(),
    }
}

fn classify_resample_interpolator(map: &ParameterMap, values: &[ParameterValue]) -> Disposition {
    match first_text(values) {
        Some("LinearInterpolator" | "FinalLinearInterpolator") => Disposition::Applied,
        Some("NearestNeighborInterpolator" | "FinalNearestNeighborInterpolator") => {
            Disposition::Applied
        }
        Some("BSplineInterpolator") => {
            let order = map.get_number("BSplineInterpolationOrder").unwrap_or(3.0);
            if order <= 1.0 {
                Disposition::Applied
            } else {
                Disposition::RefusedByName {
                    reason: "B-spline resampling above order 1 is not wired to the f64 volume path in this slice",
                }
            }
        }
        Some("FinalBSplineInterpolator") => {
            let order = map
                .get_number("FinalBSplineInterpolationOrder")
                .unwrap_or(3.0);
            if order <= 1.0 {
                Disposition::Applied
            } else {
                Disposition::RefusedByName {
                    reason: "cubic B-spline resampling exists in ritk-interpolation on Coeus tensors; the f64 volume adapter is not built in this slice",
                }
            }
        }
        Some(_) => Disposition::RefusedByName {
            reason: "no ritk counterpart for this resample interpolator",
        },
        None => invalid(),
    }
}

impl Disposition {
    /// The more severe of two dispositions (Refused > Recognized > Applied).
    fn join(self, other: Self) -> Self {
        fn rank(d: &Disposition) -> u8 {
            match d {
                Disposition::Applied => 0,
                Disposition::RecognizedNotApplied { .. } => 1,
                Disposition::RefusedByName { .. } => 2,
            }
        }
        if rank(&other) > rank(&self) {
            other
        } else {
            self
        }
    }
}

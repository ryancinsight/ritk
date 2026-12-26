// ── Re-export gaussian_kernel from ritk-core::filter ────────────────────────────
pub use ritk_tensor_ops::gaussian_kernel;

// ── Bias correction ──────────────────────────────────────────────────────────
pub mod bias;
pub use bias::N4BiasFieldCorrectionFilter;
pub mod bspline_decomposition;
pub use bspline_decomposition::bspline_decomposition;
pub mod color;
pub use color::map_color_components;
pub mod colormap;
pub use colormap::{
    Colormap, LabelMapContourOverlayFilter, LabelOverlayFilter, LabelToRGBFilter,
    ScalarToRGBColormapFilter,
};
pub mod sources;
pub use sources::{
    gabor_image_source, gaussian_image_source, grid_image_source, physical_point_image_source,
};

// ── Denoising & smoothing ────────────────────────────────────────────────────
pub mod bilateral;
pub mod diffusion;
pub mod discrete_gaussian;
pub mod discrete_gaussian_derivative;
pub mod gaussian;
pub mod median;
pub mod mppca;
pub mod noise;
pub mod recursive_gaussian;
pub mod smoothing;

pub use bilateral::{BilateralFilter, RangeSigma, SpatialSigma};
pub use diffusion::{
    AnisotropicDiffusionFilter, BinaryMinMaxCurvatureFlowConfig,
    BinaryMinMaxCurvatureFlowImageFilter, CoherenceConfig, CoherenceEnhancingDiffusionFilter,
    ConductanceFunction, ConductanceKernel, CurvatureAnisotropicDiffusionFilter, CurvatureConfig,
    CurvatureFlowConfig, CurvatureFlowImageFilter, DiffusionConfig, ExponentialConductance,
    GradientAnisotropicDiffusionFilter, GradientDiffusionConfig, MinMaxCurvatureFlowConfig,
    MinMaxCurvatureFlowImageFilter, QuadraticConductance, SpeckleReducingDiffusionFilter,
    SradConfig, StableSteps,
};
pub use discrete_gaussian::{DiscreteGaussianFilter, SpacingMode};
pub use discrete_gaussian_derivative::DiscreteGaussianDerivativeFilter;
pub use gaussian::GaussianFilter;
pub use median::MedianFilter;
pub use mppca::{MpEstimator, MpPcaDenoiser, MpPcaError, MpPcaOutput, PatchExtent};
pub use noise::{
    AdditiveGaussianNoiseFilter, SaltAndPepperNoiseFilter, ShotNoiseFilter, SpeckleNoiseFilter,
};
pub use recursive_gaussian::{
    gradient_recursive_gaussian_components, DerivativeOrder, RecursiveGaussianFilter,
    ScaleNormalization,
};
pub use smoothing::{
    BinomialBlurImageFilter, BoxMeanImageFilter, BoxSigmaImageFilter, MeanImageFilter,
    NoiseImageFilter, RankImageFilter, SpatialConvolutionFilter,
};

// ── Intensity & histogram ────────────────────────────────────────────────────
pub mod intensity;

pub use intensity::binary_ops::{AddOp, BinaryOp, BinaryOpFilter, MaxOp};
pub use intensity::{
    AbsImageFilter, AbsoluteValueDifferenceImageFilter, AcosImageFilter,
    AdaptiveHistogramEqualizationFilter, AddImageFilter, AndImageFilter, AsinImageFilter,
    Atan2ImageFilter, AtanImageFilter, BedSeparationConfig, BedSeparationFilter,
    BinaryMagnitudeImageFilter, BinaryNotImageFilter, BinaryThresholdImageFilter,
    BitwiseNotImageFilter, BlendImageFilter, BoundedReciprocalImageFilter, ClaheFilter,
    ClaheScratch, ClampImageFilter, ClampPolicy, ComponentPolicy, CosImageFilter,
    DivideFloorImageFilter, DivideImageFilter, DivideRealImageFilter, DoubleThresholdImageFilter,
    EqualImageFilter, ExpImageFilter, ExpNegativeImageFilter, GreaterEqualImageFilter,
    GreaterImageFilter, HistogramEqualizationFilter, ImageMaxFilter, ImageMinFilter,
    IntensityWindowingFilter, InvertIntensityFilter, LessEqualImageFilter, LessImageFilter,
    Log10ImageFilter, LogImageFilter, MaskImageFilter, MaskNegatedImageFilter,
    MaskedAssignImageFilter, ModulusImageFilter, MultiplyImageFilter, NormalizeImageFilter,
    NormalizeToConstantImageFilter, NotEqualImageFilter, NotImageFilter, OrImageFilter,
    PowImageFilter, RescaleIntensityFilter, RoundImageFilter, ShiftScaleImageFilter,
    SigmoidImageFilter, SinImageFilter, SqrtImageFilter, SquareImageFilter,
    SquaredDifferenceImageFilter, SubtractImageFilter, SuvBodyWeightImageFilter, TanImageFilter,
    TernaryAddImageFilter, TernaryMagnitudeImageFilter, TernaryMagnitudeSquaredImageFilter,
    ThresholdImageFilter, ThresholdMode, UnaryMinusImageFilter, UnsharpMaskFilter, XorImageFilter,
    ZeroCrossingImageFilter,
};

// ── Morphology ────────────────────────────────────────────────────────────────
pub mod morphology;

pub use morphology::{
    voxel_radii_for_physical_radius, BinaryContourImageFilter, BinaryDilateFilter,
    BinaryErodeFilter, BinaryFillholeFilter, BinaryMorphologicalClosing,
    BinaryMorphologicalOpening, BinaryPruningFilter, BinaryThinningFilter, BlackTopHatFilter,
    ClosingByReconstructionFilter, Connectivity, ErodeObjectMorphologyFilter, Foreground,
    ForegroundValue, GrayscaleClosingFilter, GrayscaleDilation, GrayscaleErosion,
    GrayscaleFillholeFilter, GrayscaleGeodesicDilationFilter, GrayscaleGeodesicErosionFilter,
    GrayscaleGrindPeakFilter, GrayscaleMorphologicalGradientFilter, GrayscaleOpeningFilter,
    HConcaveFilter, HConvexFilter, HMaximaFilter, HMinimaFilter, HitOrMissTransform,
    HoleFillCandidates, LabelClosing, LabelContourImageFilter, LabelDilation, LabelErosion,
    LabelOpening, MorphologicalReconstruction, OpeningByReconstructionFilter, ReconstructionMode,
    RegionalMaximaFilter, RegionalMinimaFilter, ValuedRegionalMaximaFilter,
    ValuedRegionalMinimaFilter, VotingBinaryHoleFillingImageFilter, VotingBinaryImageFilter,
    WhiteTopHatFilter,
};

// ── Edge detection & vesselness ──────────────────────────────────────────────
pub mod edge;
pub mod vesselness;

pub use edge::{
    emboss_plane, CannyEdgeDetectionImageFilter, CannyEdgeDetector, DerivativeImageFilter,
    EmbossError, GaussianSigma, GradientImageFilter, GradientMagnitudeFilter,
    GradientRecursiveGaussianImageFilter, InvalidGaussianSigma, InvalidSmoothingSigma,
    LaplacianFilter, LaplacianOfGaussianFilter, LaplacianSharpeningFilter, SobelFilter,
    ZeroCrossingBasedEdgeDetectionFilter,
};
pub use vesselness::{
    FrangiConfig, FrangiVesselnessFilter, LineMeasure, SatoConfig, SatoLineFilter, VesselPolarity,
};

// ── Frequency domain & deconvolution ─────────────────────────────────────────
pub mod deconvolution;
pub mod fft;

pub use deconvolution::{
    apply_iterative_with_scratch, DeconvolutionScratch, InverseDeconvolution,
    LandweberDeconvolution, LandweberProjection, RichardsonLucyDeconvolution,
    TikhonovDeconvolution, WienerDeconvolution,
};
pub use fft::{
    FftConvolution3DFilter, FftConvolutionFilter, FftFilterKind, FftNormalizedCorrelation3DFilter,
    FftNormalizedCorrelationFilter, FftShiftFilter, ForwardFftFilter, FrequencyDomainFilter,
    HalfHermitianToRealInverseFftFilter, InverseFftFilter, RealFftShiftFilter,
    RealToHalfHermitianForwardFftFilter,
};

// ── Spatial transforms & grid operations ─────────────────────────────────────
pub mod bin_shrink;
pub mod cpr;
pub mod downsample;
pub mod projection;
pub mod pyramid;
pub mod resample;
pub mod transform;

pub use bin_shrink::BinShrinkImageFilter;
pub use cpr::{generate_path, generate_path_batch};
pub use cpr::{CprConfig, CprImageFilter};
pub use downsample::DownsampleFilter;
pub use projection::{
    project_inclusive_slab, BinaryProjectionFilter, BinaryThresholdProjectionFilter,
    InclusiveRange, InclusiveSlabError, MaxIntensityProjectionFilter,
    MeanIntensityProjectionFilter, MedianIntensityProjectionFilter, MinIntensityProjectionFilter,
    ProjectionAxis, SlabReduction, StdDevIntensityProjectionFilter, SumIntensityProjectionFilter,
};
pub use pyramid::{MultiResolutionPyramid, NativeMultiResolutionPyramid};
pub use resample::ResampleImageFilter;
pub use transform::{
    transform_geometry, ConstantPadImageFilter, CyclicShiftImageFilter, ExpandImageFilter,
    FftPadBoundary, FftPadImageFilter, FlipImageFilter, FlipPolicy, MirrorPadImageFilter,
    OrientImageFilter, Padding, PasteImageFilter, PermuteAxesImageFilter,
    RegionOfInterestImageFilter, ShrinkImageFilter, TileMeanShrinkFilter, WrapPadImageFilter,
    ZeroFluxNeumannPadImageFilter,
};

mod native_displacement;
mod native_support;
pub(crate) mod sparse_field;

// ── Surface & distance ───────────────────────────────────────────────────────
pub mod colliding_fronts;
pub mod displacement;
pub mod distance;
pub mod fast_marching;
pub mod fractal_dimension;
pub mod inverse_displacement;
pub mod invert_displacement;
pub mod iso_contour;
pub mod iterative_inverse_displacement;
pub mod masked_fft_correlation;
pub mod normalized_correlation;
pub mod rank;
pub mod reinitialize_level_set;
pub mod surface;
pub mod warp;

// ── New filters ──────────────────────────────────────────────────────────────
pub mod canny_segmentation_level_set;
pub use canny_segmentation_level_set::CannySegmentationLevelSet;

pub mod gibbs_unringing;
pub use gibbs_unringing::{GibbsError, GibbsUnringer, SliceAxis, TvWindow};

pub mod patch_based_denoising;
pub use patch_based_denoising::PatchBasedDenoisingImageFilter;

pub mod scalar_chan_and_vese;
pub use scalar_chan_and_vese::ScalarChanAndVeseDenseLevelSet;

pub use colliding_fronts::CollidingFrontsFilter;
pub use displacement::transform_to_displacement_field;
pub(crate) use distance::signed_maurer_core;
pub use distance::{
    ApproximateSignedDistanceMapFilter, BinarizationThreshold, DistanceMeasure,
    DistanceTransformImageFilter, FastChamferDistanceFilter, SignedDistanceTransformImageFilter,
    SignedMaurerDistanceMapImageFilter,
};
pub use fast_marching::FastMarchingFilter;
pub use fractal_dimension::StochasticFractalDimensionFilter;
pub use inverse_displacement::InverseDisplacementField;
pub use invert_displacement::InvertDisplacementField;
pub use iso_contour::IsoContourDistanceFilter;
pub use iterative_inverse_displacement::IterativeInverseDisplacementField;
pub use masked_fft_correlation::MaskedFftNormalizedCorrelationFilter;
pub use native_displacement::{DisplacementComponents, NativeDisplacementField};
pub use normalized_correlation::normalized_correlation;
pub use rank::{PercentileFilter, RankFilter};
pub use reinitialize_level_set::ReinitializeLevelSetFilter;
pub use surface::{MarchingCubesFilter, Mesh, MeshBuilder};
pub use warp::warp_image;

// ── Anti-alias & contour ─────────────────────────────────────────────────────
pub mod anti_alias_binary;
pub use anti_alias_binary::AntiAliasBinaryImageFilter;
pub mod contour_extractor_2d;
pub use contour_extractor_2d::{Contour, ContourExtractor2DImageFilter, ContourPoint};

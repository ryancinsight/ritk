pub mod binning;
pub mod error;
pub mod histogram;
pub mod image_comparison;
pub mod image_statistics;
pub mod information;
pub mod jacobian;
pub mod label_overlap;
pub mod label_shape_extended;
pub mod label_statistics;
pub mod noise_estimation;
pub mod normalization;
pub mod population;
pub mod position_extrema;
pub mod runs;
pub mod value_indices;
pub use binning::{BinGrid, ClampOutOfRange, DropOutOfRange, OutOfRange};
pub use error::StatisticsError;
pub use histogram::{histogram, histogram_from_slice, Histogram};
pub use image_comparison::{
    dice_coefficient, hausdorff_distance, hausdorff_distance_native, mean_surface_distance,
    mean_surface_distance_native, pearson_correlation, psnr, psnr_native, similarity_index, ssim,
    ssim_native,
};
pub use image_statistics::{
    compute_statistics, compute_statistics_from_slice, masked_statistics,
    masked_statistics_from_slices, ImageStatistics,
};
pub use information::{
    conditional_mutual_information, interaction_information, joint_entropy, joint_entropy_n,
    marginal_entropy, multivariate_variation_of_information, mutual_information,
    mutual_information_mattes, normalized_mutual_information, symmetric_uncertainty,
    total_correlation, variation_of_information,
};
pub use jacobian::{analyze_jacobian, jacobian_determinant, JacobianStats};
pub use label_overlap::{
    label_overlap_measures, label_overlap_measures_from_slices, LabelOverlapMeasures,
};
pub use label_shape_extended::{
    compute_label_shape_statistics_extended, compute_label_shape_statistics_extended_from_slices,
    label_shape_statistics_extended_of_runs, LabelShapeStatisticsExtended,
};
pub use label_statistics::{
    compute_label_intensity_statistics, compute_label_intensity_statistics_from_slices,
    label_intensity_statistics_of_runs, LabelIntensityStatistics,
};
pub use noise_estimation::{
    estimate_noise_mad, estimate_noise_mad_masked, estimate_noise_mad_native,
};
pub use normalization::{
    HistogramMatcher, IntensityRange, MinMaxNormalizer, MriContrast, NativeWhiteStripeResult,
    NyulUdupaNormalizer, WhiteStripeConfig, WhiteStripeNormalizer, WhiteStripeResult,
    ZScoreNormalizer,
};
pub use position_extrema::{maximum_position, minimum_position};
pub use runs::try_for_each_run;
pub use value_indices::{value_indices, ValueIndices};

mod scalar;
pub(crate) use scalar::sort_floats;
pub use scalar::FOREGROUND_THRESHOLD;

#[cfg(test)]
mod tests_label_overlap;

#[cfg(test)]
mod tests_label_shape_extended;

#[cfg(test)]
mod tests_label_runs;

#[cfg(test)]
mod tests_label_shape_moments;

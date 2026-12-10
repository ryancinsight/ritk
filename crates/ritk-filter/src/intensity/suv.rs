//! Standardized Uptake Value (SUV) filters.
//!
//! # Mathematical Specification
//!
//! SUV Body Weight (SUVbw) normalizes tissue radioactivity concentration by the
//! injected dose and the patient's body weight.
//!
//! `SUVbw = (ActivityConcentration_BqML) * (PatientWeight_kg * 1000.0) / InjectedDose_Bq`
//!
//! `InjectedDose_Bq` must be the activity at the time to which the image
//! pixels are decay-corrected (DICOM PS3.3 C.8.9.1.1.5, QIBA FDG-PET profile):
//!
//! - `DecayCorrection (0054,1102) = ADMIN`: pixels are corrected to the
//!   administration time, so the recorded Radionuclide Total Dose (0018,1074)
//!   is used as is ([`SuvBodyWeightImageFilter::new`]).
//! - `DecayCorrection = START`: pixels are corrected to the acquisition
//!   start, so the recorded dose, measured at Radiopharmaceutical Start
//!   Time (0018,1072/1078), must first be decayed over the interval Δt from
//!   injection to that reference:
//!   `A_ref = A_admin · 2^(−Δt / T½)`
//!   ([`SuvBodyWeightImageFilter::with_decay_correction`]).
//! - `DecayCorrection = NONE`: each frame needs its own reference time; decay
//!   the dose to that frame's reference with the same formula.
//!
//! Using the raw dose on a `START` image under-reports SUV by
//! `1 − 2^(−Δt/T½)` (about 31 % for F-18 one hour after injection).
//!
//! ## Invariants
//!
//! - Spatial metadata (shape, origin, spacing, direction) is preserved exactly.
//! - Transforms voxels from Bq/mL to unitless SUV.
//! - `apply`/`apply_native` reject a non-positive or non-finite weight or dose
//!   instead of returning an all-zero image.

use crate::native_support::map_flat_image;
use coeus_core::ComputeBackend;
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec_infallible, rebuild};

/// Convert PET activity concentration (Bq/mL) to SUV Body Weight (SUVbw).
///
/// # Example
///
/// ```no_run
/// # use ritk_filter::SuvBodyWeightImageFilter;
/// // patient_weight = 75.0 kg, total_dose = 350,000,000 Bq
/// let filter = SuvBodyWeightImageFilter::new(75.0, 350e6);
/// ```
#[derive(Debug, Clone)]
pub struct SuvBodyWeightImageFilter {
    /// Patient weight in kg (DICOM 0010,1030).
    pub patient_weight_kg: f64,
    /// Injected activity in Bq at the image's decay-correction reference time.
    ///
    /// For `DecayCorrection = ADMIN` this is Radionuclide Total Dose
    /// (0018,1074). For `START` or `NONE`, build the filter with
    /// [`Self::with_decay_correction`] so the dose is decayed to the reference.
    pub total_dose_bq: f64,
}

impl SuvBodyWeightImageFilter {
    /// Create a new SUVbw filter.
    ///
    /// # Arguments
    /// * `patient_weight_kg` - Patient weight in kilograms.
    /// * `total_dose_bq` - Total injected dose in Becquerels.
    pub fn new(patient_weight_kg: f64, total_dose_bq: f64) -> Self {
        Self {
            patient_weight_kg,
            total_dose_bq,
        }
    }

    /// Create an SUVbw filter whose dose is decayed from the administration
    /// time to the image's decay-correction reference time.
    ///
    /// `A_ref = administered_dose_bq · 2^(−elapsed_s / half_life_s)`
    /// (DICOM PS3.3 C.8.9.1.1.5; QIBA). Use this for
    /// `DecayCorrection = START` (reference = acquisition/series start) or
    /// per frame for `NONE`.
    ///
    /// # Arguments
    /// * `patient_weight_kg` - Patient weight in kilograms (0010,1030).
    /// * `administered_dose_bq` - Radionuclide Total Dose (0018,1074) in Bq,
    ///   measured at Radiopharmaceutical Start Time.
    /// * `half_life_s` - Radionuclide Half Life (0018,1075) in seconds.
    /// * `elapsed_s` - Seconds from Radiopharmaceutical Start Time to the
    ///   image's decay-correction reference time.
    ///
    /// # Errors
    /// Returns an error when the weight, dose or half-life is not finite and
    /// positive, or `elapsed_s` is not finite and non-negative.
    pub fn with_decay_correction(
        patient_weight_kg: f64,
        administered_dose_bq: f64,
        half_life_s: f64,
        elapsed_s: f64,
    ) -> anyhow::Result<Self> {
        validate_positive("patient weight (kg)", patient_weight_kg)?;
        validate_positive("administered dose (Bq)", administered_dose_bq)?;
        validate_positive("radionuclide half-life (s)", half_life_s)?;
        if !elapsed_s.is_finite() || elapsed_s < 0.0 {
            anyhow::bail!("SUV decay interval must be finite and non-negative, got {elapsed_s} s");
        }
        let decayed = administered_dose_bq * (-elapsed_s / half_life_s).exp2();
        validate_positive("decayed dose (Bq)", decayed)?;
        Ok(Self::new(patient_weight_kg, decayed))
    }

    /// Calculate the multiplicative factor to convert Bq/mL to SUVbw.
    #[inline]
    pub fn suv_factor(&self) -> f64 {
        // SUVbw = (Bq/mL) * (kg * 1000 g/kg) / Bq
        if self.total_dose_bq <= 0.0 {
            return 0.0;
        }
        (self.patient_weight_kg * 1000.0) / self.total_dose_bq
    }

    /// Apply the filter to a 3-D image.
    ///
    /// Returns a new `Image` with identical spatial metadata and
    /// voxel values transformed to SUVbw.
    ///
    /// # Errors
    /// Returns an error when the weight or dose is not finite and positive.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        self.validate()?;
        let (vals_vec, dims) = extract_vec_infallible(image);
        let vals = &vals_vec;

        let factor = self.suv_factor();

        let out_vals: Vec<f32> = vals.iter().map(|&v| (v as f64 * factor) as f32).collect();

        Ok(rebuild(out_vals, dims, image))
    }

    /// Apply the SUVbw conversion to a Coeus-native image.
    ///
    /// # Errors
    /// Returns an error when the weight or dose is not finite and positive.
    pub fn apply_native<B>(
        &self,
        image: &Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<Image<f32, B, 3>>
    where
        B: ComputeBackend,
    {
        self.validate()?;
        let factor = self.suv_factor();
        map_flat_image(image, backend, move |values, _| {
            values
                .iter()
                .map(|&value| (f64::from(value) * factor) as f32)
                .collect()
        })
    }

    fn validate(&self) -> anyhow::Result<()> {
        validate_positive("patient weight (kg)", self.patient_weight_kg)?;
        validate_positive("injected dose (Bq)", self.total_dose_bq)
    }
}

fn validate_positive(name: &str, value: f64) -> anyhow::Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        anyhow::bail!("SUV {name} must be finite and positive, got {value}")
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
    use super::*;

    use coeus_core::SequentialBackend;
    use ritk_image::Image as NativeImage;
    use ritk_image::Image;
    use ritk_spatial::{Direction, Point, Spacing};

    type B = coeus_core::SequentialBackend;

    fn make_image(vals: Vec<f32>, shape: [usize; 3]) -> Image<f32, B, 3> {
        use ritk_image::tensor::Tensor;
        let tensor = Tensor::<f32, B>::from_slice(shape, &vals).unwrap();
        Image::new(
            tensor,
            Point::new([0.0_f64, 0.0, 0.0]),
            Spacing::new([1.0_f64, 1.0, 1.0]),
            Direction::identity(),
        )
        .expect("invariant: fixture tensor has the declared rank")
    }

    fn voxels(img: &Image<f32, B, 3>) -> Vec<f32> {
        img.data_slice()
            .expect("invariant: contiguous host storage")
            .to_vec()
    }

    #[test]
    fn test_suv_factor_calculation() {
        // 75 kg patient, 350 MBq dose
        let filter = SuvBodyWeightImageFilter::new(75.0, 350e6);
        let factor = filter.suv_factor();
        // 75000 / 350000000 = 0.0002142857...
        let expected = 75000.0 / 350_000_000.0;
        assert!((factor - expected).abs() < 1e-9);
    }

    #[test]
    fn test_suv_apply() {
        let filter = SuvBodyWeightImageFilter::new(75.0, 350e6);
        let factor = filter.suv_factor() as f32;

        // 10000 Bq/mL should become ~2.14 SUV
        let img = make_image(vec![0.0, 10000.0, 20000.0], [1, 1, 3]);
        let out = filter.apply(&img).unwrap();
        let v = voxels(&out);

        assert!((v[0] - 0.0).abs() < 1e-5);
        assert!((v[1] - 10000.0 * factor).abs() < 1e-5);
        assert!((v[2] - 20000.0 * factor).abs() < 1e-5);
    }

    #[test]
    fn test_suv_zero_dose_safety() {
        let filter = SuvBodyWeightImageFilter::new(75.0, 0.0);
        assert_eq!(filter.suv_factor(), 0.0);
    }

    /// QIBA reference: F-18 (T½ = 6586.2 s), 350 MBq, 75 kg, 10 kBq/mL,
    /// `DecayCorrection = START` 60 min after injection gives SUV 3.130.
    #[test]
    fn decay_corrected_suv_matches_qiba_reference_for_start_images() {
        let filter =
            SuvBodyWeightImageFilter::with_decay_correction(75.0, 350e6, 6586.2, 3600.0).unwrap();
        let suv = 10_000.0 * filter.suv_factor();
        let expected = 10_000.0 * 75_000.0 / (350e6 * (-3600.0_f64 / 6586.2).exp2());
        assert!((suv - expected).abs() < 1e-9, "suv {suv} != {expected}");
        assert!((suv - 3.130).abs() < 5e-4, "suv {suv} != QIBA 3.130");

        let out = filter
            .apply(&make_image(vec![10_000.0], [1, 1, 1]))
            .unwrap();
        assert!((f64::from(voxels(&out)[0]) - 3.130).abs() < 5e-4);
    }

    #[test]
    fn zero_elapsed_decay_matches_admin_reference() {
        let decayed =
            SuvBodyWeightImageFilter::with_decay_correction(75.0, 350e6, 6586.2, 0.0).unwrap();
        assert_eq!(decayed.total_dose_bq, 350e6);
    }

    #[test]
    fn decay_correction_rejects_invalid_inputs() {
        for (weight, dose, half_life, elapsed) in [
            (0.0, 350e6, 6586.2, 0.0),
            (75.0, 0.0, 6586.2, 0.0),
            (75.0, 350e6, 0.0, 0.0),
            (75.0, 350e6, 6586.2, -1.0),
            (75.0, 350e6, 6586.2, f64::NAN),
        ] {
            assert!(SuvBodyWeightImageFilter::with_decay_correction(
                weight, dose, half_life, elapsed
            )
            .is_err());
        }
    }

    #[test]
    fn apply_rejects_non_positive_dose_instead_of_zeroing() {
        let img = make_image(vec![10_000.0], [1, 1, 1]);
        assert!(SuvBodyWeightImageFilter::new(75.0, 0.0)
            .apply(&img)
            .is_err());
        assert!(SuvBodyWeightImageFilter::new(75.0, -1.0)
            .apply_native(&img, &SequentialBackend)
            .is_err());
        assert!(SuvBodyWeightImageFilter::new(f64::NAN, 350e6)
            .apply(&img)
            .is_err());
    }

    #[test]
    fn native_suv_matches_the_tensor_backed_values_and_metadata() {
        let filter = SuvBodyWeightImageFilter::new(75.0, 350e6);
        let values = vec![0.0, 10_000.0, 20_000.0];
        let legacy = filter
            .apply(&make_image(values.clone(), [1, 1, 3]))
            .expect("tensor-backed SUV succeeds");
        let native = NativeImage::from_flat_on(
            values,
            [1, 1, 3],
            Point::new([1.0, 2.0, 3.0]),
            Spacing::new([0.5, 1.0, 2.0]),
            Direction::identity(),
            &SequentialBackend,
        )
        .expect("invariant: valid native image");
        let output = filter
            .apply_native(&native, &SequentialBackend)
            .expect("native SUV succeeds");

        assert_eq!(
            output.data_slice().expect("invariant: contiguous storage"),
            voxels(&legacy)
        );
        assert_eq!(output.origin(), native.origin());
        assert_eq!(output.spacing(), native.spacing());
        assert_eq!(output.direction(), native.direction());
    }
}

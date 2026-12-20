//! Typed diffusion-weighting signal prediction for [`super::DiffusionTensor`].

use ritk_diffusion_scheme::{diffusivity_from_mm2_per_s, DiffusionWeighting};

use super::DiffusionTensor;

impl DiffusionTensor {
    /// Predicted signal at a unit gradient direction using a typed weighting.
    ///
    /// Computes `b · gᵀDg` through [`DiffusionWeighting::attenuation_exponent`]
    /// in canonical SI units.
    ///
    /// ```compile_fail
    /// use ritk_diffusion::dti::DiffusionTensor;
    /// use ritk_diffusion_scheme::diffusivity_from_mm2_per_s;
    ///
    /// fn check(tensor: &DiffusionTensor) {
    ///     let d = diffusivity_from_mm2_per_s(1.7e-3);
    ///     let _ = tensor.predict_signal_weighted([1.0, 0.0, 0.0], d);
    /// }
    /// ```
    #[must_use]
    pub fn predict_signal_weighted(
        &self,
        direction: [f64; 3],
        weighting: DiffusionWeighting,
    ) -> f64 {
        let q = diffusivity_from_mm2_per_s(self.quadratic_form(direction));
        self.baseline_signal * (-*weighting.attenuation_exponent(q).as_base()).exp()
    }
}

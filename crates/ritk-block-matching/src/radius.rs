//! Block-radius calculators for speckle tracking.
//!
//! The block size is the fundamental resolution knob of block matching: too
//! small a kernel has no stable speckle signature, too large a kernel smooths
//! away the sub-block strain variation the method exists to measure. These
//! calculators derive a defensible axial kernel half-length from the signal or
//! the transducer spec, instead of leaving it as a magic constant.

use aequitas::systems::si::quantities::{Dimensionless, Frequency, Length, Velocity};
use aequitas::systems::si::units::{Hertz, MeterPerSecond, Millimeter};
use anyhow::{bail, Result};

/// Minimum axial kernel half-length returned by the calculators.
///
/// A kernel of `2·1 + 1 = 3` samples is the smallest window with enough
/// samples for a stable mean-subtracted correlation. Anything below that is
/// indistinguishable from noise.
const MIN_HALF_LENGTH: usize = 1;

/// Derive a block radius from the axial autocorrelation of a reference line.
///
/// The radius is half the distance to the first lag at which the normalized
/// autocorrelation envelope drops below `threshold`. That lag is a
/// point-spread-function width estimate: the kernel should cover a full PSF so
/// it captures the correlated speckle structure rather than a single lobe.
/// The result is clamped to at least one sample half-length.
///
/// The signal is mean-subtracted and normalized so the zero-lag
/// autocorrelation is `1`; `threshold` is therefore a fraction of the peak
/// energy. A negative or zero-energy signal (a constant or empty line) is
/// rejected: it carries no PSF width to measure.
///
/// # Errors
///
/// Returns an error when `signal` is empty, has zero energy, or `threshold` is
/// outside `(0, 1)`.
pub fn radius_from_axial_autocorrelation(signal: &[f64], threshold: f64) -> Result<usize> {
    if signal.is_empty() {
        bail!("axial autocorrelation requires a non-empty signal");
    }
    if !threshold.is_finite() || threshold <= 0.0 || threshold >= 1.0 {
        bail!("autocorrelation threshold must be in (0, 1), got {threshold}");
    }

    let mean = signal.iter().sum::<f64>() / signal.len() as f64;
    let centred: Vec<f64> = signal.iter().map(|&value| value - mean).collect();
    let energy = centred.iter().map(|value| value * value).sum::<f64>();
    if energy <= 0.0 {
        bail!("axial autocorrelation requires a non-constant signal");
    }

    let n = centred.len();
    // Half-lag autocorrelation: r(k) = Σ x[i]·x[i+k] / Σ x[i]², for k ≥ 0.
    // The first lag whose normalized correlation falls below the threshold is
    // the PSF-width crossing; the kernel half-length is that lag (at least 1).
    for lag in 1..n {
        let correlation: f64 = centred[..n - lag]
            .iter()
            .zip(&centred[lag..])
            .map(|(&a, &b)| a * b)
            .sum();
        let normalized = correlation / energy;
        if normalized.abs() < threshold {
            return Ok(lag.max(MIN_HALF_LENGTH));
        }
    }
    // The autocorrelation never decorrelates within the window (e.g. a pure
    // low-frequency tone): the line is coherent end to end, so the largest
    // useful kernel is the whole line.
    Ok((n / 2).max(MIN_HALF_LENGTH))
}

/// Fractional bandwidth of a transducer: the -6 dB bandwidth divided by the
/// centre frequency, validated to `(0, 1]`.
///
/// This stands in for a bounded fraction from aequitas
/// ([aequitas#232](https://github.com/ryancinsight/aequitas/issues/232)). It is
/// a separate type so a bandwidth in hertz, or a percentage, cannot be passed
/// where the fraction is expected.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct FractionalBandwidth(f64);

impl FractionalBandwidth {
    /// Validate a fractional bandwidth.
    ///
    /// # Errors
    ///
    /// Returns an error when `fraction` is not finite or lies outside `(0, 1]`.
    pub fn new(fraction: f64) -> Result<Self> {
        if !fraction.is_finite() || fraction <= 0.0 || fraction > 1.0 {
            bail!("fractional bandwidth must be in (0, 1], got {fraction}");
        }
        Ok(Self(fraction))
    }

    /// The fraction in `(0, 1]`.
    #[inline]
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

/// Derive a block radius from transducer bandwidth and axial sample spacing.
///
/// The axial resolution of a pulse-echo system is approximately
/// `c / (2·BW)` where `BW` is the fractional bandwidth times the centre
/// frequency. The kernel half-length in samples is the number of sample
/// spacings that fit in one axial resolution cell:
///
/// ```text
/// r = round( c / (2 · f_c · BW) / dz )
/// ```
///
/// where `c` is the speed of sound, `f_c` the centre frequency, `BW` the
/// fractional bandwidth in `(0, 1]`, and `dz` the axial sample spacing. A
/// kernel of this size spans one resolution cell, which is the natural
/// correlation length of the received RF.
///
/// Every input is a typed quantity, so the ratio is a `Length / Length` with
/// no scale to get wrong: an image spacing in millimetres enters through
/// `Length::from_unit::<Millimeter>` (ADR 0074), and a speed of sound and a
/// centre frequency cannot be swapped.
///
/// # Errors
///
/// Returns an error for a non-finite or non-positive speed of sound, centre
/// frequency, or sample spacing, or when the spacing is so coarse that the
/// resolution cell rounds to zero samples. That last case is a sign of a unit
/// or decimation error, so it is reported rather than clamped to a 3-sample
/// kernel.
pub fn radius_from_bandwidth(
    speed_of_sound: Velocity,
    centre_frequency: Frequency,
    fractional_bandwidth: FractionalBandwidth,
    axial_sample_spacing: Length,
) -> Result<usize> {
    let c = speed_of_sound.in_unit::<MeterPerSecond>();
    if c <= 0.0 || !c.is_finite() {
        bail!("speed of sound must be finite and positive, got {c} m/s");
    }
    let f_c = centre_frequency.in_unit::<Hertz>();
    if f_c <= 0.0 || !f_c.is_finite() {
        bail!("centre frequency must be finite and positive, got {f_c} Hz");
    }
    let dz_mm = axial_sample_spacing.in_unit::<Millimeter>();
    if dz_mm <= 0.0 || !dz_mm.is_finite() {
        bail!("axial sample spacing must be finite and positive, got {dz_mm} mm");
    }

    let axial_resolution: Length =
        speed_of_sound / (centre_frequency * (2.0 * fractional_bandwidth.get()));
    let samples: Dimensionless = axial_resolution / axial_sample_spacing;
    let radius = samples.into_base().round();
    if radius < MIN_HALF_LENGTH as f64 {
        bail!(
            "axial sample spacing {dz_mm} mm is coarser than twice the axial resolution cell \
             {} mm (c / (2 * f_c * BW)), so the kernel would round to zero samples; check \
             the spacing's unit",
            axial_resolution.in_unit::<Millimeter>()
        );
    }
    Ok(radius as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::Meter;

    #[test]
    fn autocorrelation_recovers_a_known_psf_width() {
        // A Gaussian-envelope sinusoid. The autocorrelation of a modulated
        // signal decorrelates at the carrier zero crossings: adjacent samples
        // of a 50-sample-period carrier are near-orthogonal, so the radius is
        // a few samples. The estimator must return a small positive kernel,
        // not the full envelope width.
        let n = 512;
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64 - 256.0) / 40.0;
                (-0.5 * t * t).exp() * (2.0 * std::f64::consts::PI * 0.02 * i as f64).cos()
            })
            .collect();
        let radius = radius_from_axial_autocorrelation(&signal, 0.5).expect("valid signal");
        // A pure tone has zero autocorrelation at lag = period/4; the radius is
        // the first lag below threshold, which is small but not 1 (the envelope
        // still correlates adjacent samples slightly). 3–12 is the honest band
        // for this carrier.
        assert!(
            (3..=12).contains(&radius),
            "radius {radius} should reflect the carrier correlation length"
        );
    }

    #[test]
    fn autocorrelation_of_white_noise_is_tiny() {
        // Deterministic white noise decorrelates at lag 1: the radius is the
        // minimum, because there is no coherent structure to capture.
        let mut signal = Vec::with_capacity(64);
        let mut state = 0x1234_5678_u64;
        for _ in 0..64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            signal.push(((state >> 33) as f64 / (1_u64 << 31) as f64) - 1.0);
        }
        let radius = radius_from_axial_autocorrelation(&signal, 0.5).expect("valid signal");
        assert_eq!(radius, MIN_HALF_LENGTH);
    }

    #[test]
    fn autocorrelation_rejects_invalid_inputs() {
        assert!(radius_from_axial_autocorrelation(&[], 0.5).is_err());
        assert!(radius_from_axial_autocorrelation(&[1.0, 1.0, 1.0], 0.5).is_err());
        assert!(radius_from_axial_autocorrelation(&[0.0, 1.0], 0.0).is_err());
        assert!(radius_from_axial_autocorrelation(&[0.0, 1.0], 1.0).is_err());
    }

    fn transducer(
        c_m_s: f64,
        f_c_hz: f64,
        bw: f64,
    ) -> Result<(Velocity, Frequency, FractionalBandwidth)> {
        Ok((
            Velocity::from_unit::<MeterPerSecond>(c_m_s),
            Frequency::from_unit::<Hertz>(f_c_hz),
            FractionalBandwidth::new(bw)?,
        ))
    }

    fn mm(value: f64) -> Length {
        Length::from_unit::<Millimeter>(value)
    }

    #[test]
    fn bandwidth_formula_returns_expected_radius() {
        // 1540 m/s, 5 MHz, 60% bandwidth, 0.1 mm spacing:
        // axial resolution = 1540 / (2 · 5e6 · 0.6) = 2.5667e-4 m.
        // radius = 2.5667e-4 / 1e-4 = 2.57 → 3.
        let (c, f_c, bw) = transducer(1540.0, 5.0e6, 0.6).expect("valid transducer");
        let radius = radius_from_bandwidth(c, f_c, bw, mm(0.1)).expect("valid transducer");
        assert_eq!(radius, 3);
    }

    #[test]
    fn image_spacing_in_millimetres_gives_the_physical_radius() {
        // #1523: a ritk image stores 0.1 mm as `0.1`. Through the old raw-metre
        // parameter that gave 2.567e-4 / 0.1 → 0, silently clamped to 1. Typed,
        // the same image spacing yields the 3-sample half-length of the metre
        // spacing above, exactly as the same physical length must.
        let (c, f_c, bw) = transducer(1540.0, 5.0e6, 0.6).expect("valid transducer");
        let from_mm = radius_from_bandwidth(c, f_c, bw, mm(0.1)).expect("mm spacing");
        let from_m = radius_from_bandwidth(c, f_c, bw, Length::from_unit::<Meter>(1.0e-4))
            .expect("m spacing");
        assert_eq!(from_mm, 3);
        assert_eq!(from_m, from_mm);
    }

    #[test]
    fn spacing_coarser_than_the_resolution_cell_is_an_error_not_a_clamp() {
        // 0.1 m spacing against a 0.257 mm resolution cell: the ratio rounds to
        // zero. The old code clamped this to a 1-sample half-length and
        // returned Ok; it must now be reported.
        let (c, f_c, bw) = transducer(1540.0, 5.0e6, 0.6).expect("valid transducer");
        let error = radius_from_bandwidth(c, f_c, bw, Length::from_unit::<Meter>(0.1))
            .expect_err("a spacing 400x the resolution cell is rejected");
        assert!(error.to_string().contains("coarser"), "{error}");
    }

    #[test]
    fn bandwidth_formula_rejects_invalid_inputs() {
        let (c, f_c, bw) = transducer(1540.0, 5.0e6, 0.6).expect("valid transducer");
        let zero_c = Velocity::from_unit::<MeterPerSecond>(0.0);
        let zero_f = Frequency::from_unit::<Hertz>(0.0);
        assert!(radius_from_bandwidth(zero_c, f_c, bw, mm(0.1)).is_err());
        assert!(radius_from_bandwidth(c, zero_f, bw, mm(0.1)).is_err());
        assert!(radius_from_bandwidth(c, f_c, bw, mm(0.0)).is_err());
        assert!(radius_from_bandwidth(c, f_c, bw, mm(f64::NAN)).is_err());
        assert!(FractionalBandwidth::new(0.0).is_err());
        assert!(FractionalBandwidth::new(1.1).is_err());
        assert!(FractionalBandwidth::new(f64::NAN).is_err());
        assert_eq!(
            FractionalBandwidth::new(1.0)
                .map(FractionalBandwidth::get)
                .ok(),
            Some(1.0)
        );
    }
}

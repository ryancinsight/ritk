//! Scalar sample conversion from the stored representation to compute intensities.

use super::{NiftiDatatype, NiftiHeader, NiftiLane};
use anyhow::Result;
use consus_core::ByteOrder;
use hermes_simd::{vectorize, LaneKernel, Simd, SimdArch, SimdKernel};
use ritk_image_io::{CalibrationError, LinearCalibration};

impl NiftiHeader {
    /// A zero or non-finite slope disables both scaling fields under NIfTI's data scaling rule.
    /// Otherwise the coefficients must represent a finite linear transform.
    pub(crate) fn linear_calibration(&self) -> Result<Option<LinearCalibration>, CalibrationError> {
        if self.scl_slope == 0.0 || !self.scl_slope.is_finite() {
            return Ok(None);
        }
        LinearCalibration::new(self.scl_slope, self.scl_inter).map(Some)
    }

    /// Decode stored voxel lanes into compute `f32` intensities.
    ///
    /// All ten standard scalar NIfTI datatypes are supported.
    ///
    /// When `calibration` is present, scaling runs in `f64` via fused
    /// multiply-add (`slope.mul_add(value, intercept)`) and narrows to `f32`
    /// only once at the end, so a large integer minus an offset retains its
    /// low bits. Narrowing `i64`/`u64`/`f64` to `f32` (and `i64`/`u64` above
    /// `2^53` to `f64` during calibration) rounds with Rust's IEEE `as`
    /// conversion; unscaled `f32` is returned bit-identically (preserving
    /// signed zero and NaN payload bits).
    pub(crate) fn decode_intensities(
        &self,
        bytes: &[u8],
        calibration: Option<LinearCalibration>,
    ) -> Result<Vec<f32>> {
        let values = match self.datatype {
            NiftiDatatype::Uint8 => {
                self.convert_lanes::<u8, 1>(bytes, calibration, f64::from, f32::from)
            }
            NiftiDatatype::Int8 => {
                self.convert_lanes::<i8, 1>(bytes, calibration, f64::from, f32::from)
            }
            // Every 16-bit unsigned or signed sample is exactly representable in binary32.
            NiftiDatatype::Uint16 => {
                self.convert_lanes::<u16, 2>(bytes, calibration, f64::from, f32::from)
            }
            NiftiDatatype::Int16 => {
                self.convert_lanes::<i16, 2>(bytes, calibration, f64::from, f32::from)
            }
            NiftiDatatype::Int32 => {
                self.convert_lanes::<i32, 4>(bytes, calibration, f64::from, |v| v as f32)
            }
            NiftiDatatype::Uint32 => {
                self.convert_lanes::<u32, 4>(bytes, calibration, f64::from, |v| v as f32)
            }
            // 64-bit integers narrow to f32 (and to f64 above 2^53 when calibrated);
            // unscaled casts round once directly to f32.
            NiftiDatatype::Int64 => {
                self.convert_lanes::<i64, 8>(bytes, calibration, |v| v as f64, |v| v as f32)
            }
            NiftiDatatype::Uint64 => {
                self.convert_lanes::<u64, 8>(bytes, calibration, |v| v as f64, |v| v as f32)
            }
            NiftiDatatype::Float32 => {
                self.convert_lanes::<f32, 4>(bytes, calibration, f64::from, |v| v)
            }
            // f64 samples narrow to f32 after any fused f64 calibration.
            NiftiDatatype::Float64 => {
                self.convert_lanes::<f64, 8>(bytes, calibration, |v| v, |v| v as f32)
            }
        };
        Ok(values)
    }

    fn convert_lanes<T: NiftiLane<N>, const N: usize>(
        &self,
        bytes: &[u8],
        calibration: Option<LinearCalibration>,
        to_f64: impl Fn(T) -> f64,
        unscaled: impl Fn(T) -> f32,
    ) -> Vec<f32> {
        // Header and payload validation has already established exactly N bytes per lane.
        let (lanes, remainder) = bytes.as_chunks::<N>();
        debug_assert!(remainder.is_empty());
        // The byte order is fixed for the whole payload: dispatch it once so
        // each conversion loop is monomorphic and branch-free, rather than
        // testing it per lane and leaving vectorised loop speed to code
        // placement.
        match self.endian {
            ByteOrder::LittleEndian => {
                convert_ordered(lanes, T::from_little_endian, calibration, to_f64, unscaled)
            }
            ByteOrder::BigEndian => {
                convert_ordered(lanes, T::from_big_endian, calibration, to_f64, unscaled)
            }
        }
    }
}

/// Convert lanes already bound to one byte order; see
/// [`NiftiHeader::decode_intensities`] for the rounding contract.
fn convert_ordered<T, const N: usize>(
    lanes: &[[u8; N]],
    read: impl Fn([u8; N]) -> T,
    calibration: Option<LinearCalibration>,
    to_f64: impl Fn(T) -> f64,
    unscaled: impl Fn(T) -> f32,
) -> Vec<f32> {
    let stored = lanes.iter().map(|&lane| read(lane));
    if let Some(scale) = calibration {
        return vectorize(Calibrated {
            values: stored.map(to_f64),
            scale,
        });
    }
    // In particular, a binary32 identity decode retains signed zero and NaN bits.
    stored.map(unscaled).collect()
}

/// Keep byte decoding, widening, calibration and narrowing in one loop.
/// The iterator borrows the original bytes and preserves the exact lane count.
struct Calibrated<I> {
    values: I,
    scale: LinearCalibration,
}

impl<I: Iterator<Item = f64>> LaneKernel<f64> for Calibrated<I> {
    type Output = Vec<f32>;

    // Inline into the Hermes target-feature function so LLVM can fuse and
    // vectorize across lanes. The scalar backend uses the same rounding.
    #[inline(always)]
    fn call<A: SimdArch + SimdKernel<f64>>(self, _: Simd<f64, A>) -> Self::Output {
        let slope = self.scale.slope();
        let intercept = self.scale.intercept();
        self.values
            .map(|value| slope.mul_add(value, intercept) as f32)
            .collect()
    }
}

//! The calibrated value of a sample that holds no data (#1570).
//!
//! Reconstruction can leave voxels that no acquired plane covers, and stored
//! pixel padding (PS3.3 C.7.5.1.1.2) marks samples outside the scanned
//! region. Neither is a measurement. The modality's air, −1000 HU for CT and
//! 0 otherwise, is the default fill of out-of-field voxels, the opt-in fill
//! of padding in ritk-io, and the padding value of [`crate::series::read_series`],
//! which returns no padding mask. Decoders that keep a mask still mark these
//! samples, so callers can tell them from tissue that happens to read as air.

use aequitas::systems::ct::StandardHu;

/// Nominal air on the standard Hounsfield scale, which defines water as 0 HU
/// and air as −1000 HU (Hounsfield 1973; PS3.3 C.11.1.1.2 rescale type HU).
const CT_AIR: f64 = -1000.0;

/// Nominal air on the standard Hounsfield scale: −1000 HU.
#[must_use]
pub fn ct_air() -> StandardHu {
    StandardHu::try_from_hu(CT_AIR).expect("invariant: -1000 HU is finite")
}

/// The calibrated sample written for a no-data sample of a series of
/// `modality`: [`ct_air`] for CT and 0 for every other modality.
#[must_use]
pub fn modality_air(modality: Option<&str>) -> f32 {
    if modality == Some("CT") {
        ct_air().into_hu() as f32
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ct_no_data_is_hounsfield_air_and_other_modalities_are_zero() {
        assert_eq!(ct_air().into_hu(), -1000.0);
        assert_eq!(modality_air(Some("CT")), -1000.0);
        for other in [Some("MR"), Some("PT"), Some("ct"), None] {
            assert_eq!(modality_air(other), 0.0, "{other:?}");
        }
    }
}

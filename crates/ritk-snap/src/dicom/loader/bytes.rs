//! DICOM candidate detection is owned by the shared import provider.
//!
//! AsterSlice also admits ACR-NEMA `.acr` names, which open as standalone CT.

pub(super) fn is_likely_dicom_bytes(name_hint: &str, bytes: &[u8]) -> bool {
    ritk_io::format::dicom::is_likely_dicom_input_bytes(name_hint, bytes)
        || std::path::Path::new(name_hint)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("acr"))
}

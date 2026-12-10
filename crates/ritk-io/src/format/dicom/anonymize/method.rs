//! Export method descriptions are observations, not a certification of de-identification.
use super::{AnonymizationProfile, TagAction};
use ritk_dicom::dataset::{Dataset, DicomTag, PrimitiveValue, VR};

const METHOD: DicomTag = DicomTag::new(0x0012, 0x0063);

/// Do not carry forward an input's claims, even inside a retained sequence.
pub(super) const REMOVE_INHERITED: [(DicomTag, TagAction); 3] = [
    (DicomTag::new(0x0012, 0x0062), TagAction::Remove),
    (METHOD, TagAction::Remove),
    (DicomTag::new(0x0012, 0x0064), TagAction::Remove),
];

pub(super) enum PixelOutcome {
    Unchanged,
    Zeroed,
    Absent,
}

pub(super) fn record(dataset: &mut Dataset, profile: &AnonymizationProfile, pixels: PixelOutcome) {
    let metadata = match profile {
        AnonymizationProfile::Basic => "RITK Basic: selected metadata; source UIDs kept",
        AnonymizationProfile::BasicReplaceUids => {
            "RITK Basic export: selected metadata and UID remapping"
        }
        AnonymizationProfile::Aggressive => "RITK Aggressive: selected metadata, UIDs and dates",
        AnonymizationProfile::Enhanced => "RITK Strict export: selected metadata and UID remapping",
    };
    let pixel = match pixels {
        PixelOutcome::Unchanged => "Pixel data not cleaned",
        PixelOutcome::Zeroed => "Top-level native Pixel Data zeroed",
        PixelOutcome::Absent => "No top-level native Pixel Data to zero",
    };
    // Annex E permits method text. The current selected-attribute walk and
    // verifier do not establish full identity removal or CID 7050 conformance.
    // Zeroing also does not certify the Clean Pixel Data Option.
    dataset.put_value(
        METHOD,
        VR::LO,
        PrimitiveValue::Strs([metadata.to_owned(), pixel.to_owned()].into()),
    );
}

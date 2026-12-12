use super::*;

#[test]
fn basic_profile_minimum_tag_count() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    assert!(
        actions.len() >= 60,
        "Basic profile must cover at least 60 tags (PS 3.15 Annex E), got {}",
        actions.len()
    );
}

#[test]
fn basic_removes_annex_e_patient_history_identifiers_and_procedure_details() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    for (group, element) in [
        (0x0010, 0x1002),
        (0x0010, 0x1060),
        (0x0010, 0x21B0),
        (0x0010, 0x4000),
        (0x0040, 0x000B),
        (0x0040, 0x0011),
        (0x0040, 0x0250),
        (0x0040, 0x0251),
        (0x0040, 0x0253),
        (0x0040, 0x0254),
    ] {
        let tag = DicomTag::new(group, element);
        assert_eq!(
            find_action(&actions, tag),
            Some(TagAction::Remove),
            "{tag:?}"
        );
    }
}

#[test]
fn enhanced_includes_basic_actions() {
    // Supersession-aware: the four UID attributes Basic removes are
    // remapped, not removed, once the UID actions join the profile.
    const SUPERSEDED_BY_UID_REMAP: [DicomTag; 4] = [
        DicomTag::new(0x0018, 0x1002),
        DicomTag::new(0x0020, 0x0200),
        DicomTag::new(0x0088, 0x0140),
        DicomTag::new(0x0400, 0x0100),
    ];
    let basic = AnonymizationProfile::Basic.tag_actions();
    let enhanced = AnonymizationProfile::Enhanced.tag_actions();
    for (tag, expected_action) in &basic {
        let expected = if SUPERSEDED_BY_UID_REMAP.contains(tag) {
            TagAction::ReplaceUid
        } else {
            *expected_action
        };
        assert_eq!(
            find_action(&enhanced, *tag),
            Some(expected),
            "Enhanced must contain all Basic actions; missing {tag:?}"
        );
    }
}

fn find_action(actions: &[(DicomTag, TagAction)], tag: DicomTag) -> Option<TagAction> {
    actions
        .iter()
        .find(|(t, _)| *t == tag)
        .copied()
        .map(|(_, a)| a)
}

/// The action the walk ends up applying: the last entry for the tag.
fn effective_action(actions: &[(DicomTag, TagAction)], tag: DicomTag) -> Option<TagAction> {
    actions
        .iter()
        .rev()
        .find(|(t, _)| *t == tag)
        .copied()
        .map(|(_, a)| a)
}

// ─── #1314: private-tag removal is not an Enhanced-only behaviour ────

#[test]
fn every_profile_removes_private_tags() {
    for profile in [
        AnonymizationProfile::Basic,
        AnonymizationProfile::BasicReplaceUids,
        AnonymizationProfile::Aggressive,
        AnonymizationProfile::Enhanced,
    ] {
        assert!(
            profile.removes_private_tags(),
            "{profile:?} must mandate private tag removal (PS 3.15 Table E.1-1 action X)"
        );
    }
}

// ─── #1317: Table E.1-1 X-coded clinical attributes and overlays ─────

#[test]
fn basic_covers_annex_e_x_coded_clinical_attributes() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    for (group, element, expected) in [
        (0x0010, 0x2000, TagAction::Remove), // MedicalAlerts
        (0x0010, 0x2110, TagAction::Remove), // Allergies
        (0x0010, 0x2180, TagAction::Remove), // Occupation
        (0x0010, 0x21C0, TagAction::Remove), // PregnancyStatus
        (0x0010, 0x1020, TagAction::Remove), // PatientSize
        (0x0032, 0x1030, TagAction::Remove), // ReasonForStudy
        (0x0032, 0x1060, TagAction::Remove), // RequestedProcedureDescription
        (0x0040, 0x1001, TagAction::Remove), // RequestedProcedureID
        (0x0018, 0x1008, TagAction::Remove), // GantryID
        (0x0018, 0x700A, TagAction::Remove), // DetectorID
        (0x0012, 0x0031, TagAction::Empty),  // ClinicalTrialSiteName (Z)
        (0x0012, 0x0040, TagAction::Dummy),  // ClinicalTrialSubjectID (D)
    ] {
        let tag = DicomTag::new(group, element);
        assert_eq!(effective_action(&actions, tag), Some(expected), "{tag:?}");
    }
}

#[test]
fn basic_removes_every_overlay_group() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    for group in (0x6000..=0x601E).step_by(2) {
        for element in [0x3000, 0x4000, 0x0022, 0x1500] {
            let tag = DicomTag::new(group, element);
            assert_eq!(
                effective_action(&actions, tag),
                Some(TagAction::Remove),
                "{tag:?}"
            );
        }
    }
}

// ─── #1318: UID remap coverage and supersession ──────────────────────

#[test]
fn tag_actions_emit_each_tag_once() {
    for profile in [
        AnonymizationProfile::Basic,
        AnonymizationProfile::BasicReplaceUids,
        AnonymizationProfile::Aggressive,
        AnonymizationProfile::Enhanced,
    ] {
        let actions = profile.tag_actions();
        let mut seen = std::collections::HashSet::new();
        for (tag, _) in &actions {
            assert!(seen.insert(*tag), "{profile:?} emits {tag:?} twice");
        }
    }
}

#[test]
fn uid_profiles_remap_reference_and_device_uids() {
    for profile in [
        AnonymizationProfile::BasicReplaceUids,
        AnonymizationProfile::Aggressive,
        AnonymizationProfile::Enhanced,
    ] {
        let actions = profile.tag_actions();
        for (group, element) in [
            (0x0040, 0xA124), // UID (UIDREF)
            (0x0008, 0x0014), // InstanceCreatorUID
            (0x0020, 0x9164), // DimensionOrganizationUID
            (0x3006, 0x0024), // ReferencedFrameOfReferenceUID
            (0x3006, 0x00C2), // RelatedFrameOfReferenceUID
            (0x0020, 0x0200), // SynchronizationFrameOfReferenceUID
            (0x0018, 0x1002), // DeviceUID
            (0x0400, 0x0100), // DigitalSignatureUID
            (0x0088, 0x0140), // StorageMediaFileSetUID
        ] {
            let tag = DicomTag::new(group, element);
            assert_eq!(
                effective_action(&actions, tag),
                Some(TagAction::ReplaceUid),
                "{profile:?} {tag:?}"
            );
        }
    }
}

#[test]
fn uid_replacement_supersedes_the_basic_removal_of_uid_attributes() {
    let basic = AnonymizationProfile::Basic.tag_actions();
    let remapped = AnonymizationProfile::BasicReplaceUids.tag_actions();
    for (group, element) in [
        (0x0018, 0x1002),
        (0x0020, 0x0200),
        (0x0088, 0x0140),
        (0x0400, 0x0100),
    ] {
        let tag = DicomTag::new(group, element);
        assert_eq!(
            effective_action(&basic, tag),
            Some(TagAction::Remove),
            "Basic {tag:?}"
        );
        assert_eq!(
            effective_action(&remapped, tag),
            Some(TagAction::ReplaceUid),
            "BasicReplaceUids {tag:?}"
        );
    }
}

//! One study workflow, with general-purpose profiles in a separate submenu.
use super::{Menu, WindowAction};
use crate::presentation::native_session::export_profile::{AnonymizationScope, Deidentification};

pub(super) const ANONYMIZE_ITEMS: [(&str, WindowAction); 3] = [
    ("Anonymize study...", WindowAction::ReviewStudy),
    ("Open exported copy", WindowAction::OpenExportedCopy),
    (
        "Advanced...",
        WindowAction::OpenMenu(Menu::AdvancedAnonymize),
    ),
];

pub(super) const ADVANCED_ITEMS: [(&str, WindowAction); 7] = {
    use AnonymizationScope::{Series, Study};
    use Deidentification::{Basic, Strict};
    [
        (
            "Active study (Basic)...",
            WindowAction::Anonymize(Study, Basic),
        ),
        (
            "Active study (Strict)...",
            WindowAction::Anonymize(Study, Strict),
        ),
        (
            "Active series (Basic)...",
            WindowAction::Anonymize(Series, Basic),
        ),
        (
            "Active series (Strict)...",
            WindowAction::Anonymize(Series, Strict),
        ),
        ("Back to Anonymize", WindowAction::OpenMenu(Menu::Anonymize)),
        ("Mask burned-in text: Off", WindowAction::ToggleBurnedText),
        ("Review masks: Off", WindowAction::ToggleMaskReview),
    ]
};

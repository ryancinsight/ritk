use super::*;

#[test]
fn anonymize_menu_starts_one_study_flow_and_separates_advanced_profiles() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let app = tracing::info_span!("arrange").in_scope(SnapApp::default);
    let menu = |which| {
        tracing::info_span!("act", ?which).in_scope(|| {
            ChromeLayout::new(
                1280,
                800,
                Some(which),
                &app,
                true,
                WorkspaceLayout::Orthogonal,
            )
            .expect("Anonymize menu layout")
        })
    };
    let layout = menu(Menu::Anonymize);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(
        layout.action_at(356.0, 14.0, None),
        Some(WindowAction::OpenMenu(Menu::Anonymize))
    );
    assert_eq!(
        layout.action_at(356.0, 44.0, None),
        Some(WindowAction::ReviewStudy)
    );
    assert_eq!(
        layout.action_at(356.0, 72.0, None),
        Some(WindowAction::OpenExportedCopy)
    );
    assert_eq!(
        layout.action_at(356.0, 100.0, None),
        Some(WindowAction::OpenMenu(Menu::AdvancedAnonymize))
    );
    assert_eq!(layout.action_at(356.0, 128.0, None), None);
    let layout = menu(Menu::AdvancedAnonymize);
    assert_eq!(
        layout.action_at(356.0, 156.0, None),
        Some(WindowAction::OpenMenu(Menu::Anonymize))
    );
    assert_eq!(
        layout.action_at(356.0, 184.0, None),
        Some(WindowAction::ToggleBurnedText)
    );
    for (y, scope, profile) in [
        (44.0, AnonymizationScope::Study, Deidentification::Basic),
        (72.0, AnonymizationScope::Study, Deidentification::Strict),
        (100.0, AnonymizationScope::Series, Deidentification::Basic),
        (128.0, AnonymizationScope::Series, Deidentification::Strict),
    ] {
        assert_eq!(
            layout.action_at(356.0, y, None),
            Some(WindowAction::Anonymize(scope, profile))
        );
    }
}

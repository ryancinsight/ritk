use super::*;

#[test]
fn card_selection_returns_before_publication_and_the_last_request_wins() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut viewer, _old) = session();
    let root = super::series_browser::four_series_study();
    viewer.begin_study_open_path(root.path().into())?;
    viewer.wait_for_study_open();
    let old = Arc::clone(&viewer.app.loaded.as_ref().expect("first").data);
    let selected = viewer
        .series_browser
        .as_ref()
        .expect("rows")
        .choice(2)
        .expect("third");
    let reference = crate::dicom::loader::load_volume_from_series_info(&selected.acquisition)?;
    drop(arrange);
    let _act = info_span!("act").entered();
    viewer.apply_window_action(WindowAction::SelectSeries(1))?;
    assert!(Arc::ptr_eq(
        &old,
        &viewer.app.loaded.as_ref().expect("first").data
    ));
    viewer.apply_window_action(WindowAction::SelectSeries(0))?;
    viewer.handle_events(&[])?;
    assert_eq!(viewer.primary_series_index, Some(0));
    viewer.apply_window_action(WindowAction::SelectSeries(1))?;
    viewer.apply_window_action(WindowAction::CancelInteraction)?;
    viewer.handle_events(&[])?;
    assert!(Arc::ptr_eq(
        &old,
        &viewer.app.loaded.as_ref().expect("cancelled").data
    ));
    viewer.apply_window_action(WindowAction::SelectSeries(1))?;
    viewer.apply_window_action(WindowAction::SelectSeries(2))?;
    let deadline = Instant::now() + Duration::from_secs(3);
    while viewer.primary_series_index != Some(2) && Instant::now() < deadline {
        viewer.handle_events(&[])?;
        std::thread::yield_now();
    }
    let _check = info_span!("assert").entered();
    assert_eq!(viewer.primary_series_index, Some(2));
    assert_eq!(
        viewer.series_browser.as_ref().expect("rows").active_index(),
        2
    );
    assert_eq!(
        viewer.app.loaded.as_ref().expect("third").data,
        reference.data
    );
    Ok(())
}

#[test]
fn pixels_publish_before_the_histogram_and_a_replacement_owns_its_bins() -> Result<()> {
    let _trace = crate::tests::trace();
    let (mut viewer, _old) = session();
    let root = info_span!("arrange").in_scope(super::series_browser::four_series_study);
    let _act = info_span!("act").entered();
    viewer.begin_study_open_path(root.path().into())?;
    viewer.wait_for_study_open();
    let first = super::series_browser::distinct_samples(fixtures::SERIES_UID);
    assert_eq!(viewer.primary_series_index, Some(0));
    assert_eq!(
        viewer
            .app
            .loaded
            .as_ref()
            .expect("first acquisition")
            .data
            .as_slice(),
        fixtures::displayed_samples(&first)
    );
    assert!(
        viewer.app.cached_histogram.is_none(),
        "the first frame waited for a full histogram"
    );
    viewer.apply_window_action(WindowAction::SelectSeries(2))?;
    let deadline = Instant::now() + Duration::from_secs(3);
    while (viewer.primary_series_index != Some(2) || viewer.app.cached_histogram.is_none())
        && Instant::now() < deadline
    {
        viewer.handle_events(&[])?;
        std::thread::yield_now();
    }
    let _check = info_span!("assert").entered();
    assert_eq!(viewer.primary_series_index, Some(2));
    let choice = viewer
        .series_browser
        .as_ref()
        .expect("rows")
        .choice(2)
        .expect("third");
    let samples = super::series_browser::distinct_samples(choice.acquisition.series_instance_uid());
    let values = fixtures::displayed_samples(&samples);
    let actual = viewer
        .app
        .cached_histogram
        .as_ref()
        .expect("published on idle");
    let lo = values.iter().copied().reduce(f32::min).expect("minimum");
    let hi = values.iter().copied().reduce(f32::max).expect("maximum");
    assert_eq!((actual.min(), actual.max()), (lo, hi));
    let mut counts = [0u64; 256];
    // The fixture's integer affine calibration cancels in this ratio.
    let min = usize::from(*samples.iter().min().expect("minimum"));
    let max = usize::from(*samples.iter().max().expect("maximum"));
    for value in samples {
        counts[((usize::from(value) - min) * 256 / (max - min)).min(255)] += 1;
    }
    assert_eq!(actual.counts.as_slice(), counts);
    Ok(())
}

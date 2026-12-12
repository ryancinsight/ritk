//! First display of a plane without a usable source window.
use super::{test_volume, SnapApp};
use crate::render::GrayscalePresentation;
use std::sync::Arc;

fn opening(modality: &str, shape: [usize; 3], samples: Vec<f32>, padding: &[usize]) -> SnapApp {
    let volume = tracing::info_span!("arrange", modality).in_scope(|| {
        let mut volume = test_volume(shape);
        assert_eq!(volume.data.len(), samples.len());
        volume.data = Arc::new(samples);
        volume.modality = Some(modality.try_into().expect("modality"));
        volume.series_description = Some("Spine".into());
        volume.padding = ritk_io::StoredPaddingMask::new(volume.data.len());
        for &index in padding {
            volume.padding.try_mark(index).expect("padding");
        }
        volume
    });
    let mut app = SnapApp::default();
    tracing::info_span!("act").in_scope(|| app.load_volume(volume, String::new()));
    app
}

#[test]
fn initial_contrast_uses_the_displayed_nonpadding_samples() {
    let _trace = crate::tests::trace();
    let mut app = opening(
        "DX",
        [3, 1, 6],
        vec![-32000.0; 6]
            .into_iter()
            .chain([-4096.0, 1024.0, 2048.0, 3072.0, 4095.0, f32::NAN])
            .chain([64000.0; 6])
            .collect(),
        &[6],
    );
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(app.browser_window_level_values(), (2560.0, 3072.0));
    let volume = app.loaded.as_ref().expect("loaded");
    let display = GrayscalePresentation::for_volume(volume).expect("presentation");
    let window = app.viewer_state.window.expect("window").window_level();
    assert_eq!(
        [1024.0, 2048.0, 3072.0, 4095.0].map(|v| display.apply(window, v)),
        [0, 85, 170, 255]
    );
    app.set_slice_for_axis(0, 2);
    assert_eq!(app.browser_window_level_values(), (2560.0, 3072.0));
}

#[test]
fn initial_contrast_uses_the_coronal_row_of_a_spine_mr() {
    let _trace = crate::tests::trace();
    let app = opening(
        "MR",
        [2, 5, 2],
        (0..10)
            .flat_map(|i| match i {
                2 => [2000.0, 3000.0],
                7 => [4000.0, 5999.0],
                _ => [-9999.0, 29999.0],
            })
            .collect(),
        &[],
    );
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(app.axis, 1);
    assert_eq!(app.axis_slice_info(1), (2, 5));
    assert_eq!(app.browser_window_level_values(), (4000.0, 4000.0));
}

#[test]
fn initial_contrast_rejects_outliers_without_collapsing_sparse_signal() {
    let _trace = crate::tests::trace();
    let samples = (-99_i16..=98)
        .rev()
        .map(f32::from)
        .chain([f32::MAX, -f32::MAX])
        .collect();
    let app = opening("CR", [1, 10, 20], samples, &[]);
    let sparse = opening(
        "CR",
        [1, 10, 20],
        (0..200)
            .map(|i| if i == 57 { 4095.0 } else { 0.0 })
            .collect(),
        &[],
    );
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(app.browser_window_level_values(), (0.0, 198.0));
    assert_eq!(sparse.browser_window_level_values(), (2048.0, 4096.0));
}

#[test]
fn initial_contrast_preserves_subunit_signal_and_handles_absent_support() {
    let _trace = crate::tests::trace();
    let app = opening("PT", [1, 1, 3], vec![0.125, 0.25, 0.375], &[]);
    let empty = opening("DX", [1, 1, 3], vec![f32::NAN, 1.0, f32::INFINITY], &[1]);
    let constant = opening("DX", [1, 1, 2], vec![4095.0; 2], &[]);
    let extreme = opening("DX", [1, 1, 3], vec![-f32::MAX, 0.0, f32::MAX], &[]);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(app.browser_window_level_values(), (0.25, 0.25));
    assert_eq!(empty.browser_window_level_values(), (128.0, 256.0));
    assert_eq!(
        constant
            .viewer_state
            .window
            .expect("flat plane")
            .window_level()
            .apply(4095.0),
        128
    );
    let mapping = extreme.viewer_state.window.expect("range").window_level();
    assert!(mapping.width.is_finite());
    assert_eq!(
        [-f32::MAX, 0.0, f32::MAX].map(|v| mapping.apply(f64::from(v))),
        [0, 128, 255]
    );
}

#[test]
fn initial_contrast_rescales_the_displayed_dicom_plane() -> anyhow::Result<()> {
    use crate::dicom::loader::{load_volume_from_path, tests::fixtures};
    use crate::presentation::PresentationFrame;
    use crate::render::NamedColorMap;
    let _trace = crate::tests::trace();
    let directory = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| {
        fixtures::write_study(
            directory.path(),
            "DX",
            fixtures::SERIES_UID,
            &fixtures::SAMPLES,
        )
    })?;
    let mut app = SnapApp::default();
    let frame = tracing::info_span!("act").in_scope(|| -> anyhow::Result<_> {
        app.load_volume(load_volume_from_path(directory.path())?, String::new());
        PresentationFrame::from_slice(
            app.loaded.as_ref().expect("volume"),
            0,
            app.viewer_state.slice_index,
            app.viewer_state.window.expect("window").window_level(),
            NamedColorMap::Grayscale,
        )
    })?;
    let _assert = tracing::info_span!("assert").entered();
    // The three files have reverse instance order. The middle stored
    // plane is 80..150, transformed by 2x-20 to 140..280.
    assert_eq!(app.browser_window_level_values(), (210.5, 141.0));
    let bytes = frame.rgba();
    assert_eq!(&bytes[..4], &[0, 0, 0, 255]);
    assert_eq!(&bytes[bytes.len() - 4..], &[255; 4]);
    assert!(!app.reset_file_window());
    #[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
    {
        use crate::app::volume_input::VolumeInput;
        app.compare_axes = [1, 1];
        app.load_secondary(VolumeInput::Path(directory.path().to_owned()));
        // Row 1 across every depth spans stored values 40..230.
        let secondary = app.secondary_window.expect("secondary").window_level();
        assert_eq!((secondary.center, secondary.width), (250.5, 381.0));
    }
    Ok(())
}

#[test]
fn initial_contrast_rank_selection_agrees_with_sorted_samples() {
    let _trace = crate::tests::trace();
    for n in [199, 200, 201, 399, 400, 401, 1025] {
        let mut samples: Vec<_> = (0..n)
            .map(|i| {
                let k = i16::try_from((i * 317) % 1021).expect("bounded index");
                f32::from(k - 510) * 0.125
            })
            .collect();
        let app = opening("NM", [1, 1, n], samples.clone(), &[]);
        let _assert = tracing::info_span!("assert", n).entered();
        samples.sort_unstable_by(f32::total_cmp);
        let (low, high) = (samples[n / 200], samples[n - 1 - n / 200]);
        assert_eq!(
            app.browser_window_level_values(),
            ((low + high + 1.0) / 2.0, high - low + 1.0)
        );
    }
}

#[test]
fn initial_contrast_ct_retains_useful_protocol_and_replaces_saturation() {
    let _trace = crate::tests::trace();
    let useful = opening("CT", [1, 1, 2], vec![0.0, 500.0], &[]);
    let saturated = opening("CT", [1, 1, 2], vec![7000.0, 7999.0], &[]);
    let _assert = tracing::info_span!("assert").entered();
    let protocol = crate::dicom::select_hanging_protocol(Some("CT"), Some("Spine"), [1, 1, 2]);
    assert_eq!(
        useful.browser_window_level_values(),
        (protocol.window_center, protocol.window_width)
    );
    assert_eq!(saturated.browser_window_level_values(), (7500.0, 1000.0));
}

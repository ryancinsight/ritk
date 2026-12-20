//! Behavioral tests for the presentation frame boundary.

use super::*;
use arrayvec::ArrayString;
use std::sync::Arc;

fn test_volume() -> LoadedVolume {
    LoadedVolume {
        data: Arc::new(vec![0.0, 255.0]),
        shape: [1, 1, 2],
        channels: 1,
        spacing: [1.0, 1.0, 1.0],
        origin: [0.0, 0.0, 0.0],
        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        metadata: None,
        acquired_planes: crate::AcquiredPlanes::Unqualified,
        source: None,
        modality: Some(ArrayString::from("CT").expect("bounded modality")),
        patient_name: None,
        patient_id: None,
        study_date: None,
        series_description: None,
        series_time: None,
        patient_weight_kg: None,
        injected_dose_bq: None,
        radionuclide_half_life_s: None,
        radiopharmaceutical_start_time: None,
        decay_correction: None,
        padding: ritk_io::StoredPaddingMask::new(0),
    }
}

#[test]
fn frame_preserves_rendered_pixel_order_and_alpha() {
    let frame =
        PresentationFrame::from_rgba(2, 1, &[0, 0, 0, 0, 200, 150, 100, 255]).expect("valid frame");
    assert_eq!(frame.width(), 2);
    assert_eq!(frame.height(), 1);
    assert_eq!(frame.rgba(), &[0, 0, 0, 0, 200, 150, 100, 255]);
    assert_eq!(frame.display_spacing().values(), [1.0, 1.0]);
}

#[test]
fn frame_rejects_inconsistent_rgba_storage() {
    let error = PresentationFrame::from_rgba(2, 1, &[255; 4]).expect_err("mismatched bytes");
    assert!(error.to_string().contains("byte count"));
}

#[test]
fn frame_rejects_zero_dimensions() {
    let error = PresentationFrame::from_rgba(0, 1, &[]).expect_err("zero width");
    assert!(error.to_string().contains("dimensions must be nonzero"));
}

#[test]
fn frame_rejects_host_oversized_storage_before_copying_pixels() {
    let width = u32::try_from(MAX_PIXELS + 1).expect("test width fits u32");
    let error = PresentationFrame::from_rgba(width, 1, &[]).expect_err("oversized frame");
    assert!(error.to_string().contains("exceeds host limit"));
}

#[test]
fn frame_uses_ritk_slice_display_semantics() {
    let frame = PresentationFrame::from_slice(
        &test_volume(),
        0,
        0,
        WindowLevel::new(127.5, 255.0),
        NamedColorMap::Grayscale,
    )
    .expect("rendered slice frame");
    assert_eq!(frame.width(), 2);
    assert_eq!(frame.height(), 1);
    assert_eq!(frame.rgba(), &[0, 0, 0, 255, 255, 255, 255, 255]);
    assert_eq!(frame.display_spacing().values(), [1.0, 1.0]);
}

#[test]
fn slice_frame_uses_corrected_scientific_palettes() {
    let volume = LoadedVolume {
        data: Arc::new(vec![0.0, 128.0, 255.0]),
        shape: [1, 1, 3],
        ..test_volume()
    };
    // This DICOM window maps each input to the matching byte. At 128/255,
    // the reference knots are Matplotlib rows 128 and 136 with weight 16/255.
    let window = WindowLevel::new(128.0, 256.0);
    for (map, expected) in [
        (
            NamedColorMap::Plasma,
            [[13, 8, 135, 255], [204, 72, 119, 255], [240, 249, 33, 255]],
        ),
        (
            NamedColorMap::Viridis,
            [[68, 1, 84, 255], [32, 145, 140, 255], [253, 231, 37, 255]],
        ),
        (
            NamedColorMap::Inferno,
            [[0, 0, 4, 255], [188, 55, 84, 255], [252, 255, 164, 255]],
        ),
        (
            NamedColorMap::Magma,
            [[0, 0, 4, 255], [183, 55, 121, 255], [252, 253, 191, 255]],
        ),
        (
            NamedColorMap::Turbo,
            [[48, 18, 59, 255], [165, 252, 59, 255], [122, 4, 3, 255]],
        ),
    ] {
        let frame = PresentationFrame::from_slice(&volume, 0, 0, window, map)
            .expect("rendered palette frame");
        assert_eq!([frame.width(), frame.height()], [3, 1]);
        assert_eq!(frame.rgba(), expected.as_flattened(), "{}", map.label());
    }
}

#[test]
fn orthogonal_frames_preserve_axis_order_and_dimensions() {
    let frames = PresentationFrame::from_orthogonal_slices(
        &test_volume(),
        [0, 0, 0],
        WindowLevel::new(127.5, 255.0),
        NamedColorMap::Grayscale,
    )
    .expect("orthogonal frames");

    assert_eq!(frames[0].width(), 2);
    assert_eq!(frames[0].height(), 1);
    assert_eq!(frames[1].width(), 2);
    assert_eq!(frames[1].height(), 1);
    assert_eq!(frames[2].width(), 1);
    assert_eq!(frames[2].height(), 1);
    assert_eq!(frames[0].rgba(), frames[1].rgba());
    assert_eq!(frames[2].rgba(), &[0, 0, 0, 255]);
    assert_eq!(frames[0].display_spacing().values(), [1.0, 1.0]);
    assert_eq!(frames[1].display_spacing().values(), [1.0, 1.0]);
    assert_eq!(frames[2].display_spacing().values(), [1.0, 1.0]);
}

#[test]
fn slice_frame_carries_axis_specific_spacing() {
    let volume = LoadedVolume {
        spacing: [2.0, 3.0, 5.0],
        ..test_volume()
    };
    let frames = [0_usize, 1, 2].map(|axis| {
        PresentationFrame::from_slice(
            &volume,
            axis,
            0,
            WindowLevel::new(127.5, 255.0),
            NamedColorMap::Grayscale,
        )
        .expect("rendered spacing frame")
    });
    assert_eq!(frames[0].display_spacing().values(), [3.0, 5.0]);
    assert_eq!(frames[1].display_spacing().values(), [2.0, 5.0]);
    assert_eq!(frames[2].display_spacing().values(), [2.0, 3.0]);
}

#[test]
fn malformed_display_spacing_is_rejected() {
    for [row, column] in [
        [0.0, 1.0],
        [-1.0, 1.0],
        [f64::NAN, 1.0],
        [1.0, f64::INFINITY],
    ] {
        let error = PresentationSpacing::try_new(row, column).expect_err("invalid display spacing");
        assert!(error.to_string().contains("display spacing"));
    }
}

#[test]
fn slice_rejects_invalid_volume_spacing() {
    let volume = LoadedVolume {
        spacing: [1.0, 0.0, 1.0],
        ..test_volume()
    };
    let error = PresentationFrame::from_slice(
        &volume,
        0,
        0,
        WindowLevel::new(127.5, 255.0),
        NamedColorMap::Grayscale,
    )
    .expect_err("invalid volume spacing");
    assert!(error.to_string().contains("display spacing"));
}

#[test]
fn repeated_slice_updates_reuse_rgba_capacity() {
    let volume = test_volume();
    let mut scratch = FrameRenderScratch::default();
    let mut frame = PresentationFrame::empty();
    let window_level = WindowLevel::new(127.5, 255.0);

    frame
        .render_slice_into(
            &volume,
            0,
            0,
            window_level,
            NamedColorMap::Grayscale,
            false,
            true,
            &mut scratch,
        )
        .expect("first reusable frame");
    let expected =
        PresentationFrame::from_slice(&volume, 0, 0, window_level, NamedColorMap::Grayscale)
            .expect("reference frame");
    assert_eq!(frame.rgba(), expected.rgba());

    frame
        .render_slice_into(
            &volume,
            0,
            0,
            window_level,
            NamedColorMap::Grayscale,
            false,
            true,
            &mut scratch,
        )
        .expect("second reusable frame");
    assert_eq!(frame.rgba(), expected.rgba());
    let frame_capacity = frame.rgba.capacity();
    let scratch_capacity = scratch.rgba.capacity();

    frame
        .render_slice_into(
            &volume,
            0,
            0,
            window_level,
            NamedColorMap::Grayscale,
            false,
            true,
            &mut scratch,
        )
        .expect("third reusable frame");
    assert_eq!(frame.rgba(), expected.rgba());
    assert_eq!(frame.rgba.capacity(), frame_capacity);
    assert_eq!(scratch.rgba.capacity(), scratch_capacity);
}

/// One 2x2 slice whose instance carries a 6000 overlay plane with bits at
/// stored (0, 0) and (1, 1); the image values window to exact grays.
fn overlay_volume() -> LoadedVolume {
    let mut dataset = ritk_dicom::dataset::Dataset::new();
    dataset.put_value(
        ritk_dicom::DicomTag::new(0x6000, 0x0010),
        ritk_dicom::dataset::VR::US,
        2_u16,
    );
    dataset.put_value(
        ritk_dicom::DicomTag::new(0x6000, 0x0011),
        ritk_dicom::dataset::VR::US,
        2_u16,
    );
    dataset.put_value(
        ritk_dicom::DicomTag::new(0x6000, 0x0100),
        ritk_dicom::dataset::VR::US,
        1_u16,
    );
    dataset.put_value(
        ritk_dicom::DicomTag::new(0x6000, 0x3000),
        ritk_dicom::dataset::VR::OW,
        0b1001_u16.to_le_bytes().to_vec(),
    );
    let planes =
        ritk_io::format::overlay::decode_overlay_planes(&dataset).expect("overlay decodes");
    let mut volume = test_volume();
    volume.data = Arc::new(vec![0.0, 85.0, 170.0, 255.0]);
    volume.shape = [1, 2, 2];
    volume.acquired_planes = crate::AcquiredPlanes::SourceInstances;
    volume.metadata = Some(Box::new(ritk_io::DicomReadMetadata {
        slices: vec![ritk_io::DicomSliceMetadata {
            overlay_planes: planes,
            ..Default::default()
        }],
        ..Default::default()
    }));
    volume
}

fn render_overlay_volume(volume: &LoadedVolume) -> PresentationFrame {
    let mut frame = PresentationFrame::empty();
    let mut scratch = FrameRenderScratch::default();
    frame
        .render_voi_slice_into(
            volume,
            (0, 0),
            SliceVoi::Window(WindowLevel::new(127.5, 255.0)),
            NamedColorMap::Grayscale,
            false,
            true,
            &mut scratch,
        )
        .expect("rendered overlay slice");
    frame
}

/// Assert every display pixel's tint against the overlay plane's own
/// displayed-bit oracle for `orientation`.
fn assert_tint_matches_oracle(
    frame: &PresentationFrame,
    volume: &LoadedVolume,
    orientation: ritk_io::format::overlay::ImageOrientation,
) {
    let plane = &volume.graphic_overlay_planes(0)[0];
    let width = frame.width();
    let height = frame.height();
    for row in 0..height {
        for column in 0..width {
            let offset = ((row * width + column) * 4) as usize;
            let tinted = frame.rgba()[offset..offset + 3] == [255, 255, 0];
            let expected = plane.displayed_bit(2, 2, orientation, column, row) == Some(true);
            assert_eq!(
                tinted, expected,
                "display pixel ({column}, {row}) tint disagrees with displayed_bit"
            );
        }
    }
}

#[test]
fn graphic_overlay_bits_are_tinted_in_stored_orientation() {
    let volume = overlay_volume();
    let frame = render_overlay_volume(&volume);
    assert_eq!(
        frame.rgba(),
        &[
            255, 255, 0, 255, // (0, 0) overlay bit set
            85, 85, 85, 255, // (0, 1) plain gray
            171, 171, 171, 255, // (1, 0) plain gray
            255, 255, 0, 255, // (1, 1) overlay bit set
        ]
    );
    assert_tint_matches_oracle(
        &frame,
        &volume,
        ritk_io::format::overlay::ImageOrientation::default(),
    );
}

#[test]
fn graphic_overlay_follows_a_horizontal_flip() {
    let volume = overlay_volume();
    let mut frame = render_overlay_volume(&volume);
    let mut scratch = FrameRenderScratch::default();
    frame
        .apply_view_transform(
            ViewTransform {
                flip_h: true,
                ..ViewTransform::default()
            },
            PresentationSpacing::unit(),
            &mut scratch,
        )
        .expect("flip applies");
    assert_tint_matches_oracle(
        &frame,
        &volume,
        ritk_io::format::overlay::ImageOrientation {
            flip_horizontal: true,
            ..Default::default()
        },
    );
}

#[test]
fn graphic_overlay_follows_a_quarter_turn() {
    let volume = overlay_volume();
    let mut frame = render_overlay_volume(&volume);
    let mut scratch = FrameRenderScratch::default();
    frame
        .apply_view_transform(
            ViewTransform {
                rotation: crate::ui::RotationSteps::Ninety,
                ..ViewTransform::default()
            },
            PresentationSpacing::unit(),
            &mut scratch,
        )
        .expect("rotation applies");
    assert_tint_matches_oracle(
        &frame,
        &volume,
        ritk_io::format::overlay::ImageOrientation {
            clockwise_quarter_turns: 1,
            ..Default::default()
        },
    );
}

#[test]
fn graphic_overlay_never_tints_reformat_planes() {
    let volume = overlay_volume();
    let mut frame = PresentationFrame::empty();
    let mut scratch = FrameRenderScratch::default();
    frame
        .render_voi_slice_into(
            &volume,
            (1, 0),
            SliceVoi::Window(WindowLevel::new(127.5, 255.0)),
            NamedColorMap::Grayscale,
            false,
            true,
            &mut scratch,
        )
        .expect("rendered coronal slice");
    assert!(
        frame
            .rgba()
            .chunks_exact(4)
            .all(|pixel| pixel[..3] != [255, 255, 0]),
        "reformat planes carry no acquired overlay: {:?}",
        frame.rgba()
    );
}

#[test]
fn graphic_overlay_stays_hidden_when_the_flag_is_off() {
    let volume = overlay_volume();
    let mut frame = PresentationFrame::empty();
    let mut scratch = FrameRenderScratch::default();
    frame
        .render_voi_slice_into(
            &volume,
            (0, 0),
            SliceVoi::Window(WindowLevel::new(127.5, 255.0)),
            NamedColorMap::Grayscale,
            false,
            false,
            &mut scratch,
        )
        .expect("rendered without overlays");
    assert_eq!(
        frame.rgba(),
        &[0, 0, 0, 255, 85, 85, 85, 255, 171, 171, 171, 255, 255, 255, 255, 255,]
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[path = "tests_owned_rgba.rs"]
mod owned_rgba;

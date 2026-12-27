//! Exercise the actual loader and neutral render providers without a shell.

pub(crate) mod fusion;

use crate::dicom::loader::{
    load_dicom_series_from_named_bytes, load_volume_from_bytes, load_volume_from_path,
    tests::fixtures,
};
use crate::render::{
    render_fused_slice, FusedSliceParams, GrayscalePresentation, NamedColorMap, RgbaImage,
    SliceRenderer, VoiLutFunction, WindowLevel,
};
use crate::ui::{view_transform::apply_to_rgba_into, voxel_to_lps, RotationSteps, ViewTransform};
use anyhow::{ensure, Result};
use ritk_io::{literal_arraystring, DicomReadMetadata};
use std::path::Path;

fn save(root: &Path, name: &str, frame: &RgbaImage) -> Result<()> {
    let [w, h] = frame.size();
    image::save_buffer(
        root.join(format!("{name}.png")),
        frame.pixels(),
        w.try_into()?,
        h.try_into()?,
        image::ColorType::Rgba8,
    )?;
    Ok(())
}

#[test]
fn synthetic_metis_study() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let output = std::env::var_os("RITK_SYNTHETIC_OUTPUT")
        .map_or_else(|| temp.path().join("workflow"), std::path::PathBuf::from);
    std::fs::create_dir(&output)?;
    fusion::write(&output.join("comparison"))?;
    let study = output.join("study");
    let files = fixtures::write_study(&study, "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)?;
    let volume = load_volume_from_path(&study)?;
    let borrowed: Vec<_> = files
        .iter()
        .map(|(name, bytes)| (name.clone(), bytes.as_slice()))
        .collect();
    let dropped = load_dicom_series_from_named_bytes(&borrowed)?;

    let expected: Vec<f32> = (0_i16..24).map(|i| f32::from(i) * 20.0 - 20.0).collect();
    for loaded in [&volume, &dropped] {
        ensure!(
            loaded.data.as_slice() == expected && loaded.channels == 1,
            "voxel oracle"
        );
        ensure!(
            loaded.shape == [3, 2, 4] && loaded.spacing == [2.0, 1.5, 0.5],
            "shape or spacing"
        );
        ensure!(
            loaded.origin == [10., 20., 30.]
                && loaded.direction == [1., 0., 0., 0., 0., 1., 0., 1., 0.],
            "origin or direction"
        );
        ensure!(
            loaded
                .metadata
                .as_ref()
                .and_then(|m| m.series_instance_uid.as_deref())
                == Some("2.25.20260905001"),
            "series identity"
        );
        ensure!(
            voxel_to_lps([2, 1, 3], loaded.origin, loaded.direction, loaded.spacing)
                == [14., 21.5, 31.5],
            "physical landmark"
        );
    }
    let multiframe_study = output.join("multiframe-study");
    let (multiframe_filename, multiframe_bytes) =
        fixtures::write_multiframe(&multiframe_study, fixtures::MULTIFRAME_SHAPE[0], None)?;
    let multiframe_volume = load_volume_from_path(&multiframe_study)?;
    let multiframe_borrowed = [(multiframe_filename.clone(), multiframe_bytes.as_slice())];
    let multiframe_dropped = load_dicom_series_from_named_bytes(&multiframe_borrowed)?;
    let expected_multiframe: Vec<f32> = fixtures::MULTIFRAME_RAW
        .iter()
        .map(|&sample| 2.0 * f32::from(sample) - 10.0)
        .collect();
    ensure!(
        multiframe_volume.shape == fixtures::MULTIFRAME_SHAPE
            && multiframe_volume.channels == 1
            && multiframe_volume.data.as_slice() == expected_multiframe.as_slice()
            && multiframe_dropped.channels == 1
            && multiframe_dropped.shape == multiframe_volume.shape
            && multiframe_dropped.data.as_slice() == expected_multiframe.as_slice(),
        "multi-frame filesystem and byte-batch oracle"
    );
    // The reviewed grids use centre 235 and width 510, independent of
    // the automatic CT window used in both host captures.
    for (axis, index, name) in [(0, 1, "depth"), (1, 1, "row"), (2, 2, "column")] {
        let rendered = SliceRenderer::render_rgba(
            &volume,
            axis,
            index,
            WindowLevel::new(235.0, 510.0),
            NamedColorMap::Grayscale,
        );

        save(&output, name, &rendered)?;
    }
    let color_study = output.join("color-study");
    let (color_filename, color_bytes) = fixtures::write_color_multiframe(&color_study)?;
    let color_volume = load_volume_from_path(&color_study)?;
    let color_borrowed = [(color_filename.clone(), color_bytes.as_slice())];
    let color_dropped = load_dicom_series_from_named_bytes(&color_borrowed)?;
    let expected_color: Vec<f32> = fixtures::COLOR_MULTIFRAME_RAW
        .iter()
        .map(|&sample| f32::from(sample))
        .collect();
    ensure!(
        color_volume.channels == 3
            && color_dropped.channels == 3
            && color_volume.data.as_slice() == expected_color.as_slice()
            && color_dropped.data.as_slice() == expected_color.as_slice(),
        "RGB DICOM path and byte-batch channel oracle"
    );
    for (axis, name) in [(0, "color-depth"), (1, "color-row"), (2, "color-column")] {
        let rendered = SliceRenderer::render_rgba(
            &color_volume,
            axis,
            0,
            WindowLevel::new(-10_000.0, 1.0),
            NamedColorMap::Hot,
        );

        save(&output, name, &rendered)?;
    }
    let grayscale_study = output.join("grayscale-study");
    let (grayscale_filename, grayscale_bytes) = fixtures::grayscale::write_grayscale_presentation(
        &grayscale_study,
        "MONOCHROME1",
        Some("LINEAR_EXACT"),
    )?;
    let grayscale_volume = load_volume_from_path(&grayscale_study)?;
    let grayscale_dropped = load_volume_from_bytes(&grayscale_filename, &grayscale_bytes)?;
    ensure!(
        grayscale_volume.data.as_slice() == [-30.0, -10.0, 10.0, 30.0]
            && grayscale_dropped.data == grayscale_volume.data,
        "signed grayscale and modality-rescale oracle"
    );
    let grayscale_presentation = GrayscalePresentation::for_volume(&grayscale_volume)
        .map_err(|error| anyhow::anyhow!("resolve grayscale presentation: {error}"))?;
    ensure!(
        grayscale_presentation.voi_function == VoiLutFunction::LinearExact
            && grayscale_presentation.invert,
        "MONOCHROME1 and VOI LUT Function metadata oracle"
    );
    let grayscale_rendered = SliceRenderer::render_rgba(
        &grayscale_volume,
        0,
        0,
        WindowLevel::new(0.0, 40.0),
        NamedColorMap::Grayscale,
    );

    save(&output, "grayscale", &grayscale_rendered)?;
    let depth = SliceRenderer::render_rgba(
        &volume,
        0,
        1,
        WindowLevel::new(235., 510.),
        NamedColorMap::Grayscale,
    );
    let mut bytes = Vec::new();
    let size = apply_to_rgba_into(
        depth.size(),
        depth.pixels(),
        ViewTransform {
            flip_h: true,
            flip_v: false,
            rotation: RotationSteps::Ninety,
        },
        &mut bytes,
    )?;
    save(&output, "orientation", &RgbaImage::new(size, bytes))?;
    let mut fusion_primary = volume.clone();
    let mut fusion_secondary = volume.clone();
    let frame_uid = literal_arraystring::<64>("2.25.20260905099");
    for candidate in [&mut fusion_primary, &mut fusion_secondary] {
        let metadata = candidate
            .metadata
            .get_or_insert_with(|| Box::new(DicomReadMetadata::default()));
        metadata.frame_of_reference_uid = Some(frame_uid);
    }
    // Shift the secondary grid by one column spacing in patient space. The
    // samples are deliberately distinct so normalized raster scaling and
    // physical mapping produce different pixels.
    fusion_secondary.origin[1] -= fusion_secondary.spacing[2];
    fusion_secondary.data = std::sync::Arc::new(
        fusion_secondary
            .data
            .iter()
            .map(|value| 440.0 - *value)
            .collect(),
    );
    let fusion_wl = WindowLevel::new(235.0, 510.0);
    let secondary_slice =
        crate::render::secondary_slice_for_primary(&fusion_primary, 0, 1, &fusion_secondary, 0)
            .map_err(|error| anyhow::anyhow!("derive fused slice: {error}"))?;
    let fused = render_fused_slice(
        FusedSliceParams {
            volume: &fusion_primary,
            axis: 0,
            slice: 1,
            wl: fusion_wl,
            colormap: NamedColorMap::Grayscale,
        },
        FusedSliceParams {
            volume: &fusion_secondary,
            axis: 0,
            slice: secondary_slice,
            wl: fusion_wl,
            colormap: NamedColorMap::Hot,
        },
        0.5,
    )
    .map_err(|error| anyhow::anyhow!("render fused slice: {error}"))?;

    ensure!(secondary_slice == 1, "secondary physical plane");
    save(&output, "fusion", &fused)
}

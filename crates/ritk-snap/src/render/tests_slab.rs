use super::{ProjectionStatistic, SlabProjection, SlabProjectionError};
use crate::LoadedVolume;
use std::sync::Arc;

fn scalar_volume(shape: [usize; 3]) -> LoadedVolume {
    let [depth, rows, cols] = shape;
    let data = (0..depth)
        .flat_map(|depth_index| {
            (0..rows).flat_map(move |row| {
                (0..cols).map(move |column| (100 * depth_index + 10 * row + column) as f32)
            })
        })
        .collect();
    LoadedVolume {
        data: Arc::new(data),
        shape,
        channels: 1,
        spacing: [1.0, 1.0, 1.0],
        origin: [0.0, 0.0, 0.0],
        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        metadata: None,
        acquired_planes: crate::AcquiredPlanes::Unqualified,
        source: None,
        modality: None,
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
fn padded_corner_is_left_out_of_minip_mip_and_average() {
    let mut volume = scalar_volume([3, 1, 2]);
    let voxels = Arc::make_mut(&mut volume.data);
    // Column 0: plane 0 is padding, planes 1 and 2 are tissue.
    voxels[0] = -3024.0;
    voxels[2] = 10.0;
    voxels[4] = 30.0;
    // Column 1 is padding in every plane.
    voxels[1] = -3024.0;
    voxels[3] = -3024.0;
    voxels[5] = -3024.0;
    let mut mask = ritk_io::StoredPaddingMask::new(6);
    for index in [0, 1, 3, 5] {
        mask.try_mark(index).expect("mark padding");
    }
    volume.padding = mask;
    let slab = SlabProjection::try_new(&volume, 0, 1, 1).expect("three-plane slab");
    let minimum = slab
        .compute(&volume, ProjectionStatistic::Minimum)
        .expect("minip");
    let maximum = slab
        .compute(&volume, ProjectionStatistic::Maximum)
        .expect("mip");
    let average = slab
        .compute(&volume, ProjectionStatistic::Average)
        .expect("average");
    assert_eq!(minimum.pixels()[0], 10.0);
    assert_eq!(maximum.pixels()[0], 30.0);
    assert_eq!(average.pixels()[0], 20.0);
    assert!(minimum.pixels()[1].is_nan());
    assert!(maximum.pixels()[1].is_nan());
    assert!(average.pixels()[1].is_nan());
}

#[test]
fn projection_statistics_match_the_manufactured_volume_on_all_axes() {
    let volume = scalar_volume([3, 3, 3]);

    let axial = SlabProjection::try_new(&volume, 0, 1, 1).expect("valid axial slab");
    assert_eq!(axial.dimensions(), [3, 3]);
    assert_eq!(axial.sample_count(), 3);
    assert_eq!(
        axial
            .compute(&volume, ProjectionStatistic::Minimum)
            .expect("valid minimum projection")
            .pixels(),
        &[0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 20.0, 21.0, 22.0]
    );
    assert_eq!(
        axial
            .compute(&volume, ProjectionStatistic::Maximum)
            .expect("valid maximum projection")
            .pixels(),
        &[200.0, 201.0, 202.0, 210.0, 211.0, 212.0, 220.0, 221.0, 222.0]
    );
    assert_eq!(
        axial
            .compute(&volume, ProjectionStatistic::Average)
            .expect("valid average projection")
            .pixels(),
        &[100.0, 101.0, 102.0, 110.0, 111.0, 112.0, 120.0, 121.0, 122.0]
    );

    let coronal = SlabProjection::try_new(&volume, 1, 1, 1).expect("valid coronal slab");
    assert_eq!(coronal.dimensions(), [3, 3]);
    assert_eq!(
        coronal
            .compute(&volume, ProjectionStatistic::Minimum)
            .expect("valid coronal minimum projection")
            .pixels(),
        &[0.0, 1.0, 2.0, 100.0, 101.0, 102.0, 200.0, 201.0, 202.0]
    );
    assert_eq!(
        coronal
            .compute(&volume, ProjectionStatistic::Maximum)
            .expect("valid coronal maximum projection")
            .pixels(),
        &[20.0, 21.0, 22.0, 120.0, 121.0, 122.0, 220.0, 221.0, 222.0]
    );
    assert_eq!(
        coronal
            .compute(&volume, ProjectionStatistic::Average)
            .expect("valid coronal average projection")
            .pixels(),
        &[10.0, 11.0, 12.0, 110.0, 111.0, 112.0, 210.0, 211.0, 212.0]
    );

    let sagittal = SlabProjection::try_new(&volume, 2, 1, 1).expect("valid sagittal slab");
    assert_eq!(sagittal.dimensions(), [3, 3]);
    assert_eq!(
        sagittal
            .compute(&volume, ProjectionStatistic::Minimum)
            .expect("valid sagittal minimum projection")
            .pixels(),
        &[0.0, 10.0, 20.0, 100.0, 110.0, 120.0, 200.0, 210.0, 220.0]
    );
    assert_eq!(
        sagittal
            .compute(&volume, ProjectionStatistic::Maximum)
            .expect("valid sagittal maximum projection")
            .pixels(),
        &[2.0, 12.0, 22.0, 102.0, 112.0, 122.0, 202.0, 212.0, 222.0]
    );
    assert_eq!(
        sagittal
            .compute(&volume, ProjectionStatistic::Average)
            .expect("valid sagittal average projection")
            .pixels(),
        &[1.0, 11.0, 21.0, 101.0, 111.0, 121.0, 201.0, 211.0, 221.0]
    );
}

#[test]
fn one_sample_maximum_matches_the_existing_slice_contract() {
    let volume = scalar_volume([3, 3, 3]);
    for axis in 0..=2 {
        let extent = volume.shape[axis];
        for index in 0..extent {
            let request =
                SlabProjection::try_new(&volume, axis, index, 0).expect("one-sample slab is valid");
            let projection = request
                .compute(&volume, ProjectionStatistic::Maximum)
                .expect("one-sample projection is valid");
            let (slice, width, height) = volume.extract_slice(axis, index);
            assert_eq!(projection.dimensions(), [width, height]);
            assert_eq!(projection.pixels(), slice.as_slice());
        }
    }
}

#[test]
fn compute_into_reuses_capacity_and_rejects_shape_changes() {
    let volume = scalar_volume([3, 3, 3]);
    let request = SlabProjection::try_new(&volume, 0, 1, 1).expect("valid scratch slab");
    let mut pixels = Vec::new();
    request
        .compute_into(&volume, ProjectionStatistic::Average, &mut pixels)
        .expect("average scratch projection is valid");
    let capacity = pixels.capacity();
    request
        .compute_into(&volume, ProjectionStatistic::Minimum, &mut pixels)
        .expect("minimum scratch projection is valid");
    assert_eq!(pixels.capacity(), capacity);
    assert_eq!(pixels, [0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 20.0, 21.0, 22.0]);

    let changed = scalar_volume([4, 3, 3]);
    assert!(matches!(
        request.compute(&changed, ProjectionStatistic::Maximum),
        Err(SlabProjectionError::ShapeChanged { .. })
    ));
}

#[test]
fn invalid_requests_and_payloads_return_typed_errors() {
    let volume = scalar_volume([3, 2, 2]);
    assert!(matches!(
        SlabProjection::try_new(&volume, 3, 0, 0),
        Err(SlabProjectionError::InvalidAxis { axis: 3 })
    ));
    assert!(matches!(
        SlabProjection::try_new(&volume, 0, 3, 0),
        Err(SlabProjectionError::CenterOutOfBounds { .. })
    ));
    assert!(matches!(
        SlabProjection::try_new(&volume, 0, 0, 1),
        Err(SlabProjectionError::RangeOutOfBounds { .. })
    ));

    let mut rgb = volume.clone();
    rgb.channels = 3;
    assert!(matches!(
        SlabProjection::try_new(&rgb, 0, 1, 0),
        Err(SlabProjectionError::UnsupportedChannels { channels: 3 })
    ));

    let mut malformed = volume;
    Arc::make_mut(&mut malformed.data).pop();
    assert!(matches!(
        SlabProjection::try_new(&malformed, 0, 1, 0),
        Err(SlabProjectionError::MalformedPayload { .. })
    ));
}

#[test]
fn padded_voxel_is_left_out_of_cpu_mip_and_volume_render() {
    use crate::render::{render_mip_axial_rgba, render_vr_axial_rgba, NamedColorMap, WindowLevel};
    // One ray of two planes: plane 0 is bright padding, plane 1 is tissue.
    let mut padded = scalar_volume([2, 1, 1]);
    Arc::make_mut(&mut padded.data).copy_from_slice(&[3000.0, 0.0]);
    let unmasked = padded.clone();
    padded.padding = ritk_io::StoredPaddingMask::new(2);
    padded.padding.try_mark(0).expect("mark padding");
    // Reference: the same ray with tissue alone.
    let mut tissue = scalar_volume([1, 1, 1]);
    Arc::make_mut(&mut tissue.data)[0] = 0.0;

    let (wl, map) = (WindowLevel::new(1000.0, 500.0), NamedColorMap::Grayscale);
    let mip = |v: &LoadedVolume| render_mip_axial_rgba(v, wl, map).pixels().to_vec();
    let vr = |v: &LoadedVolume| render_vr_axial_rgba(v, wl, map, 1.0).pixels().to_vec();
    assert_eq!(mip(&padded), mip(&tissue));
    assert_eq!(vr(&padded), vr(&tissue));
    // Without the mask the padding wins the MIP and saturates the ray.
    assert_ne!(mip(&unmasked), mip(&tissue));
    assert_ne!(vr(&unmasked), vr(&tissue));
}

#[test]
fn registered_full_axis_projection_reuses_storage_across_axes() {
    let volume = scalar_volume([2, 3, 4]);
    let mut pixels = Vec::with_capacity(12);
    let pointer = pixels.as_ptr();
    let capacity = pixels.capacity();
    for (axis, dimensions, expected) in [
        (
            0,
            [4, 3],
            &[
                50.0, 51.0, 52.0, 53.0, 60.0, 61.0, 62.0, 63.0, 70.0, 71.0, 72.0, 73.0,
            ][..],
        ),
        (
            1,
            [4, 2],
            &[10.0, 11.0, 12.0, 13.0, 110.0, 111.0, 112.0, 113.0][..],
        ),
        (2, [3, 2], &[1.5, 11.5, 21.5, 101.5, 111.5, 121.5][..]),
    ] {
        let actual = SlabProjection::compute_full_axis_into(
            &volume,
            axis,
            ProjectionStatistic::Average,
            &mut pixels,
        )
        .expect("full-axis projection");
        assert_eq!(actual, dimensions);
        assert_eq!(pixels.as_slice(), expected);
        assert_eq!(pixels.as_ptr(), pointer);
        assert_eq!(pixels.capacity(), capacity);
    }
    let previous = pixels.clone();
    assert!(SlabProjection::compute_full_axis_into(
        &volume,
        3,
        ProjectionStatistic::Average,
        &mut pixels,
    )
    .is_err());
    assert_eq!(pixels, previous);
    assert_eq!(pixels.as_ptr(), pointer);
}

#[test]
#[ignore = "explicit same-runner native slab output comparison"]
fn native_slab_output_release_comparison() {
    use std::hint::black_box;
    use std::time::Instant;

    let volume = scalar_volume([32, 512, 512]);
    let range = ritk_filter::InclusiveRange::new(0, 0, 31).expect("valid range");
    let mut reference = Vec::with_capacity(512 * 512);
    let mut candidate = Vec::with_capacity(512 * 512);
    let ptr = candidate.as_ptr();
    let mut reference_times = Vec::new();
    let mut candidate_times = Vec::new();
    for pair in 0..12 {
        for direct in [pair % 2 == 1, pair % 2 == 0] {
            let start = Instant::now();
            if direct {
                assert_eq!(
                    SlabProjection::compute_full_axis_into(
                        black_box(&volume),
                        0,
                        ProjectionStatistic::Average,
                        &mut candidate,
                    )
                    .expect("direct projection"),
                    [512, 512]
                );
            } else {
                let source = black_box(&volume);
                let temporary = ritk_filter::project_inclusive_slab(
                    &source.data,
                    source.shape,
                    range,
                    |voxel| source.is_padding_at(voxel),
                    ritk_filter::SlabReduction::Average,
                )
                .expect("owned projection");
                reference.clear();
                reference.extend_from_slice(&temporary);
            }
            let elapsed = start.elapsed().as_nanos();
            if pair > 0 {
                if direct {
                    candidate_times.push(elapsed);
                } else {
                    reference_times.push(elapsed);
                }
            }
        }
        assert_eq!(reference, candidate);
        assert_eq!(candidate.as_ptr(), ptr);
    }
    reference_times.sort_unstable();
    candidate_times.sort_unstable();
    let report = format!(
        "native_slab,512x512,owned_copy_ns={},direct_ns={}\n",
        reference_times[5], candidate_times[5]
    );
    let path = std::env::var_os("RITK_NATIVE_SLAB_REPORT").expect("report path");
    std::fs::write(path, report).expect("write report");
}

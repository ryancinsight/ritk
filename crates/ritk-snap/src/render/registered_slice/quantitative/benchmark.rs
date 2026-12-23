//! Same-runner release comparison against the unpruned source scan.

use super::*;

#[test]
#[ignore = "explicit same-runner PET ROI traversal comparison"]
fn registered_pet_roi_release_comparison() -> Result<()> {
    use crate::session::save_to_file;
    use crate::session::workspace::tests::{fixture_with_shapes, pet::classic_pet};
    use std::{fmt::Write as _, hint::black_box, time::Instant};

    let pet_root = tempfile::tempdir()?;
    let pet_path = pet_root.path().join("workspace.json");
    save_to_file(&classic_pet(&pet_path)?, &pet_path)?;
    let pet = RegisteredViewer::open(&pet_path)?;
    let suv = pet.images[1].suv.context("qualified classic PET")?;
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut snapshot = fixture_with_shapes(&path, [3, 8, 8], [64, 256, 256], [42., 86.5, 25.])?;
    let image = RegisteredImage::Secondary(0);
    let mut report = String::new();
    for oblique in [false, true] {
        if oblique {
            let (sin, cos) = 0.3_f64.sin_cos();
            snapshot
                .registered_workspace
                .as_mut()
                .context("graph")?
                .transforms[0]
                .matrix = [
                cos, -sin, 0., 0., sin, cos, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ];
        }
        save_to_file(&snapshot, &path)?;
        let mut viewer = RegisteredViewer::open(&path)?;
        // Stored-SUV calibration is independently admitted by the Part 10 tests.
        viewer.images[1].suv = Some(suv);
        let cases = if oblique {
            let graph = snapshot.registered_workspace.as_ref().context("graph")?;
            let map = graph.prepare_frame_to_reference(&graph.secondary[0].frame)?;
            let center =
                map.map_point(viewer.images[1].affine.voxel_to_patient([10., 128., 128.]))?;
            [
                (
                    "oblique-small",
                    std::array::from_fn(|i| center[i] - 10.),
                    std::array::from_fn(|i| center[i] + 10.),
                ),
                ("oblique-large", [-1e6; 3], [1e6; 3]),
            ]
        } else {
            [
                ("small", [-30.5, 62., 40.], [-10.5, 102., 50.]),
                ("large", [-1000., -1000., -1000.], [1000., 2000., 1000.]),
            ]
        };
        for (name, min, max) in cases {
            let expected = viewer
                .reference_suvbw_box_summary_impl(image, min, max, false)?
                .context("nonempty baseline")?;
            let mut full = [0; 7];
            let mut bounded = [0; 7];
            for i in 0..7 {
                for prune in [i % 2 == 0, i % 2 != 0] {
                    let start = Instant::now();
                    let actual = black_box(
                        viewer
                            .reference_suvbw_box_summary_impl(image, min, max, prune)?
                            .context("nonempty ROI")?,
                    );
                    let elapsed = start.elapsed().as_nanos();
                    if prune {
                        bounded[i] = elapsed;
                    } else {
                        full[i] = elapsed;
                    }
                    assert_eq!(
                        (actual.count, actual.excluded),
                        (expected.count, expected.excluded)
                    );
                    assert_eq!(actual.mean.to_bits(), expected.mean.to_bits());
                    assert_eq!(actual.min.to_bits(), expected.min.to_bits());
                    assert_eq!(actual.max.to_bits(), expected.max.to_bits());
                    assert_eq!(
                        actual.standard_deviation.to_bits(),
                        expected.standard_deviation.to_bits()
                    );
                }
            }
            full.sort_unstable();
            bounded.sort_unstable();
            writeln!(
                report,
                "PET_ROI {name} full_ns={} bounded_ns={} count={} excluded={}",
                full[3], bounded[3], expected.count, expected.excluded
            )?;
        }
    }
    std::fs::write(std::env::var("RITK_PET_ROI_COMPARISON")?, report)?;
    Ok(())
}

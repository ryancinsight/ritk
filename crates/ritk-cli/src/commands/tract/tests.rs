//! Tests for the `tract` command group.
//!
//! These cover the command's own responsibilities — output format selection
//! and argument validation. Seeding and tracking are tested at their reusable
//! `ritk_tractography` boundary.

use super::*;

// ── Output format ─────────────────────────────────────────────────────────────

#[test]
fn the_format_follows_the_extension() {
    for (name, expected) in [
        ("tracks.tck", TrackFormat::Tck),
        ("tracks.trk", TrackFormat::Trk),
        ("tracks.trx", TrackFormat::Trx),
    ] {
        assert_eq!(TrackFormat::from_path(Path::new(name)), Some(expected));
    }
}

#[test]
fn extension_matching_ignores_case() {
    // A path from a Windows shell or a GUI file picker often arrives uppercased,
    // and rejecting it would look like an unsupported format rather than a
    // spelling difference.
    assert_eq!(
        TrackFormat::from_path(Path::new("TRACKS.TCK")),
        Some(TrackFormat::Tck)
    );
}

#[test]
fn an_unknown_extension_is_rejected_rather_than_guessed() {
    // Defaulting to one format would write a file whose contents do not match
    // its name, which nothing downstream would flag.
    for name in ["tracks.vtk", "tracks.nii.gz", "tracks", "tracks."] {
        assert_eq!(
            TrackFormat::from_path(Path::new(name)),
            None,
            "{name} should not resolve to a format"
        );
    }
}

// ── World frame of written tractograms ────────────────────────────────────────

/// Every format stores world RAS millimetres, so a point written as `.tck`,
/// `.trk` or `.trx` must read back at the RAS position of the RITK (LPS)
/// physical point it came from — issue #1211, where `.tck`/`.trx` kept LPS.
#[test]
fn every_format_stores_the_same_world_ras_points() {
    use ritk_spatial::{Direction, Point, Spacing, Vector};

    let reference = Image::from_flat_on(
        vec![0.0_f32; 64],
        [4, 4, 4],
        Point::new([10.0, 20.0, 30.0]),
        Spacing::new([2.0, 2.0, 2.0]),
        Direction::identity(),
        &Backend::default(),
    )
    .expect("invariant: valid reference fixture");
    let config = TractographyConfig::new(1.0, 1, 60.0, TrackingDirection::Forward)
        .expect("invariant: valid tracking config");
    let tracks =
        ritk_tractography::euler_tractography(&[Point::new([1.0, 1.0, 1.0])], config, |_| {
            Some(Vector::new([1.0, 0.0, 0.0]))
        })
        .expect("tracking");
    assert_eq!(tracks.streamlines().len(), 1);

    let expected: Vec<[f64; 3]> = tracks.streamlines()[0]
        .geometry()
        .points()
        .iter()
        .map(|p| {
            let [x, y, z] = reference
                .continuous_index_to_physical_point(&ritk_spatial::ContinuousIndex::new([
                    p.x, p.y, p.z,
                ]))
                .to_array();
            [-x, -y, z]
        })
        .collect();
    // The fixture must not be symmetric under the flip, or it proves nothing.
    assert!(expected.iter().all(|p| p[0] != 0.0 && p[1] != 0.0));

    let directory = tempfile::tempdir().expect("temp dir");
    let tck = directory.path().join("tracks.tck");
    let trk = directory.path().join("tracks.trk");
    let trx = directory.path().join("tracks.trx");
    for path in [&tck, &trk, &trx] {
        write_tracks(path, &tracks, &reference).expect("writing tracks");
    }

    let read = |path: &Path| std::io::BufReader::new(File::open(path).expect("open"));
    let from_tck = ritk_tck::TckTractogram::read(read(&tck)).expect("read .tck");
    let from_trk = ritk_trk::TrkTractogram::read(&mut read(&trk)).expect("read .trk");
    let from_trx = ritk_trx::TrxTractogram::read_dir(&trx).expect("read .trx");

    for (format, streamlines) in [
        ("tck", &from_tck.streamlines),
        ("trk", &from_trk.streamlines),
        ("trx", &from_trx.streamlines),
    ] {
        let points = streamlines[0].points();
        assert_eq!(points.len(), expected.len(), "{format}");
        for (point, want) in points.iter().zip(&expected) {
            let got = [point.x, point.y, point.z];
            for axis in 0..3 {
                assert!(
                    (got[axis] - want[axis]).abs() < 1e-3,
                    "{format}: {got:?} vs RAS {want:?}"
                );
            }
        }
    }
}

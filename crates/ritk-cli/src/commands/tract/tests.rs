//! Tests for the `tract` command group.
//!
//! These cover the command's own responsibilities — output format selection
//! and argument validation, and that tracking uses the image's grid. Seeding and
//! tracking are tested at their reusable `ritk_tractography` boundary.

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
        .map(|p| [-p.x, -p.y, p.z])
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

// ── Tracking frame ────────────────────────────────────────────────────────────

/// A fibre at 45° between the thick and a thin axis of 4 × 2 × 2 mm voxels. The
/// step was taken in voxels, which bent such a track 18° toward the thick axis
/// and made its length depend on its direction (#1207).
#[test]
fn a_track_keeps_its_angle_and_step_length_on_uneven_voxels() {
    use ritk_spatial::{Direction, Point, Spacing};
    const D: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const B_VALUE: f64 = 1000.0;
    let gradients = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [D, D, 0.0],
        [D, 0.0, D],
        [0.0, D, D],
    ];

    let directory = tempfile::tempdir().expect("temp dir");
    let file = |name: &str| directory.path().join(name);
    let backend = Backend::default();
    let volume = |signal: f64| {
        #[expect(clippy::cast_possible_truncation, reason = "signals are within f32")]
        let voxels = vec![signal as f32; 8 * 3 * 16];
        Image::from_flat_on(
            voxels,
            [8, 3, 16],
            Point::new([0.0; 3]),
            Spacing::new([4.0, 2.0, 2.0]),
            Direction::identity(),
            &backend,
        )
        .expect("invariant: valid volume fixture")
    };
    // The fibre runs along (1, 0, 1)/√2 of the column, row and depth axes.
    let mut volumes = vec![volume(1000.0)];
    volumes.extend(gradients.iter().map(|[x, _, z]| {
        let along = (x + z) * D;
        volume(1000.0 * (-B_VALUE * (3.0e-4 + 1.4e-3 * along * along)).exp())
    }));
    ritk_nifti::write_nifti_series(file("dwi.nii"), &volumes, &backend).expect("write series");
    std::fs::write(file("bval"), "0 1000 1000 1000 1000 1000 1000").expect("write bval");
    let rows = [0, 1, 2].map(|axis| {
        let row = gradients.iter().map(|g| format!(" {}", g[axis]));
        format!("0{}\n", row.collect::<String>())
    });
    std::fs::write(file("bvec"), rows.concat()).expect("write bvec");

    dti(DtiArgs {
        dwi: file("dwi.nii"),
        bval: file("bval"),
        bvec: file("bvec"),
        bvec_axes: BvecAxes::Fsl,
        output: file("tracks.tck"),
        seed_anisotropy: 0.25,
        track_anisotropy: 0.15,
        max_seeds: 0,
        step_size: 1.5,
        max_steps: 4,
        max_turn_degrees: 60.0,
        interpolation: Interpolation::Trilinear,
        background_fraction: 0.0,
    })
    .expect("tracking the phantom");

    let written = std::io::BufReader::new(File::open(file("tracks.tck")).expect("open"));
    let tracks = ritk_tck::TckTractogram::read(written).expect("read .tck");
    let mut steps = 0;
    for pair in tracks
        .streamlines
        .iter()
        .flat_map(|s| s.points().windows(2))
    {
        let [thick, row, thin] = [
            pair[1].x - pair[0].x,
            pair[1].y - pair[0].y,
            pair[1].z - pair[0].z,
        ]
        .map(f64::abs);
        let length = (thick * thick + row * row + thin * thin).sqrt();
        assert!((length - 1.5).abs() < 1e-3, "step of {length} mm");
        assert!(
            (thick - thin).abs() < 1e-3 && row < 1e-3,
            "step along ({thick}, {row}, {thin})"
        );
        steps += 1;
    }
    assert!(steps > 100, "only {steps} steps tracked");
}

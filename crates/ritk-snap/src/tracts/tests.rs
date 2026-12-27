use super::*;
use crate::app::tests::test_volume;
use std::io::Write;

pub(crate) fn tck(lines: &[[[f32; 3]; 2]]) -> Result<tempfile::NamedTempFile> {
    let mut file = tempfile::Builder::new().suffix(".TCK").tempfile()?;
    write!(
        file,
        "mrtrix tracks\ncount: {}\ndatatype: Float32LE\nfile: .\nEND\n",
        lines.len()
    )?;
    let mut put = |point: [f32; 3]| -> Result<()> {
        for component in point {
            file.write_all(&component.to_le_bytes())?;
        }
        Ok(())
    };
    for &[a, b] in lines {
        put(a)?;
        put(b)?;
        put([f32::NAN; 3])?;
    }
    put([f32::INFINITY; 3])?;
    Ok(file)
}

#[test]
fn tck_crosses_each_slab_without_an_inside_endpoint() -> Result<()> {
    // RAS (-10,-20,30) + (-2,-3,4)*t maps to z=y=x=t.
    let file = tck(&[[[-8., -17., 26.], [-20., -35., 50.]]])?;
    let mut volume = test_volume([5; 3]);
    volume.spacing = [4., 3., 2.];
    volume.direction = [0., 0., 1., 0., 1., 0., 1., 0., 0.];
    volume.origin = [10., 20., 30.];
    let overlay = TractOverlay::load(file.path(), &volume)?;
    assert_eq!(overlay.streamline_count(), 1);
    for axis in 0..3 {
        assert_eq!(
            overlay.segments(axis, 2).collect::<Vec<_>>(),
            vec![([1.5; 3], [2.5; 3])]
        );
        assert_eq!(overlay.segments(axis, 5).count(), 0);
        let mut pixels = [0; 100];
        overlay.paint(&mut pixels, 5, axis, 2);
        assert_eq!(pixels[4 * 12 + 3], 255);
    }
    volume.direction = [0.; 9];
    assert!(TractOverlay::load(file.path(), &volume).is_err());
    Ok(())
}

#[test]
fn distinct_streamlines_have_no_join_and_perpendicular_crossings_leave_a_dot() -> Result<()> {
    let file = tck(&[
        [[-1., -1., 1.], [-3., -1., 1.]],
        [[-3., -3., 3.], [-1., -3., 3.]],
    ])?;
    let mut volume = test_volume([5; 3]);
    let overlay = TractOverlay::load(file.path(), &volume)?;
    assert_eq!(overlay.segments(1, 2).count(), 0);
    assert_eq!(overlay.segments(0, 2).count(), 2);
    let mut pixels = [0; 100];
    overlay.paint(&mut pixels, 5, 0, 2);
    assert_eq!(pixels.chunks_exact(4).filter(|p| p[3] > 0).count(), 2);
    volume.origin = [100.; 3];
    assert!(TractOverlay::load(file.path(), &volume).is_err());
    Ok(())
}

#[test]
#[ignore = "set NIBABEL_TEST_DATA to nibabel/tests/data"]
fn nibabel_standard_trk_tck_voxel_order_parity() -> Result<()> {
    let data = std::path::PathBuf::from(std::env::var("NIBABEL_TEST_DATA")?);
    let mut volume = test_volume([7, 5, 4]);
    volume.spacing = [2., 3., 1.];
    volume.direction = [0., 0., -1., 0., -1., 0., 1., 0., 0.];
    let ras = TractOverlay::load(&data.join("standard.trk"), &volume)?;
    let lps = TractOverlay::load(&data.join("standard.LPS.trk"), &volume)?;
    assert_eq!(ras.streamline_count(), 120);
    assert_eq!(ras.points.len(), 360);
    assert_eq!(
        &ras.points[..3],
        &[[0.5, -0.5, -0.5], [1., 0., 0.], [1.5, 0.5, 0.5]]
    );
    assert_eq!(ras.points, lps.points);
    let tck = TractOverlay::load(&data.join("standard.tck"), &volume)?;
    assert_eq!(ras.points, tck.points);
    Ok(())
}

#[test]
fn trackvis_order_reverses_voxel_centres_before_lps_conversion() -> Result<()> {
    use gaia::domain::core::scalar::Point3r;
    use gaia::Polyline;
    use ritk_trk::{TrkHeader, TrkTractogram};
    let mut file = tempfile::Builder::new().suffix(".trk").tempfile()?;
    let mut trk = TrkTractogram {
        header: TrkHeader {
            voxel_order: *b"LPS\0",
            dim: [5, 6, 7],
            n_count: 1,
            ..Default::default()
        },
        streamlines: vec![Polyline::new(vec![
            Point3r::new(0., 0., 1.),
            Point3r::new(3., 2., 1.),
        ])?],
        scalars: Vec::new(),
        properties: Vec::new(),
    };
    trk.write(&mut file)?;
    let mut volume = test_volume([5, 6, 7]);
    volume.origin = [-4., -5., 0.];
    let overlay = TractOverlay::load(file.path(), &volume)?;
    assert_eq!(overlay.points, [[0., 0., 1.], [3., 2., 1.]]);
    trk.header.voxel_order = *b"ARS\0";
    let mut invalid = tempfile::Builder::new().suffix(".trk").tempfile()?;
    trk.write(&mut invalid)?;
    assert!(TractOverlay::load(invalid.path(), &volume).is_err());
    Ok(())
}

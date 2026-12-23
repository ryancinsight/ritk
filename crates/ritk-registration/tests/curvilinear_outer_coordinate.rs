use coeus_core::SequentialBackend;
use ritk_image::{tensor::Tensor, Image};
use ritk_registration::label_transfer::warp_label_map;
use ritk_spatial::{CoordinateMap, CurvilinearArray, Direction, Point, Spacing};
use ritk_transform::TranslationTransform;

type B = SequentialBackend;
fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() <= 1e-4),
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn public_curvilinear_paths() -> anyhow::Result<()> {
    let dev = Default::default();
    let index = Tensor::<f32, B>::from_slice_on([1, 3], &[2., 0., 3.], &dev)?;
    let identity = TranslationTransform::<B, 3>::new(Tensor::from_slice_on([3], &[0.; 3], &dev)?);
    let mut v = vec![0.; 24 * 2 * 3];
    v[0] = 13.;
    v[3 * 6 + 2] = 7.;
    v[17 * 6 + 2] = 9.;
    let behind_fan =
        TranslationTransform::<B, 3>::new(Tensor::from_slice_on([3], &[0., -100., 0.], &dev)?);
    for (name, direction, expected) in [
        ("identity", Direction::identity(), [16., 41., 0.]),
        (
            "coupled",
            Direction::from_row_major([0.6, -0.8, 0., 0.8, 0.6, 0., 0., 0., 1.]),
            [13.6, 41., 0.],
        ),
    ] {
        let image = Image::new(
            Tensor::<f32, B>::from_slice_on([24, 2, 3], &v, &dev)?,
            Point::new([10., 0., 0.]),
            Spacing::new([2., 1., 1.]),
            direction,
        )?
        .with_coordinate_map(CoordinateMap::CurvilinearArray(
            CurvilinearArray::try_new(
                ritk_spatial::length_millimetres(0.5),
                ritk_spatial::length_millimetres(40.),
                ritk_spatial::angle_radians(std::f64::consts::FRAC_PI_6),
                ritk_spatial::angle_radians(0.),
            )?,
        ))?;
        let world = image.index_to_world_native(&index)?;
        let roundtrip = image.world_to_index_native(&world)?;
        let scalar = image
            .continuous_index_to_physical_point(&ritk_spatial::ContinuousIndex::new([3., 0., 2.]));
        let inverse =
            image.physical_point_to_continuous_index(&Point::new(expected.map(f64::from)))?;
        let output = warp_label_map(&image, &identity, &image)?;
        close(world.as_slice(), &expected);
        close(roundtrip.as_slice(), &[2., 0., 3.]);
        assert!(
            (scalar[0] - f64::from(expected[0])).abs() <= 1e-4,
            "{name}: scalar world"
        );
        assert!((inverse[0] - 3.).abs() <= 1e-4, "{name}: scalar inverse");
        let off = Tensor::<f32, B>::from_slice_on([1, 3], &[2., 1., 3.], &dev)?;
        let off_world = image.index_to_world_native(&off)?;
        close(
            off_world.as_slice(),
            &[
                if name == "coupled" { 12.8 } else { 16. },
                41. * (std::f32::consts::FRAC_PI_6).cos(),
                20.5,
            ],
        );
        close(
            image.world_to_index_native(&off_world)?.as_slice(),
            &[2., 1., 3.],
        );
        assert_eq!(output.data_slice()?, v, "{name}: identity warp");
        let outside = warp_label_map(&image, &behind_fan, &image)?;
        let outside = outside.data_slice()?;
        assert_eq!(outside.len(), 144);
        let foreground = outside.iter().filter(|&&label| label != 0.).count();
        assert_eq!(
            foreground, 0,
            "{name}: outside fan; first voxel {}",
            outside[0]
        );
        let invalid = Tensor::<f32, B>::from_slice_on([1, 3], &[10., -1., 0.], &dev)?;
        assert!(image
            .world_to_index_native(&invalid)?
            .as_slice()
            .iter()
            .all(|i| i.is_nan()));
        assert!(image
            .physical_point_to_continuous_index(&Point::new([10., -1., 0.]))
            .is_err());
    }
    Ok(())
}

#[test]
fn singular_outer_direction_rejected_without_panic() -> anyhow::Result<()> {
    let dev = Default::default();
    let img = Image::new(
        Tensor::<f32, B>::from_slice_on([4, 2, 3], &[0.; 24], &dev)?,
        Point::new([10., 0., 0.]),
        Spacing::new([2., 1., 1.]),
        Direction::from_row_major([0., -1., 0., 1., 0., 0., 0., 0., 1.]),
    )?
    .with_coordinate_map(CoordinateMap::CurvilinearArray(CurvilinearArray::try_new(
        ritk_spatial::length_millimetres(0.5),
        ritk_spatial::length_millimetres(40.),
        ritk_spatial::angle_radians(std::f64::consts::FRAC_PI_6),
        ritk_spatial::angle_radians(0.),
    )?))?;
    let points = Tensor::<f32, B>::from_slice_on([1, 3], &[10., 41., 0.], &dev)?;
    assert!(img
        .world_to_index_native(&points)
        .is_err_and(|error| error.to_string().contains("outer direction is singular")));
    assert!(img
        .physical_point_to_continuous_index(&Point::new([10., 41., 0.]))
        .is_err_and(|error| error.to_string().contains("outer direction is singular")));
    Ok(())
}

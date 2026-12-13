use super::*;

#[test]
fn workflow_anisotropic_closed_ball_preserves_edges_and_excludes_diagonals() -> Result<()> {
    let _guard = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let shape = [7, 17, 17];
    let spacing = [3., 1., 1.];
    let polygon = Contour {
        z: 3,
        xy: vec![[7, 7], [9, 7], [9, 9], [7, 9]],
    };
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let labels = rasterize(shape, &[polygon])?;
    let target = expand(
        &labels,
        shape,
        spacing,
        Direction::<3>::identity().to_row_major(),
        5.,
    )?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    ensure!(labels.iter().sum::<u32>() == 9);
    for (i, &id) in target.iter().enumerate() {
        let [z, y, x] = coordinates(i, shape);
        let squared = (3 * z.abs_diff(3)).pow(2)
            + y.abs_diff(y.clamp(7, 9)).pow(2)
            + x.abs_diff(x.clamp(7, 9)).pow(2);
        assert_eq!(id, u32::from(squared <= 25));
    }
    ensure!(rasterize(shape, &[]).is_err());
    ensure!(expand(
        &labels,
        shape,
        spacing,
        Direction::<3>::identity().to_row_major(),
        10.
    )
    .is_err());
    Ok(())
}

#[test]
fn workflow_rejects_shear_and_resolves_binary32_distance_ties() -> Result<()> {
    let _guard = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let shape = [13; 3];
    let mut mask = vec![0; 13 * 13 * 13];
    let center = mask.len() / 2;
    mask[center] = 1;
    let axes = Direction::<3>::identity().to_row_major();
    let mut shear = axes;
    shear[1] = 0.1;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let invalid = expand(&mask, shape, [1.; 3], shear, 5.);
    let at = |r| -> Result<u32> { Ok(expand(&mask, shape, [1.; 3], axes, r)?[center + 5]) };
    let ids = [at(5_f64.next_down())?, at(5.)?, at(5_f64.next_up())?];
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    ensure!(invalid.is_err());
    assert_eq!(ids, [0, 1, 1]);
    Ok(())
}

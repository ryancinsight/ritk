//! Public marker floods must preserve the numeric order of finite gradients.
use coeus_core::SequentialBackend;
use ritk_image::test_support::make_image;
use ritk_segmentation::{FloodConnectivity, MarkerControlledWatershed, WatershedLinePolicy};
use tracing::info_span;

#[test]
fn sign_of_a_zero_valley_cannot_move_the_ridge() -> anyhow::Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let _scope = info_span!("marker_flood", backend = "SequentialBackend").entered();
    let arrange = info_span!("arrange").entered();
    let dims = [1, 1, 9];
    let markers = make_image::<_, SequentialBackend, 3>(
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        dims,
    );
    drop(arrange);

    // On a line both neighbourhoods agree. The right basin reaches the
    // valley before the left reaches height 3. Only index 4, the unique
    // maximum, can separate them. Without a line the first arrival owns it.
    for connectivity in [FloodConnectivity::Face, FloodConnectivity::Full] {
        for (policy, ridge) in [
            (WatershedLinePolicy::Mark, 0.0),
            (WatershedLinePolicy::Omit, 2.0),
        ] {
            let filter = MarkerControlledWatershed::new()
                .with_connectivity(connectivity)
                .with_watershed_lines(policy);
            let expected = [1.0, 1.0, 1.0, 1.0, ridge, 2.0, 2.0, 2.0, 2.0];
            for a in [0.0_f32, -0.0, 0.0_f32.next_up()] {
                for b in [0.0_f32, -0.0, 0.0_f32.next_up()] {
                    let _case = info_span!("valley", ?connectivity, ?policy, a, b).entered();
                    let gradient = info_span!("arrange").in_scope(|| {
                        make_image::<_, SequentialBackend, 3>(
                            vec![1.0, 1.0, 1.0, 3.0, 5.0, a, b, 1.0, 1.0],
                            dims,
                        )
                    });
                    let act = info_span!("act").entered();
                    let result = filter.apply(&gradient, &markers)?;
                    let native = filter.apply_native(&gradient, &markers, &SequentialBackend)?;
                    drop(act);
                    let _check = info_span!("assert").entered();
                    assert_eq!(result.data_slice()?, expected);
                    assert_eq!(native.data_slice()?, expected);
                }
            }
        }
    }
    // A single smallest positive step is enough to move the ridge off
    // centre. Treating subnormals as zero would flood a constant plateau.
    let filter = MarkerControlledWatershed::new();
    let mut relief = vec![-0.0; 9];
    relief[2] = 0.0_f32.next_up();
    let image =
        info_span!("arrange").in_scope(|| make_image::<_, SequentialBackend, 3>(relief, dims));
    let act = info_span!("act").entered();
    let labels = filter.apply(&image, &markers)?;
    let native = filter.apply_native(&image, &markers, &SequentialBackend)?;
    drop(act);
    let _check = info_span!("assert").entered();
    let expected = [1.0, 1.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
    assert_eq!(labels.data_slice()?, expected);
    assert_eq!(native.data_slice()?, expected);
    Ok(())
}

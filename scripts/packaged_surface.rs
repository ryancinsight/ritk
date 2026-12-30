//! A consumer of three separately packaged RITK APIs. Run with check_packaged_geometry.py.
use ritk_filter::MarchingCubesFilter;
use std::collections::BTreeSet;
use tracing::info_span;

pub fn selected_mask(selection: &ritk_io::EnhancedPetSelection) -> &ritk_io::StoredPaddingMask {
    selection.selected_padding()
}

fn main() {
    tracing_subscriber::fmt()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .init();
    let (field, filter) = info_span!("arrange").in_scope(|| {
        let field = [0., 2., 0., 2., 0., 2., 0., 2.];
        let filter = MarchingCubesFilter::new()
            .with_origin([-8., 1., -2.])
            .with_spacing([4., 2., 4.]);
        (field, filter)
    });
    // I(i,j,k) = 2i. Thus X = -8 + 2I mm at the crossing, for either level.
    // All four corners have exactly representable integer coordinates in VTK.
    for (level, x) in [(0.5, -7.0_f32), (1.5, -5.0_f32)] {
        let poly = info_span!("act", level).in_scope(|| {
            let mesh = filter
                .clone()
                .with_isovalue(level)
                .extract(&field, [2; 3])
                .unwrap();
            ritk_vtk::indexed_mesh_to_poly(&mesh)
        });
        info_span!("assert", level).in_scope(|| {
            let expected = [[x, 1., -2.], [x, 3., -2.], [x, 1., 2.], [x, 3., 2.]];
            let bits = |p: [f32; 3]| p.map(f32::to_bits);
            assert_eq!(poly.points.len(), expected.len());
            assert_eq!(poly.polygons.len(), 2);
            assert_eq!(
                poly.points.into_iter().map(bits).collect::<BTreeSet<_>>(),
                BTreeSet::from(expected.map(bits))
            );
        });
    }
    let invalid = info_span!("act", condition = "zero spacing")
        .in_scope(|| filter.with_spacing([4., 0., 4.]).extract(&field, [2; 3]));
    info_span!("assert").in_scope(|| assert!(invalid.is_err()));
}

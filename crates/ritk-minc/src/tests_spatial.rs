use super::*;

#[test]
fn default_direction_cosines_canonical_axes() {
    assert_eq!(default_direction_cosines("xspace"), [1.0, 0.0, 0.0]);
    assert_eq!(default_direction_cosines("yspace"), [0.0, 1.0, 0.0]);
    assert_eq!(default_direction_cosines("zspace"), [0.0, 0.0, 1.0]);
    assert_eq!(default_direction_cosines("tspace"), [1.0, 0.0, 0.0]);
}

#[test]
fn order_dimensions_by_dimorder_zyx() {
    let dims = vec![
        MincDimension {
            name: "xspace".to_string(),
            start: 0.0,
            step: 1.0,
            length: 64,
            direction_cosines: [1.0, 0.0, 0.0],
        },
        MincDimension {
            name: "yspace".to_string(),
            start: 0.0,
            step: 1.0,
            length: 80,
            direction_cosines: [0.0, 1.0, 0.0],
        },
        MincDimension {
            name: "zspace".to_string(),
            start: 0.0,
            step: 1.0,
            length: 48,
            direction_cosines: [0.0, 0.0, 1.0],
        },
    ];
    let dimorder = vec![
        "zspace".to_string(),
        "yspace".to_string(),
        "xspace".to_string(),
    ];
    let ordered =
        order_dimensions_by_dimorder(&dims, &dimorder).expect("infallible: validated precondition");
    assert_eq!(ordered[0].name, "zspace");
    assert_eq!(ordered[0].length, 48);
    assert_eq!(ordered[1].name, "yspace");
    assert_eq!(ordered[1].length, 80);
    assert_eq!(ordered[2].name, "xspace");
    assert_eq!(ordered[2].length, 64);
}

#[test]
fn order_dimensions_missing_dim_errors() {
    let dims = vec![MincDimension {
        name: "xspace".to_string(),
        start: 0.0,
        step: 1.0,
        length: 64,
        direction_cosines: [1.0, 0.0, 0.0],
    }];
    let dimorder = vec![
        "zspace".to_string(),
        "yspace".to_string(),
        "xspace".to_string(),
    ];
    assert!(order_dimensions_by_dimorder(&dims, &dimorder).is_err());
}

#[test]
fn build_spatial_metadata_positive_steps() {
    let dims = vec![
        MincDimension {
            name: "zspace".to_string(),
            start: -10.0,
            step: 2.0,
            length: 20,
            direction_cosines: [0.0, 0.0, 1.0],
        },
        MincDimension {
            name: "yspace".to_string(),
            start: -20.0,
            step: 1.5,
            length: 30,
            direction_cosines: [0.0, 1.0, 0.0],
        },
        MincDimension {
            name: "xspace".to_string(),
            start: -15.0,
            step: 1.0,
            length: 40,
            direction_cosines: [1.0, 0.0, 0.0],
        },
    ];
    let (origin, spacing, _direction) = build_spatial_metadata(&dims);
    // World RAS origin is (x, y, z) = (-15, -20, -10) whatever the dimorder;
    // LPS negates x and y.
    assert!((origin[0] - 15.0).abs() < 1e-10);
    assert!((origin[1] - 20.0).abs() < 1e-10);
    assert!((origin[2] - (-10.0)).abs() < 1e-10);
    assert!((spacing[0] - 2.0).abs() < 1e-10);
    assert!((spacing[1] - 1.5).abs() < 1e-10);
    assert!((spacing[2] - 1.0).abs() < 1e-10);
}

#[test]
fn build_spatial_metadata_negative_step_negates_cosines() {
    let dims = vec![
        MincDimension {
            name: "zspace".to_string(),
            start: 10.0,
            step: -2.0,
            length: 20,
            direction_cosines: [0.0, 0.0, 1.0],
        },
        MincDimension {
            name: "yspace".to_string(),
            start: 0.0,
            step: 1.0,
            length: 30,
            direction_cosines: [0.0, 1.0, 0.0],
        },
        MincDimension {
            name: "xspace".to_string(),
            start: 0.0,
            step: 1.0,
            length: 40,
            direction_cosines: [1.0, 0.0, 0.0],
        },
    ];
    let (origin, spacing, direction) = build_spatial_metadata(&dims);
    assert!((spacing[0] - 2.0).abs() < 1e-10);
    // Column 0 of direction = negated zspace cosines.
    assert!((direction.0[(0, 0)] - 0.0).abs() < 1e-10);
    assert!((direction.0[(1, 0)] - 0.0).abs() < 1e-10);
    assert!((direction.0[(2, 0)] - (-1.0)).abs() < 1e-10);
    // zspace.start = 10 along +z; x and y starts are 0.
    assert!(origin[0].abs() < 1e-10);
    assert!(origin[1].abs() < 1e-10);
    assert!((origin[2] - 10.0).abs() < 1e-10);
}

fn dim(name: &str, start: f64, step: f64, length: usize, cosines: [f64; 3]) -> MincDimension {
    MincDimension {
        name: name.to_string(),
        start,
        step,
        length,
        direction_cosines: cosines,
    }
}

/// `origin + D·diag(s)·idx` for a tensor-order index.
fn index_to_lps(
    origin: &ritk_spatial::Point<3>,
    spacing: &ritk_spatial::Spacing<3>,
    direction: &ritk_spatial::Direction<3>,
    index: [f64; 3],
) -> [f64; 3] {
    std::array::from_fn(|row| {
        origin[row]
            + (0..3)
                .map(|axis| direction[(row, axis)] * spacing[axis] * index[axis])
                .sum::<f64>()
    })
}

/// MNI152 2 mm (issue #1189): dimorder `zspace,yspace,xspace`, starts
/// z = -72, y = -126, x = -90, identity cosines. The MNI origin voxel
/// (x, y, z) = (45, 63, 36) — tensor index [36, 63, 45] — is world (0, 0, 0),
/// and index 0 is RAS (-90, -126, -72), i.e. LPS (90, 126, -72).
#[test]
fn mni152_origin_voxel_maps_to_the_world_origin() {
    let dims = vec![
        dim("zspace", -72.0, 2.0, 91, [0.0, 0.0, 1.0]),
        dim("yspace", -126.0, 2.0, 109, [0.0, 1.0, 0.0]),
        dim("xspace", -90.0, 2.0, 91, [1.0, 0.0, 0.0]),
    ];
    let (origin, spacing, direction) = build_spatial_metadata(&dims);

    let corner = index_to_lps(&origin, &spacing, &direction, [0.0, 0.0, 0.0]);
    for (got, want) in corner.iter().zip([90.0, 126.0, -72.0]) {
        assert!((got - want).abs() < 1e-9, "{corner:?}");
    }
    let centre = index_to_lps(&origin, &spacing, &direction, [36.0, 63.0, 45.0]);
    assert!(centre.iter().all(|c| c.abs() < 1e-9), "{centre:?}");
}

/// A 15° rotation about z: `start` is a coordinate along each cosine, so the
/// world origin is the cosine-weighted sum of the starts, not the starts.
#[test]
fn oblique_starts_are_projected_onto_their_cosines() {
    let (c, s) = (15.0_f64.to_radians().cos(), 15.0_f64.to_radians().sin());
    let dims = vec![
        dim("zspace", 30.0, 1.0, 10, [0.0, 0.0, 1.0]),
        dim("yspace", 20.0, 1.0, 10, [-s, c, 0.0]),
        dim("xspace", 10.0, 1.0, 10, [c, s, 0.0]),
    ];
    let (origin, _, direction) = build_spatial_metadata(&dims);
    let ras = [10.0 * c - 20.0 * s, 10.0 * s + 20.0 * c, 30.0];
    assert!((origin[0] + ras[0]).abs() < 1e-9, "{origin:?}");
    assert!((origin[1] + ras[1]).abs() < 1e-9, "{origin:?}");
    assert!((origin[2] - ras[2]).abs() < 1e-9, "{origin:?}");
    // The xspace column (tensor axis 2) is its cosine in LPS.
    assert!((direction[(0, 2)] + c).abs() < 1e-12);
    assert!((direction[(1, 2)] + s).abs() < 1e-12);
}

//! Independent connectivity and attribute fixtures produced by VTK.
//!
//! Run the ignored interoperability test explicitly after generating fixtures
//! with scripts/packed_cell_vtk_reference.py.

use gaia::domain::topology::PackedRows;
use ritk_vtk::{
    read_vtk_polydata, read_vtk_unstructured_grid, read_vtp_polydata, read_vtu_unstructured_grid,
    write_vtk_polydata, write_vtk_unstructured_grid, write_vtp_polydata,
    write_vtu_unstructured_grid, AttributeArray, VtkPolyData, VtkUnstructuredGrid,
};
use std::path::PathBuf;

const MODES: [&str; 6] = [
    "ascii",
    "binary_le",
    "binary_be",
    "appended_base64",
    "appended_raw",
    "appended_raw_zlib",
];

fn scalars(attr: &AttributeArray, count: usize, start: f32) {
    let AttributeArray::Scalars {
        values,
        num_components,
    } = attr
    else {
        panic!("expected scalar attribute");
    };
    assert_eq!(*num_components, 1);
    assert_eq!(
        values,
        &(0..count).map(|i| start + i as f32).collect::<Vec<_>>()
    );
}

fn vectors(attr: &AttributeArray, count: usize) {
    let AttributeArray::Vectors { values } = attr else {
        panic!("expected vector attribute");
    };
    assert_eq!(
        values,
        &(0..count)
            .map(|i| [i as f32, -(i as f32), i as f32 + 0.25])
            .collect::<Vec<_>>()
    );
}

fn coords() -> [[f32; 3]; 8] {
    [
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [1., 1., 1.],
        [0., 1., 1.],
    ]
}

fn check_poly(p: &VtkPolyData) {
    p.validate().expect("valid imported polydata");
    assert_eq!(p.points, coords());
    assert_eq!(p.vertices.offsets(), &[0, 1, 3]);
    assert_eq!(p.vertices.values(), &[0, 2, 4]);
    assert_eq!(p.lines.offsets(), &[0, 3]);
    assert_eq!(p.lines.values(), &[3, 1, 0]);
    assert_eq!(p.polygons.offsets(), &[0, 3, 7]);
    assert_eq!(p.polygons.values(), &[0, 1, 2, 0, 2, 3, 4]);
    assert_eq!(p.triangle_strips.offsets(), &[0, 4]);
    assert_eq!(p.triangle_strips.values(), &[4, 5, 7, 6]);
    scalars(&p.point_data["point_id"], 8, 100.);
    scalars(&p.cell_data["cell_id"], 6, 200.);
    vectors(&p.cell_data["cell_vector"], 6);
}

fn check_grid(g: &VtkUnstructuredGrid) {
    g.validate().expect("valid imported grid");
    assert_eq!(g.points, coords());
    assert_eq!(g.cells.offsets(), &[0, 1, 3, 6, 10, 18]);
    assert_eq!(
        g.cells.values(),
        &[0, 3, 1, 0, 1, 2, 0, 1, 2, 4, 0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(
        g.cell_types
            .iter()
            .map(|t| u8::from(*t))
            .collect::<Vec<_>>(),
        [1, 3, 5, 10, 12]
    );
    scalars(&g.point_data["point_id"], 8, 100.);
    scalars(&g.cell_data["cell_id"], 5, 200.);
    vectors(&g.cell_data["cell_vector"], 5);
}

#[test]
#[ignore = "requires independently generated VTK files; explicitly run with --ignored"]
fn independent_vtk_roundtrip() {
    let root =
        PathBuf::from(std::env::var_os("RITK_PACKED_FIXTURES").expect("set fixture directory"));
    let out = PathBuf::from(std::env::var_os("RITK_PACKED_OUTPUT").expect("set output directory"));
    std::fs::create_dir_all(&out).expect("create output directory");

    for mode in MODES {
        check_poly(&read_vtp_polydata(root.join(format!("poly_{mode}.vtp"))).expect("VTK VTP"));
        check_grid(
            &read_vtu_unstructured_grid(root.join(format!("grid_{mode}.vtu"))).expect("VTK VTU"),
        );
    }
    for version in [42, 51] {
        for mode in ["ascii", "binary"] {
            check_poly(
                &read_vtk_polydata(root.join(format!("poly_{version}_{mode}.vtk")))
                    .expect("VTK legacy polydata"),
            );
            check_grid(
                &read_vtk_unstructured_grid(root.join(format!("grid_{version}_{mode}.vtk")))
                    .expect("VTK legacy grid"),
            );
        }
    }
    let p = read_vtp_polydata(root.join("poly_ascii.vtp")).expect("independent polydata");
    let g = read_vtu_unstructured_grid(root.join("grid_ascii.vtu")).expect("independent grid");
    write_vtp_polydata(out.join("poly_ritk.vtp"), &p).expect("write VTP");
    write_vtk_polydata(out.join("poly_ritk.vtk"), &p).expect("write legacy polydata");
    write_vtu_unstructured_grid(out.join("grid_ritk.vtu"), &g).expect("write VTU");
    write_vtk_unstructured_grid(out.join("grid_ritk.vtk"), &g).expect("write legacy grid");
}

#[test]
fn empty_rows_and_bad_point_indices_are_distinct_from_layout_errors() {
    let mut p = VtkPolyData {
        polygons: PackedRows::try_from_parts(vec![0, 0], vec![]).expect("empty row"),
        ..Default::default()
    };
    assert_eq!(p.num_cells(), 1);
    assert!(p.validate().is_ok());
    p.polygons =
        PackedRows::try_from_parts(vec![0, 1], vec![99]).expect("valid layout, invalid mesh");
    assert!(p.validate().is_err());
    assert!(PackedRows::<u32>::try_from_parts(vec![0, 1, 0], vec![]).is_err());
}

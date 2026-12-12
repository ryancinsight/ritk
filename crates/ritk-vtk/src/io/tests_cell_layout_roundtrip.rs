//! Round trips of the packed cell layout through every mesh reader and writer.
//!
//! Each format gets the richest cells it can carry: legacy VTK, VTP and VTU
//! take mixed sizes and an empty cell; OBJ and PLY take mixed polygon sizes;
//! STL takes triangles only.

use crate::domain::vtk_data_object::{VtkCellType, VtkPolyData, VtkUnstructuredGrid};
use crate::io::{
    read_obj_mesh, read_ply_mesh, read_stl_mesh, read_vtk_polydata, read_vtk_unstructured_grid,
    read_vtp_polydata, read_vtu_unstructured_grid, write_obj_mesh, write_ply_ascii,
    write_ply_binary_le, write_stl_ascii, write_stl_binary, write_vtk_polydata,
    write_vtk_unstructured_grid, write_vtp_polydata, write_vtu_unstructured_grid,
};
use gaia::domain::topology::PackedRows;
use std::path::PathBuf;
use tempfile::TempDir;

fn tmp(dir: &TempDir, name: &str) -> PathBuf {
    dir.path().join(name)
}

fn points(n: u8) -> Vec<[f32; 3]> {
    (0..n)
        .map(|i| {
            let i = u16::from(i);
            [f32::from(i), f32::from(i * i), 1.0]
        })
        .collect()
}

/// Mixed polygon sizes: a triangle, a quad and a pentagon sharing points.
fn mixed_polygons() -> PackedRows<u32> {
    PackedRows::from_rows(vec![
        vec![0u32, 1, 2],
        vec![1, 3, 4, 2],
        vec![4, 5, 6, 7, 3],
    ])
}

/// Every cell kind populated, with an empty vertex cell in the middle.
fn every_cell_kind() -> VtkPolyData {
    VtkPolyData {
        points: points(8),
        vertices: PackedRows::from_rows(vec![vec![0u32], vec![], vec![7]]),
        lines: PackedRows::from_rows(vec![vec![0u32, 1], vec![2, 3, 4]]),
        polygons: mixed_polygons(),
        triangle_strips: PackedRows::from_rows(vec![vec![0u32, 1, 2, 3, 4]]),
        ..Default::default()
    }
}

fn assert_same_cells(read: &VtkPolyData, want: &VtkPolyData) {
    assert_eq!(read.vertices, want.vertices, "vertices");
    assert_eq!(read.lines, want.lines, "lines");
    assert_eq!(read.polygons, want.polygons, "polygons");
    assert_eq!(
        read.triangle_strips, want.triangle_strips,
        "triangle strips"
    );
    assert_eq!(read.validate(), Ok(()));
}

#[test]
fn legacy_vtk_polydata_round_trips_every_cell_kind() {
    let dir = TempDir::new().expect("tempdir");
    let path = tmp(&dir, "cells.vtk");
    let want = every_cell_kind();
    write_vtk_polydata(&path, &want).expect("write");
    assert_same_cells(&read_vtk_polydata(&path).expect("read"), &want);
}

#[test]
fn vtp_round_trips_every_cell_kind() {
    let dir = TempDir::new().expect("tempdir");
    let path = tmp(&dir, "cells.vtp");
    let want = every_cell_kind();
    write_vtp_polydata(&path, &want).expect("write");
    assert_same_cells(&read_vtp_polydata(&path).expect("read"), &want);
}

#[test]
fn empty_mesh_round_trips_through_legacy_and_vtp() {
    let dir = TempDir::new().expect("tempdir");
    let empty = VtkPolyData::default();
    let legacy = tmp(&dir, "empty.vtk");
    write_vtk_polydata(&legacy, &empty).expect("write legacy");
    assert_same_cells(&read_vtk_polydata(&legacy).expect("read legacy"), &empty);
    let vtp = tmp(&dir, "empty.vtp");
    write_vtp_polydata(&vtp, &empty).expect("write vtp");
    assert_same_cells(&read_vtp_polydata(&vtp).expect("read vtp"), &empty);
}

#[test]
fn legacy_v51_offsets_and_connectivity_read_into_the_same_layout() {
    let dir = TempDir::new().expect("tempdir");
    let path = tmp(&dir, "v51.vtk");
    std::fs::write(
        &path,
        "# vtk DataFile Version 5.1\nv51\nASCII\nDATASET POLYDATA\n\
         POINTS 8 float\n0 0 0 1 0 0 1 1 0 0 1 0 2 0 0 2 1 0 3 0 0 3 1 0\n\
         POLYGONS 4 12\nOFFSETS vtktypeint64\n0 3 7 12\n\
         CONNECTIVITY vtktypeint64\n0 1 2 1 3 4 2 4 5 6 7 3\n",
    )
    .expect("write fixture");
    let poly = read_vtk_polydata(&path).expect("read");
    assert_eq!(poly.polygons, mixed_polygons());
    assert_eq!(poly.polygons.offsets(), &[0, 3, 7, 12]);
}

fn mixed_grid() -> VtkUnstructuredGrid {
    VtkUnstructuredGrid {
        points: points(8),
        cells: PackedRows::from_rows(vec![
            vec![0u32, 1, 2, 3],
            vec![4, 5, 6],
            vec![],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
        ]),
        cell_types: vec![
            VtkCellType::Tetra,
            VtkCellType::Triangle,
            VtkCellType::PolyVertex,
            VtkCellType::Hexahedron,
        ],
        ..Default::default()
    }
}

#[test]
fn legacy_unstructured_grid_round_trips_mixed_cells() {
    let dir = TempDir::new().expect("tempdir");
    let path = tmp(&dir, "grid.vtk");
    let want = mixed_grid();
    write_vtk_unstructured_grid(&path, &want).expect("write");
    let read = read_vtk_unstructured_grid(&path).expect("read");
    assert_eq!(read.cells, want.cells);
    assert_eq!(read.cell_types, want.cell_types);
    assert_eq!(read.validate(), Ok(()));
}

#[test]
fn vtu_round_trips_mixed_cells() {
    let dir = TempDir::new().expect("tempdir");
    let path = tmp(&dir, "grid.vtu");
    let want = mixed_grid();
    write_vtu_unstructured_grid(&path, &want).expect("write");
    let read = read_vtu_unstructured_grid(&path).expect("read");
    assert_eq!(read.cells, want.cells);
    assert_eq!(read.cell_types, want.cell_types);
    assert_eq!(read.validate(), Ok(()));
}

fn mixed_polygon_mesh() -> VtkPolyData {
    VtkPolyData {
        points: points(8),
        polygons: mixed_polygons(),
        ..Default::default()
    }
}

#[test]
fn obj_round_trips_mixed_polygon_sizes() {
    let dir = TempDir::new().expect("tempdir");
    let path = tmp(&dir, "mixed.obj");
    let want = mixed_polygon_mesh();
    write_obj_mesh(&path, &want).expect("write");
    assert_eq!(read_obj_mesh(&path).expect("read").polygons, want.polygons);
}

#[test]
fn ply_round_trips_mixed_polygon_sizes_ascii_and_binary() {
    let dir = TempDir::new().expect("tempdir");
    let want = mixed_polygon_mesh();
    let ascii = tmp(&dir, "mixed_ascii.ply");
    write_ply_ascii(&ascii, &want).expect("write ascii");
    assert_eq!(
        read_ply_mesh(&ascii).expect("read ascii").polygons,
        want.polygons
    );
    let binary = tmp(&dir, "mixed_binary.ply");
    write_ply_binary_le(&binary, &want).expect("write binary");
    assert_eq!(
        read_ply_mesh(&binary).expect("read binary").polygons,
        want.polygons
    );
}

#[test]
fn stl_round_trips_triangles_as_uniform_cells() {
    let dir = TempDir::new().expect("tempdir");
    let want = VtkPolyData {
        points: points(4),
        polygons: PackedRows::from_rows(vec![[0u32, 1, 2], [0, 2, 3]]),
        ..Default::default()
    };
    for (name, binary) in [("tri_ascii.stl", false), ("tri_binary.stl", true)] {
        let path = tmp(&dir, name);
        if binary {
            write_stl_binary(&path, &want).expect("write binary");
        } else {
            write_stl_ascii(&path, &want).expect("write ascii");
        }
        let read = read_stl_mesh(&path).expect("read");
        // STL stores unshared corners, so every triangle gets fresh points.
        assert_eq!(
            read.polygons,
            PackedRows::from_rows(vec![[0u32, 1, 2], [3, 4, 5]])
        );
        let corners: Vec<[f32; 3]> = want
            .polygons
            .iter()
            .flatten()
            .map(|&i| want.points[usize::try_from(i).expect("fixture point index fits usize")])
            .collect();
        assert_eq!(read.points, corners);
    }
}

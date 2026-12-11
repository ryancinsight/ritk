//! Independent mesh-format qualification, using synthetic VTK-produced files.

use ritk_vtk::{
    read_obj_mesh, read_ply_mesh, read_stl_mesh, write_gltf, write_obj_mesh, write_ply_ascii,
    write_ply_binary_le, write_stl_ascii, write_stl_binary, AttributeArray, VtkPolyData,
};
use std::path::PathBuf;

const POINTS: [[f32; 3]; 5] = [
    [0., 0., 0.],
    [1., 0., 0.],
    [1., 1., 0.],
    [0., 1., 0.],
    [-1., 0., 0.],
];
const NORMALS: [[f32; 3]; 5] = [
    [0., 0., 1.],
    [0., 1., 0.],
    [1., 0., 0.],
    [0., -1., 0.],
    [-1., 0., 0.],
];

fn mixed(mesh: &VtkPolyData) {
    mesh.validate().expect("valid mixed mesh");
    assert_eq!(mesh.points, POINTS);
    assert_eq!(mesh.polygons.len(), 2);
    assert_eq!(&mesh.polygons[0][..], &[4, 0, 3]);
    assert_eq!(&mesh.polygons[1][..], &[0, 1, 2, 3]);
    assert_eq!(
        mesh.point_data["Normals"],
        AttributeArray::Normals {
            values: NORMALS.to_vec()
        }
    );
}

fn soup(mesh: &VtkPolyData) {
    mesh.validate().expect("valid STL soup");
    assert_eq!(
        mesh.points,
        [
            POINTS[0], POINTS[1], POINTS[2], POINTS[0], POINTS[2], POINTS[3]
        ]
    );
    assert_eq!(mesh.polygons.len(), 2);
    assert_eq!(&mesh.polygons[0][..], &[0, 1, 2]);
    assert_eq!(&mesh.polygons[1][..], &[3, 4, 5]);
    assert_eq!(
        mesh.cell_data["Normals"],
        AttributeArray::Normals {
            values: vec![[0., 0., 1.]; 2]
        }
    );
}

#[test]
#[ignore = "requires independently generated mesh files; run with --ignored"]
fn independent_mesh_formats() {
    let root =
        PathBuf::from(std::env::var_os("RITK_MESH_FIXTURES").expect("set fixture directory"));
    let out =
        PathBuf::from(std::env::var_os("RITK_MESH_OUTPUT").expect("set output directory"));
    std::fs::create_dir_all(&out).expect("output directory");
    let obj = read_obj_mesh(root.join("mixed.obj")).expect("VTK OBJ");
    mixed(&obj);
    for mode in ["ascii", "binary"] {
        let ply = read_ply_mesh(root.join(format!("mixed_{mode}.ply"))).expect("VTK PLY");
        mixed(&ply);
        let stl = read_stl_mesh(root.join(format!("square_{mode}.stl"))).expect("VTK STL");
        soup(&stl);
    }
    let stl = read_stl_mesh(root.join("square_binary.stl")).expect("VTK binary STL");
    write_obj_mesh(out.join("ritk.obj"), &obj).expect("RITK OBJ");
    write_ply_ascii(out.join("ritk_ascii.ply"), &obj).expect("RITK ASCII PLY");
    write_ply_binary_le(out.join("ritk_binary.ply"), &obj).expect("RITK binary PLY");
    write_stl_ascii(out.join("ritk_ascii.stl"), &stl).expect("RITK ASCII STL");
    write_stl_binary(out.join("ritk_binary.stl"), &stl).expect("RITK binary STL");
    write_gltf(out.join("ritk.gltf"), &obj).expect("RITK glTF");
}

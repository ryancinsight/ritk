//! Component count belongs to each voxel of a structured points array.
use super::read_vtk_flat;
use tempfile::tempdir;

fn two_by_two_scalars(scalars_line: &str, payload: &str) -> String {
    format!(
        "# vtk DataFile Version 3.0\nrgb\nASCII\nDATASET STRUCTURED_POINTS\n\
         DIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 4\n\
         {scalars_line}\nLOOKUP_TABLE default\n{payload}\n"
    )
}

/// A multi-component `SCALARS` array stores `numComp` values per voxel.
/// Reading only `POINT_DATA` values of it would interleave components into
/// the spatial grid (#1204), so the single-channel reader must refuse it.
#[test]
fn multi_component_structured_points_scalars_are_rejected() {
    let directory = tempdir().expect("temporary directory");
    let path = directory.path().join("rgb.vtk");
    std::fs::write(
        &path,
        two_by_two_scalars(
            "SCALARS rgb unsigned_char 3",
            "10 20 30 11 21 31 12 22 32 13 23 33",
        ),
    )
    .expect("write rgb VTK");

    let error = read_vtk_flat(&path).expect_err("3-component scalars must be rejected");
    assert!(
        format!("{error:#}").contains("3 components"),
        "unexpected error: {error:#}"
    );
}

/// An explicit `numComp` of 1 is the default and still decodes.
#[test]
fn explicit_single_component_structured_points_scalars_decode() {
    let directory = tempdir().expect("temporary directory");
    let path = directory.path().join("one.vtk");
    std::fs::write(&path, two_by_two_scalars("SCALARS s float 1", "1 2 3 4")).expect("write VTK");

    let (data, dims, _, _) = read_vtk_flat(&path).expect("read single-component VTK");
    assert_eq!(dims, [2, 2, 1]);
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0]);
}

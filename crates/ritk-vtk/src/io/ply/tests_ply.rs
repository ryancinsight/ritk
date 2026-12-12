use super::{read_ply_mesh, write_ply_ascii, write_ply_binary_le};
use crate::domain::vtk_data_object::{AttributeArray, VtkPolyData};
use crate::io::ply::reader::parse_ply;
use crate::io::ply::writer::{write_ply_ascii_to_writer, write_ply_binary_le_to_writer};
use tempfile::NamedTempFile;

// ── Test fixtures ─────────────────────────────────────────────────────────────

/// Regular tetrahedron with shared vertex topology.
///
/// V0=(0,0,0) V1=(1,0,0) V2=(0.5,1,0) V3=(0.5,0.5,1)
/// 4 triangular faces.
fn tetrahedron() -> VtkPolyData {
    VtkPolyData {
        points: vec![
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, 0.5, 1.0],
        ],
        polygons: gaia::domain::topology::PackedRows::from_rows(vec![
            vec![0u32, 1, 2],
            vec![0, 1, 3],
            vec![0, 2, 3],
            vec![1, 2, 3],
        ]),
        ..Default::default()
    }
}

/// Tetrahedron augmented with per-vertex normals (unit axis directions).
fn tetrahedron_with_normals() -> VtkPolyData {
    let mut mesh = tetrahedron();
    mesh.point_data.insert(
        "Normals".to_string(),
        AttributeArray::Normals {
            values: vec![
                [1.0f32, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.577_350_3, 0.577_350_3, 0.577_350_3], // unit (1,1,1)/√3
            ],
        },
    );
    mesh
}

// ── Round-trip: ASCII ─────────────────────────────────────────────────────────

#[test]
fn test_ply_ascii_roundtrip_coordinates() {
    let mesh = tetrahedron();
    let file = NamedTempFile::new().expect("infallible: validated precondition");
    write_ply_ascii(file.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_ply_mesh(file.path()).expect("infallible: validated precondition");

    assert_eq!(
        loaded.points.len(),
        4,
        "point count must survive round-trip"
    );
    assert_eq!(
        loaded.polygons.len(),
        4,
        "polygon count must survive round-trip"
    );

    let eps = 1e-5_f32;
    // V0 = (0,0,0)
    assert!((loaded.points[0][0]).abs() < eps);
    assert!((loaded.points[0][1]).abs() < eps);
    assert!((loaded.points[0][2]).abs() < eps);
    // V1 = (1,0,0)
    assert!((loaded.points[1][0] - 1.0).abs() < eps);
    // V2 = (0.5,1,0)
    assert!((loaded.points[2][0] - 0.5).abs() < eps);
    assert!((loaded.points[2][1] - 1.0).abs() < eps);
    // V3 = (0.5,0.5,1)
    assert!((loaded.points[3][2] - 1.0).abs() < eps);
}

#[test]
fn test_ply_ascii_roundtrip_polygon_indices() {
    let mesh = tetrahedron();
    let file = NamedTempFile::new().expect("infallible: validated precondition");
    write_ply_ascii(file.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_ply_mesh(file.path()).expect("infallible: validated precondition");

    let expected: Vec<Vec<u32>> = vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 2, 3], vec![1, 2, 3]];
    for (i, (e, g)) in expected.iter().zip(loaded.polygons.iter()).enumerate() {
        assert_eq!(e, g, "polygon {i} must survive round-trip");
    }
}

// ── Round-trip: binary little-endian ─────────────────────────────────────────

#[test]
fn test_ply_binary_le_roundtrip_coordinates() {
    let mesh = tetrahedron();
    let file = NamedTempFile::new().expect("infallible: validated precondition");
    write_ply_binary_le(file.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_ply_mesh(file.path()).expect("infallible: validated precondition");

    assert_eq!(loaded.points.len(), 4);
    assert_eq!(loaded.polygons.len(), 4);

    // Exact bit-for-bit: binary carries no formatting rounding.
    let eps = 1e-7_f32;
    assert!((loaded.points[0][0]).abs() < eps);
    assert!((loaded.points[1][0] - 1.0).abs() < eps);
    assert!((loaded.points[2][0] - 0.5).abs() < eps);
    assert!((loaded.points[2][1] - 1.0).abs() < eps);
    assert!((loaded.points[3][2] - 1.0).abs() < eps);
}

#[test]
fn test_ply_binary_le_roundtrip_polygon_indices() {
    let mesh = tetrahedron();
    let file = NamedTempFile::new().expect("infallible: validated precondition");
    write_ply_binary_le(file.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_ply_mesh(file.path()).expect("infallible: validated precondition");

    let expected: Vec<Vec<u32>> = vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 2, 3], vec![1, 2, 3]];
    for (i, (e, g)) in expected.iter().zip(loaded.polygons.iter()).enumerate() {
        assert_eq!(e, g, "polygon {i} index mismatch in binary LE round-trip");
    }
}

// ── Normals round-trip ────────────────────────────────────────────────────────

#[test]
fn test_ply_ascii_normals_roundtrip() {
    let mesh = tetrahedron_with_normals();
    let file = NamedTempFile::new().expect("infallible: validated precondition");
    write_ply_ascii(file.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_ply_mesh(file.path()).expect("infallible: validated precondition");

    let got = match loaded
        .point_data
        .get("Normals")
        .expect("Normals must be present")
    {
        AttributeArray::Normals { values } => values.clone(),
        other => panic!("expected Normals, got {other:?}"),
    };
    assert_eq!(got.len(), 4);
    let eps = 1e-5_f32;
    assert!((got[0][0] - 1.0).abs() < eps, "V0 normal x must be 1.0");
    assert!((got[1][1] - 1.0).abs() < eps, "V1 normal y must be 1.0");
    assert!((got[2][2] - 1.0).abs() < eps, "V2 normal z must be 1.0");
}

#[test]
fn test_ply_binary_le_normals_roundtrip() {
    let mesh = tetrahedron_with_normals();
    let file = NamedTempFile::new().expect("infallible: validated precondition");
    write_ply_binary_le(file.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_ply_mesh(file.path()).expect("infallible: validated precondition");

    let got = match loaded.point_data.get("Normals").expect("valid index") {
        AttributeArray::Normals { values } => values.clone(),
        _ => panic!("expected Normals"),
    };
    assert_eq!(got.len(), 4);
    let eps = 1e-7_f32;
    assert!((got[0][0] - 1.0).abs() < eps, "V0 normal x");
    assert!((got[1][1] - 1.0).abs() < eps, "V1 normal y");
    assert!((got[2][2] - 1.0).abs() < eps, "V2 normal z");
}

// ── Empty mesh ────────────────────────────────────────────────────────────────

#[test]
fn test_ply_ascii_empty_roundtrip() {
    let mesh = VtkPolyData::default();
    let file = NamedTempFile::new().expect("infallible: validated precondition");
    write_ply_ascii(file.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_ply_mesh(file.path()).expect("infallible: validated precondition");
    assert_eq!(loaded.points.len(), 0);
    assert_eq!(loaded.polygons.len(), 0);
}

#[test]
fn test_ply_binary_le_empty_roundtrip() {
    let mesh = VtkPolyData::default();
    let file = NamedTempFile::new().expect("infallible: validated precondition");
    write_ply_binary_le(file.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_ply_mesh(file.path()).expect("infallible: validated precondition");
    assert_eq!(loaded.points.len(), 0);
    assert_eq!(loaded.polygons.len(), 0);
}

// ── Negative / boundary ───────────────────────────────────────────────────────

#[test]
fn test_ply_big_endian_rejected() {
    let ply_be = b"ply\nformat binary_big_endian 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n";
    let result = parse_ply(ply_be);
    let msg = result
        .expect_err("big-endian PLY must return Err")
        .to_string();
    assert!(
        msg.contains("big-endian"),
        "error must mention 'big-endian', got: {msg}"
    );
}

#[test]
fn test_ply_missing_end_header() {
    let bad = b"ply\nformat ascii 1.0\nelement vertex 0\n";
    assert!(
        parse_ply(bad).is_err(),
        "missing end_header must return Err"
    );
}

#[test]
fn test_ply_header_format_in_memory() {
    let mesh = tetrahedron();
    let mut buf = Vec::new();
    write_ply_ascii_to_writer(&mut buf, &mesh).expect("infallible: validated precondition");
    let text = String::from_utf8(buf).expect("infallible: validated precondition");

    assert!(text.starts_with("ply\n"), "must start with ply");
    assert!(
        text.contains("format ascii 1.0"),
        "must contain format line"
    );
    assert!(text.contains("element vertex 4"), "must declare 4 vertices");
    assert!(text.contains("element face 4"), "must declare 4 faces");
    assert!(text.contains("end_header"), "must contain end_header");
}

#[test]
fn test_ply_binary_le_header_format_in_memory() {
    let mesh = tetrahedron();
    let mut buf = Vec::new();
    write_ply_binary_le_to_writer(&mut buf, &mesh).expect("infallible: validated precondition");
    // The header is ASCII; scan for the marker bytes.
    let header_end_pos = buf
        .windows(10)
        .position(|w| w == b"end_header")
        .expect("infallible: validated precondition");
    let header =
        std::str::from_utf8(&buf[..header_end_pos]).expect("infallible: validated precondition");
    assert!(header.contains("format binary_little_endian 1.0"));
    assert!(header.contains("element vertex 4"));
    assert!(header.contains("element face 4"));
}

#[test]
fn parse_ply_rejects_hostile_vertex_count_without_oom() {
    // Header claims four billion vertices but supplies one line of data. The
    // bounded reservation must keep allocation small and the read must fail with
    // a truncation error rather than reserving ~48 GiB and aborting on OOM.
    let ply = b"ply\nformat ascii 1.0\nelement vertex 4000000000\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n0.0 0.0 0.0\n";
    let err = parse_ply(ply).expect_err("hostile vertex count must error");
    assert!(
        err.to_string().contains("truncated vertex data"),
        "unexpected error: {err}"
    );
}

// ── #1227: extra properties and elements are skipped by declared size ───────

fn header(body: &str) -> Vec<u8> {
    format!("ply\nformat binary_little_endian 1.0\n{body}end_header\n").into_bytes()
}

fn quad_vertices() -> Vec<u8> {
    [[0.0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]]
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

/// Per-face colours after `vertex_indices` (MeshLab / Open3D layout).
#[test]
fn binary_ply_with_face_colours_reads_every_face() {
    let mut ply = header(
        "element vertex 4\nproperty float x\nproperty float y\nproperty float z\n\
         element face 2\nproperty list uchar int vertex_indices\n\
         property uchar red\nproperty uchar green\nproperty uchar blue\n",
    );
    ply.extend(quad_vertices());
    for (face, rgb) in [([0i32, 1, 2], [255u8, 0, 0]), ([1, 3, 2], [0, 255, 0])] {
        ply.push(3);
        ply.extend(face.iter().flat_map(|i| i.to_le_bytes()));
        ply.extend_from_slice(&rgb);
    }
    let poly = parse_ply(&ply).expect("coloured PLY must decode");
    assert_eq!(
        poly.polygons
            .iter()
            .map(<[u32]>::to_vec)
            .collect::<Vec<_>>(),
        vec![vec![0u32, 1, 2], vec![1, 3, 2]]
    );
}

/// A vertex list property, an `edge` element and a face texcoord list.
#[test]
fn binary_ply_skips_vertex_lists_other_elements_and_texcoords() {
    let mut ply = header(
        "element vertex 4\nproperty float x\nproperty list uchar float extra\n\
         property float y\nproperty float z\n\
         element edge 1\nproperty int vertex1\nproperty int vertex2\n\
         element face 1\nproperty list uchar uint vertex_indices\n\
         property list uchar float texcoord\n",
    );
    for p in [[0.0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]] {
        ply.extend(p[0].to_le_bytes());
        ply.push(2);
        ply.extend([9.0f32, 9.0].iter().flat_map(|v| v.to_le_bytes()));
        ply.extend(p[1].to_le_bytes());
        ply.extend(p[2].to_le_bytes());
    }
    ply.extend([0i32, 3].iter().flat_map(|v| v.to_le_bytes()));
    ply.push(3);
    ply.extend([1u32, 3, 2].iter().flat_map(|v| v.to_le_bytes()));
    ply.push(6);
    ply.extend([0.5f32; 6].iter().flat_map(|v| v.to_le_bytes()));

    let poly = parse_ply(&ply).expect("PLY with extra data must decode");
    assert_eq!(poly.points[3], [1.0, 1.0, 0.0]);
    assert_eq!(
        poly.polygons
            .iter()
            .map(<[u32]>::to_vec)
            .collect::<Vec<_>>(),
        vec![vec![1u32, 3, 2]]
    );
}

/// ASCII: a face element declared before the vertex element.
#[test]
fn ascii_ply_face_element_before_vertex_element() {
    let ply = b"ply\nformat ascii 1.0\nelement face 1\nproperty list uchar int vertex_indices\n\
property uchar red\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
end_header\n3 0 1 2 200\n0 0 0\n1 0 0\n0 1 0\n";
    let poly = parse_ply(ply).expect("face-first PLY must decode");
    assert_eq!(poly.points.len(), 3);
    assert_eq!(
        poly.polygons
            .iter()
            .map(<[u32]>::to_vec)
            .collect::<Vec<_>>(),
        vec![vec![0u32, 1, 2]]
    );
}

/// A dangling face index is an error instead of a later panic.
#[test]
fn ply_out_of_range_face_index_is_rejected() {
    let ply = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n\
property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n\
0 0 0\n1 0 0\n0 1 0\n3 0 1 7\n";
    let err = parse_ply(ply).expect_err("index 7 of 3 vertices");
    assert!(err.to_string().contains("out of range"), "{err}");
}

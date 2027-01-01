use super::*;
use gaia::MeshBuilder;
use tempfile::NamedTempFile;

/// A single equilateral-ish triangle for smoke tests.
fn single_triangle() -> IndexedMesh {
    let mut b = MeshBuilder::new();
    b.add_triangle_soup_arrays(&[([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0])]);
    b.build()
}

// ── STL round-trip ───────────────────────────────────────────────────────

#[test]
fn stl_binary_roundtrip_vertex_and_face_counts() {
    let mesh = single_triangle();
    let f = NamedTempFile::new().expect("infallible: validated precondition");
    write_indexed_stl_binary(f.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_stl_indexed(f.path()).expect("infallible: validated precondition");
    assert_eq!(loaded.face_count(), 1, "one triangle round-tripped");
    // Vertex count: exactly 3 unique welded vertices.
    assert_eq!(
        loaded.vertex_count(),
        3,
        "three distinct vertices after welding"
    );
}

#[test]
fn stl_ascii_roundtrip_vertex_and_face_counts() {
    let mesh = single_triangle();
    let f = NamedTempFile::new().expect("infallible: validated precondition");
    write_indexed_stl_ascii(f.path(), "test", &mesh).expect("infallible: validated precondition");
    let loaded = read_stl_indexed(f.path()).expect("infallible: validated precondition");
    assert_eq!(loaded.face_count(), 1);
    assert_eq!(loaded.vertex_count(), 3);
}

#[test]
fn stl_binary_roundtrip_coords() {
    let mesh = single_triangle();
    let f = NamedTempFile::new().expect("infallible: validated precondition");
    write_indexed_stl_binary(f.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_stl_indexed(f.path()).expect("infallible: validated precondition");
    use gaia::domain::core::index::VertexId;
    // Collect all vertex positions.
    let pts: Vec<_> = (0..loaded.vertex_count())
        .map(|i| loaded.vertices.position(VertexId::new(i as u32)))
        .collect();
    let eps = 1e-4_f64; // binary STL stores f32, so tolerance ≥ f32 epsilon
    let has_origin = pts
        .iter()
        .any(|p| p.x.abs() < eps && p.y.abs() < eps && p.z.abs() < eps);
    assert!(
        has_origin,
        "origin vertex must survive round-trip; pts={pts:?}"
    );
}

// ── OBJ round-trip ───────────────────────────────────────────────────────

#[test]
fn obj_roundtrip_vertex_and_face_counts() {
    let mesh = single_triangle();
    let f = NamedTempFile::new().expect("infallible: validated precondition");
    write_indexed_obj(f.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_obj_indexed(f.path()).expect("infallible: validated precondition");
    assert_eq!(loaded.face_count(), 1);
    assert_eq!(loaded.vertex_count(), 3);
}

// ── PLY round-trip ───────────────────────────────────────────────────────

#[test]
fn ply_roundtrip_vertex_and_face_counts() {
    let mesh = single_triangle();
    let f = NamedTempFile::new().expect("infallible: validated precondition");
    write_indexed_ply(f.path(), &mesh).expect("infallible: validated precondition");
    let loaded = read_ply_indexed(f.path()).expect("infallible: validated precondition");
    assert_eq!(loaded.face_count(), 1);
    assert_eq!(loaded.vertex_count(), 3);
}

// ── GLB write ────────────────────────────────────────────────────────────

#[test]
fn glb_write_produces_valid_glb_header() {
    let mesh = single_triangle();
    let f = NamedTempFile::new().expect("infallible: validated precondition");
    write_indexed_glb(f.path(), &mesh).expect("infallible: validated precondition");
    let bytes = std::fs::read(f.path()).expect("infallible: validated precondition");
    // GLB magic = 0x46546C67 ("glTF" in little-endian).
    assert!(
        bytes.len() >= 4,
        "GLB must be non-empty; got {} bytes",
        bytes.len()
    );
    assert_eq!(&bytes[..4], b"glTF", "GLB magic bytes must be 'glTF'");
}

#[test]
fn reserved_binary_import_matches_gaia_across_weld_boundaries() -> Result<()> {
    use gaia::domain::core::index::VertexId;
    use gaia::infrastructure::io::stl::{self, facet};
    // Straddle a cell boundary within tolerance, then move outside it.
    let facets = [0.000049, 0.000051, 0.00020].map(|x| {
        Ok(facet::Facet {
            normal: [0.0, -7.0, 0.0],
            vertices: [[x, 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            attribute: 31,
        })
    });
    let mut bytes = Vec::new();
    facet::write_binary(&mut bytes, &[0; 80], facets.len(), facets)?;
    let expected = stl::read_stl_bytes(&bytes)?;
    let file = NamedTempFile::new()?;
    std::fs::write(file.path(), &bytes)?;
    let actual = read_stl_indexed(file.path())?;
    assert_eq!(actual.vertex_count(), 4);
    assert_eq!(actual.vertex_count(), expected.vertex_count());
    assert_eq!(actual.face_count(), expected.face_count());
    for (a, b) in actual.faces.iter().zip(expected.faces.iter()) {
        assert_eq!(a.vertices, b.vertices);
        assert_eq!(a.region, b.region);
    }
    for i in 0..4 {
        let id = VertexId::new(i);
        assert_eq!(actual.vertices.position(id), expected.vertices.position(id));
        assert_eq!(actual.vertices.normal(id), expected.vertices.normal(id));
    }
    std::fs::write(file.path(), &bytes[..bytes.len() - 1])?;
    assert!(read_stl_indexed(file.path()).is_err());
    Ok(())
}

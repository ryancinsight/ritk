use super::*;
use crate::io::stl::read_stl_mesh_with_report;

const SOUP: &str = "solid a\nfacet normal -0 -7 1\nouter loop\nvertex 0 0 0\nvertex 0 0 0\nvertex 0 0 0\nendloop\nendfacet\nendsolid a\n";

fn normals(poly: &VtkPolyData) -> &[[f32; 3]] {
    match &poly.cell_data["Normals"] {
        AttributeArray::Normals { values } => values,
        _ => panic!("expected cell normals"),
    }
}

#[test]
fn coincident_and_degenerate_corners_keep_normal_alignment() -> anyhow::Result<()> {
    let input = format!("{SOUP}{}", SOUP.replace("-0 -7 1", "8 9 10").to_uppercase());
    let mesh = parse_stl(input.as_bytes())?;
    for binary in [false, true] {
        let mut out = Vec::new();
        if binary {
            write_stl_binary_to_writer(&mut out, &mesh)?;
        } else {
            write_stl_ascii_to_writer(&mut out, &mesh)?;
        }
        let decoded = parse_stl(&out)?;
        decoded.validate().map_err(anyhow::Error::msg)?;
        assert_eq!(decoded.points, vec![[0.0; 3]; 6]);
        assert_eq!(
            decoded.polygons.iter().collect::<Vec<_>>(),
            [&[0, 1, 2][..], &[3, 4, 5][..]]
        );
        assert_eq!(normals(&decoded), [[-0., -7., 1.], [8., 9., 10.]]);
        assert!(normals(&decoded)[0][0].is_sign_negative());
    }
    Ok(())
}

#[test]
fn binary_payload_and_nonfinite_policy() -> anyhow::Result<()> {
    let mut bytes = vec![0; 134];
    bytes[..5].copy_from_slice(b"solid");
    bytes[80..84].copy_from_slice(&1_u32.to_le_bytes());
    bytes[84..88].copy_from_slice(&0x7fc01234_u32.to_le_bytes());
    bytes[88..92].copy_from_slice(&f32::INFINITY.to_le_bytes());
    bytes[132..].copy_from_slice(&0xfedc_u16.to_le_bytes());
    let file = NamedTempFile::new()?;
    std::fs::write(file.path(), &bytes)?;
    let (mesh, report) = read_stl_mesh_with_report(file.path())?;
    assert_eq!(report.nonzero_attribute_words, 1);
    assert_eq!(normals(&mesh)[0][0].to_bits(), 0x7fc01234);
    let mut encoded = Vec::new();
    write_stl_binary_to_writer(&mut encoded, &mesh)?;
    assert_eq!(&encoded[84..132], &bytes[84..132]);
    assert_eq!(&encoded[132..], &[0, 0]);
    for end in 0..bytes.len() {
        assert!(parse_stl(&bytes[..end]).is_err(), "prefix {end}");
    }
    for count in [0, 2, u32::MAX] {
        let mut bad = bytes.clone();
        bad[80..84].copy_from_slice(&count.to_le_bytes());
        assert!(parse_stl(&bad).is_err());
    }
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        bytes[96..100].copy_from_slice(&x.to_le_bytes());
        assert!(parse_stl(&bytes).is_err());
        assert!(parse_stl(SOUP.replace("vertex 0", &format!("vertex {x}")).as_bytes()).is_err());
    }
    Ok(())
}

#[test]
fn ascii_requires_complete_framing() {
    for input in [
        SOUP.replace("endsolid a", ""),
        format!("{SOUP}solid b\n"),
        SOUP.replace("outer loop", ""),
        SOUP.replace("endloop", ""),
        SOUP.replace("endfacet", ""),
        SOUP.replace("facet normal -0 -7 1", "facet normal 1 2"),
        SOUP.replace("endloop", "vertex 0 1 2\nendloop"),
        SOUP.replacen("vertex 0 0 0\n", "", 1),
        SOUP.replace("vertex 0 0 0", "vertex 0 0 0 1"),
        SOUP.replace("solid a\nfacet", "solid a\nsolid b\nfacet"),
    ] {
        assert!(parse_stl(input.as_bytes()).is_err(), "{input:?}");
    }
}

#[test]
fn finite_numbers_round_trip_at_source_precision() -> anyhow::Result<()> {
    let mut mesh = tet_stl();
    mesh.cell_data.clear();
    mesh.points[0] = [f32::from_bits(1), -0.0, f32::MAX];
    mesh.points[1] = [
        f32::MIN_POSITIVE,
        -f32::MAX,
        f32::from_bits(1.0_f32.to_bits() + 1),
    ];
    for binary in [true, false] {
        let mut bytes = Vec::new();
        if binary {
            write_stl_binary_to_writer(&mut bytes, &mesh)?;
        } else {
            write_stl_ascii_to_writer(&mut bytes, &mesh)?;
        }
        let loaded = parse_stl(&bytes)?;
        assert_eq!(normals(&loaded), [[0.0; 3]; 4]);
        for (p, q) in mesh.points.iter().zip(&loaded.points) {
            assert_eq!(p.map(f32::to_bits), q.map(f32::to_bits));
        }
    }
    // Just above a binary32 midpoint. Parsing via binary64 first rounds to the midpoint.
    let input = SOUP.replace("vertex 0", "vertex 1.0000000596046447753906250000001");
    assert_eq!(
        parse_stl(input.as_bytes())?.points[0][0].to_bits(),
        1.0_f32.to_bits() + 1
    );
    Ok(())
}

#[test]
fn invalid_data_never_truncates_a_destination() -> anyhow::Result<()> {
    use gaia::domain::topology::PackedRows;
    let file = NamedTempFile::new()?;
    std::fs::write(file.path(), b"retained")?;
    for i in 0..6 {
        let mut mesh = tet_stl();
        match i {
            0 => mesh.polygons = PackedRows::from_rows(vec![[0, 1, 99]]),
            1 => mesh.polygons = PackedRows::from_rows(vec![[0, 1, 2, 3]]),
            2 => mesh.points[0][1] = f32::INFINITY,
            3 => mesh.vertices = PackedRows::from_rows(vec![[0]]),
            4 => mesh.lines = PackedRows::from_rows(vec![[0, 1]]),
            _ => mesh.triangle_strips = PackedRows::from_rows(vec![[0, 1, 2]]),
        }
        assert!(write_stl_ascii(file.path(), &mesh).is_err());
        assert!(write_stl_binary(file.path(), &mesh).is_err());
        assert_eq!(std::fs::read(file.path())?, b"retained");
    }
    Ok(())
}

#[test]
fn write_and_final_flush_errors_are_observable() {
    struct Fault(bool);
    impl std::io::Write for Fault {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.0 {
                Ok(bytes.len())
            } else {
                Err(std::io::Error::other("write"))
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::other("flush"))
        }
    }
    let mesh = tet_stl();
    for flush in [true, false] {
        for result in [
            write_stl_ascii_to_writer(&mut Fault(flush), &mesh),
            write_stl_binary_to_writer(&mut Fault(flush), &mesh),
        ] {
            assert_eq!(
                result
                    .expect_err("injected I/O failure")
                    .root_cause()
                    .to_string(),
                if flush { "flush" } else { "write" }
            );
        }
    }
}

#[test]
fn shared_indices_and_short_normal_arrays_preserve_the_legacy_fallback() -> anyhow::Result<()> {
    let mut mesh = tet_stl();
    mesh.polygons = gaia::domain::topology::PackedRows::from_rows(vec![[1, 0, 2], [1, 2, 0]]);
    mesh.points[5][0] = f32::NAN; // Unreferenced coordinates are outside the export.
    mesh.cell_data.insert(
        "Normals".into(),
        AttributeArray::Normals {
            values: vec![[2., -1., 4.]],
        },
    );
    for binary in [true, false] {
        let mut out = Vec::new();
        if binary {
            write_stl_binary_to_writer(&mut out, &mesh)?;
        } else {
            write_stl_ascii_to_writer(&mut out, &mesh)?;
        }
        let read = parse_stl(&out)?;
        assert_eq!(normals(&read), [[2., -1., 4.], [0.; 3]]);
        assert_eq!(read.points.len(), 6);
        assert_eq!(read.points[0], read.points[3]);
    }
    Ok(())
}

#[test]
fn dense_indices_do_not_imply_sequential_triangles() -> anyhow::Result<()> {
    use gaia::domain::topology::PackedRows;
    let mut mesh = tet_stl();
    mesh.polygons = PackedRows::from_rows(vec![[2, 0, 1], [3, 5, 4], [6, 7, 8], [11, 9, 10]]);
    let mut encoded = Vec::new();
    write_stl_binary_to_writer(&mut encoded, &mesh)?;
    let loaded = parse_stl(&encoded)?;
    for (&id, point) in mesh.polygons.values().iter().zip(&loaded.points) {
        assert_eq!(mesh.points[id as usize], *point);
    }
    // Same total length and identity indices, but invalid row boundaries.
    mesh.polygons = PackedRows::try_from_parts(vec![0, 2, 6, 9, 12], (0..12).collect())?;
    encoded.clear();
    assert!(write_stl_binary_to_writer(&mut encoded, &mesh).is_err());
    assert!(encoded.is_empty());
    // More references than points, with the last reference out of bounds.
    mesh.points.truncate(3);
    mesh.polygons = PackedRows::from_rows(vec![[2, 1, 0], [1, 0, 3]]);
    assert!(write_stl_binary_to_writer(&mut encoded, &mesh).is_err());
    assert!(encoded.is_empty());
    Ok(())
}

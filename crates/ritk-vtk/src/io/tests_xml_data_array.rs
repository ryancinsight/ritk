//! Regression tests for the shared VTK XML DataArray decoder (#1202).
//!
//! Each fixture is built the way `vtkXMLWriter` lays out its payload, so the
//! expected values are the ones VTK itself returns for the same bytes.

use crate::domain::vtk_data_object::AttributeArray;
use crate::io::image_xml::reader::read_vti_binary_appended_bytes;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::Write as _;

const N: usize = 8; // WholeExtent 0 7 0 0 0 0 → 8 points

fn vti(root_attrs: &str, data_array: &str, appended: Option<(&str, &[u8])>) -> Vec<u8> {
    let mut doc = format!(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"ImageData\" version=\"1.0\" {root_attrs}>\n\
         <ImageData WholeExtent=\"0 7 0 0 0 0\" Origin=\"0 0 0\" Spacing=\"1 1 1\">\n\
         <Piece Extent=\"0 7 0 0 0 0\">\n<PointData Scalars=\"s\">\n{data_array}\n</PointData>\n\
         </Piece>\n</ImageData>\n"
    )
    .into_bytes();
    if let Some((encoding, payload)) = appended {
        doc.extend_from_slice(format!("<AppendedData encoding=\"{encoding}\">\n_").as_bytes());
        doc.extend_from_slice(payload);
        doc.extend_from_slice(b"\n</AppendedData>\n");
    }
    doc.extend_from_slice(b"</VTKFile>\n");
    doc
}

fn scalars(bytes: &[u8]) -> Vec<f32> {
    let image = read_vti_binary_appended_bytes(bytes).expect("VTK-conformant VTI must decode");
    match image.point_data.get("s").expect("array 's'") {
        AttributeArray::Scalars { values, .. } => values.clone(),
        other => panic!("expected scalars, got {other:?}"),
    }
}

fn ramp() -> Vec<f32> {
    [0., 100., 200., 300., 400., 500., 600., 700.].to_vec()
}

fn f32_le(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_sized_payload(data: &[u8], encode_header: fn(u32) -> [u8; 4]) -> Vec<u8> {
    let length = u32::try_from(data.len()).expect("fixture payload fits its UInt32 header");
    let mut bytes = encode_header(length).to_vec();
    bytes.extend_from_slice(data);
    bytes
}

fn u64_le_word(value: usize) -> [u8; 8] {
    u64::try_from(value)
        .expect("fixture header word fits UInt64")
        .to_le_bytes()
}

fn zlib(bytes: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(bytes).expect("zlib write");
    enc.finish().expect("zlib finish")
}

const APPENDED_TAG: &str =
    "<DataArray type=\"Float32\" Name=\"s\" NumberOfComponents=\"1\" format=\"appended\" offset=\"0\"/>";

#[test]
fn int16_raw_appended_decodes_by_declared_type() {
    let extent = i16::try_from(N).expect("fixture extent fits Int16");
    let vals: Vec<i16> = (0..extent).map(|i| i * 100).collect();
    let data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let block = u32_sized_payload(&data, u32::to_le_bytes);
    let doc = vti(
        "byte_order=\"LittleEndian\" header_type=\"UInt32\"",
        &APPENDED_TAG.replace("Float32", "Int16"),
        Some(("raw", &block)),
    );
    assert_eq!(scalars(&doc), ramp());
}

#[test]
fn uint64_header_type_is_honoured() {
    let data = f32_le(&ramp());
    let mut block = u64_le_word(data.len()).to_vec();
    block.extend_from_slice(&data);
    let doc = vti(
        "byte_order=\"LittleEndian\" header_type=\"UInt64\"",
        APPENDED_TAG,
        Some(("raw", &block)),
    );
    assert_eq!(scalars(&doc), ramp());
}

fn compressed_block_u64(data: &[u8], block_size: usize) -> (Vec<u8>, Vec<u8>) {
    let chunks: Vec<&[u8]> = data.chunks(block_size).collect();
    let compressed: Vec<Vec<u8>> = chunks.iter().map(|c| zlib(c)).collect();
    let last = data.len() % block_size;
    let mut header = Vec::new();
    for word in [chunks.len(), block_size, last] {
        header.extend_from_slice(&u64_le_word(word));
    }
    for c in &compressed {
        header.extend_from_slice(&u64_le_word(c.len()));
    }
    (header, compressed.concat())
}

#[test]
fn zlib_compressed_raw_appended_decodes() {
    // Two blocks: one full 20-byte block and a partial 12-byte last block.
    let (header, blocks) = compressed_block_u64(&f32_le(&ramp()), 20);
    let payload = [header, blocks].concat();
    let doc = vti(
        "byte_order=\"LittleEndian\" header_type=\"UInt64\" compressor=\"vtkZLibDataCompressor\"",
        APPENDED_TAG,
        Some(("raw", &payload)),
    );
    assert_eq!(scalars(&doc), ramp());
}

#[test]
fn vtk_default_base64_zlib_appended_decodes() {
    // VTK's defaults: appended, base64, zlib, UInt64 header. The compression
    // header is base64-encoded separately from the compressed blocks.
    let (header, blocks) = compressed_block_u64(&f32_le(&ramp()), 32);
    let text = format!("{}{}", STANDARD.encode(header), STANDARD.encode(blocks));
    let doc = vti(
        "byte_order=\"LittleEndian\" header_type=\"UInt64\" compressor=\"vtkZLibDataCompressor\"",
        APPENDED_TAG,
        Some(("base64", text.as_bytes())),
    );
    assert_eq!(scalars(&doc), ramp());
}

#[test]
fn inline_binary_float64_decodes() {
    let data: Vec<u8> = ramp()
        .iter()
        .flat_map(|&v| f64::from(v).to_le_bytes())
        .collect();
    let stream = u32_sized_payload(&data, u32::to_le_bytes);
    let da = format!(
        "<DataArray type=\"Float64\" Name=\"s\" format=\"binary\">\n  {}\n</DataArray>",
        STANDARD.encode(stream)
    );
    let doc = vti("byte_order=\"LittleEndian\"", &da, None);
    assert_eq!(scalars(&doc), ramp());
}

#[test]
fn big_endian_payload_decodes() {
    let data: Vec<u8> = ramp().iter().flat_map(|v| v.to_be_bytes()).collect();
    let block = u32_sized_payload(&data, u32::to_be_bytes);
    let doc = vti(
        "byte_order=\"BigEndian\" header_type=\"UInt32\"",
        APPENDED_TAG,
        Some(("raw", &block)),
    );
    assert_eq!(scalars(&doc), ramp());
}

#[test]
fn ascii_array_with_bad_token_is_an_error() {
    let da = "<DataArray type=\"Float32\" Name=\"s\" format=\"ascii\">0 1 2 x 4 5 6 7</DataArray>";
    let err = read_vti_binary_appended_bytes(&vti("", da, None)).expect_err("bad token");
    assert!(format!("{err:#}").contains("'x'"), "{err:#}");
}

#[test]
fn array_length_must_match_extent() {
    let da = "<DataArray type=\"Float32\" Name=\"s\" format=\"ascii\">0 1 2</DataArray>";
    let err = read_vti_binary_appended_bytes(&vti("", da, None)).expect_err("short array");
    assert!(format!("{err:#}").contains("expected 8 values"), "{err:#}");
}

#[test]
fn unsupported_compressor_is_an_error() {
    let doc = vti(
        "compressor=\"vtkLZ4DataCompressor\"",
        APPENDED_TAG,
        Some(("raw", &[0u8; 16])),
    );
    let err = read_vti_binary_appended_bytes(&doc).expect_err("LZ4 unsupported");
    assert!(
        format!("{err:#}").contains("vtkLZ4DataCompressor"),
        "{err:#}"
    );
}

#[test]
fn oblique_direction_is_rejected_and_identity_accepted() {
    let da = "<DataArray type=\"Float32\" Name=\"s\" format=\"ascii\">0 100 200 300 400 500 600 700</DataArray>";
    let plain = String::from_utf8(vti("", da, None)).expect("utf8");

    let oblique = plain.replace(
        "Spacing=\"1 1 1\"",
        "Spacing=\"1 1 1\" Direction=\"0 -1 0 1 0 0 0 0 1\"",
    );
    let err = read_vti_binary_appended_bytes(oblique.as_bytes()).expect_err("oblique");
    assert!(format!("{err:#}").contains("not the identity"), "{err:#}");

    let identity = plain.replace(
        "Spacing=\"1 1 1\"",
        "Spacing=\"1 1 1\" Direction=\"1 0 0 0 1 0 0 0 1\"",
    );
    assert_eq!(scalars(identity.as_bytes()), ramp());
}

// ── VTP / VTU readers share the decoder (#1202 follow-up) ───────────────────

fn vtp_binary_triangle(offsets: &[i64]) -> String {
    let b64 = |bytes: Vec<u8>| STANDARD.encode(u32_sized_payload(&bytes, u32::to_le_bytes));
    let points: Vec<u8> = [0.0f64, 0., 0., 1., 0., 0., 0., 1., 0.]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let conn: Vec<u8> = [0i64, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
    let offs: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
    format!(
        "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\">\n<PolyData>\n\
         <Piece NumberOfPoints=\"3\" NumberOfPolys=\"{}\">\n\
         <PointData><DataArray type=\"UInt8\" Name=\"label\" format=\"ascii\">7 8 9</DataArray></PointData>\n\
         <Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"binary\">{}</DataArray></Points>\n\
         <Polys>\n<DataArray type=\"Int64\" Name=\"connectivity\" format=\"binary\">{}</DataArray>\n\
         <DataArray type=\"Int64\" Name=\"offsets\" format=\"binary\">{}</DataArray>\n</Polys>\n\
         </Piece>\n</PolyData>\n</VTKFile>\n",
        offsets.len(),
        b64(points),
        b64(conn),
        b64(offs),
    )
}

#[test]
fn vtp_binary_int64_cells_decode() {
    let poly = crate::io::polydata_xml::reader::parse_vtp(&vtp_binary_triangle(&[3]))
        .expect("binary VTP must decode");
    assert_eq!(poly.points[1], [1.0, 0.0, 0.0]);
    assert_eq!(
        poly.polygons
            .iter()
            .map(<[u32]>::to_vec)
            .collect::<Vec<_>>(),
        vec![vec![0u32, 1, 2]]
    );
    assert_eq!(
        poly.point_data.get("label"),
        Some(&AttributeArray::Scalars {
            values: vec![7.0, 8.0, 9.0],
            num_components: 1
        })
    );
}

#[test]
fn vtp_non_monotonic_offsets_are_an_error_not_a_panic() {
    let err = crate::io::polydata_xml::reader::parse_vtp(&vtp_binary_triangle(&[2, 1, 3]))
        .expect_err("decreasing offsets");
    assert!(format!("{err:#}").contains("less than previous"), "{err:#}");
}

#[test]
fn vtu_binary_point_data_of_wrong_length_is_an_error() {
    let vtu = "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\">\n\
        <UnstructuredGrid><Piece NumberOfPoints=\"1\" NumberOfCells=\"1\">\n\
        <PointData><DataArray type=\"Float32\" Name=\"p\" format=\"ascii\">1 2</DataArray></PointData>\n\
        <Points><DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">0 0 0</DataArray></Points>\n\
        <Cells><DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">0</DataArray>\n\
        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">1</DataArray>\n\
        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">1</DataArray></Cells>\n\
        </Piece></UnstructuredGrid></VTKFile>\n";
    let err =
        crate::io::unstructured_xml::reader::parse_vtu(vtu).expect_err("2 values for 1 point");
    assert!(format!("{err:#}").contains("expected 1 values"), "{err:#}");
}

const INFORMATION_KEY: &str = r#"<InformationKey name="L2_NORM_RANGE" location="vtkDataArray" length="2">
  <Value index="0">123</Value><Value index="1">456</Value>
</InformationKey>"#;

#[test]
fn inline_ascii_ignores_vtk_information_values() {
    let da = format!(
        r#"<DataArray type="Float32" Name="s" format="ascii">
        0 100 200 300 400 500 600 700
        {INFORMATION_KEY}
        <InformationKey name="EMPTY" location="vtkDataArray"/>
        </DataArray>"#
    );
    assert_eq!(scalars(&vti("", &da, None)), ramp());
}

#[test]
fn inline_binary_ignores_vtk_information_values() {
    let data = f32_le(&ramp());
    let stream = u32_sized_payload(&data, u32::to_le_bytes);
    let da = format!(
        r#"<DataArray type="Float32" Name="s" format="binary">
        {}{INFORMATION_KEY}</DataArray>"#,
        STANDARD.encode(stream)
    );
    assert_eq!(scalars(&vti("", &da, None)), ramp());
}

#[test]
fn malformed_information_key_and_payload_after_metadata_are_errors() {
    for suffix in [
        "<InformationKey><Value>1</Value>",
        "<InformationKey><Value>1</InformationKey>",
        "<Other/>",
        "<InformationKey/> 800",
    ] {
        let da = format!(
            r#"<DataArray type="Float32" Name="s" format="ascii">
            0 100 200 300 400 500 600 700 {suffix}</DataArray>"#
        );
        assert!(read_vti_binary_appended_bytes(&vti("", &da, None)).is_err());
    }
}

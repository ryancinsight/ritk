#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
//! The `file: . <offset>` data location (issue #1183): reading data at the
//! declared offset past MRtrix3's padding, and writing the real offset.

use std::io::Write;

use super::*;

/// Two streamlines laid out the way MRtrix3 writes them (issue #1183):
/// `data_offset = header_len + 65`, aligned to 4, and zero padding between
/// `END` and the data.
fn mrtrix_padded_tck(magic: &str, body: &[f32]) -> Vec<u8> {
    let mut head = format!("{magic}\ndatatype: Float32LE\ntimestamp: 1700000000.0\n").into_bytes();
    let mut data_offset = head.len() + 65;
    data_offset = data_offset.next_multiple_of(4);
    write!(
        head,
        "file: . {data_offset}\ncount: 2\ntotal_count: 2\nEND\n"
    )
    .unwrap();
    assert!(head.len() < data_offset);
    // The issue's fixture: 26 bytes of padding, not a multiple of 12.
    assert_ne!((data_offset - head.len()) % 12, 0);
    head.resize(data_offset, 0);
    for v in body {
        head.extend_from_slice(&v.to_le_bytes());
    }
    head
}

const TWO_STREAMLINES: [f32; 24] = [
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    f32::NAN,
    f32::NAN,
    f32::NAN,
    7.0,
    8.0,
    9.0,
    10.0,
    11.0,
    12.0,
    13.0,
    14.0,
    15.0,
    f32::NAN,
    f32::NAN,
    f32::NAN,
    f32::INFINITY,
    f32::INFINITY,
    f32::INFINITY,
];

#[test]
fn reads_data_at_the_declared_file_offset() {
    let bytes = mrtrix_padded_tck("mrtrix tracks", &TWO_STREAMLINES);
    let tractogram = TckTractogram::read(bytes.as_slice()).expect("valid .tck");
    assert_eq!(tractogram.streamlines.len(), 2);
    let first = tractogram.streamlines[0].points();
    assert_eq!(first.len(), 2);
    assert_eq!((first[0].x, first[0].y, first[0].z), (1.0, 2.0, 3.0));
    let second = tractogram.streamlines[1].points();
    assert_eq!(second.len(), 3);
    assert_eq!((second[2].x, second[2].y, second[2].z), (13.0, 14.0, 15.0));
}

/// Byte offset declared by `file: . <offset>` in `bytes`, and the length of
/// the text header up to and including `END\n`.
fn declared_and_actual_offset(bytes: &[u8]) -> (usize, usize) {
    let end = bytes
        .windows(4)
        .position(|w| w == b"END\n")
        .expect("END line")
        + 4;
    let text = std::str::from_utf8(&bytes[..end]).unwrap();
    let declared = text
        .lines()
        .find_map(|l| l.strip_prefix("file: . "))
        .expect("file line")
        .parse()
        .unwrap();
    (declared, end)
}

#[test]
fn writer_declares_the_real_data_offset() {
    let bytes = mrtrix_padded_tck("mrtrix tracks", &TWO_STREAMLINES);
    let tractogram = TckTractogram::read(bytes.as_slice()).expect("valid .tck");
    let stale = tractogram.header.file_path.clone().expect("file key");
    assert!(stale.starts_with(". "));

    let mut out = Vec::new();
    tractogram.write(&mut out).unwrap();
    let (declared, header_end) = declared_and_actual_offset(&out);
    assert_ne!(
        format!(". {declared}"),
        stale,
        "the input offset must not be echoed"
    );
    assert_eq!(declared % 4, 0);
    assert!(declared >= header_end && declared - header_end < 4);
    assert!(out[header_end..declared].iter().all(|&b| b == 0));
    // The first point sits exactly at the declared offset.
    assert_eq!(&out[declared..declared + 4], &1.0f32.to_le_bytes());

    let reread = TckTractogram::read(out.as_slice()).expect("re-read");
    assert_eq!(reread.streamlines.len(), 2);
}

#[test]
fn rejects_external_or_backwards_data_offsets() {
    for file in ["other.dat", ". 3", ". x", ". 12 34"] {
        let mut buf = Vec::new();
        writeln!(buf, "mrtrix tracks\ndatatype: Float32LE\nfile: {file}\nEND").unwrap();
        let err = TckTractogram::read(buf.as_slice()).unwrap_err();
        assert!(
            matches!(err, TckError::InvalidDataOffset { .. }),
            "{file}: {err:?}"
        );
    }
}

#[test]
fn unterminated_header_is_an_error() {
    let buf = b"mrtrix tracks\ndatatype: Float32LE\n";
    let err = TckTractogram::read(buf.as_slice()).unwrap_err();
    assert!(
        matches!(err, TckError::UnterminatedHeader { .. }),
        "{err:?}"
    );
}

#[test]
fn reads_mrtrix_track_scalar_file_at_its_offset() {
    let body = [0.5f32, 0.25, f32::NAN, 0.75, f32::NAN, f32::INFINITY];
    let bytes = mrtrix_padded_tck("mrtrix track scalars", &body);
    let scalars = read_tck_weights(bytes.as_slice()).expect("valid .tsf");
    assert_eq!(scalars.len(), 2);
    assert_eq!(&*scalars[0], &[0.5, 0.25]);
    assert_eq!(&*scalars[1], &[0.75]);
}

#[test]
fn weights_writer_emits_track_scalar_magic_and_offset() {
    let scalars: Vec<Box<[f32]>> = vec![vec![0.5f32, 0.25].into_boxed_slice()];
    let mut out = Vec::new();
    write_tck_weights(&scalars, TckDatatype::Float32LE, &mut out).unwrap();
    assert!(out.starts_with(b"mrtrix track scalars\n"));
    let (declared, header_end) = declared_and_actual_offset(&out);
    assert!(declared >= header_end && declared % 4 == 0);
    assert_eq!(&out[declared..declared + 4], &0.5f32.to_le_bytes());
}

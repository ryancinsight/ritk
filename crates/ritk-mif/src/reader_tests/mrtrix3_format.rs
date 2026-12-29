//! MRtrix3-conformant headers and payloads (#1193).
//!
//! Each fixture is laid out as the MRtrix3 "MRtrix image formats"
//! documentation specifies: comma-separated lists, one `transform:` line per
//! row with unit direction columns in scanner RAS, `vox` carrying the
//! spacing, `layout` stride ranks with signs, `scaling: offset,scale`, and a
//! `file: . N` offset measured from byte 0.

use super::*;
use ritk_spatial::Vector;

/// Build `header` + `file: . N` + `END`, padded so the payload starts at N.
fn with_payload(header: &str, payload: &[u8]) -> Vec<u8> {
    let mut offset = header.len() + 32;
    offset = offset.next_multiple_of(16);
    let mut text = format!("{header}file: . {offset}\nEND\n").into_bytes();
    assert!(text.len() <= offset, "fixture offset too small");
    text.resize(offset, 0);
    text.extend_from_slice(payload);
    text
}

fn write_fixture(bytes: &[u8]) -> PathBuf {
    let path = temp_mif_path();
    std::fs::write(&path, bytes).expect("write fixture");
    path
}

/// Rotation about the scanner z axis by 30°, as unit columns.
fn rotation() -> [[f64; 3]; 3] {
    let (s, c) = 30f64.to_radians().sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

#[test]
fn an_mrtrix3_oblique_int16_volume_decodes_geometry_layout_and_scaling() {
    let backend = SequentialBackend;
    let (nx, ny, nz) = (4usize, 3usize, 2usize);
    let vox = [2.5, 1.5, 3.0];
    let t = [-12.0, 7.0, 30.0];
    let r = rotation();

    // layout -0,-1,+2: x and y are stored reversed, z outermost.
    let start = (nx - 1) + (ny - 1) * nx;
    let mut stored = vec![0i16; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let m = start - x - y * nx + z * nx * ny;
                stored[m] = (x + 10 * y + 100 * z) as i16;
            }
        }
    }
    let payload: Vec<u8> = stored.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut header = format!(
        "mrtrix image\ndim: {nx},{ny},{nz}\nvox: {},{},{}\nlayout: -0,-1,+2\n\
         datatype: Int16LE\nscaling: 0.5,2\n",
        vox[0], vox[1], vox[2]
    );
    for (row, ti) in r.iter().zip(t) {
        header.push_str(&format!(
            "transform: {},{},{},{}\n",
            row[0], row[1], row[2], ti
        ));
    }
    let path = write_fixture(&with_payload(&header, &payload));
    let image: Image<f32, SequentialBackend, 3> = read_mif(&path, &backend).expect("read");
    let _ = std::fs::remove_file(&path);

    assert_eq!(image.shape(), [nz, ny, nx]);
    let data = image.data_slice().expect("contiguous");
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let expected = 0.5 + 2.0 * (x + 10 * y + 100 * z) as f32;
                assert_eq!(data[(z * ny + y) * nx + x], expected, "voxel ({x},{y},{z})");
            }
        }
    }

    // World oracle: MRtrix scanner RAS = R·(index ⊙ vox) + t; RITK is LPS.
    for (x, y, z) in [(0, 0, 0), (3, 0, 0), (0, 2, 1), (3, 2, 1)] {
        let mm = [x as f64 * vox[0], y as f64 * vox[1], z as f64 * vox[2]];
        let ras: Vec<f64> = (0..3)
            .map(|i| r[i][0] * mm[0] + r[i][1] * mm[1] + r[i][2] * mm[2] + t[i])
            .collect();
        let lps = [-ras[0], -ras[1], ras[2]];
        let got = image.continuous_index_to_physical_point(&ritk_spatial::ContinuousIndex::new([
            z as f64, y as f64, x as f64,
        ]));
        for i in 0..3 {
            assert!(
                (got[i] - lps[i]).abs() < 1e-9,
                "index ({x},{y},{z}) axis {i}: got {got:?}, want {lps:?}"
            );
        }
    }
}

#[test]
fn a_volume_interleaved_4d_layout_is_de_interleaved_by_rank() {
    let backend = SequentialBackend;
    let (nx, ny, nz, nf) = (2usize, 2usize, 1usize, 3usize);
    // layout +1,+2,+3,+0: the volume axis varies fastest.
    let mut stored = Vec::new();
    for _z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                for f in 0..nf {
                    stored.push((1000 * f + 10 * y + x) as f32);
                }
            }
        }
    }
    let payload: Vec<u8> = stored.iter().flat_map(|v| v.to_le_bytes()).collect();
    let header = format!(
        "mrtrix image\ndim: {nx},{ny},{nz},{nf}\nvox: 1,1,1,1\nlayout: +1,+2,+3,+0\n\
         datatype: Float32LE\ntransform: 1,0,0,0\ntransform: 0,1,0,0\ntransform: 0,0,1,0\n"
    );
    let path = write_fixture(&with_payload(&header, &payload));
    let series = read_mif_series::<SequentialBackend, _>(&path, &backend).expect("read series");
    let _ = std::fs::remove_file(&path);

    assert_eq!(series.len(), nf);
    for (f, volume) in series.iter().enumerate() {
        let want: Vec<f32> = (0..ny)
            .flat_map(|y| (0..nx).map(move |x| (1000 * f + 10 * y + x) as f32))
            .collect();
        assert_eq!(volume.data_slice().expect("contiguous"), want, "frame {f}");
    }
}

#[test]
fn an_inline_offset_inside_the_header_is_rejected() {
    let backend = SequentialBackend;
    let bytes =
        b"mrtrix image\ndim: 1,1,1\nvox: 1,1,1\ndatatype: Float32LE\nfile: . 0\nEND\n\0\0\0\0";
    let path = write_fixture(bytes);
    let err =
        read_mif::<SequentialBackend, _>(&path, &backend).expect_err("offset 0 is the header");
    let _ = std::fs::remove_file(&path);
    assert!(err.to_string().contains("inside the"), "got: {err}");
}

#[test]
fn written_headers_follow_the_mrtrix3_format() {
    let backend = SequentialBackend;
    let (s, c) = 30f64.to_radians().sin_cos();
    // An oblique LPS direction (RITK columns are [depth, row, col]).
    let direction = Direction::from_columns([
        Vector::new([0.0, 0.0, 1.0]),
        Vector::new([-s, c, 0.0]),
        Vector::new([c, s, 0.0]),
    ]);
    let image = Image::from_flat_on(
        (0..24).map(|v| v as f32).collect(),
        [4, 3, 2],
        Point::new([10.0, -20.0, 5.0]),
        Spacing::new([3.0, 2.0, 0.5]),
        direction,
        &backend,
    )
    .expect("image");
    let path = temp_mif_path();
    write_mif(&path, &image, &backend).expect("write");
    let bytes = std::fs::read(&path).expect("read back bytes");

    let end = bytes
        .windows(4)
        .position(|w| w == b"END\n")
        .expect("END marker");
    let text = std::str::from_utf8(&bytes[..end]).expect("utf8 header");
    assert!(text.contains("dim: 2,3,4\n"), "{text}");
    assert!(text.contains("vox: 0.5,2,3\n"), "{text}");
    assert_eq!(text.matches("transform: ").count(), 3, "{text}");
    // Translation is the RAS position of voxel 0: LPS (10,-20,5) → RAS (-10,20,5).
    assert!(text.contains(",-10\n") && text.contains(",20\n"), "{text}");
    let offset: usize = text
        .lines()
        .find_map(|l| l.strip_prefix("file: . "))
        .expect("file key")
        .parse()
        .expect("offset");
    assert!(offset >= end + 4, "payload offset must follow the header");
    assert_eq!(
        f32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().expect("4 bytes")),
        1.0,
        "the second stored value sits at the declared offset"
    );

    // And it reads back to the same grid.
    let back: Image<f32, SequentialBackend, 3> = read_mif(&path, &backend).expect("read");
    let _ = std::fs::remove_file(&path);
    for index in [[0.0, 0.0, 0.0], [3.0, 2.0, 1.0]] {
        let a =
            image.continuous_index_to_physical_point(&ritk_spatial::ContinuousIndex::new(index));
        let b = back.continuous_index_to_physical_point(&ritk_spatial::ContinuousIndex::new(index));
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() < 1e-9, "{index:?}: {a:?} vs {b:?}");
        }
    }
}

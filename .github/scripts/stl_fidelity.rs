//! Seeded finite bit patterns spanning both scalar types and both encodings.
use gaia::{domain::core::error::MeshError, infrastructure::io::stl::facet::*};

pub(super) fn verify(report: &mut impl std::io::Write) -> Result<(), MeshError> {
    let mut seed = 0x7a5b_83c1_1052_e977_u64;
    let mut bits = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    macro_rules! corpus {
        ($t:ty,$u:ty,$is_binary:expr) => {{
            let mut value = || loop {
                let x = <$t>::from_bits(bits() as $u);
                if x.is_finite() {
                    break x;
                }
            };
            let mut triple = || std::array::from_fn(|_| value());
            let source: Vec<_> = (0..8192)
                .map(|_| Facet {
                    normal: triple(),
                    vertices: [triple(), triple(), triple()],
                    attribute: 0,
                })
                .collect();
            let mut text = Vec::new();
            write_ascii(&mut text, "precision", source.iter().copied().map(Ok))?;
            let mut i = 0;
            let count =
                read_ascii::<$t, MeshError>(&mut text.as_slice(), Ascii::Stored, |actual| {
                    let expected = source[i];
                    assert_eq!(
                        actual.normal.map(<$t>::to_bits),
                        expected.normal.map(<$t>::to_bits)
                    );
                    for j in 0..3 {
                        assert_eq!(
                            actual.vertices[j].map(<$t>::to_bits),
                            expected.vertices[j].map(<$t>::to_bits)
                        );
                    }
                    i += 1;
                    Ok(())
                })?;
            assert_eq!(count, source.len());
            writeln!(
                report,
                "{} ASCII: {} finite fields bit-exact",
                stringify!($t),
                i * 12
            )
            .map_err(MeshError::Io)?;
            if $is_binary {
                let mut bytes = vec![];
                write_binary(
                    &mut bytes,
                    &[0; 80],
                    source.len(),
                    source.iter().map(|f| {
                        Ok(Facet {
                            normal: f.normal.map(|x| x as f32),
                            vertices: f.vertices.map(|p| p.map(|x| x as f32)),
                            attribute: 0x81fb,
                        })
                    }),
                )?;
                assert_eq!(bytes.len(), 84 + 50 * i);
                for (raw, f) in bytes[84..].chunks_exact(50).zip(&source) {
                    for (j, &x) in f
                        .normal
                        .iter()
                        .chain(f.vertices.iter().flatten())
                        .enumerate()
                    {
                        assert_eq!(raw[j * 4..j * 4 + 4], (x as f32).to_le_bytes());
                    }
                    assert_eq!(raw[48..], [0xfb, 0x81]);
                }
                let mut idx = 0;
                read_buffered_records::<MeshError>(
                    &mut std::io::BufReader::new(&bytes[84..]),
                    i as u32,
                    |f| {
                        for (actual, expected) in
                            f.normal.iter().chain(f.vertices.iter().flatten()).zip(
                                source[idx]
                                    .normal
                                    .iter()
                                    .chain(source[idx].vertices.iter().flatten()),
                            )
                        {
                            assert_eq!(actual.to_bits(), (*expected as f32).to_bits());
                        }
                        assert_eq!(f.attribute, 0x81fb);
                        idx += 1;
                        Ok(())
                    },
                )?;
                assert_eq!(idx, i);
                writeln!(
                    report,
                    "binary: {} f32 fields bit-exact and {} attribute words exact",
                    i * 12,
                    i
                )
                .map_err(MeshError::Io)?;
            }
        }};
    }
    corpus!(f32, u32, true);
    corpus!(f64, u64, false);
    Ok(())
}

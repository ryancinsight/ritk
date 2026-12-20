//! Offline oracle: these input bytes were produced by NiBabel, not RITK.
use anyhow::{Context, Result};
use ritk_nifti::{NiftiDocument, NiftiExtension, NiftiText, NiftiVersion};
use std::fs;
use std::path::Path;

fn sample_bytes(big_endian: bool) -> Vec<u8> {
    (-12_i16..12)
        .flat_map(|sample| {
            if big_endian {
                sample.to_be_bytes()
            } else {
                sample.to_le_bytes()
            }
        })
        .collect()
}

fn padded(data: &[u8]) -> Vec<u8> {
    let mut bytes = data.to_vec();
    bytes.resize((bytes.len() + 8).next_multiple_of(16) - 8, 0);
    bytes
}

#[test]
fn nibabel_fixtures_are_read_and_editable_without_python() -> Result<()> {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nibabel");
    let temp = tempfile::tempdir()?;
    for (version, expected_version) in [(1, NiftiVersion::One), (2, NiftiVersion::Two)] {
        for (endian, big_endian) in [("le", false), ("be", true)] {
            for paired in [false, true] {
                let name = format!("nifti{version}-{endian}");
                let dir = temp.path().join(format!("{name}-{paired}"));
                fs::create_dir(&dir)?;
                let input = if paired {
                    for suffix in ["hdr", "img"] {
                        let member = format!("{name}-pair.{suffix}");
                        fs::copy(fixtures.join(&member), dir.join(&member))?;
                    }
                    // Exercise both entry points into a pair.
                    let suffix = if big_endian { "img" } else { "hdr" };
                    dir.join(format!("{name}-pair.{suffix}"))
                } else {
                    let input = dir.join(format!("{name}.nii"));
                    fs::copy(fixtures.join(format!("{name}.nii")), &input)?;
                    input
                };
                check_fixture(&input, &dir, expected_version, big_endian, paired)
                    .with_context(|| format!("{name}, pair={paired}"))?;
            }
        }
    }
    Ok(())
}

fn check_fixture(
    input: &Path,
    dir: &Path,
    version: NiftiVersion,
    big_endian: bool,
    paired: bool,
) -> Result<()> {
    let doc = NiftiDocument::read(input)?;
    let header = doc.header();
    let metadata = doc.metadata();
    assert_eq!(header.version, version);
    assert_eq!(header.dimensions, [3, 4, 3, 2, 1, 1, 1, 1]);
    assert_eq!(header.datatype_code, 4);
    assert_eq!((header.scl_slope, header.scl_inter), (-0.5, 8.0));
    assert_eq!(doc.sample_bytes(), sample_bytes(big_endian));
    assert_eq!((header.qform_code, header.sform_code), (1, 2));
    assert_eq!(metadata.annotations.descrip.text(), "nibabel fixture");
    assert_eq!(metadata.annotations.aux_file.text(), "fixture.lut");
    assert_eq!(metadata.annotations.intent.code, 3);
    assert_eq!(metadata.annotations.intent.name.text(), "independent");
    assert_eq!(metadata.annotations.intent.parameters, [17.0, 0.0, 0.0]);
    assert_eq!(metadata.annotations.dim_info.0, 57);
    let timing = metadata.annotations.slice_timing;
    assert_eq!((timing.code, timing.start, timing.end), (2, 0, 1));
    assert_eq!(timing.duration, 0.125);
    assert_eq!(metadata.annotations.toffset, 1.5);
    assert_eq!(
        (metadata.annotations.cal_min, metadata.annotations.cal_max),
        (-6.0, 7.0)
    );
    assert_eq!(metadata.non_spatial_pixdim[0], 2.5);
    assert_eq!(metadata.extensions.len(), 2);
    assert_eq!(metadata.extensions[0].code, 6);
    assert_eq!(metadata.extensions[0].data(), padded(b"nibabel fixture"));
    assert_eq!(metadata.extensions[1].code, 4242);
    assert_eq!(
        metadata.extensions[1].data(),
        padded(b"\x01\x00\xfeopaque\x00\x02")
    );

    if paired {
        let hdr = dir.join("copy.hdr");
        let img = dir.join("copy.img");
        doc.write_pair(&hdr, &img)?;
        assert_eq!(fs::read(&hdr)?, fs::read(input.with_extension("hdr"))?);
        assert_eq!(fs::read(&img)?, fs::read(input.with_extension("img"))?);
    } else {
        let output = dir.join("copy.nii");
        doc.write(&output)?;
        assert_eq!(fs::read(output)?, fs::read(input)?);
    }

    let series = doc.to_stored_series()?;
    // Stored-series writers canonicalize to little endian. Exact transport
    // above preserves the original byte order even for big-endian input.
    let rebuilt = NiftiDocument::from_stored_series_with_metadata("nifti", &series, metadata, [])?;
    if !big_endian {
        assert_eq!(rebuilt.uncompressed_bytes(), doc.uncompressed_bytes());
    }
    assert_eq!(rebuilt.sample_bytes(), sample_bytes(false));
    assert_eq!(rebuilt.metadata().extensions, metadata.extensions);
    assert_eq!(rebuilt.metadata().annotations, metadata.annotations);
    drop(rebuilt);

    // Public metadata is editable and must remain valid after the document
    // goes away. Reorder the unknown block and replace the known payload
    // with a differently sized one; the source extension stays untouched.
    let mut edited = metadata.clone();
    edited.extensions[0].data_mut()[0] ^= 0xff;
    assert_eq!(metadata.extensions[0].data(), padded(b"nibabel fixture"));
    edited.extensions.swap(0, 1);
    let replacement = b"edited independent fixture payload";
    edited.extensions[1] = NiftiExtension::new(6, replacement.to_vec());
    edited.annotations.descrip = NiftiText::new("edited by RITK")?;
    assert_eq!(doc.metadata().annotations.descrip.text(), "nibabel fixture");
    assert_eq!(
        doc.metadata().extensions[0].data(),
        padded(b"nibabel fixture")
    );
    drop(doc);
    let changed = NiftiDocument::from_stored_series_with_metadata("nifti", &series, &edited, [])?;
    assert_eq!(changed.sample_bytes(), sample_bytes(false));
    assert_eq!(changed.metadata().annotations, edited.annotations);
    assert_eq!(changed.metadata().extensions[0], edited.extensions[0]);
    assert_eq!(changed.metadata().extensions[1].code, 6);
    assert_eq!(changed.metadata().extensions[1].data(), padded(replacement));
    assert_eq!(
        changed.header().voxel_offset,
        header_len(version) + 4 + 32 + (replacement.len() + 8).next_multiple_of(16)
    );
    Ok(())
}

fn header_len(version: NiftiVersion) -> usize {
    match version {
        NiftiVersion::One => 348,
        NiftiVersion::Two => 540,
    }
}

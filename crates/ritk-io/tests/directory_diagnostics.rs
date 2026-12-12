//! Public flat-export diagnostics for preamble and prefix-only input failures.
use ritk_io::{anonymize_dicom_directory, AnonymizeOptions};
use std::fs;

#[test]
fn failures_use_counted_positions_even_when_source_names_are_identifiers() -> anyhow::Result<()> {
    let capture = tempfile::NamedTempFile::new()?;
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(capture.reopen()?))
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let _test = tracing::info_span!("flat_export").entered();
    let arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let input = root.path().join("Smith_John_MRN12345");
    let output = root.path().join("destination");
    fs::create_dir(&input)?;
    fs::write(input.join("00-sidecar.txt"), b"unrelated")?;
    // Incomplete Part 10 meta group with and without the optional preamble.
    let prefix = b"DICM\x02\x00\x00\x00UL\x04\x00\x10";
    fs::write(input.join("IM1"), prefix)?;
    let mut framed = vec![0; 128];
    framed.extend_from_slice(prefix);
    fs::write(input.join("JM2-MRN556677.dcm"), framed)?;
    drop(arrange);

    let act = tracing::info_span!("act").entered();
    let stats = anonymize_dicom_directory(&input, &output, &AnonymizeOptions::default())?;
    drop(act);

    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        (stats.file_count, stats.success_count, stats.error_count),
        (2, 0, 2)
    );
    let log = fs::read_to_string(capture.path())?;
    let diagnostics = format!("{stats:?}\n{log}");
    for id in ["Smith", "John", "MRN12345", "IM1", "MRN556677"] {
        assert!(
            !diagnostics.contains(id),
            "identifying source data in flat-export diagnostics"
        );
    }
    assert_eq!(
        stats.errors,
        [
            (1, "DICOM file could not be read".to_owned()),
            (2, "DICOM file could not be read".to_owned())
        ]
    );
    let warnings: Vec<_> = log.lines().filter(|line| line.contains("WARN")).collect();
    assert_eq!(warnings.len(), 2);
    for (index, line) in warnings.iter().enumerate() {
        assert!(line.contains(&format!("input_ordinal={}", index + 1)));
        assert!(line.contains("DICOM file could not be read"));
    }
    assert_eq!(fs::read_dir(output)?.count(), 0);
    Ok(())
}

//! Exercise exact and first-excess limits on a real two-plane Part 10 series.
use super::*;
use crate::write_dicom_series_native;
use ritk_dicom::ParseBudget;
use ritk_spatial::{Direction, Point, Spacing};
use tracing::info_span;

#[test]
fn streaming_admits_exact_budget_and_rejects_the_first_excess_before_ready() -> Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let dir = root.path().join("planes");
    let image = ritk_image::Image::<_, coeus_core::MoiraiBackend, 3>::from_flat(
        vec![-7.0, 1.0, 8.0, 10.0, 3.0, -6.0, 2.0, 4.0],
        [2, 2, 2],
        Point::new([1.0, 2.0, 3.0]),
        Spacing::new([0.5, 0.75, 1.25]),
        Direction::identity(),
    )?;
    write_dicom_series_native(&dir, &image)?;
    let mut bytes = 0;
    for entry in std::fs::read_dir(&dir)? {
        bytes += usize::try_from(entry?.metadata()?.len())?;
    }
    std::fs::write(dir.join("00"), b"sidecar")?;
    drop(arrange);

    for (count, limit, expected) in [
        (2, bytes, None),
        (1, bytes, Some("candidate count exceeds budget")),
        (2, bytes - 1, Some("encoded bytes exceed budget")),
    ] {
        let budget =
            DicomReadBudget::try_new_with_max_instances(ParseBudget::DEFAULT, limit, bytes, count)?;
        let sync = crate::DicomStudyCatalog::display_entries_with_budget(&dir, &budget);
        let progress = crate::DicomStudyCatalog::display_entries_with_progress_and_budget(
            &dir,
            &budget,
            |_, _, _| Ok(()),
        );
        let mut headers = 0;
        let mut ready = vec![];
        let outcome = info_span!("act", count, limit).in_scope(|| {
            crate::DicomStudyCatalog::visit_display_entries_with_budget(&dir, &budget, |event| {
                match event {
                    DicomDisplayEvent::Image { .. } => headers += 1,
                    DicomDisplayEvent::Ready(rows) => ready.extend(rows),
                }
                Ok(())
            })
        });
        let _check = info_span!("assert", count, limit).entered();
        if let Some(message) = expected {
            assert!(sync.is_err() && progress.is_err());
            let error = outcome.expect_err("first excess must stop import");
            assert!(format!("{error:#}").contains(message), "{error:#}");
            assert_eq!((headers, ready.len()), (1, 0));
        } else {
            outcome?;
            assert_eq!(sync?, ready);
            assert_eq!(progress?, ready);
            assert_eq!((headers, ready.len()), (2, 1));
            assert_eq!(ready[0].file_paths.len(), 2);
        }
    }
    Ok(())
}

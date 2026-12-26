//! Classic and Enhanced CT files through the viewer loader, ROI tool and session histogram.

use super::{Annotation, ImagePoint, SnapApp};
use anyhow::Result;
use ritk_io::{DicomObjectModel, DicomObjectNode, DicomTag};
use std::path::Path;

fn write_ct(
    path: &Path,
    signed: bool,
    range: bool,
    all_padding: bool,
    enhanced: bool,
) -> Result<()> {
    let mut model = DicomObjectModel::new();
    if enhanced {
        model.insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x0008),
            "IS",
            "2",
        ));
    }
    let sop_class = if enhanced {
        "1.2.840.10008.5.1.4.1.1.2.1"
    } else {
        "1.2.840.10008.5.1.4.1.1.2"
    };
    for (group, element, vr, value) in [
        (0x0008, 0x0016, "UI", sop_class),
        (0x0008, 0x0018, "UI", "2.25.1305.1.1.1"),
        (0x0008, 0x0060, "CS", "CT"),
        (0x0020, 0x000D, "UI", "2.25.1305.1"),
        (0x0020, 0x000E, "UI", "2.25.1305.1.1"),
        (0x0020, 0x0032, "DS", "0\\0\\0"),
        (0x0020, 0x0037, "DS", "1\\0\\0\\0\\1\\0"),
        (0x0028, 0x0004, "CS", "MONOCHROME2"),
        (0x0028, 0x0030, "DS", "1\\1"),
        (0x0018, 0x0050, "DS", "1"),
        (0x0028, 0x1052, "DS", "-20"),
        (0x0028, 0x1053, "DS", "2"),
    ] {
        model.insert(DicomObjectNode::text(
            DicomTag::new(group, element),
            vr,
            value,
        ));
    }
    for (element, value) in [
        (0x0002, 1),
        (0x0010, 4),
        (0x0011, 4),
        (0x0100, 16),
        (0x0101, 16),
        (0x0102, 15),
        (0x0103, u16::from(signed)),
    ] {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x0028, element),
            "US",
            value,
        ));
    }
    let mut padding = |element, offset: i16| {
        let tag = DicomTag::new(0x0028, element);
        if signed {
            let value = -2000_i16 + offset;
            model.insert(DicomObjectNode::bytes(
                tag,
                "SS",
                value.to_le_bytes().to_vec(),
            ));
            value.to_le_bytes()
        } else {
            let value = 60000_u16 + offset.unsigned_abs();
            model.insert(DicomObjectNode::with_value(tag, "US", value));
            value.to_le_bytes()
        }
    };
    let first = padding(0x0120, 0);
    let second = if range { padding(0x0121, 1) } else { first };
    let mut pixels = [first, second].repeat(8);
    if !all_padding {
        for pair in pixels[2..].chunks_exact_mut(2) {
            pair.copy_from_slice(&[10_u16.to_le_bytes(), 30_u16.to_le_bytes()]);
        }
    }
    // Two identical frames, so the Enhanced object is a multiframe volume.
    let frames = if enhanced { 2 } else { 1 };
    model.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7fe0, 0x0010),
        "OW",
        pixels.into_flattened().repeat(frames),
    ));
    ritk_io::write_dicom_object(&model, path)?;
    Ok(())
}

#[test]
fn classic_and_enhanced_ct_histogram_and_roi_admit_the_same_measured_samples() -> Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    for signed in [false, true] {
        for range in [false, true] {
            // Enhanced CT routes through the multiframe reader (#1305).
            for (all_padding, enhanced) in [false, true]
                .into_iter()
                .flat_map(|all| [(all, false), (all, true)])
            {
                let arrange =
                    tracing::info_span!("arrange", signed, range, all_padding, enhanced).entered();
                let dir = tempfile::tempdir()?;
                let path = dir.path().join("CT.dcm");
                write_ct(&path, signed, range, all_padding, enhanced)?;
                let mut app = SnapApp::default();
                drop(arrange);

                let act = tracing::info_span!("act").entered();
                let loaded = crate::dicom::loader::load_volume_from_path(&path)?;
                app.load_volume(loaded, "CT".into());
                app.finalise_roi_rect(ImagePoint::new(0.0, 0.0), ImagePoint::new(4.0, 4.0));
                drop(act);

                let _assert = tracing::info_span!("assert").entered();
                let volume = app.loaded.as_ref().expect("loaded volume");
                let depth = 1 + usize::from(enhanced);
                assert_eq!(volume.shape, [depth, 4, 4]);
                for i in 0..16 * depth {
                    let padded = all_padding || i % 16 < 2;
                    assert_eq!(volume.padding.is_padding(i), Some(padded), "{i}");
                }
                if all_padding {
                    assert!(app.annotations.is_empty());
                    assert!(app.cached_histogram.is_none());
                    continue;
                }
                // Seven 10/30 pairs rescale to seven 0/40 pairs. Their
                // population mean and standard deviation both equal 20.
                let [Annotation::RoiRect {
                    mean,
                    std_dev,
                    min,
                    max,
                    excluded,
                    ..
                }] = app.annotations.as_slice()
                else {
                    anyhow::bail!("expected one rectangle, got {:?}", app.annotations);
                };
                assert_eq!(
                    (*mean, *std_dev, *min, *max, *excluded),
                    (20.0, 20.0, 0.0, 40.0, 2)
                );
                assert!(
                    app.status_message
                        .starts_with("ROI: \u{03bc}=20.0 \u{03c3}=20.0 [0, 40] ")
                        && app.status_message.ends_with(" mm\u{b2} excluded 2"),
                    "{}",
                    app.status_message
                );
                let histogram = app
                    .cached_histogram
                    .as_ref()
                    .expect("two measured intensities");
                assert_eq!((histogram.min(), histogram.max()), (0.0, 40.0));
                // The session histogram spans every frame of the volume.
                let pairs = 7 * (1 + u64::from(enhanced));
                assert_eq!(histogram.counts.iter().sum::<u64>(), 2 * pairs);
                assert_eq!((histogram.counts[0], histogram.counts[255]), (pairs, pairs));
            }
        }
    }
    Ok(())
}

#[test]
fn classic_ct_ellipse_roi_excludes_a_padded_corner() -> Result<()> {
    for signed in [false, true] {
        for range in [false, true] {
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("CT.dcm");
            write_ct(&path, signed, range, false, false)?;
            let mut app = SnapApp::default();
            app.load_volume(
                crate::dicom::loader::load_volume_from_path(&path)?,
                "CT".into(),
            );
            app.finalise_roi_ellipse(ImagePoint::new(0.0, 0.0), ImagePoint::new(4.0, 4.0));
            // The inscribed ellipse covers 12 pixels: rows 0 and 3 keep
            // columns 1..=2, rows 1 and 2 keep all four. Pixel 1 is padding,
            // pixel 0 lies outside. Six admitted samples are 0 HU, five 40 HU.
            let [Annotation::RoiEllipse {
                mean,
                min,
                max,
                excluded,
                ..
            }] = app.annotations.as_slice()
            else {
                anyhow::bail!("expected one ellipse, got {:?}", app.annotations);
            };
            assert_eq!((*min, *max, *excluded), (0.0, 40.0, 1));
            assert!(
                app.status_message
                    .starts_with("Ellipse ROI: \u{03bc}=18.2 \u{03c3}=")
                    && app.status_message.ends_with(" mm\u{b2} excluded 1"),
                "{}",
                app.status_message
            );
            assert!((*mean - 200.0 / 11.0).abs() < 1e-4, "mean {mean}");
        }
    }
    Ok(())
}

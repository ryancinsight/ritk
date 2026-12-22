//! Classic PET Part 10 fixture shared by rendering and native presentation tests.

use super::{fixture, Path, ViewerSessionSnapshot};
use anyhow::{Context, Result};

pub(crate) fn classic_pet(path: &Path) -> Result<ViewerSessionSnapshot> {
    use crate::session::{workspace::FileRevision, StudySource};
    use ritk_io::{DicomObjectModel, DicomObjectNode, DicomTag};

    let root = path.parent().context("workspace directory")?;
    let mut snapshot = fixture(path)?;
    let series = "2.25.2026122201719";
    let mut files = Vec::new();
    let mut revisions = Vec::new();
    for depth in 0_u8..3 {
        let mut model = DicomObjectModel::new();
        let sop = format!("{series}.{}", depth + 1);
        let position = format!("10\\20\\{}", 30 + depth * 2);
        for (group, element, vr, value) in [
            (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.128"),
            (0x0008, 0x0018, "UI", sop.as_str()),
            (0x0008, 0x0060, "CS", "PT"),
            (0x0020, 0x000D, "UI", "2.25.2026122201"),
            (0x0020, 0x000E, "UI", series),
            (0x0020, 0x0052, "UI", "2.25.2026122202"),
            (0x0020, 0x0032, "DS", position.as_str()),
            (0x0020, 0x0037, "DS", "1\\0\\0\\0\\1\\0"),
            (0x0028, 0x0004, "CS", "MONOCHROME2"),
            (0x0028, 0x0030, "DS", "3\\0.5"),
            (0x0018, 0x0050, "DS", "2"),
            (0x0028, 0x1052, "DS", "0"),
            (0x0028, 0x1053, "DS", "0.25"),
            (0x0054, 0x1001, "CS", "GML"),
            (0x0054, 0x1006, "CS", "BW"),
        ] {
            model.insert(DicomObjectNode::text(
                DicomTag::new(group, element),
                vr,
                value,
            ));
        }
        for (element, value) in [
            (0x0002, 1_u16),
            (0x0010, 2),
            (0x0011, 4),
            (0x0100, 8),
            (0x0101, 8),
            (0x0102, 7),
            (0x0103, 0),
            (0x0120, 0), // Pixel Padding Value
        ] {
            model.insert(DicomObjectNode::with_value(
                DicomTag::new(0x0028, element),
                "US",
                value,
            ));
        }
        model.insert(DicomObjectNode::bytes(
            DicomTag::new(0x7FE0, 0x0010),
            "OB",
            (depth * 8..depth * 8 + 8).collect(),
        ));
        let relative = std::path::PathBuf::from(format!("pet-{depth}.dcm"));
        ritk_io::write_dicom_object(&model, &root.join(&relative))?;
        revisions.push(FileRevision::capture(path, relative.clone())?);
        files.push(relative);
    }
    let graph = snapshot.registered_workspace.as_mut().context("graph")?;
    graph.secondary[0].source = StudySource::Dicom {
        series_uid: series.to_owned(),
        files,
    };
    graph.secondary[0].revisions = revisions;
    graph.transforms[0].matrix = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    Ok(snapshot)
}

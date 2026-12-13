//! Real Part 10 reference images for direct SEG admission.
use crate::{dicom::loader::load_volume_from_path, LoadedVolume};
use ritk_dicom::{dataset::VR, parse_file_with, NativeBackend};
use ritk_io::{DicomObjectModel, DicomObjectNode as Node, DicomTag};
use std::path::Path;

pub(super) const FRAME: &str = "2.25.15120001";
const TAG: DicomTag = DicomTag::new(0x0020, 0x0052);

pub(super) fn external_frame(path: &Path) -> anyhow::Result<String> {
    let file = parse_file_with::<NativeBackend, _>(path)?;
    Ok(file.element(TAG)?.to_str()?.into_owned())
}

pub(super) fn encode(
    path: &Path,
    seg: &ritk_io::DicomSegmentation,
    frame: Option<(VR, &str)>,
) -> anyhow::Result<()> {
    ritk_io::write_dicom_seg(path, seg)?;
    let mut file = parse_file_with::<NativeBackend, _>(path)?;
    if let Some((vr, uid)) = frame {
        file.put_value(TAG, vr, uid);
    } else {
        file.remove_element(TAG);
    }
    file.write_to_file(path)
}

pub(crate) fn stack<'a>(
    [depth, rows, cols]: [usize; 3],
    [x, y, z]: [f64; 3],
    [dz, dy, dx]: [f64; 3],
    frame: impl Fn(usize) -> Option<&'a str>,
) -> anyhow::Result<LoadedVolume> {
    let root = tempfile::tempdir()?;
    for plane in 0..depth {
        let mut image = DicomObjectModel::new();
        // Fixture coordinates are exact to six decimal places. Reformat
        // the sum at that precision to respect the 16-byte DS limit.
        let position = format!("{x}\\{y}\\{:.6}", z + dz * f64::from(u16::try_from(plane)?));
        for (group, element, vr, value) in [
            (8, 0x16, "UI", "1.2.840.10008.5.1.4.1.1.7"),
            (8, 0x18, "UI", &format!("2.25.1512.1.{plane}")),
            (8, 0x60, "CS", "CT"),
            (0x20, 0x0d, "UI", "2.25.1512"),
            (0x20, 0x0e, "UI", "2.25.1512.1"),
            (0x20, 0x13, "IS", &(plane + 1).to_string()),
            (0x20, 0x32, "DS", &position),
            (0x20, 0x37, "DS", "1\\0\\0\\0\\1\\0"),
            (0x28, 4, "CS", "MONOCHROME2"),
            (0x28, 0x30, "DS", &format!("{dy}\\{dx}")),
            (0x18, 0x50, "DS", &dz.to_string()),
        ] {
            image.insert(Node::text(DicomTag::new(group, element), vr, value));
        }
        if let Some(uid) = frame(plane) {
            image.insert(Node::text(TAG, "UI", uid));
        }
        for (element, value) in [
            (2, 1),
            (0x10, u16::try_from(rows)?),
            (0x11, u16::try_from(cols)?),
            (0x100, 8),
            (0x101, 8),
            (0x102, 7),
            (0x103, 0),
        ] {
            image.insert(Node::with_value(DicomTag::new(0x28, element), "US", value));
        }
        let pixels = (0..=u8::MAX)
            .cycle()
            .skip(plane)
            .take(rows * cols)
            .collect::<Vec<_>>();
        image.insert(Node::bytes(DicomTag::new(0x7fe0, 0x10), "OB", pixels));
        ritk_io::write_dicom_object(&image, &root.path().join(format!("{plane}.dcm")))?;
    }
    load_volume_from_path(root.path())
}

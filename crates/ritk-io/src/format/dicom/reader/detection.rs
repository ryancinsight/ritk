//! Shared, cheap candidate detection for DICOM image import.

use crate::ImageFormat;
use std::io::Read;
use std::path::Path;

use crate::format::dicom::export_source::has_part10_prefix_bytes;

/// A bounded prefix hint, not an admission or transfer-syntax decision.
/// Recognize possible initial group 0008 tags up through SOP Class UID in
/// either byte order, including retired recognition and group-length tags.
/// An ordered native image dataset with SOP Class UID must start at or
/// before that tag. Full structural and identity validation still follows.
fn native_prefix_hint(bytes: &[u8]) -> bool {
    let Some(prefix) = bytes.get(..8) else {
        return false;
    };
    for little in [true, false] {
        let word = |a, b| {
            if little {
                u16::from_le_bytes([a, b])
            } else {
                u16::from_be_bytes([a, b])
            }
        };
        let group = word(prefix[0], prefix[1]);
        let element = word(prefix[2], prefix[3]);
        if group == 8 && element <= 0x0016 {
            return true;
        }
    }
    false
}

fn dicom_name(path: &Path) -> bool {
    ImageFormat::from_path(path) == Some(ImageFormat::Dicom)
        || path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("dcm")
                    || ext.eq_ignore_ascii_case("dicom")
                    || ext.eq_ignore_ascii_case("ima")
            })
        || path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("DICOMDIR"))
}

/// Return whether a named payload is a DICOM import candidate.
/// A positive result requires validation by the actual importer.
#[must_use]
pub fn is_likely_dicom_input_bytes(name: &str, bytes: &[u8]) -> bool {
    dicom_name(Path::new(name)) || has_part10_prefix_bytes(bytes) || native_prefix_hint(bytes)
}

/// Return whether a file is a likely framed or headerless DICOM candidate.
/// No more than 132 bytes are read for the content probe.
#[must_use]
pub fn is_likely_dicom_input_file(path: &Path) -> bool {
    if dicom_name(path) {
        return true;
    }
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut header = [0_u8; 132];
    let mut used = 0;
    while used < header.len() {
        match file.read(&mut header[used..]) {
            Ok(0) => break,
            Ok(count) => used += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    has_part10_prefix_bytes(&header[..used]) || native_prefix_hint(&header[..used])
}

/// Folder discovery admits native candidates only once import can skip them.
pub(super) fn is_likely_dicom_file(path: &Path) -> bool {
    let mut header = [0_u8; 132];
    dicom_name(path)
        || std::fs::File::open(path).is_ok_and(|mut file| file.read_exact(&mut header).is_ok())
            && has_part10_prefix_bytes(&header)
}

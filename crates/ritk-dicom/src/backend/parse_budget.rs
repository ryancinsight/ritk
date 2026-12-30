//! Resource-bounded DICOM parsing.
//!
//! One traversal validates Part 10 framing, value spans, sequence delimiters,
//! element counts, and nesting for both catalog selection and materialization.

mod scan;

use std::cell::RefCell;
use std::fs::{self, File, Metadata};
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use consus_core::ParseBudget;
use moirai_pal::fs::open_file_within_root;

use super::DicomParseBackend;

pub use scan::attributes::{
    scan_native_dataset_attributes, scan_part10_attributes, DatasetAttributes, Part10Attributes,
};
pub(crate) use scan::inflate::dataset as inflate_bounded;
pub(crate) use scan::object::{materialize, materialize_native};
pub use scan::{validate_native_dataset, validate_part10, DicomParseSummary, NativeDatasetError};

pub(super) fn check_input_bytes(data: &[u8], budget: &ParseBudget) -> Result<()> {
    let length = u64::try_from(data.len()).context("DICOM input length does not fit u64")?;
    budget
        .checked_bytes(length, "DICOM encoded input")
        .context("DICOM input exceeds parse budget")?;
    Ok(())
}

/// Read one DICOM file through the supplied byte ceiling.
///
/// The requested path is opened once with the platform's final-component
/// policy, the handle identity is checked against its resolved path, and the
/// returned bytes are read from that same handle. This bounds the allocation
/// before any parser sees the input and detects a file replacement between
/// opening and handle inspection. Callers should retain the returned bytes
/// across later decode stages.
///
/// # Errors
///
/// Returns an error when the path cannot be opened or inspected, its length
/// exceeds the byte ceiling, or the bounded read fails.
pub fn read_file_with_budget<P: AsRef<Path>>(path: P, budget: &ParseBudget) -> Result<Vec<u8>> {
    let requested_path = path.as_ref();
    let file = open_read_handle(requested_path)?;
    let path = requested_path
        .canonicalize()
        .with_context(|| format!("failed to resolve DICOM file path {:?}", requested_path))?;
    let handle_metadata = file
        .metadata()
        .with_context(|| format!("failed to inspect DICOM file handle {:?}", path))?;
    let path_metadata = fs::metadata(&path)
        .with_context(|| format!("failed to inspect resolved DICOM file {:?}", path))?;
    if !same_file_identity(&handle_metadata, &path_metadata) {
        anyhow::bail!("DICOM file identity changed while opening {:?}", path);
    }
    read_open_file(file, budget, "DICOM file bytes")
}

/// Open and read one DICOM file beneath a selected root with a byte ceiling.
///
/// Moirai PAL resolves every path component from directory handles and returns
/// the handle that this function reads. RITK owns the DICOM parse budget and
/// consumes the bytes after the filesystem contract has been established.
///
/// # Errors
///
/// Returns an error when the path is outside the root, a path component is a
/// link or has the wrong kind, the file cannot be read, or the byte ceiling is
/// exceeded.
pub fn read_file_within_root_with_budget<P, R>(
    path: P,
    root: R,
    budget: &ParseBudget,
) -> Result<Vec<u8>>
where
    P: AsRef<Path>,
    R: AsRef<Path>,
{
    let file = open_file_within_root(path.as_ref(), root.as_ref()).with_context(|| {
        format!(
            "failed to open DICOM file {} below {}",
            path.as_ref().display(),
            root.as_ref().display()
        )
    })?;
    read_open_file(file, budget, "confined DICOM file bytes")
}

thread_local! {
    static FILE_READ_CANCEL: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Makes DICOM file reads on this thread stop between chunks when `flag` is set.
///
/// The guard restores the previous flag when dropped. A scan that calls
/// [`read_file_with_budget`] observes the flag after each chunk, so cancellation
/// does not wait for the rest of the file.
pub struct FileReadCancel {
    previous: Option<Arc<AtomicBool>>,
}

impl FileReadCancel {
    /// Whether the current worker has cancelled its active read or decode.
    #[must_use]
    pub fn is_cancelled() -> bool {
        file_read_cancelled()
    }

    /// Install `flag` for subsequent budgeted file reads on this thread.
    #[must_use]
    pub fn install(flag: Arc<AtomicBool>) -> Self {
        let previous = FILE_READ_CANCEL.with(|slot| slot.replace(Some(flag)));
        Self { previous }
    }
}

impl Drop for FileReadCancel {
    fn drop(&mut self) {
        let previous = self.previous.take();
        FILE_READ_CANCEL.with(|slot| *slot.borrow_mut() = previous);
    }
}

const READ_CHUNK: usize = 8 * 1024;

pub(super) fn read_open_file(
    file: File,
    budget: &ParseBudget,
    what: &'static str,
) -> Result<Vec<u8>> {
    let file_length =
        usize::try_from(file.metadata()?.len()).context("DICOM file length does not fit usize")?;
    budget
        .checked_bytes(
            u64::try_from(file_length).context("DICOM file length does not fit u64")?,
            what,
        )
        .map_err(|error| anyhow::anyhow!("DICOM file exceeds parse budget: {error}"))?;
    read_exact_until(file, file_length, |_| file_read_cancelled())
}

fn read_exact_until(
    mut file: File,
    file_length: usize,
    mut stop: impl FnMut(usize) -> bool,
) -> Result<Vec<u8>> {
    if stop(0) {
        anyhow::bail!("DICOM read cancelled");
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(file_length)
        .context("failed to reserve DICOM file bytes")?;
    let mut chunk = [0_u8; READ_CHUNK];
    while bytes.len() < file_length {
        if !bytes.is_empty() && stop(bytes.len()) {
            anyhow::bail!("DICOM read cancelled");
        }
        let read = file
            .read(&mut chunk)
            .context("failed to read DICOM file bytes")?;
        if read == 0 {
            anyhow::bail!("DICOM file ended before {file_length} bytes");
        }
        anyhow::ensure!(
            read <= file_length - bytes.len(),
            "DICOM file grew during read"
        );
        bytes.extend_from_slice(&chunk[..read]);
    }
    // An exact chunk boundary has no short final read to expose a growing file.
    anyhow::ensure!(
        usize::try_from(file.metadata()?.len())? == file_length,
        "DICOM file length changed during read"
    );
    Ok(bytes)
}

fn file_read_cancelled() -> bool {
    FILE_READ_CANCEL.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    })
}

#[cfg(windows)]
fn open_read_handle(path: &Path) -> Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);

    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};

    // CreateFileW's OPEN_REPARSE_POINT flag prevents following a final
    // reparse point. The handle is rejected if the opened object is one.
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    let file = options
        .open(path)
        .with_context(|| format!("failed to open DICOM file {:?}", path))?;
    if file.metadata()?.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(anyhow::anyhow!(
            "DICOM file path resolves to a Windows reparse point: {:?}",
            path
        ));
    }
    Ok(file)
}

#[cfg(not(windows))]
fn open_read_handle(path: &Path) -> Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW);
    }

    options
        .open(path)
        .with_context(|| format!("failed to open DICOM file {:?}", path))
}

#[cfg(unix)]
fn same_file_identity(handle: &Metadata, path: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    handle.dev() == path.dev() && handle.ino() == path.ino()
}

#[cfg(windows)]
fn same_file_identity(handle: &Metadata, path: &Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    handle.file_type() == path.file_type()
        && handle.file_size() == path.file_size()
        && handle.creation_time() == path.creation_time()
        && handle.last_write_time() == path.last_write_time()
        && handle.file_attributes() == path.file_attributes()
}

#[cfg(not(any(unix, windows)))]
fn same_file_identity(handle: &Metadata, path: &Metadata) -> bool {
    handle.file_type() == path.file_type()
        && handle.len() == path.len()
        && handle.modified().ok() == path.modified().ok()
}

/// Parsing backend which can enforce a [`ParseBudget`] before materialization.
pub trait BoundedDicomParseBackend: DicomParseBackend {
    /// Parse a file after checking its encoded bytes and DICOM structure.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be read, the input violates the
    /// Part 10 structure, or any resource ceiling is exceeded.
    fn parse_file_with_budget(path: &Path, budget: &ParseBudget) -> Result<Self::Object>;

    /// Parse bytes after checking their encoded bytes and DICOM structure.
    ///
    /// # Errors
    ///
    /// Returns an error when the input violates the Part 10 structure or any
    /// resource ceiling is exceeded, or when the backend cannot materialize
    /// the validated data set.
    fn parse_bytes_with_budget(data: &[u8], budget: &ParseBudget) -> Result<Self::Object>;
}

/// Parse a file through a budget-aware DICOM backend.
pub fn parse_file_with_budget<B, P>(
    path: P,
    budget: &ParseBudget,
) -> Result<<B as DicomParseBackend>::Object>
where
    B: BoundedDicomParseBackend,
    P: AsRef<Path>,
{
    B::parse_file_with_budget(path.as_ref(), budget)
}

/// Parse bytes through a budget-aware DICOM backend.
pub fn parse_bytes_with_budget<B>(
    data: &[u8],
    budget: &ParseBudget,
) -> Result<<B as DicomParseBackend>::Object>
where
    B: BoundedDicomParseBackend,
{
    B::parse_bytes_with_budget(data, budget)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

    use super::same_file_identity;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    #[cfg(unix)]
    use super::read_file_with_budget;
    #[cfg(unix)]
    use consus_core::ParseBudget;

    #[test]
    fn file_identity_detects_replaced_path() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("slice.dcm");
        std::fs::write(&path, [1_u8]).unwrap();
        let handle = std::fs::File::open(&path).unwrap();
        let handle_metadata = handle.metadata().unwrap();

        // Replace the path, rather than rewriting the file behind it. Writing
        // to an existing path truncates in place and keeps the same inode, so
        // on Unix -- where identity is `(dev, ino)` -- the guard would
        // correctly report the *same* file and this test would fail. Renaming
        // a sibling over the path is both the real substitution and the
        // TOCTOU sequence the guard exists to catch.
        let replacement = directory.path().join("other.dcm");
        std::fs::write(&replacement, [1_u8, 2_u8]).unwrap();
        std::fs::rename(&replacement, &path).unwrap();
        let path_metadata = std::fs::metadata(&path).unwrap();

        assert!(
            !same_file_identity(&handle_metadata, &path_metadata),
            "a replaced path must not match the original open handle"
        );
    }

    #[test]
    fn rejects_growth_in_partial_and_full_final_chunks() -> anyhow::Result<()> {
        use std::io::Write;
        for length in [super::READ_CHUNK + 1, 2 * super::READ_CHUNK] {
            let file = tempfile::NamedTempFile::new()?;
            file.as_file().set_len(u64::try_from(length)?)?;
            let mut append = std::fs::OpenOptions::new().append(true).open(file.path())?;
            let reader = file.reopen()?;
            let result = super::read_exact_until(reader, length, |offset| {
                if offset == super::READ_CHUNK {
                    append.write_all(&[1]).expect("append one byte");
                }
                false
            });
            assert!(result.unwrap_err().to_string().contains("during read"));
        }
        Ok(())
    }

    #[test]
    fn a_cancelled_read_stops_partway_through_the_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("slice.dcm");
        let file_length = super::READ_CHUNK.saturating_mul(3);
        let contents = vec![9_u8; file_length];
        std::fs::write(&path, &contents).unwrap();
        let stopped = std::fs::File::open(&path).unwrap();
        let error = super::read_exact_until(stopped, file_length, |read| read > 0).unwrap_err();
        assert!(
            error.to_string().contains("cancelled"),
            "a read that stops after the first chunk must say so: {error}"
        );
        let flag = Arc::new(AtomicBool::new(true));
        let _guard = super::FileReadCancel::install(Arc::clone(&flag));
        let error =
            super::read_file_with_budget(&path, &consus_core::ParseBudget::DEFAULT).unwrap_err();
        assert!(
            error.to_string().contains("cancelled"),
            "an armed flag must stop before the file is returned: {error}"
        );
        flag.store(false, Ordering::Release);
        let bytes =
            super::read_file_with_budget(&path, &consus_core::ParseBudget::DEFAULT).unwrap();
        assert_eq!(bytes, contents);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_final_symlink_before_canonicalization() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("slice.dcm");
        let link = directory.path().join("selected.dcm");
        std::fs::write(&target, [1_u8, 2_u8, 3_u8]).unwrap();
        symlink(&target, &link).unwrap();

        let error = read_file_with_budget(&link, &ParseBudget::DEFAULT).unwrap_err();
        assert!(
            error.to_string().contains("failed to open DICOM file"),
            "final symlink must be rejected by the no-follow open: {error}"
        );
    }
}

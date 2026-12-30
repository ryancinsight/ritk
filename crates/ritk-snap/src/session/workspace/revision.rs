//! Exact-byte file revision handling, independently of image codecs.

use super::RegisteredWorkspace;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

/// Source path (relative to session file parent, or absolute) and lowercase
/// hexadecimal SHA-256 of the entire encoded file, including headers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileRevision {
    pub path: PathBuf,
    pub sha256: String,
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

impl FileRevision {
    /// Capture the digest of an existing regular file without modifying it.
    pub fn capture(session_path: &Path, path: PathBuf) -> Result<Self> {
        let mut file = open(&parent(session_path).join(&path))?;
        let sha256 = digest(&mut file)?;
        let revision = Self { path, sha256 };
        revision.validate()?;
        Ok(revision)
    }

    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            !self.path.as_os_str().is_empty()
                && self.sha256.len() == 64
                && self
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "invalid asset path or SHA-256 revision"
        );
        Ok(())
    }

    /// Resolve relative paths against the directory containing the session.
    pub fn resolved_path(&self, session_path: &Path) -> PathBuf {
        parent(session_path).join(&self.path)
    }

    /// Verify the current revision using bounded streaming memory.
    pub fn verify(&self, session_path: &Path) -> Result<()> {
        self.validate()?;
        let mut file = open(&self.resolved_path(session_path))?;
        ensure!(
            digest(&mut file)? == self.sha256,
            "changed workspace asset {}",
            self.path.display()
        );
        Ok(())
    }

    /// Read the same exact encoded bytes that were verified; use these bytes
    /// for decoding instead of reopening a mutable path.
    /// The caller supplies the maximum encoded size to retain.
    pub fn read_verified(&self, session_path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
        self.validate()?;
        let file = open(&self.resolved_path(session_path))?;
        let mut data = Vec::new();
        file.take(max_bytes.saturating_add(1))
            .read_to_end(&mut data)?;
        ensure!(
            data.len() as u64 <= max_bytes,
            "workspace asset exceeds byte budget: {}",
            self.path.display()
        );
        self.verify_bytes(data)
    }

    pub(super) fn read_dicom(
        &self,
        session_path: &Path,
        budget: &ritk_io::DicomReadBudget,
        remaining: usize,
    ) -> Result<Vec<u8>> {
        self.validate()?;
        let path = self.resolved_path(session_path);
        ensure!(
            path.is_file(),
            "workspace DICOM source is not a regular file"
        );
        let mut parser = budget.parser();
        parser.max_alloc_bytes = parser.max_alloc_bytes.min(remaining);
        let bytes = ritk_io::format::read_file_with_budget(path, &parser)?;
        self.verify_bytes(bytes)
    }

    fn verify_bytes(&self, data: Vec<u8>) -> Result<Vec<u8>> {
        ensure!(
            format!("{:x}", Sha256::digest(&data)) == self.sha256,
            "changed workspace asset {}",
            self.path.display()
        );
        Ok(data)
    }
}

fn open(path: &Path) -> Result<File> {
    let metadata = std::fs::metadata(path)
        .with_context(|| format!("missing or inaccessible workspace asset {}", path.display()))?;
    ensure!(
        metadata.is_file(),
        "workspace asset is not a regular file: {}",
        path.display()
    );
    File::open(path).with_context(|| format!("opening workspace asset {}", path.display()))
}

fn digest(reader: &mut impl Read) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 8192];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Atomically replace the manifest, never opening a source for writing.
pub(in crate::session) fn write_manifest(
    path: &Path,
    json: &[u8],
    workspace: &RegisteredWorkspace,
) -> Result<()> {
    if let Ok(destination) = path.canonicalize() {
        for file in workspace.files() {
            ensure!(
                file.resolved_path(path).canonicalize()? != destination,
                "session destination aliases source asset {}",
                file.path.display()
            );
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::io::Write;
        let mut temp = tempfile::NamedTempFile::new_in(parent(path))?;
        temp.write_all(json)?;
        temp.as_file().sync_all()?;
        temp.persist(path)
            .with_context(|| format!("writing session file {}", path.display()))?;
        Ok(())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = json;
        anyhow::bail!("registered file persistence requires a native filesystem")
    }
}

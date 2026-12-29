//! A physical commit checksum for the draft codec, independent of future
//! logical content IDs. Verification never allocates a second subject.
use crate::{codec::Encoding, Subject};
use anyhow::{ensure, Context, Result};
use consus_core::NumericElement;
use consus_hdf5::{dataset::StorageLayout, file::Hdf5File};
pub use consus_io::staged::Published;
use consus_io::{
    staged::{Mode, Source, StagedWrite, View},
    ReadAt, WriteAt,
};
use sha2::{Digest, Sha256};
use std::path::Path;

const BLOCK: usize = 64 * 1024;
const EMPTY: [u8; 32] = [0; 32];

fn slot(view: View<'_>) -> Result<u64> {
    let file = Hdf5File::open(view)?;
    let sb = file.superblock();
    ensure!(
        sb.offset == 0 && sb.eof_address == view.size()?,
        "unexpected container extent"
    );
    let ds = file.dataset_at(
        file.open_path("commit_sha256")
            .context("unsealed subject")?,
    )?;
    ensure!(
        ds.layout == StorageLayout::Contiguous
            && ds.shape.current_dims().as_slice() == [32]
            && u8::stored_order(&ds.datatype).is_some(),
        "invalid commit checksum dataset"
    );
    let offset = ds.data_address.context("missing checksum address")?;
    ensure!(
        offset
            .checked_add(32)
            .is_some_and(|end| end <= sb.eof_address),
        "bad checksum address"
    );
    Ok(offset)
}

// Include all bytes (metadata, alignment and superblock too), substituting
// zeroes for just the fixed-width checksum payload.
fn checksum(view: View<'_>, offset: u64) -> Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0; BLOCK];
    for (mut pos, end) in [(0, offset), (offset + 32, view.size()?)] {
        while pos < end {
            let n = usize::try_from((end - pos).min(BLOCK as u64))?;
            view.read_at(pos, &mut buf[..n])?;
            hasher.update(&buf[..n]);
            pos += n as u64;
        }
        if end == offset {
            hasher.update(EMPTY);
        }
    }
    Ok(hasher.finalize().into())
}

// Replay the deterministic encoder against the actual file. Detect a
// short/incorrect write before blessing bytes with a new digest. Avoid
// decoding a second volume or collecting an encoded file in memory.
struct Compare<'a> {
    view: View<'a>,
    buf: Vec<u8>,
    extent: u64,
}
impl WriteAt for Compare<'_> {
    fn write_at(&mut self, mut pos: u64, bytes: &[u8]) -> consus_core::Result<()> {
        for block in bytes.chunks(BLOCK) {
            let actual = &mut self.buf[..block.len()];
            self.view.read_at(pos, actual)?;
            if actual != block {
                return Err(consus_core::Error::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "subject encoding mismatch",
                )));
            }
            pos += block.len() as u64;
            self.extent = self.extent.max(pos);
        }
        Ok(())
    }
    fn flush(&mut self) -> consus_core::Result<()> {
        Ok(())
    }
}

impl<const D: usize> Subject<D> {
    fn compare(&self, view: View<'_>, seal: &[u8; 32], encoding: Encoding) -> Result<()> {
        let sink = Compare {
            view,
            buf: vec![0; BLOCK],
            extent: 0,
        };
        ensure!(
            self.encode(sink, Some(seal), encoding)?.extent == view.size()?,
            "noncanonical subject length"
        );
        Ok(())
    }

    fn verified(view: View<'_>, max_bytes: usize) -> Result<Self> {
        let offset = slot(view)?;
        let mut seal = EMPTY;
        view.read_at(offset, &mut seal)?;
        ensure!(seal == checksum(view, offset)?, "subject checksum mismatch");
        let (subject, encoding) = Self::decode(view, max_bytes)?;
        subject.compare(view, &seal, encoding)?;
        Ok(subject)
    }

    fn publish(&self, stage: StagedWrite) -> Result<Published> {
        #[cfg(test)]
        tests::arm();
        let mut stage = self.encode(stage, Some(&EMPTY), Encoding::Current)?;
        #[cfg(test)]
        tests::pause("finalized");
        let offset = slot(stage.view())?;
        self.compare(stage.view(), &EMPTY, Encoding::Current)?;
        let digest = checksum(stage.view(), offset)?;
        stage.write_at(offset, &digest)?;
        let mut stored = EMPTY;
        stage.view().read_at(offset, &mut stored)?;
        ensure!(stored == digest, "commit checksum write failed");
        #[cfg(test)]
        tests::pause("sealed");
        Ok(stage.commit()?)
    }

    /// Create a sealed subject. Never overwrite a concurrent creator.
    pub fn create(&self, path: impl AsRef<Path>) -> Result<Published> {
        self.publish(StagedWrite::new(path, Mode::Create)?)
    }

    /// Intentionally replace a regular file or create a new one.
    /// Use amend for edits derived from an existing generation.
    pub fn replace(&self, path: impl AsRef<Path>) -> Result<Published> {
        self.publish(StagedWrite::new(path, Mode::Replace)?)
    }

    /// Verify the physical checksum and require a canonical draft encoding.
    /// The decoded array budget is the same as for the raw reader.
    pub fn open_verified(path: impl AsRef<Path>, max_bytes: usize) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        Self::verified(View::from_file(&file), max_bytes)
    }

    /// Pin the original before decoding. Reject unsealed or damaged sources.
    pub fn amend(path: impl AsRef<Path>, max_bytes: usize) -> Result<Amendment<D>> {
        let source = Source::open(path)?;
        let subject = Self::verified(source.view(), max_bytes)?;
        Ok(Amendment { source, subject })
    }
}

/// A private edit. Dropping this value has no effect on the published file.
pub struct Amendment<const D: usize> {
    source: Source,
    subject: Subject<D>,
}
impl<const D: usize> Amendment<D> {
    /// Modify the decoded, verified subject through its validated API.
    pub fn subject_mut(&mut self) -> &mut Subject<D> {
        &mut self.subject
    }

    /// Publish only if the original file still matches its opening snapshot.
    pub fn commit(self) -> Result<Published> {
        self.subject.publish(self.source.amend()?)
    }
}

#[cfg(test)]
pub(crate) mod tests;

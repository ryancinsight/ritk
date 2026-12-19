//! Paired file framing. Keep scalar, calibration and geometry handling in
//! the existing single-file codecs.
use crate::document::MAX_DOCUMENT_BYTES;
use crate::header::pair::normalize_pair;
use crate::writer::is_gzip_path;
use anyhow::{ensure, Context, Result};
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub(crate) struct Pair {
    header: PathBuf,
    image: PathBuf,
}

fn plain(path: &Path) -> PathBuf {
    if is_gzip_path(path) {
        path.with_extension("")
    } else {
        path.to_owned()
    }
}

fn variants(raw: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    std::iter::once(raw.to_owned()).chain(
        ["gz", "GZ", "Gz", "gZ"]
            .into_iter()
            .map(|suffix| raw.with_added_extension(suffix)),
    )
}

/// Only use mixed compression when each role has a unique member. Multiple
/// suffix spellings can be aliases on a case-insensitive filesystem, so
/// count actual directory entries only when multiple probes succeed.
fn unique_member(path: &Path) -> Result<PathBuf> {
    let raw = plain(path);
    let mut matches = Vec::new();
    for candidate in variants(&raw) {
        if candidate.try_exists()? {
            matches.push(candidate);
        }
    }
    if matches.len() > 1 {
        let parent = path.parent().context("missing pair directory")?;
        let mut count = 0;
        for entry in fs::read_dir(parent.join("."))? {
            let name = entry?.file_name();
            if matches.iter().any(|p| {
                p.file_name()
                    .is_some_and(|file| file.eq_ignore_ascii_case(&name))
            }) {
                count += 1;
            }
        }
        ensure!(count == 1, "ambiguous paired NIfTI companion");
    }
    matches.pop().context("missing paired NIfTI member")
}

impl Pair {
    pub(crate) fn at(path: &Path) -> Option<Self> {
        let base = plain(path);
        let ext = base.extension()?.to_str()?;
        let header = ext.eq_ignore_ascii_case("hdr");
        if !header && !ext.eq_ignore_ascii_case("img") {
            return None;
        }
        let mut other = if header { *b"img" } else { *b"hdr" };
        for (letter, pattern) in other.iter_mut().zip(ext.bytes()) {
            if pattern.is_ascii_uppercase() {
                letter.make_ascii_uppercase();
            }
        }
        let mut mate = base.with_extension(std::str::from_utf8(&other).ok()?);
        if is_gzip_path(path) {
            mate = mate.with_added_extension(path.extension()?);
        }
        let (header, image) = if header {
            (path.to_owned(), mate)
        } else {
            (mate, path.to_owned())
        };
        Some(Self { header, image })
    }

    pub(crate) fn explicit(header: &Path, image: &Path) -> Result<Self> {
        let mut pair = Self::at(header).context("expected .hdr or .hdr.gz")?;
        ensure!(
            pair.header == header && plain(&pair.image) == plain(image),
            "expected matching .hdr and .img members"
        );
        pair.image = image.to_owned();
        Ok(pair)
    }

    pub(crate) fn read(mut self, requested: &Path) -> Result<Vec<u8>> {
        let mate = if self.header == requested {
            &mut self.image
        } else {
            &mut self.header
        };
        if !mate.try_exists()? {
            ensure!(requested.try_exists()?, "missing requested NIfTI member");
            unique_member(requested)?;
            *mate = unique_member(mate)?;
        }
        let mut bytes = Vec::new();
        append_member(&self.header, 0, &mut bytes)?;
        let skip = normalize_pair(&mut bytes)?;
        append_member(&self.image, skip, &mut bytes)?;
        Ok(bytes)
    }

    pub(crate) fn write(
        &self,
        header: &[u8],
        payload: impl FnOnce(&mut dyn Write) -> Result<()>,
    ) -> Result<()> {
        // A stale alternate member could be selected on a later mixed read.
        for path in [&self.header, &self.image] {
            let raw = plain(path);
            for candidate in variants(&raw) {
                ensure!(
                    !candidate.try_exists()?,
                    "refusing to replace an existing pair member at {}",
                    candidate.display()
                );
            }
        }
        write_new(&self.image, payload)?;
        if let Err(error) = write_new(&self.header, |out| Ok(out.write_all(header)?)) {
            let _ = fs::remove_file(&self.image);
            return Err(error);
        }
        Ok(())
    }
}

fn append_member(path: &Path, skip: u64, bytes: &mut Vec<u8>) -> Result<()> {
    let limit = MAX_DOCUMENT_BYTES
        .checked_sub(bytes.len() as u64)
        .and_then(|n| n.checked_sub(skip))
        .context("paired NIfTI exceeds decoded size limit")?;
    let file = BufReader::new(File::open(path).with_context(|| path.display().to_string())?);
    // A raw image can legitimately start with the gzip signature.
    let mut reader: Box<dyn Read> = if is_gzip_path(path) {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let skipped = io::copy(&mut reader.by_ref().take(skip), &mut io::sink())?;
    ensure!(skipped == skip, "paired NIfTI offset beyond end of image");
    let count = reader.take(limit + 1).read_to_end(bytes)?;
    ensure!(count as u64 <= limit, "paired NIfTI exceeds size limit");
    Ok(())
}

fn write_new(path: &Path, emit: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<()> {
    let file = File::create_new(path)?;
    let result = (|| {
        let mut writer = BufWriter::new(file);
        if is_gzip_path(path) {
            let mut encoder = GzEncoder::new(&mut writer, Compression::fast());
            emit(&mut encoder)?;
            encoder.finish()?;
        } else {
            emit(&mut writer)?;
        }
        writer.flush()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}

#[cfg(test)]
mod tests;

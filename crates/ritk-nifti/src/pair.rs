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

fn compressed(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".gz");
    name.into()
}

impl Pair {
    pub(crate) fn at(path: &Path) -> Option<Self> {
        let base = plain(path);
        let (other, header) = match base.extension()?.to_str()? {
            "hdr" => ("img", true),
            "img" => ("hdr", false),
            "HDR" => ("IMG", true),
            "IMG" => ("HDR", false),
            _ => return None,
        };
        let mut mate = base.with_extension(other);
        if is_gzip_path(path) {
            mate = compressed(&mate);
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
            *mate = if is_gzip_path(mate) {
                plain(mate)
            } else {
                compressed(mate)
            };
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
            ensure!(
                !raw.try_exists()? && !compressed(&raw).try_exists()?,
                "refusing to replace an existing pair member at {}",
                path.display()
            );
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

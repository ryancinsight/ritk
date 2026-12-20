//! A stable, per-stem lock protects both members. The staged header is the
//! commit point. Never overwrite a live image while its header is visible.
use super::{plain, unique_member, variants, write_new, Pair};
use anyhow::{ensure, Context, Result};
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

struct Journal {
    lock: PathBuf,
    dir: PathBuf,
    header: PathBuf,
    image: PathBuf,
    old_header: PathBuf,
    old_image: PathBuf,
}

impl Journal {
    fn new(pair: &Pair) -> Self {
        let stem = plain(&pair.header).with_extension("");
        let dir = stem.with_added_extension("ritk-pair-txn");
        let staged = |path: &Path| dir.join(path.file_name().expect("pair filename"));
        Self {
            lock: stem.with_added_extension("ritk-pair-lock"),
            header: staged(&pair.header),
            image: staged(&pair.image),
            old_header: dir.join("previous-header"),
            old_image: dir.join("previous-image"),
            dir,
        }
    }

    fn exclusive(&self) -> Result<File> {
        regular(&self.lock)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&self.lock)?;
        lock.lock()?;
        Ok(lock)
    }

    fn begin(&self) -> Result<()> {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(&self.dir)
            .context("pair transaction already exists or cannot be created")?;
        Ok(())
    }

    fn marker(&self, replace: bool) -> PathBuf {
        let mode = if replace { "replacing" } else { "creating" };
        let suffix = |path: &Path| {
            let base = plain(path);
            let ext = base.extension().expect("pair extension").to_string_lossy();
            if super::is_gzip_path(path) {
                let gz = path.extension().expect("gzip extension").to_string_lossy();
                format!("{ext}.{gz}")
            } else {
                ext.into_owned()
            }
        };
        let header = suffix(&self.header);
        let image = suffix(&self.image);
        self.dir.join(format!("{mode}-{header}-{image}"))
    }

    fn finish(&self, pair: &Pair) -> Result<()> {
        // Reject a different casing/compression layout or unrelated entries.
        let create = self.marker(false);
        let replace = self.marker(true);
        let allowed = [
            &create,
            &replace,
            &self.header,
            &self.image,
            &self.old_header,
            &self.old_image,
        ];
        ensure!(
            fs::symlink_metadata(&self.dir)?.is_dir(),
            "invalid pair journal"
        );
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            ensure!(
                entry.file_type()?.is_file() && allowed.iter().any(|p| **p == entry.path()),
                "unexpected pair transaction member"
            );
        }
        let replacing = replace.try_exists()?;
        let creating = create.try_exists()?;
        ensure!(!(creating && replacing), "conflicting journal markers");
        let visible = regular(&pair.header)?;
        let image = regular(&pair.image)?;
        if visible && (creating || replacing) {
            ensure!(image, "published pair is missing its image");
            ensure!(
                !self.header.try_exists()? || (!creating && !self.old_header.try_exists()?),
                "unexpected header during publication"
            );
        }
        if replacing && !visible {
            ensure!(self.old_header.is_file(), "missing previous header");
            // Moving the saved image back first also makes rollback restartable.
            if self.old_image.try_exists()? {
                fs::rename(&self.old_image, &pair.image)?;
            }
            ensure!(pair.image.is_file(), "missing previous image");
            fs::rename(&self.old_header, &pair.header)?;
        }
        if creating && !visible && !self.image.try_exists()? {
            remove(&pair.image)?;
        }
        for path in allowed {
            remove(path)?;
        }
        fs::remove_dir(&self.dir)?;
        Ok(())
    }
}

/// Follow no links, including dangling links at a prospective destination.
fn regular(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            ensure!(meta.is_file(), "expected a regular pair member");
            Ok(true)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn remove(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        result => Ok(result?),
    }
}

pub(super) fn read(pair: &Pair, requested: &Path) -> Result<Vec<u8>> {
    let journal = Journal::new(pair);
    // Imported pairs need no writable directory. A first writer creates the
    // permanent lock before touching either member. Retry if it appeared.
    if !regular(&journal.lock)? {
        let result = pair.read_members(requested);
        if !regular(&journal.lock)? {
            ensure!(!journal.dir.try_exists()?, "pair recovery required");
            return result;
        }
    }
    let lock = File::open(&journal.lock)?;
    lock.lock_shared()?;
    ensure!(!journal.dir.try_exists()?, "pair recovery required");
    pair.read_members(requested)
}

impl Pair {
    pub(crate) fn recover(&self) -> Result<()> {
        let journal = Journal::new(self);
        let _lock = journal.exclusive()?;
        if journal.dir.try_exists()? {
            journal.finish(self)?;
        }
        Ok(())
    }

    fn preflight(&self, replace: bool) -> Result<()> {
        for path in [&self.header, &self.image] {
            if replace {
                ensure!(
                    fs::symlink_metadata(path)?.is_file(),
                    "replacement requires two regular files"
                );
                unique_member(path)?;
            } else {
                for candidate in variants(&plain(path)) {
                    ensure!(
                        !regular(&candidate)?,
                        "refusing to replace an existing pair member"
                    );
                }
            }
        }
        if replace {
            crate::NiftiDocument::from_owned_bytes(self.read_members(&self.header)?)?;
        }
        Ok(())
    }

    pub(crate) fn publish(
        &self,
        header: &[u8],
        payload: impl FnOnce(&mut dyn Write) -> Result<()>,
        replace: bool,
    ) -> Result<()> {
        self.publish_parts(header, &[], payload, replace)
    }

    /// Stage a fixed header and its original extension bytes without
    /// concatenating them into another prefix allocation.
    pub(crate) fn publish_parts(
        &self,
        header: &[u8],
        extensions: &[u8],
        payload: impl FnOnce(&mut dyn Write) -> Result<()>,
        replace: bool,
    ) -> Result<()> {
        let journal = Journal::new(self);
        let _lock = journal.exclusive()?;
        self.preflight(replace)?;
        journal.begin()?;
        let result = (|| -> Result<()> {
            write_new(&journal.image, payload)?;
            write_new(&journal.header, |out| {
                out.write_all(header)?;
                Ok(out.write_all(extensions)?)
            })?;
            File::create_new(journal.marker(replace))?.sync_all()?;
            if replace {
                fs::rename(&self.header, &journal.old_header)?;
                fs::rename(&self.image, &journal.old_image)?;
            }
            ensure!(!regular(&self.image)?, "image destination occupied");
            fs::rename(&journal.image, &self.image)?;
            ensure!(!regular(&self.header)?, "header destination occupied");
            fs::rename(&journal.header, &self.header)?;
            Ok(())
        })();
        journal.finish(self).context("pair recovery required")?;
        result
    }
}

#[cfg(test)]
mod tests;

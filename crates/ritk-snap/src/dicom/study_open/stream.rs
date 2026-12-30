//! The native import producer. See [the contract](../study_open.md).
use super::{PreparedStudy, SeriesTree, StudyOpen};
use crate::dicom::loader::{initial, load_volume_from_series_info, scan};
use anyhow::{anyhow, bail, ensure, Result};
use ritk_io::{DicomDisplayEvent, DicomSeriesInfo, DicomStudyCatalog};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{atomic::Ordering, Arc, Mutex};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Progress {
    pub(crate) patients: usize,
    pub(crate) series: usize,
    all: Images,
    current: Images,
}

impl Progress {
    pub(crate) fn images(self) -> (usize, &'static str) {
        self.all.display()
    }

    pub(crate) fn current(self) -> (usize, &'static str) {
        self.current.display()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Images {
    objects: usize,
    frames: usize,
    unknown: bool,
}

impl Images {
    fn display(self) -> (usize, &'static str) {
        if self.unknown {
            (self.objects, "objects")
        } else if self.frames == self.objects {
            (self.frames, "slices")
        } else {
            (self.frames, "frames")
        }
    }

    fn add(&mut self, frames: Option<usize>) -> Result<()> {
        self.objects = self
            .objects
            .checked_add(1)
            .ok_or_else(|| anyhow!("object count overflow"))?;
        if let Some(total) = frames.and_then(|n| self.frames.checked_add(n)) {
            self.frames = total;
        } else {
            self.unknown = true;
        }
        Ok(())
    }
}

#[derive(Default)]
struct Counts {
    patients: HashSet<String>,
    anonymous: usize,
    progress: Progress,
}

impl Counts {
    fn image(
        &mut self,
        seen: &mut HashMap<String, (Images, bool)>,
        patient: &str,
        uid: &str,
        frames: Option<usize>,
    ) -> Result<()> {
        self.progress.all.add(frames)?;
        // Members need not be contiguous. Empty UIDs identify standalone CT
        // objects, so each such object starts a new count.
        let mut current = seen.get(uid).map(|x| x.0).unwrap_or_default();
        if current.objects == 0 {
            self.progress.series += 1;
            self.patient(patient);
        }
        current.add(frames)?;
        if !uid.is_empty() {
            if let Some(count) = seen.get_mut(uid) {
                count.0 = current;
            } else {
                seen.insert(uid.to_owned(), (current, patient.is_empty()));
            }
        }
        self.progress.current = current;
        Ok(())
    }

    /// Retire each provisional UID once, including when it splits into
    /// echoes, localizers or enhanced stacks. Other UIDs may still be growing.
    fn retire(&mut self, seen: &mut HashMap<String, (Images, bool)>, rows: &[DicomSeriesInfo]) {
        for row in rows {
            let uid = row.series_instance_uid();
            let anonymous = if uid.is_empty() {
                row.patient_id.is_empty()
            } else if let Some((_, anonymous)) = seen.remove(uid) {
                anonymous
            } else {
                continue;
            };
            self.progress.series -= 1;
            self.anonymous -= usize::from(anonymous);
        }
    }

    fn patient(&mut self, id: &str) {
        if id.is_empty() {
            self.anonymous += 1;
        } else if !self.patients.contains(id) {
            self.patients.insert(id.to_owned());
        }
        self.progress.patients = self.patients.len() + self.anonymous;
    }
}

/// The worker moves each acquisition once. Only superseded counts coalesce.
/// No encoded planes or repeated snapshots of the catalog queue up.
#[derive(Default)]
pub(crate) struct Update {
    pub(crate) progress: Option<Progress>,
    pub(crate) first: Option<PreparedStudy>,
    pub(crate) added: Vec<SeriesTree<'static>>,
}

#[derive(Clone, Default)]
struct Publisher(Arc<Mutex<Update>>);

impl Publisher {
    fn send(&self, publish: impl FnOnce(&mut Update)) -> Result<()> {
        let mut slot = self
            .0
            .lock()
            .map_err(|_| anyhow!("study progress lock was poisoned"))?;
        publish(&mut slot);
        Ok(())
    }
}

pub(crate) struct Import {
    pub(crate) worker: StudyOpen<()>,
    output: Publisher,
    pub(crate) append: bool,
}

impl Drop for Import {
    fn drop(&mut self) {
        self.worker.cancel();
    }
}

impl Import {
    pub(crate) fn start(path: PathBuf, append: bool) -> Self {
        Self::observed(path, append, None::<fn(Progress)>)
    }

    pub(crate) fn observed(
        path: PathBuf,
        append: bool,
        observe: Option<impl Fn(Progress) + Send + 'static>,
    ) -> Self {
        let output = Publisher::default();
        let publish = output.clone();
        let worker = StudyOpen::start(move |cancel| {
            let running = || !cancel.load(Ordering::Acquire);
            let mut counts = Counts::default();
            let mut pending = SeriesTree::new();
            let mut opened = append;
            let budget = crate::dicom::loader::disk_budget();
            scan::visit_sets(&path, |dir, _| {
                ensure!(running(), "study open cancelled");
                let mut uids = HashMap::new();
                DicomStudyCatalog::visit_display_entries_with_budget(dir, budget, |event| {
                    ensure!(running(), "study open cancelled");
                    let series = match event {
                        DicomDisplayEvent::Image {
                            patient,
                            uid,
                            frames,
                        } => {
                            counts.image(&mut uids, patient, uid, frames)?;
                            publish.send(|update| update.progress = Some(counts.progress))?;
                            if let Some(report) = &observe {
                                report(counts.progress);
                            }
                            return Ok(());
                        }
                        DicomDisplayEvent::Ready(series) => series,
                    };
                    counts.retire(&mut uids, &series);
                    let tree = SeriesTree::from_discovery(scan::entries_with_metadata(series)?);
                    let n = tree.total_series();
                    // A UID can expand into several echoes or Enhanced MR stacks.
                    // Reconcile with the same anonymous-patient rule as SeriesTree.
                    counts.progress.series += n;
                    for patient in &tree.patients {
                        counts.patient(&patient.patient_id);
                    }
                    publish.send(|update| update.progress = Some(counts.progress))?;
                    if opened {
                        return publish.send(|update| update.added.push(tree));
                    }
                    let mut choices = tree.iter_series();
                    let decoded = initial::first_readable_while(
                        n,
                        move |_| {
                            let row = choices
                                .next()
                                .ok_or_else(|| anyhow!("missing study acquisition"))?;
                            load_volume_from_series_info(&row.acquisition)
                        },
                        running,
                    );
                    ensure!(running(), "study open cancelled");
                    // Until the first success, every preceding set is retained.
                    let base = pending.total_series();
                    pending.patients.extend(tree.patients);
                    if let Ok((index, volume)) = decoded {
                        let study = PreparedStudy {
                            path: path.clone(),
                            catalog: std::mem::take(&mut pending),
                            index: base + index,
                            volume,
                        };
                        publish.send(|update| update.first = Some(study))?;
                        opened = true;
                    }
                    Ok(())
                })
            })?;
            if counts.progress.series == 0 {
                bail!("no DICOM series were found");
            }
            ensure!(opened, "no series in the selected study could be opened");
            Ok(())
        });
        Self {
            worker,
            output,
            append,
        }
    }

    pub(crate) fn take(&self) -> Result<Update> {
        let mut slot = self
            .output
            .0
            .lock()
            .map_err(|_| anyhow!("study progress lock was poisoned"))?;
        Ok(std::mem::take(&mut *slot))
    }
}

//! A dab records only differing cells. Undo traverses assignments in reverse,
//! so even revisiting a cell restores its first value. Forward replay restores
//! its final value. At fixed brush value every covered cell changes at most
//! once. Storing D changes costs O(D) regardless of volume size. Caller-held
//! snapshots retain LabelImage's usual copy-on-write isolation.
use super::{LabelEditor, LabelId, LabelImage, Visibility};
use ritk_annotation::LabelEntry;

#[derive(Debug, Clone)]
pub(super) struct VoxelChange {
    pub(super) idx: [usize; 3],
    pub(super) old: LabelId,
    pub(super) new: LabelId,
}

#[derive(Debug, Clone)]
pub(super) enum Edit {
    Stroke(Vec<VoxelChange>),
    Add {
        entry: LabelEntry,
        previous: LabelId,
    },
    Visibility {
        id: LabelId,
        old: Visibility,
        visible: Visibility,
    },
}

impl Edit {
    pub(super) fn revert(&self, map: &mut LabelImage, active: &mut LabelId) {
        match self {
            Self::Stroke(changes) => {
                for change in changes.iter().rev() {
                    map.set_label_at(change.idx, change.old);
                }
            }
            Self::Add { entry, previous } => {
                assert!(map.table.remove_label(entry.id));
                *active = *previous;
            }
            Self::Visibility { id, old, .. } => assert!(map.table.set_visibility(*id, *old)),
        }
    }

    pub(super) fn apply(&self, map: &mut LabelImage, active: &mut LabelId) {
        match self {
            Self::Stroke(changes) => {
                for change in changes {
                    map.set_label_at(change.idx, change.new);
                }
            }
            Self::Add { entry, .. } => {
                map.table
                    .add_label(entry.id, &entry.name, entry.color)
                    .expect("undo removed this label");
                *active = entry.id;
            }
            Self::Visibility { id, visible, .. } => {
                assert!(map.table.set_visibility(*id, *visible))
            }
        }
    }
}

impl LabelEditor {
    pub(super) fn has_pending_changes(&self) -> bool {
        self.stroke
            .as_ref()
            .is_some_and(|changes| !changes.is_empty())
    }

    pub(crate) fn begin_stroke(&mut self) {
        self.stroke.get_or_insert_with(Vec::new);
    }

    pub(crate) fn finish_stroke(&mut self) {
        if let Some(changes) = self.stroke.take()
            && !changes.is_empty()
        {
            self.history.push(Some(Edit::Stroke(changes)));
        }
    }
}

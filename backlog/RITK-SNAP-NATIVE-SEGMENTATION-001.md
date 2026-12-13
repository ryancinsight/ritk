<a id="RITK-SNAP-NATIVE-SEGMENTATION-001"></a>
## RITK-SNAP-NATIVE-SEGMENTATION-001 — Draw and edit label maps natively — in progress
- outcome: Native panes draw the label map through the view transform with hidden labels skipped and a visibility toggle, and label paint edits it with undo and redo on Ctrl+Z, Ctrl+Y and Ctrl+Shift+Z.
- acceptance: Native tests assert overlay pixels for a known label map under every display transform, that a hidden label draws nothing, and that undo then redo restores the edited voxels.
- scope: `crates/ritk-snap/src/presentation/native_session/`, `crates/ritk-snap/src/label/`, `crates/ritk-snap/src/app/action_adapter.rs`
- next: Check NIfTI and [DICOM SEG](https://github.com/ryancinsight/ritk/issues/1512) selection, cancellation and rejection in an interactive Windows session.
- basis: 60878d06e
- [patch] [#1236](https://github.com/ryancinsight/ritk/issues/1236) verifies NIfTI and SEG file admission against the patient grid. [#1480](https://github.com/ryancinsight/ritk/issues/1480) covers sparse IDs in the importer and editor. [#1481](https://github.com/ryancinsight/ritk/issues/1481) groups dabs per stroke. Check rejection, selection, visibility, painting and undo with IDs 2 and 7 on the installed viewer.
- priority: feature; milestone: M-viewer-advanced

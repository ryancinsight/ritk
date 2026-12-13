<a id="RITK-SNAP-NATIVE-SEGMENTATION-001"></a>
## RITK-SNAP-NATIVE-SEGMENTATION-001 — Draw and edit label maps natively — in progress
- outcome: [minor] File → Add label selects the smallest free foreground ID. Select any foreground ID by name and color. Show or hide it without changing the paint target. Each addition and stroke has independent undo and redo. Native panes transform visible labels with the image.
- acceptance: Native tests assert overlay pixels for a known label map under every display transform, that a hidden label draws nothing, and that undo then redo restores the edited voxels.
- scope: `crates/ritk-snap/src/presentation/native_session/`, `crates/ritk-snap/src/label/`, `crates/ritk-snap/src/app/action_adapter.rs`
- next: [patch] Repeat with physical pointer input at non-default display scale. Check label targeting and history after capture loss.
- basis: 60878d06e
- [patch] [#1236](https://github.com/ryancinsight/ritk/issues/1236) verifies NIfTI and SEG file admission against the patient grid. [#1480](https://github.com/ryancinsight/ritk/issues/1480) covers sparse IDs in the importer and editor. [#1481](https://github.com/ryancinsight/ritk/issues/1481) groups dabs per stroke. [Installed tests](../gap_audit.md#installed-label-import-patch) verify row selection, cancellation, rejection and three-plane brush history in both formats.
- priority: feature; milestone: M-viewer-advanced

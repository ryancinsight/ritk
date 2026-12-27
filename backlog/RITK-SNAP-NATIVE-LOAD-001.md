<a id="RITK-SNAP-NATIVE-LOAD-001"></a>
## [minor] Browse a study while it loads

The [study design](../crates/ritk-snap/src/dicom/study_open.md) assigns discovery to RITK and presentation to the Métis loop. [#1303](https://github.com/ryancinsight/ritk/issues/1303) covers desktop import. M-viewer-compare tracks interaction. See [resource bounds](RITK-SNAP-LARGE-STUDY-001.md) for larger studies.

- [x] [minor] Publish validated UIDs through interleaved discovery, duplicate paths, identity changes and missing members. Retain early selections, linked scrolling, cancellation and retry. See the [comparison checks](../docs/manual/comparison-checklist.md).
- [x] [patch] Keep the last visible frame during panel changes. Reject late completions and partial exports. Compare streamed and parallel catalogs for 503 phantom slices, selected voxels, Escape and malformed input in [native tests](../crates/ritk-snap/src/presentation/native_session/tests/streaming.rs).
- [x] [patch] Open a CT stack and its localizers under one UID in either order. Check F4 selection, both reference lines and Basic and Strict study and series exports. Keep every derived MR view and reject ambiguous UIDs in [mixed views](../crates/ritk-snap/src/presentation/native_session/tests/streaming/mixed_views.rs).
- [x] [patch] Verify portable Windows and Mac app downloads, manual, icons and checksums for [0.6.0](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.6.0) and [0.7.0](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.7.0).
- [x] [patch] Exercise Open Study, Add Study, early selection, linked scrolling, manual alignment and cancellation in the [Windows executable](https://github.com/ryancinsight/ritk/actions/runs/51165223769). Export and reopen both profiles through the native menu. See [linked comparisons](../gap_audit.md#linked-comparisons).
- [x] [patch] Cancel both native file and folder choosers with two source panels and a pending import on [all four display paths](../docs/ritk-stable-qualification.md#asterslice-0170-desktop-consumer).
- [ ] [patch] Complete Open Study and Add Study through the macOS folder dialogs. Verify early selection and cancellation during loading. The installed comparison tests supply study paths directly.

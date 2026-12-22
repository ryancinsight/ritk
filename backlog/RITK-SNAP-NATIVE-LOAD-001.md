<a id="RITK-SNAP-NATIVE-LOAD-001"></a>
## [minor] Browse a study while it loads

AsterSlice 0.6.0 and ritk-io 0.12.0 address [#1303](https://github.com/ryancinsight/ritk/issues/1303).
The [design](../crates/ritk-snap/src/dicom/study_open.md) assigns discovery to
RITK and presentation to the existing Métis loop.

- [x] [minor] Report header counts while idle. Publish complete sets as they become available. Keep an early selection through later appends.
- [x] [minor] Keep the last image visible during a single-pane card switch. Reject late completions and block whole-study exports from a partial import.
- [x] [patch] Compare streamed and parallel catalogs for all 503 phantom slices. Verify frame changes, selected voxels, Escape and malformed input in [native tests](../crates/ritk-snap/src/presentation/native_session/tests/streaming.rs).
- [ ] [patch] Repeat Open Study, Add Study, early selection and cancellation through the installed Windows and macOS folder pickers. Record the interactive results in the [gap audit](../gap_audit.md#streaming-desktop-import).

Milestone M-viewer-compare. Resource bounds for larger studies belong to
[RITK-SNAP-LARGE-STUDY-001](RITK-SNAP-LARGE-STUDY-001.md).

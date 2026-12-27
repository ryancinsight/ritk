<a id="RITK-SNAP-NATIVE-FUSION-001"></a>
## [minor] Fuse series and read SUV natively

M-viewer-advanced builds on the [comparison controls](../docs/manual/comparison-checklist.md). The native viewer owns panel state. The [geometry and display contract](../crates/ritk-snap/src/presentation/native_session/fusion/design.md) defines the sample grid and coverage.

- [x] [patch] Verify available and withheld classic PET SUVbw with Part 10 pointer and compatibility fusion regressions.
- [x] [minor] Preserve both sources and open a [third pane](https://github.com/ryancinsight/ritk/issues/1815) at matched patient coordinates. Verify 50% blends in source display units, padding and exact high-range offsets.
- [x] [patch] Keep PET and tract imports on source panes. Clearing imports preserves fusion. Unavailable planes suppress segmentation until navigation restores a matched frame.
- [ ] [minor] Add adjustable opacity, independent secondary window controls and primary/secondary swap. Verify native Windows controls and PET SUVbw readouts against the formula and known overlay pixels.
- [ ] [minor] Normalize distinct valid frame references before spatial interpolation.

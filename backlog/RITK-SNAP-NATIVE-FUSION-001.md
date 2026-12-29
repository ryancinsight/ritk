<a id="RITK-SNAP-NATIVE-FUSION-001"></a>
## [minor] Fuse series and read SUV natively

M-viewer-advanced builds on the [comparison controls](../docs/manual/comparison-checklist.md). The native viewer owns panel state. The [geometry and display contract](../crates/ritk-snap/src/presentation/native_session/fusion/design.md) defines the sample grid and coverage.

- [x] [patch] Verify available and withheld classic PET SUVbw with Part 10 pointer and compatibility fusion regressions.
- [x] [minor] Preserve both sources and open a [third pane](https://github.com/ryancinsight/ritk/issues/1815) at matched patient coordinates. Verify 50% blends in source display units, padding and exact high-range offsets.
- [x] [patch] Keep PET and tract imports on source panes. Clearing imports preserves fusion. Unavailable planes suppress segmentation until navigation restores a matched frame.
- [x] [minor] [Open either source order](https://github.com/ryancinsight/ritk/issues/1876) from View. Set opacity, palette, threshold, secondary level and width. Restore file windows and VOI tables.
- [x] [minor] Measure [source and fused PET](https://github.com/ryancinsight/ritk/issues/1877) with explicit coverage and calibration. Verify [phase transitions](https://github.com/ryancinsight/ritk/issues/1884).
- [x] [patch] Preserve [edits during series selection](https://github.com/ryancinsight/ritk/issues/1890) and [complete measurement labels](https://github.com/ryancinsight/ritk/issues/1887) in narrow panes.
- [ ] [minor] Verify [installed controls](https://github.com/ryancinsight/ritk/issues/1878) and [CI package delivery](https://github.com/ryancinsight/ritk/issues/1880) on the integrated revision.
- [ ] [minor] Qualify [Enhanced PET fusion](https://github.com/ryancinsight/ritk/issues/1896) from selected frames and [publish the reader](https://github.com/ryancinsight/ritk/issues/1899) with the next library cohort.
- [ ] [patch] Check [routing after reversal](https://github.com/ryancinsight/ritk/issues/1897) and [label placement around obstacles](https://github.com/ryancinsight/ritk/issues/1898).
- [ ] [minor] Normalize [distinct valid frame references](https://github.com/ryancinsight/ritk/issues/1879) before spatial interpolation.
- [ ] [minor] Qualify quantitative regions for the separate [PET-folder overlay](https://github.com/ryancinsight/ritk/issues/1881).
- [ ] [minor] Recompute statistics when [moving or resizing regions](https://github.com/ryancinsight/ritk/issues/1882).

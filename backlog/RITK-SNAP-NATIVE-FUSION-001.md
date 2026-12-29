<a id="RITK-SNAP-NATIVE-FUSION-001"></a>
## [minor] Fuse series and read SUV natively

M-viewer-advanced builds on the [comparison controls](../docs/manual/comparison-checklist.md). The native viewer owns panel state. The [geometry and display contract](../crates/ritk-snap/src/presentation/native_session/fusion/design.md) defines the sample grid and coverage.

- [x] [minor] Check patient identity in both fusion paths. Preserve both sources and open a [third pane](https://github.com/ryancinsight/ritk/issues/1815) at matched patient coordinates. Verify 50% blends in source display units, padding and exact high-range offsets. Keep PET and tract imports on source panes. Clearing imports preserves fusion. Unavailable planes suppress segmentation until navigation restores a matched frame.
- [x] [minor] [Open either source order](https://github.com/ryancinsight/ritk/issues/1876) from View. Set opacity, palette, threshold, secondary level and width. Restore file windows and VOI tables.
- [x] [minor] Measure [source and fused PET](https://github.com/ryancinsight/ritk/issues/1877) using Part 10 pointer tests for coverage and missing calibration. Verify [phase transitions](https://github.com/ryancinsight/ritk/issues/1884).
- [x] [patch] Preserve [edits during series selection](https://github.com/ryancinsight/ritk/issues/1890) and [complete measurement labels](https://github.com/ryancinsight/ritk/issues/1887) in narrow panes.
- [x] [minor] Verify [installed controls](https://github.com/ryancinsight/ritk/issues/1878), [CI publication](https://github.com/ryancinsight/ritk/actions/runs/52525796196) and [fresh downloads](../docs/ritk-stable-qualification.md#asterslice-0180-interactive-fusion) of 0.18.0 at `ab92ce433`.
- [x] [minor] Bind [Enhanced PET fusion](https://github.com/ryancinsight/ritk/issues/1896) to the selected source frames. Display the chosen dimensions and retain the original grid and calibration for edited comparisons.
- [ ] [minor] Verify [open PET/CT measurements](../scripts/qualify_pet/README.md) and [the two desktop packages](https://github.com/ryancinsight/ritk/issues/1927).
- [ ] [minor] Qualify a [scanner-exported Enhanced PET pair](https://github.com/ryancinsight/ritk/issues/1929). Check [caller-supplied grids](https://github.com/ryancinsight/ritk/issues/1935) separately and [publish the reader](https://github.com/ryancinsight/ritk/issues/1899) with the next library cohort.
- [ ] [minor] Retain [Enhanced MR partner positions](https://github.com/ryancinsight/ritk/issues/1942). Distinguish malformed values from absent ones in [direct pixel](https://github.com/ryancinsight/ritk/issues/1940) and [multiframe rescale](https://github.com/ryancinsight/ritk/issues/1941) paths.
- [ ] [patch] Check [routing after reversal](https://github.com/ryancinsight/ritk/issues/1897) and [label placement around obstacles](https://github.com/ryancinsight/ritk/issues/1898).
- [ ] [minor] Normalize [distinct valid frame references](https://github.com/ryancinsight/ritk/issues/1879) before spatial interpolation.
- [ ] [minor] Qualify quantitative regions for the separate [PET-folder overlay](https://github.com/ryancinsight/ritk/issues/1881).
- [x] [minor] Recompute statistics when [moving or resizing regions](https://github.com/ryancinsight/ritk/issues/1882) in [0.19.0 source](../docs/ritk-stable-qualification.md#asterslice-0190-region-editing).

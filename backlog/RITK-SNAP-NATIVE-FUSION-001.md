<a id="RITK-SNAP-NATIVE-FUSION-001"></a>
## [minor] Fuse series and read SUV natively

M-viewer-advanced builds on the [comparison controls](../docs/manual/comparison-checklist.md). The native viewer owns panel state. The [geometry and display contract](../crates/ritk-snap/src/presentation/native_session/fusion/design.md) defines the sample grid and coverage.

- [x] [minor] Qualify [native comparison, display controls and quantitative PET regions](https://github.com/ryancinsight/ritk/issues/1293) in [the 0.18.0 packages](../docs/ritk-stable-qualification.md#asterslice-0180-interactive-fusion).
- [x] [minor] Bind [Enhanced PET fusion](https://github.com/ryancinsight/ritk/issues/1896) to the selected source frames. Display the chosen dimensions and retain the original grid and calibration for edited comparisons.
- [x] [minor] Verify [open PET/CT measurements](../scripts/qualify_pet/README.md) with full native images, displayed pixels and pointer readouts.
- [x] [minor] Verify [the two desktop packages](https://github.com/ryancinsight/ritk/issues/1927).
- [ ] [minor] Qualify a [scanner-exported Enhanced PET pair](https://github.com/ryancinsight/ritk/issues/1929). Check [caller-supplied grids](https://github.com/ryancinsight/ritk/issues/1935) separately. The [IDC scan](../scripts/qualify_pet/discovery/README.md) and [reader publication](https://github.com/ryancinsight/ritk/issues/1899) are complete.
- [ ] [minor] Retain [Enhanced MR partner positions](https://github.com/ryancinsight/ritk/issues/1942). Distinguish malformed values from absent ones in [direct pixel](https://github.com/ryancinsight/ritk/issues/1940) and [multiframe rescale](https://github.com/ryancinsight/ritk/issues/1941) paths.
- [ ] [patch] Check [routing after reversal](https://github.com/ryancinsight/ritk/issues/1897), [label placement](https://github.com/ryancinsight/ritk/issues/1898), [status width](https://github.com/ryancinsight/ritk/issues/1950) and [measurement contrast](https://github.com/ryancinsight/ritk/issues/1951).
- [ ] [minor] Normalize [distinct valid frame references](https://github.com/ryancinsight/ritk/issues/1879) before spatial interpolation.
- [ ] [minor] Qualify quantitative regions for the separate [PET-folder overlay](https://github.com/ryancinsight/ritk/issues/1881).
- [x] [minor] Recompute statistics when [moving or resizing regions](https://github.com/ryancinsight/ritk/issues/1882) in [0.19.0 source](../docs/ritk-stable-qualification.md#asterslice-0190-region-editing).

# RITK stable-release qualification record

### ritk-dicom 0.12.0 and ritk-io 0.24.0

- [x] [minor] Reproduce the [missing public APIs](https://github.com/ryancinsight/ritk/issues/1974) against ritk-dicom 0.11.0 and ritk-io 0.23.0. The [open consumer](../crates/ritk-snap/examples/qualify_pmod.rs) requires cancellation, ownership transfer and the measured results. With `--release-type minor`, cargo-semver-checks 0.51.0 passes 202 checks per package against the registry and skips 58 per package.
- [x] [minor] [CI](https://github.com/ryancinsight/ritk/actions/runs/52725840260/job/163187991372) published [ritk-dicom 0.12.0](https://crates.io/crates/ritk-dicom/0.12.0) then [ritk-io 0.24.0](https://crates.io/crates/ritk-io/0.24.0). [Both tags, archive digests, manifests and 447 source files](https://github.com/ryancinsight/ritk/issues/1974#issuecomment-8217466653) match `92804eb9b`. A fresh client with 481 registry packages reproduced the results, including the exact workspace boundary and all 126,087,192 transformed samples.

### AsterSlice 0.20.1 native DICOM admission

- [x] [patch] The [large-file change](https://github.com/ryancinsight/ritk/pull/1970) at `42c62f1ba` and the candidate reader produce identical results on macOS. Both orders now reject the 1,078-frame pair for unqualified geometry and the 1,180-frame pair for an invalid concatenation total. The [originals](../scripts/qualify_pet/pmod/README.md) remain unchanged.
- [x] [patch] At `92804eb9b` the [Windows suite](https://github.com/ryancinsight/ritk/actions/runs/52725913386) passed 2,406 viewer and I/O tests with 43 skipped plus two legacy CT tests. The [three-platform frame comparison](https://github.com/ryancinsight/ritk/actions/runs/52725917964) passed. The [app extracted from the Mac ZIP](https://github.com/ryancinsight/ritk/actions/runs/52725909090/job/163183046664) and [icon-linked Windows executable](https://github.com/ryancinsight/ritk/actions/runs/52731598949/job/163202255604) reproduced the four expected PMOD refusals without creating captures.
- [x] [patch] All four [CI-published files](https://github.com/ryancinsight/ritk/actions/runs/52735590654) match the staged files byte for byte on [fresh download](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.20.1). The [Windows receipt](https://github.com/ryancinsight/ritk/issues/1975#issuecomment-8218701832) covers the downloaded EXE digest. The freshly extracted Mac app repeated both PMOD cases. On the [five TCIA controls](../scripts/qualify_pet/README.md), four derived pairs matched all 361,248 evaluated pixels per order. The gated pair with noncoincident planes refused both orders. [Scanner-export qualification](https://github.com/ryancinsight/ritk/issues/1929) remains open.

### ritk-io 0.22.1

- [x] [patch] Reproduce [#1966](https://github.com/ryancinsight/ritk/issues/1966) with the 1,180-frame [PMOD export](https://doi.org/10.5281/zenodo.3968290). Check each member independently with [absent, invalid, matching and mismatched totals](../crates/ritk-io/src/format/dicom/multiframe/tests/pet_reference/concatenation.rs). Retain the measured values on accepted prefixes and pairs.
- [x] [patch] Compare 0.22.0 at `97592ff6b` against the patch with cargo-semver-checks 0.51.0. All 229 executed checks pass, 31 skip. The local reader suite passes 913 tests with one skipped, six doctests pass and three are ignored.
- [x] [patch] Match [CI publication](https://github.com/ryancinsight/ritk/actions/runs/52689783636/job/163106795251), tag `ritk-io-v0.22.1` and [registry archive](https://crates.io/crates/ritk-io/0.22.1) to `3299cba06`. SHA-256 `7c05b6a375b9baca37bd8bef2045ac6b34f00e2361125feba09ff764ebe67181` matches the index. A [fresh client](https://github.com/ryancinsight/ritk/issues/1966#issuecomment-8213738353) resolved 481 registry packages, matched all 126,087,192 transformed samples and reported the invalid total of one on the 1,180-frame object.

### ritk-io 0.21.0 and coordinated libraries

- [x] [patch] Preserve all 28 prior consumer versions separately from the [release map](../.github/workflows/rust-release.yml). Check the [new public types](../scripts/packaged_surface.rs) in a separate process.
- [x] [patch] Reproduce the missing positive front on `66fd6c363`. At 2 mm pitch the [public test](../crates/ritk-filter/tests/front_contract.rs) returns 0 instead of 2 mm beside the interface.
- [x] [patch] Verify that Helios Math and VTK share the same Mesh 0.14.2 registry package. A second package identity [fails qualification](https://github.com/ryancinsight/ritk/actions/runs/52593572249/job/162741030073).
- [x] [patch] On both host and native APIs, recover the exact signed distances at and between sample centres. Preserve an impassable zero-speed barrier.
- [x] [minor] Before [#1936](https://github.com/ryancinsight/ritk/pull/1936), all 24 [archive comparisons](https://github.com/ryancinsight/ritk/actions/runs/52596334976/job/162768305729) and both [physical isosurfaces](https://github.com/ryancinsight/ritk/actions/runs/52596334976/job/162750680628) passed. A separate consumer recovered the phase masks in order 0, 3, 1, 2, 0 and rejected a 39-byte budget where 40 bytes are required for compressed PET.
- [x] [minor] At `efc144c9d`, the SimpleITK sphere and six analytical line tests failed on a local Python 3.11 wheel. With separate boundary conventions all seven passed against SimpleITK 2.5.8 and all three Rust front tests passed. The maximum sphere difference fell from 1.8939818 to 0.000000477 with the original 0.0001 limit.
- [x] [minor] At `a290c9ad8`, the [24 archives](https://github.com/ryancinsight/ritk/actions/runs/52620423840/job/162833251255) and [version boundaries](https://github.com/ryancinsight/ritk/actions/runs/52620423840/job/162893073112) pass. The patch audit reported the external re-export of `redistance_sample` missing. Filter advances to 0.11 and a direct consumer on both minor lines recovered ±0.5 mm at the original import path.
- [x] [minor] The combined reader passed [8,407 Ubuntu tests](https://github.com/ryancinsight/ritk/actions/runs/52620423346/job/162908341060) with 77 skipped. The [wheel suite](https://github.com/ryancinsight/ritk/actions/runs/52620423346/job/162900900263) passed 1,406 with 37 skipped and one unexpected pass. The Mac archive consumer checked the phase masks, compressed budget and 4 and 7 mm acquired plane locations. The [Windows NVIDIA host](https://github.com/ryancinsight/atlas/actions/runs/52620476283) passed the transform checks.
- [x] [patch] All 24 [published archives](https://github.com/ryancinsight/ritk/actions/runs/52656226611/job/162966136709) match the index SHA-256 values and carry clean source revision `507b9e445`. All 24 Git tags resolve to that revision. The 2,245 files and 105 internal dependency checksums agree with local packages. The planner reports zero pending versions.
- [x] [patch] Fresh Cargo projects without patches passed the previous 28-library and current 32-library checks. With [unpinned providers](https://github.com/ryancinsight/ritk/issues/1920#issuecomment-8207066728), Helios Math, Filter, I/O and VTK resolve one Mesh 0.14.2. The [two surfaces](../scripts/packaged_surface.rs) matched −7 and −5 mm. The original `redistance_sample` import returned −0.5 and +0.5 mm with Filter 0.11.0.
- [x] [patch] The [public I/O consumer](https://github.com/ryancinsight/ritk/issues/1899#issuecomment-8207066013) preserved phase masks and 4 and 7 mm origins on synthetic Part 10 data. Lossless RLE and JPEG-LS rejected 39 bytes and accepted the required 40.

### AsterSlice open PET discovery

- [x] [patch] Reconcile the [instance audit](../scripts/qualify_pet/discovery/README.md) with 58,908,561 IDC v26 objects. Two independent reads agree on all 40 class totals. No .130 objects occur in this snapshot. The [main report](https://github.com/ryancinsight/ritk/actions/runs/52689734967) matches both local JSON outputs byte for byte.
- [ ] [minor] Qualify [an open scanner-exported pair](https://github.com/ryancinsight/ritk/issues/1929) with matched anatomy, a verified spatial reference, both fusion orders and independent uptake values.

### AsterSlice 0.20.0 Enhanced PET comparison

- [x] [minor] The 97 focused tests exercise decoded plane evidence, malformed and mixed grids, both fusion orders, pane labels and retained measurements with [reader](../crates/ritk-io/src/format/dicom/multiframe/tests/pet_reference.rs) and [desktop](../crates/ritk-snap/src/presentation/native_session/fusion/tests/enhanced.rs) tests. All passed after review, including signed half-pixel ties, loss of calibration and window edits on padding-only planes. The functional group pointer regression rejects the 32 previously admitted combinations of axis, ownership defect and selected phase.
- [x] [minor] Compare [open PET/CT](../scripts/qualify_pet/README.md) in both orders. Across five studies, 29 reconstructions match 5,568,768 activity samples. The four aligned pairs match 3,773,184 full-resolution native pixels and 2,889,984 visible capture pixels. Both orders refuse the 0.0599823 mm offset. The FDG pointer rectangle covers 256 of 256 pixel centres. SUVbw mean and maximum are 1.527 and 2.356 on PET, 1.207 and 1.537 on CT. These are lossless research derivatives of classic PET.
- [x] [minor] Compare public items against `3d69d55ac` using cargo-semver-checks 0.51.0 with matching nightly rustdoc JSON. Both ritk-io and ritk-snap passed 202 checks each, with 58 skipped each.
- [x] [minor] On [the merged revision](https://github.com/ryancinsight/ritk/commit/6085c30c25e4517f2f8f98f4ce17aa3d5f11af37), 2,406 local tests passed with 42 skipped. Thirty doctests passed and four were ignored. [Ubuntu](https://github.com/ryancinsight/ritk/actions/runs/52610295772/job/162819038175) passed 8,404 tests with 77 skipped. [Windows](https://github.com/ryancinsight/ritk/actions/runs/52610362714) passed 2,400 with 42 skipped and both standalone legacy CT cases. All eight [Windows and Mac frame comparisons against Linux](https://github.com/ryancinsight/ritk/actions/runs/52610295193) had zero differing pixels.
- [x] [minor] In [the Apple silicon package](https://github.com/ryancinsight/ritk/actions/runs/52610356786) at 1280 × 800, a 16 × 16 screen-pixel drag in the FDG blend touched 650 CT pixels or 420 PET pixels. The respective SUVbw means and maxima matched the original files at 1.358 and 2.023, 1.471 and 2.868. The RIDER source changed 76,473 image pixels between gates 1 and 2 and restored them on return. In both orders the edited pane stayed on gate 1 through maximization and resizing to 900 pixels wide. After restoring the original width, every pixel in the edited pane matched its original value.
- [x] [minor] [Windows verification](https://github.com/ryancinsight/ritk/actions/runs/52618200159) binds the tested EXE to build 52610356786 and commit `6085c30c2`. Check both phantom series, fusion controls and independent readback of Basic and Strict exports.
- [x] [minor] Match all four [CI-published files](https://github.com/ryancinsight/ritk/actions/runs/52626302818) byte for byte on [fresh download](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.20.0). Repeat both orders on the five open studies in the downloaded Mac app. The Windows executable matches the portable test receipt. [Library publication](https://github.com/ryancinsight/ritk/issues/1899) has its own release process.

- [x] [patch] In the [open PMOD study](../scripts/qualify_pet/pmod/README.md), the Mac preview rejects both fusion orders for each pair at discovery. A fresh ritk-io 0.21.0 consumer matches all 126,087,192 display samples from the first object and rejects the second object's single-member total. Neither PET object establishes scanner export.
- [x] [patch] The [Windows source build](https://github.com/ryancinsight/ritk/actions/runs/52696010333/job/163083867549) at `4cf2913c5` used workspace ritk-io 0.22.1. With `pmod=true` the job recovered 173,878,276 remaining bytes after a timeout and HTTP 504. All 461,018,269 archive bytes passed the pinned SHA-256 check. The [aggregate results](https://github.com/ryancinsight/ritk/actions/runs/52696010333/artifacts/18220027384) matched macOS. Both orders stopped at the 64 MiB discovery limit for both pairs. Neither reached registration or ROI measurement.

### AsterSlice 0.19.1 folder progress

- [x] [patch] At `09ded0095`, the [three-file test](../crates/ritk-snap/src/presentation/native_session/tests/streaming/unindexed.rs) saw just the first header. Each callback now precedes the next probe. The final stack matches the synchronous catalog, including member order.
- [x] [patch] Admit exactly two planes at the measured byte ceiling. Reduce the count or byte allowance by one and require one provisional header, a budget error and no complete stack.
- [x] [patch] On [Windows 11](https://github.com/ryancinsight/atlas/actions/runs/52532148959), 16,384 cold prefix reads took 76.853 s on one worker and 4.379 s with 24. The first fix restored linked scrolling and idle updates but missed the third-card deadline. [Overlapping opens alone](https://github.com/ryancinsight/atlas/actions/runs/52533515120) allowed the reader to probe and read all 46,202,880 bytes in order in 8.465 s. These measurements exclude parsing and rendering.
- [x] [patch] At `9695cef6d`, the [Windows 11 workstation](https://github.com/ryancinsight/atlas/actions/runs/52534434449) passed the original [16,384-file test](../scripts/qualify_study/verify.py) without deadline changes. The second series scrolled while the third was loading. Linking, idle updates, final arrival, reverse linking, realignment, cancellation, Basic and Strict export and coded CT and MR readback all passed.
- [x] [patch] On Apple silicon at `03fc1ce87`, the bundle rendered 31 distinct 1280 × 800 views including three scouts. All 1,374 source planes retained their hashes. AppKit verified both source panes and 24 comparison cells.
- [x] [patch] At `4af57602c`, the [Windows suite](https://github.com/ryancinsight/ritk/actions/runs/52545362764) passed 2,369 tests and two legacy CT checks with 40 tests skipped. All nine [browser scenarios](https://github.com/ryancinsight/ritk/actions/runs/52545376870) passed.
- [x] [patch] Verify all six [published files](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.19.1) against their digests. Both desktop apps match the [qualified builds](https://github.com/ryancinsight/ritk/actions/runs/52554247097). The installed Apple silicon app passed the 31-view and source integrity checks again.
- [x] [patch] Verify the [portable EXE](https://github.com/ryancinsight/ritk/actions/runs/52551478826) and repeat the [Windows 11 workstation test](https://github.com/ryancinsight/atlas/actions/runs/52554564720) on the public download. Build 26340 displayed the shell icon and passed mid-import navigation and cancellation, Basic and Strict export and independent readback of 409 CT and 94 MR phantom images.
- [ ] [patch] Repeat the workstation checks on Windows 10 and compare directly with RadiAnt.

### AsterSlice 0.19.0 region editing

- [x] [minor] Exercise rectangle and ellipse pointer edits, cancellation, undo, partial fusion coverage and an Enhanced PET gate without calibration. Verify both numerical labels in the comparison layout.
- [x] [minor] At `06773b9be`, the [browser scenarios](https://github.com/ryancinsight/ritk/actions/runs/52518869988) and [native captures](https://github.com/ryancinsight/ritk/actions/runs/52518757871) passed.

### AsterSlice 0.18.1 direct member selection

- [x] [patch] Open both CT grid variants and the MR reformat by file. Verify the selected paths, volumes and every pixel. Reject mixed widths within the same ordinary stack and ambiguous UID-only requests.
- [x] [patch] At `06773b9be`, the [Windows viewer and I/O suites](https://github.com/ryancinsight/ritk/actions/runs/52518873702) passed. The next package check includes the folder progress fix.

### AsterSlice 0.18.0 interactive fusion

- [x] [minor] Reproduce the missing View action and unchanged 50% blend on `062399e85`. Compare both [series orders and controls](../crates/ritk-snap/src/presentation/native_session/fusion/tests/controls.rs) with known pixels. Test hidden and closed panes, an edited grid, one-batch input, a prior user window and file table restoration.
- [x] [minor] On [Part 10 studies](../crates/ritk-snap/src/presentation/native_session/tests/pet_roi.rs), check 0.825 g/mL mean, 1.500 maximum, four admitted samples from four or eight selected pixels, excluded padding and absent calibration. Distinguish 1.250 mean and 0.250 population SD on two ellipse pixels. Confirm raw and calibrated measurements follow the four Enhanced PET phases and return to the original result.
- [x] [patch] At `c0d29bb32`, the installed Apple silicon viewer passed both live AppKit launches at 2×. Resizing passed through 960 × 680 and 900 × 640. All 24 comparison cells matched after each opacity change, inversion and restoration. The 54 focused tests passed. Nextest flagged two late stream closures on this run.
- [x] [patch] Select CT and MR with F4. Verify the eight oriented cells at 50% and 100% and both original images. Preserve edits during Home, End, F4, deferred loading, maximize and restore. Compare [complete text and painted glyphs](../crates/ritk-snap/src/presentation/native_session/tests/pet_roi/narrow.rs) for dual PET, partial overlap and unavailable calibration through 900 × 640, 960 × 680 and restoration.
- [x] [minor] At [ab92ce433](https://github.com/ryancinsight/ritk/commit/ab92ce433f1a3be8166f6d846ce6c721d7644920), strict Clippy and WASM compilation passed. Comparing each of `ritk-snap` and `ritk-io` to the pre-merge base passed 202 SemVer checks with 58 skipped. The desktop preview uses its locked reader. [Reader publication](https://github.com/ryancinsight/ritk/issues/1899) follows the library cohort.
- [x] [patch] The merged viewer passed 1,471 tests with 39 skipped locally. I/O passed 890 with one skipped. The [Linux workspace](https://github.com/ryancinsight/ritk/actions/runs/52454138462/job/162396260234) passed 8,334 with 74 skipped and all three targeted Vulkan cases.
- [x] [patch] At `72c6fe4ea` the I/O suite passed 889 selected tests with one skipped. Check 40-byte compressed outputs against a 39-byte budget and verify the resampled limit independently. Confirm the stored exclusions on phase changes. Reject transverse offsets above 0.0001 mm in both directions. Accept a common translation of all frames in a phase.
- [x] [patch] At `87e1e80b3`, View → Fusion admitted conflicting Patient IDs despite the sidebar showing two patients. Check [conflicting, blank and mixed keys](../crates/ritk-snap/src/presentation/native_session/fusion/tests/identity.rs), including opposite file order, conflicting issuers and preservation of the unmodified primary pixels on a rejected PET import.
- [x] [patch] The [installed matrix](https://github.com/ryancinsight/ritk/actions/runs/52454137329) passed 341 session tests per platform with two ignored each. Four frames on macOS and Windows each matched Linux pixel for pixel. Win32, virtual X11 and virtual Wayland exercised the five opacity steps. [Windows](https://github.com/ryancinsight/ritk/actions/runs/52454173079) passed 2,355 viewer and reader tests with 40 skipped, plus both standalone legacy CT checks.
- [x] [minor] [CI published](https://github.com/ryancinsight/ritk/actions/runs/52525796196) the [0.18.0 preview](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.18.0). Fresh public downloads of both [packages](https://github.com/ryancinsight/ritk/actions/runs/52454169140), the OCR notice and SHA256SUMS matched the four staged files byte for byte. The unsigned x64 EXE matched [portable verification](https://github.com/ryancinsight/ritk/actions/runs/52471096307). The later PDF has a separate verified checksum.
- [x] [patch] On Apple silicon the downloaded ad hoc bundle passed strict signature verification. macOS logged sandbox extension warnings on launch. All three AppKit launches exited normally. At 2× all 24 comparison cells matched their expected values at each opacity step, including both original sources. Drawing a CT/PET rectangle at 50% and changing to 75% retained mean 0.825 g/mL, maximum 1.500 and 4/8 coverage. Conflicting patient IDs produced no capture. These synthetic checks do not establish trusted signing, workstation compatibility or clinical accuracy.
- [x] [patch] The [mixed-metadata regression](https://github.com/ryancinsight/ritk/issues/1914) injected an Enhanced PET gate without a map into a classic volume in memory. The preview retained classic uptake. The [0.19.0 source](https://github.com/ryancinsight/ritk/pull/1911) reports unavailable. All 59 selected region, phase and fusion tests passed at `06773b9be`.

### AsterSlice 0.17.0 desktop consumer

- [x] [minor] Confirm both synthetic source panes and 24 oriented cells across three panes from an installed Mac executable. Verify ordinary launch, resize, Pan, inversion, restoration and orderly close at 2×. These preliminary tests used platform 0.7.0.
- [x] [patch] Reject incompatible identities, half-plane shifts and disjoint inputs. Replay calibrated source VOI, padding, high-range integer windowing and adding another acquisition. Confirm that clearing imports leaves all eight blend cells intact. On an unmatched plane reject both PET and tract layers and keep all eight cells black even with active labels. Return to the matched plane and verify the edited pixel and undo state.
- [x] [patch] Exercise the installed comparison in [X11 and Wayland](https://github.com/ryancinsight/ritk/actions/runs/52040939988/job/160909838897) and [Win32](https://github.com/ryancinsight/ritk/actions/runs/52040939988/job/160909839151) on `bba57d6b6`. The probes visit all three panes, check 24 image cells after each selection, invert only the primary, restore it and close. Each display passes file and folder cancellation separately. Both Linux displays are virtual. Windows uses targeted key messages in a disposable desktop.
- [x] [patch] Raise the native dependency floor to [metis-platform 0.7.1](https://github.com/ryancinsight/metis/actions/runs/52039703977). Its lock checksum matches the registry archive from `6f979b24`. The browser remains a separate target.
- [x] [minor] At `3568800d2`, [all three jobs and the frame comparison](https://github.com/ryancinsight/ritk/actions/runs/52047084183) passed with platform 0.7.1. The installed Apple silicon viewer passed both live launches and both picker cancellations. The locked viewer suite passed 1,439 tests with 39 skipped. The [Intel Safari job](https://github.com/ryancinsight/ritk/issues/1831) passed on an unchanged retry. Its initial missing reference picker remains under investigation.
- [x] [patch] Provision the three [digest-checked process modules](../scripts/standalone_capture_runtime.py) by sparse checkout after a [raw download failure](https://github.com/ryancinsight/ritk/issues/1833). Keep the checkout outside the evidence directory and use the offline runtime for all four manual frames.
- [x] [minor] Repeat the [installed matrix](https://github.com/ryancinsight/ritk/actions/runs/52060230247) on the 0.16.0 base with platform 0.7.1. At `e208081ef` each system passed 301 native regressions with two ignored. [Win32](https://github.com/ryancinsight/ritk/actions/runs/52060230247/job/160971410775) and [X11 and Wayland](https://github.com/ryancinsight/ritk/actions/runs/52060230247/job/160971410722) passed both installed launches and picker cancellations. Linux also rejected missing displays and unavailable Zenity and compiled WASM. The local Apple silicon installation passed both live AppKit launches and cancellations. The [hosted Mac](https://github.com/ryancinsight/ritk/actions/runs/52060230247/job/160971410820) checked captures.
- [x] [patch] Verify the [four decoded manual frames](https://github.com/ryancinsight/ritk/actions/runs/52060230247/job/160980948330). Across all three downloads, 18,432,174 same-size RGBA pixels matched the local captures byte for byte, including the synthetic images. Three Win32 images used a 1028 × 749 client. Check their 26 single-view regions, 16 source cells and 24 comparison cells in client coordinates without scaling.
- [x] [minor] Verify the [merged viewer](https://github.com/ryancinsight/ritk/commit/0f29196a8e28d07d60222a51f41ee0384cf7e9ab). The [installed matrix and frame comparison](https://github.com/ryancinsight/ritk/actions/runs/52080504087) repeated the pixel counts above. All 301 selected session tests passed on each platform with two ignored. Win32, X11 and Wayland also passed live input and picker checks on the runners. Linux compiled the separate WASM target.
- [x] [patch] Distinguish Mac window tests from captures. The [reviewed PR head](https://github.com/ryancinsight/ritk/commit/099eb6da7f9620137c0c5a7912a470fbd2763fbc) passed both local live AppKit launches and file and folder cancellation. The merge preserves the viewer sources and lock. The local display was locked during the integration replay. Only offscreen Mac results are credited to the merged revision.
- [x] [patch] Run the merged viewer suite. All 1,440 selected tests passed with 39 skipped after host load fell. The 28 coded-study and 22 capture checks passed separately. Keep the [export deadline](https://github.com/ryancinsight/ritk/issues/1843) and [linked import stall](https://github.com/ryancinsight/ritk/issues/1844) under investigation.
- [x] [patch] Keep desktop packages, signing, receiving workstations and clinical validation separate from these synthetic software checks. See [Métis #629](https://github.com/ryancinsight/metis/issues/629).

### AsterSlice 0.16.0 desktop preview

- [x] [patch] Keep the shipping decoder unchanged. The [Windows export check](https://github.com/ryancinsight/ritk/actions/runs/52465375396) preserves all 527,433,728 unmasked CT and T2 MRI samples. The [test-only mathematical reference](../scripts/qualify_study/wavelet/README.md) reproduces the independent high-precision digest on all 263,716,864 irreversible JPEG 2000 samples, with exact fallback for 55 half-integers.

- [x] [minor] Build [AsterSlice 0.16.0](https://github.com/ryancinsight/ritk/commit/cd5f977cb40d4b8d7835754e4e11a3b9bbb34826) against the integrated workspace, including the [review path](https://github.com/ryancinsight/ritk/pull/1816) and [descriptor removal](https://github.com/ryancinsight/ritk/pull/1828). Standalone registry builds of ritk-io 0.19.0 and ritk-codecs 0.10.0 predate these changes.
- [x] [minor] Export all 409 CT and 94 MRI images from independently encoded lossy and lossless JPEG 2000. Require [exact decoded values](manual/development.md#lossless-conversion-of-full-studies), fresh UIDs, retained geometry and separate clock and compression warnings. Verify that malformed compression history on the last image blocks the Chrome ZIP for both studies.
- [x] [patch] Reopen both studies and both encodings before and after conversion with the extracted, ad hoc signed Apple silicon app. All four rendered comparisons agree below the header. Run the same studies in Chrome with masking off and repeat lossy conversion with local OCR. These unmarked studies have no redactions.
- [x] [patch] Verify the [anonymization manual](manual/dicom-workflow.md#when-the-report-says-review-only), sample reports and the eight-page PDF. Compare the app’s public Rust API with 0.13.1 and 0.15.0. Each comparison passes 196 checks with 57 skipped.
- [x] [patch] Check the [portable Windows executable](https://github.com/ryancinsight/ritk/actions/runs/52052464612) against the package inventory. [Windows Server 2025](https://github.com/ryancinsight/ritk/actions/runs/52057744650) reopens the uncompressed public CT and MRI studies with masking off, automatic or reviewed. The six exports retain all 1,509 pixel payloads. These checks do not exercise lossy input on Windows.

### AsterSlice 0.13.1 desktop preview

- [x] [patch] Build on the [integrated release](https://github.com/ryancinsight/ritk/pull/1752) with the verified export report. All 30 registry libraries in the native RITK dependency tree match their latest published version numbers on 2026-12-23. This is a workspace build. Morphology 0.2.1 also includes the merged binary morphology module. The viewer, TCK and TRK are local packages.
- [x] [patch] Explain how to distinguish JPEG 2000 Lossless Only from mixed-mode encodings and check loss history even in an uncompressed file. See the [operator instructions](manual/dicom-workflow.md#if-the-image-opens-but-the-coded-export-stops).
- [x] [patch] Verify [the merged source](https://github.com/ryancinsight/ritk/commit/ca20f4a14147824ed32912b8995f423c7c9342b2) against the tested package source `251540016`. The trees match and [main CI](https://github.com/ryancinsight/ritk/actions/runs/51408916150) passed. All 223 applicable API checks against 0.13.0 and 2,260 viewer and I/O tests passed. The tools skipped 30 API checks and 40 tests.
- [x] [patch] Compare [full JPEG 2000 Lossless Only studies](manual/development.md#lossless-conversion-of-full-studies) with masking off. Native and Chrome exports each matched all 131,858,432 stored samples. The extracted Apple silicon app opened the originals, compressed inputs and coded copies. A fresh crates.io project with all 30 published dependencies repeated both exports and passed all 24 coded tests online and offline.
- [x] [patch] Check that Chrome withholds the whole ZIP when the last of 409 CT or 94 MRI images carries prior loss, reversible data under a mixed-mode UID or lossy data. All six runs displayed the [compression warning](manual/dicom-workflow.md#if-the-image-opens-but-the-coded-export-stops).
- [x] [patch] Verify the [Windows package](https://github.com/ryancinsight/ritk/actions/runs/51402304321) on [Windows Server 2025](https://github.com/ryancinsight/ritk/actions/runs/51408211679). All 503 unmarked images retained their pixel payloads in each of three modes. The reader verified geometry, new UIDs, field handling and removal of 58,455 private elements per mode.
- [x] [patch] Download all five [0.13.1 release files](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.13.1) through public links. Both apps, the seven-page manual, model attribution and [checksums](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.13.1/SHA256SUMS) match the local files and GitHub digests. The Windows executable is unsigned. The Mac app has an ad hoc signature without notarization.

### [AsterSlice 0.13.0 desktop preview](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.13.0) and ritk-io 0.19.0

- [x] [minor] Verify the [lossless coded export](manual/development.md#lossless-conversion-of-full-studies) on the two complete public phantom studies in local Chrome. Confirm the images and metadata with an independent reader.
- [x] [minor] Check the [release source](https://github.com/ryancinsight/ritk/commit/5fc395e11b0c16ca5327c184e35503eaaa86434d) against the 0.12.1 tag. AsterSlice passed all 196 applicable minor-version API checks, with 57 skipped. The preview added a field to the ritk-io result that broke existing literals and exhaustive patterns.
- [x] [minor] Check the native release library with OpenJPEG inputs and masking off. Independent pydicom readback matched every stored word and all 131,858,432 samples. The extracted Apple silicon application rendered matching frames from the original and compressed studies. Only the text overlays changed when reopening coded copies.
- [x] [minor] Verify all five public files against the local artifacts. The [Windows package](https://github.com/ryancinsight/ritk/actions/runs/51336604932) passed [six coded readbacks](https://github.com/ryancinsight/ritk/actions/runs/51342924330) on Windows Server 2025. All 409 CT and 94 MRI pixel payloads matched in each mode on unmarked studies. This checks preservation only.
- [ ] [minor] Qualify converted CT and MR copies separately with the receiving system. Verify Windows 10 and 11 and repeat the browser download on Safari.
- [x] [minor] Restore two-field results for 0.18.0 callers and separate conversion reports. On the revised code, all 196 applicable minor checks pass with 57 skipped. The [regression](../crates/ritk-io/tests/coded_study/transcode.rs) also verifies the JPEG 2000 output samples.
- [x] [major] Resolve and compile [the 28 updated libraries](../CHANGELOG.md#ritk-libraries-for-ritk-io-0190) from extracted archives in one external consumer. Require one version per package. All 24 coded study tests passed.
- [x] [patch] Preserve the public 0.59.0 registration normalization codes and check the seeded 0.6.0 model entry point during its 0.7 migration.
- [x] [patch] Verify [PR #1752](https://github.com/ryancinsight/ritk/pull/1752) on [main](https://github.com/ryancinsight/ritk/actions/runs/51361192931). The [release workflow](https://github.com/ryancinsight/ritk/actions/runs/51361193391) published all 28 versions on 2026-12-23. The [I/O archive](https://crates.io/crates/ritk-io/0.19.0) has SHA-256 `db0ae4449265bba0d9c9bd3f6deee74ef5691015555767bfedf272caea8fdb16`.
- [x] [patch] Check each index checksum against the downloaded archive. All 28 release tags and Cargo source revisions match [`290bbe617`](https://github.com/ryancinsight/ritk/commit/290bbe6172e68316fe312dfa6af57d75b3d81f2c). The original manifests and 1,794 packaged library source files match the reviewed tree.
- [x] [minor] Compare the 28 public APIs with their locked published archives. Twenty-seven pass all 229 applicable patch checks. The two model deprecation checks require a minor increment. The explicit minor comparison against 0.6.0 passes all 196 applicable checks. The corrected registration modes retain codes 0 and 1.
- [x] [patch] Compile a fresh 2024-edition project with exact crates.io dependencies on all 32 published RITK libraries and no overrides. One version of each resolves. Run [24 coded study cases](../crates/ritk-io/tests/coded_study.rs), [PNG precision](../crates/ritk-io/tests/png_precision.rs), [registration codes](../crates/ritk-registration/tests/normalization.rs) and [four seeded model tests](../crates/ritk-model/tests/seeded_state_space.rs). All 30 pass on initial resolution and again with `--locked --offline`.
- [x] [patch] Repeat with `ritk-io = "=0.19.0"` as the sole direct dependency. Its graph resolves 27 distinct RITK packages. Both public export methods accept a native CT and a native MR instance. The two-field result and the report agree on clock provenance, each copy has one file and the conversion count is zero.

For the original desktop source against `e429cd623`, cargo-semver-checks 0.49.0 treats both pre-1.0 increments
as incompatible version boundaries and skips 253 checks per package.
Forcing a minor comparison with default features found one change in ritk-io,
`constructible_struct_adds_field` for `CodedStudyExport.converted` (195 passed,
1 failed, 57 skipped). AsterSlice passed 196 with 57 skipped.

### [AsterSlice 0.12.1 desktop preview](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.12.1) and ritk-io 0.18.0 (crate unreleased)

- [x] [patch] Check the [manual](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.12.1/AsterSlice-0.12.1-Anonymization-Manual.pdf) against the coded export. Separate timing notices from failed exports and retain checks for identifiers, study membership and image geometry.
- [ ] [patch] Complete the [mask review and host checks](../backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md), including independent review of remaining identifiers and anatomy overlap. Keep the [OCR model attribution](../crates/ritk-snap/models/README.md) with redistributed weights.
- [x] [minor] Retain the 0.18.0 preview as the API baseline. Distribute the combined changes through 0.19.0.

### AsterSlice 0.10.1 Windows desktop preview

- [x] [patch] Check [detached and terminal launches](https://github.com/ryancinsight/ritk/actions/runs/51222451554), error dialogs, opt-in consoles and redirected output. The [x64 package](https://github.com/ryancinsight/ritk/actions/runs/51231341810) at `c14b60ee8` uses the GUI subsystem. The [Windows Server 2025 desktop run](https://github.com/ryancinsight/ritk/actions/runs/51235028277) exercised that exact executable.
- [x] [patch] Check the [desktop downloads](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.10.1) against SHA256SUMS. The Apple silicon app rendered both phantom studies identically to 0.10.0. The [manual](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.10.1/AsterSlice-0.10.1-User-Manual.pdf) covers console diagnostics on page 2 and anonymization on pages 7–10.
- [x] [patch] Check ritk-io and ritk-snap against 0.10.0 with cargo-semver-checks. Each passed 223 checks with 30 skipped. The registry hold and the Windows client and receiver checks below remain open.

### AsterSlice 0.10.0 desktop preview and ritk-io 0.16.0 (crate unreleased)

- [x] [minor] Verify the [desktop release](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.10.0) at `bb4c0a1d4`. All four public downloads matched the local files. The extracted Apple silicon bundle passed strict signature verification, reported 0.10.0 and rendered both public phantoms. The ad hoc signature carries no notarization.
- [x] [patch] Check [Windows registration and streaming](https://github.com/ryancinsight/ritk/actions/runs/51218923759), the [unsigned x64 package](https://github.com/ryancinsight/ritk/actions/runs/51220429128) and [portable desktop](https://github.com/ryancinsight/ritk/actions/runs/51228987538) on Windows Server 2025. The qualification commits changed only workflows and test scripts. All seven icon sizes matched the pinned Métis artwork.
- [x] [minor] Verify the [illustrated manual](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.10.0/AsterSlice-0.10.0-User-Manual.pdf). Pages 7–10 cover coded CT and MR, clock warnings and both Advanced profiles. The [independent checks](../gap_audit.md#asterslice-desktop-export-verification) include pixel, geometry, identifier and time comparisons.
- [ ] [minor] Complete [site and receiver checks](../backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md) separately. Windows 10 and 11 and a direct RadiAnt comparison remain open.
- [x] [minor] The newest registry version at preview time was 0.11.0. The 0.16.0 changes shipped in 0.19.0. API checks against the prior desktop source passed 196 checks with 57 skipped for each of ritk-io and ritk-snap.

### AsterSlice 0.7.0 desktop preview and ritk-io 0.13.0 (crate unreleased)

- [x] [minor] Keep the 0.13.0 preview out of the registry. The coordinated 0.19.0 release includes its changes.
- [x] [minor] Open a verified indexed acquisition while the rest import. Compare side by side in the [native session](../crates/ritk-snap/src/presentation/native_session/tests/streaming/linked.rs).
- [x] [patch] Check rectified CT and lower-plane ties, registration preview scrolling, failed decodes and cancellation. See the [Mac checks](../gap_audit.md#linked-comparisons).
- [x] [patch] Run [Windows viewer and I/O tests](https://github.com/ryancinsight/ritk/actions/runs/51158961369), [registration and import](https://github.com/ryancinsight/ritk/actions/runs/51157229485) and the [three-platform frame comparison](https://github.com/ryancinsight/ritk/actions/runs/51157236161) against application source `161500e7ac87`.
- [x] [patch] Exercise the [portable Windows EXE](https://github.com/ryancinsight/ritk/actions/runs/51165223769) through native dialogs, early card selection, forward and reverse linked scrolling, manual offset, Escape, and the Basic and Strict exports from pages 7–8.
- [x] [patch] Verify the [public downloads](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.7.0), icon resources and SHA-256 list. The downloaded app matches the installed Apple silicon executable. See the [release record](../gap_audit.md#linked-comparisons).

### AsterSlice 0.6.0 desktop preview and ritk-io 0.12.0 (crate unreleased)

- [x] [minor] Stream native DICOM progress and make complete series available during import. Preserve selection through appends and cancellation. See the [test record](../gap_audit.md#streaming-desktop-import).
- [x] [patch] Verify CT scout and MR reformat selection, projected slice positions, and Basic and Strict export scopes through the native session.
- [x] [patch] Verify both [desktop downloads](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.6.0), embedded icons, manual and SHA-256 list at `c103ccfaacaf`. Only the application preview is published.
- [ ] [patch] Verify the macOS system folder picker with an early switch. Windows passed in 0.7.0. Follow [the import checklist](../backlog/RITK-SNAP-NATIVE-LOAD-001.md).
- [x] [minor] Verify the combined changes in the 0.19.0 registry consumer on a fresh resolution.

### Reviewed registry versions

- [x] [patch] Compare the reviewed map at `fe9198a64` with the [planner](../.github/workflows/rust-release.yml) and [consumer](../scripts/check_packaged_geometry.py). The 13 matching and 15 registry-only entries are disjoint. Their union exactly reproduces all 28 name and version pairs. The planner selects zero pending releases on main and on `03fc1ce87`.
- [x] [patch] Compile the historical and reviewed registry consumers without path overrides. Retain the typed geometry and coded DICOM export checks.
- [x] [patch] On [66fd6c363](https://github.com/ryancinsight/ritk/actions/runs/52589708145/job/162727729658), verify all four archives and build the fresh geometry client with [Cartesian 0.6.3](https://github.com/ryancinsight/gaia/releases/tag/crate-gaia-cartesian-v0.6.3) and Aequitas 0.14.4. The [same client failed](https://github.com/ryancinsight/ritk/actions/runs/52531459151/job/162525713262) with Cartesian 0.6.2. No consumer pin is required.

### Rigid registration

- [x] [patch] Compare [registration and camera fits](../scripts/bench/rigid.py) against `062399e85`. At `deabf87f5` all 27 extracted tests and ten paired timing cases passed on Apple silicon. Successful means, landmark fits and refits requested no heap storage. The full trimmed fit still allocates.
- [x] [patch] The [Linux comparison](https://github.com/ryancinsight/ritk/actions/runs/52519072101/job/162483889377) passed before merging #1908.
- [ ] [patch] Qualify the registration 0.62.0 and spatial 0.10.1 registry consumer before publishing dependents.

### Scalar color mapping

- [x] [patch] Compare all four channel layouts at both finite extremes and at the smallest subnormal magnitudes. Check the values bracketing the first truncated display code and the all-invalid case. See the [range analysis](../gap_audit.md#scalar-display-range).

### Previous candidates

- [x] [minor] AsterSlice 0.5.0 — Add a macOS Métis surface, local study plans and reproducible review. Render standalone images in the series bar at their physical aspect ratio (#1544). Scale the cyan slice handle with display density and separate it from the grayscale ramp, orientation letters and histogram (#1546). Report both contour volumes in cm³. Validate rectified CT geometry, correct superior orientation for NIfTI and previews, and check physical margins against the distance field. Both directions of the RIRE fixture pass all eight fiducial corners within one CT slice.

- [x] [minor] ritk-io 0.11.0 — Remove Scheduled Procedure Step ID and verify its original value across files and buffers. Enhanced selection exports count and skip known protocol images, secondary captures and documents. They reject positive or unreadable burned-in flags. All 754 I/O library tests pass.

- [x] [patch] ritk-filter 0.7.1 and ritk-nifti 0.6.1 — Preserve strictly increasing distance envelope starts (#1535). Decode unsigned 16-bit intensities with calibration and labels without scaling (#1536). The distance regression compares every sample against direct nearest-point distances.

The board item [RITK-STABLE-QUALIFICATION](../backlog/ritk-stable-qualification.md) owns status and next steps; this record carries its historical evidence and the patch-by-patch sprint checklist. Record new exit receipts in the [gap audit](../gap_audit.md).

- [x] [minor] ritk-subject 0.2.0 — Reopen a sealed draft 1 subject, retain the original on a dropped edit, reject corruption and verify the committed draft 2 values.
- [x] [minor] At `6c94f643a`, repeat [transform interchange](../scripts/qualify_itk/verify.py) with the [native and browser subject checks](https://github.com/ryancinsight/ritk/actions/runs/52511918841), [Linux and Mac](https://github.com/ryancinsight/ritk/actions/runs/52511919301) and [Windows NVIDIA](https://github.com/ryancinsight/atlas/actions/runs/52511936914).
- [x] [minor] ritk-transform 0.8.0 — The [ITK golden cases](../crates/ritk-transform/tests/itk.rs) and paired CPU timings passed on Linux, [Windows NVIDIA](https://github.com/ryancinsight/atlas/actions/runs/52455766926) and macOS before merging [#1607](https://github.com/ryancinsight/ritk/pull/1607). The Windows runner belongs to Atlas. Push a reviewed Atlas branch named `qualification/ritk-transform-<full SHA>` with `.github/workflows/ritk-transform.yml` calling `ryancinsight/ritk/.github/workflows/transform-qualification.yml@<full SHA>` and that same SHA as `revision`. The [evidence check](../scripts/verify_transform_host.py) requires the matching workflow revision and successful NVIDIA discovery, release tests and 60 paired timings. Keep the transform crate outside automatic publication until the next coordinated consumer release.
- [x] [minor] ritk-model 0.7.0 — Keep the [seeded consumer](../crates/ritk-model/tests/seeded_state_space.rs) running alongside the [scan comparison](../crates/ritk-model/src/ssmmorph/state_space/scan_tests.rs) throughout 0.7.x.

- [x] [patch] For [capture optics](../gap_audit.md#capture-optics), verify a root-only JPEG model, 96 px equivalent estimate, 64 px explicit projection and rejection of invalid spans.

### Historical evidence and follow-ups

- [x] [patch] ritk-filter 0.7.1 source. Verify [physical distance](../gap_audit.md#physical-distance-transform-patch) through both public filter paths.
- [ ] [patch] Repeat the 0.7.1 consumer after the [registry compatibility fix](../gap_audit.md#clean-registry-consumer-patch) and coordinated publication.
- [x] [patch] RITK I/O 0.10.0. Decode two slices at the exact limit and reject the same study at one across six [DICOM scan routes](../gap_audit.md#dicom-candidate-count-patch).
- [x] [patch] Resolve URL 2.5.9 and the [Metis provider update](https://github.com/ryancinsight/metis/pull/589) in the viewer lock. The all-feature audit clears RUSTSEC-2026-0592 and RUSTSEC-2023-0071.
- [x] [patch] Triage all 13 unmaintained package versions and the yanked executor. Remove four maintenance findings, update the executor, and record the [owner and migration for every remaining dependency](../gap_audit.md#viewer-dependency-audit-patch).
- [ ] [patch] Reconcile and retire the outstanding unmaintained dependency versions across the independent DICOM test peer, native accessibility and font stack, Metal backend and EXR codec. Replay the unwaived all-feature audit after each migration.
- [x] [minor] Recover all three native encodings, reject ambiguous or incomplete inputs and verify signed words through pydicom and GDCM ([#1436](https://github.com/ryancinsight/ritk/pull/1436)).
- [x] [minor] Qualify opt-in repair of mixed native and Part 10 inputs, preserving protected bytes and prior corrections. Roll back malformed input without printing source names ([#1432](https://github.com/ryancinsight/ritk/issues/1432)).
- [x] [patch] Check both classic RGB precision orders, exact homogeneous samples, and rejection of missing and repeated stored precision after a valid scan (#1390).
- [x] [major] RITK I/O 0.10.0 and ritk-python 0.14.0. Check counted failure positions, identifier-free warnings, callback identity and rejected output cleanup ([#1334](https://github.com/ryancinsight/ritk/issues/1334)).
- [x] [patch] Exercise RITK I/O 0.10.0 file aliases, failed verification with and without existing output, cross-study rollback and failed removal (#1319, #1320, #1378).
- [x] [minor] **0.4.0 DICOM export.** Basic and Strict preserve the downloaded CT’s cross-series references and open the same 34-image acquisition in Chromium and the native disk reader. Windows CI covers **Anonymize → Open exported copy** for both profiles on a separate study. The retained CT is tested locally. [DICOM export qualification](../backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md) · [Windows procedure](manual/development.md#five-series-ct-initial-selection).
- [x] [minor] Published ritk-analyze 0.5.1, ritk-filter 0.6.1, ritk-io 0.9.0, ritk-metaimage 0.4.1, ritk-mgh 0.7.0 and ritk-nifti 0.5.1 from `db308af40`. All six archive checksums, version tags and fresh registry resolution passed after the [compatibility and release workflow](https://github.com/ryancinsight/ritk/actions/runs/45099368440). [Main CI](https://github.com/ryancinsight/ritk/actions/runs/45099368058) and [Python CI](https://github.com/ryancinsight/ritk/actions/runs/45099367500) passed.
- [x] [patch] The [hosted Chromium replay](https://github.com/ryancinsight/ritk/actions/runs/45111738624/job/137486577958) passed four consecutive 94-file loads on one page. Each decoded 94 × 512 × 512 voxels and matched three independent plane references. WebAssembly capacity stayed at 654,770,176 bytes before selection, after decode and after navigation on loads three and four.
- [x] [patch] All eight saved-study scenarios passed [before merge](https://github.com/ryancinsight/ritk/actions/runs/45110321950) and [on main `8550491eb`](https://github.com/ryancinsight/ritk/actions/runs/45111738624), including [native Safari](https://github.com/ryancinsight/ritk/actions/runs/45111738624/job/137486577976) and [hosted WebGPU](https://github.com/ryancinsight/ritk/actions/runs/45111738624/job/137486577964). [Rust CI](https://github.com/ryancinsight/ritk/actions/runs/45111739042) and [Python CI](https://github.com/ryancinsight/ritk/actions/runs/45111738478) passed on the same merge.
- [x] [patch] Native [Apple-silicon](https://github.com/ryancinsight/ritk/actions/runs/45125986365/job/137531685370) and [Intel Safari](https://github.com/ryancinsight/ritk/actions/runs/45125986365/job/137531685361) each verified all three raw and displayed MRI planes on main `407de02a7`. [Nine browser scenarios](https://github.com/ryancinsight/ritk/actions/runs/45125986365), [Rust CI](https://github.com/ryancinsight/ritk/actions/runs/45125985185) and [Python CI](https://github.com/ryancinsight/ritk/actions/runs/45125984845) passed.
- [ ] [patch] Attach exact-revision evidence for the local exits and this member’s [Atlas qualification criteria](https://github.com/ryancinsight/atlas/blob/17b0124a7548ad81e817284afc5cb115c1d1bc78/docs/parity/repositories.json).

- [x] [major] Accept the [DICOM frame migration](adr/0072-dicom-frame-migration.md).
- [x] [major] Hold ritk-codecs 0.9.0 and ritk-dicom 0.7.0 out of automatic publication under ADR 0072.
- [x] [major] Coordinate provider release approval for ritk-codecs 0.9.0 and ritk-dicom 0.7.0. Merging [#1505](https://github.com/ryancinsight/ritk/pull/1505) approved the cohort, and both versions reached crates.io on 2026-12-13. The clean registry consumer check stays open under 0.4.0.

- [x] [major] #1627 — Verify tensor-order indices, millimetre beam coordinates, NIfTI axis mapping and registered workspace labels. See [spatial validation](../gap_audit.md#spatial-validation-major).

- [x] [patch] Trace all 61 [stored-series phases](../gap_audit.md#stored-series-deadline) on macOS. Compare every decoded byte after 15 scalar round trips and retain the exact unsupported path and 60-second test limit.

## Patch sprint checklist

- [x] [patch] Verify ritk-png 0.6.1 RGB and grayscale codes in the [fresh registry consumer](../gap_audit.md#clean-registry-consumer-patch) and compare the public API with 0.6.0.

The [member release lanes](ritk-v1-sprint-plan.md#member-backlogs-and-version-checkpoints) identify the crates supplying these AsterSlice-numbered checkpoints. Close .0 through .9 in order and finish required .10+ work before advancing the minor. Keep added patches in the same subsection with their own exit and evidence. Prefix version numbers with the member name when recording off-cycle crate work. For every exit, record the exact revision, affected package versions, commands, fixture digest, executed tests and skips, host/build profile, results and artifact IDs in the [gap audit](../gap_audit.md).

<a id="sprint-0-4"></a>

### 0.4 · Establish the installed candidate baseline

- [x] [patch] AsterSlice 0.4.0. Check the histogram midpoint, inverse click, band and endpoint labels at fractional and subnormal scales ([#1484](https://github.com/ryancinsight/ritk/issues/1484)).
- [x] [patch] AsterSlice 0.4.0. Verify the cine cap, retained fractional timing and linked cursor through a repeated timestamp and the next scheduled frame ([#1483](https://github.com/ryancinsight/ritk/issues/1483)).
- [x] [patch] Check [sorted annotations](../gap_audit.md#sorted-annotations-patch) through CT sampling, session round-trip, overlay pixels, calibration, polygon deletion and interrupted gestures (#1462).
- [x] [patch] Verify [sorted comparisons](../gap_audit.md#sorted-comparisons-patch) across a reversed source and cyclic target, with physical anchors, cursor and reference pixels and a registered preview (#1462).
- [x] [patch] Check sorted paint, erase, undo and redo on the three [brush planes](../crates/ritk-snap/src/volume/image_order_tests.rs) (#1462).
- [x] [patch] Verify initial contrast against sorted pixel ranks, rescaled DICOM bytes and the selected comparison plane (#1283).
- [x] [patch] Compare measured counts, min, max, mean and population deviation with the displayed histogram for signed and unsigned 4 × 4 CT objects, with and without a padding range, including wholly padded slices.
- [ ] [patch] Open a windowless 12-bit radiograph and a coronal MR study on installed hosts. Verify the opening plane, contrast, and persistence of a manual adjustment.
- [x] [patch] Verify subunit PET output bytes, file LINEAR rejection, fractional drag and histogram state, and Metal MIP and VR samples (#1233, #1424).
- [x] [patch] Verify three [packaged Chrome window cases](../scripts/browser_window.py) with real DICOM files, independent RGBA references and pointer drags (#1233).
- [ ] [minor] Check SemVer and fresh registry resolution of ritk-codecs 0.9.0 followed by ritk-dicom 0.7.0 before promoting the direct decoder.
- [x] [patch] Replay the 94-file saved MRI four times in packaged Chrome at both device scales. Compare all three planes and the full memory history on loads three and four.
- [x] [patch] Check NIfTI and SEG import with a painted voxel and undo state after deferred editor initialization.
- [x] [patch] Verify selected MR echo identity after adding a study. Compare both catalog entries with direct file loads and reject duplicate positions within one echo.
- [x] [patch] Verify the Safari file picker and displayed MRI pixels on both architectures with the pinned XcodeGen archive ([saved-study matrix](https://github.com/ryancinsight/ritk/actions/runs/48938398676)).
- [x] [patch] Inspect all four retained-session captures on Linux, macOS and Windows for [#1414](https://github.com/ryancinsight/ritk/issues/1414).
- [x] [patch] Check #1308 with reverse-order MR files, a constant signal, three window presets, two wheel directions, manual pinning, key `0`, and exact rendered pixels.
- [ ] [patch] Repeat the fractional PET preset and drag on installed Windows and browser hosts.

- [ ] **0.4.0 — Baseline the release graph.** Reconcile viewer 0.4.0, I/O 0.10.0, the crates.io inventory and installed PyPI wheel. Record a first-open trace on retained CT and redistributable MRI.
- [x] [patch] The PR and release SemVer gates list all 32 published library crates, and both call the Atlas gate at `1bf5e745`.
- [x] [patch] The CHANGELOG dates the December 13 cohort that crates.io now carries.
- [ ] [patch] A clean registry consumer of the cohort resolves one version of every RITK crate but fails to build through `eunomia` 0.12.2 and `leto-ops` 0.52.0. Re-run once Eunomia or Leto ships the fix. [Receipt](../gap_audit.md#clean-registry-consumer-patch)
- [ ] **0.4.1 — Verify study admission.** Open a single file, nested extensionless folder and DICOMDIR file set. Compare SOP/series inventory and the expected 34-slice selection on the retained five-series CT when applicable. [Series check](../scripts/verify_ct_series_selection.py)
  - [x] [patch] **I/O 0.10.0** — Both named scanners preserve the SOP instance and original bytes at the exact limit, then report the declared size and ceiling one byte below it. See [the admission check](../gap_audit.md#named-dicom-admission).
  - [x] [patch] Check malformed diffusion diagnostics at catalog, native startup, series lookup and Study Open without disclosing the file or folder.
  - [x] [patch] Track C-STORE file meta through decode and reject browser exports with reconstructed sources. Verify [stale copy invalidation](../gap_audit.md#import-source-framing-patch) in Chrome.
  - [x] [patch] Require five named import results and two named repair results in the Windows job. Qualify the integrated binary for [ordinary import](adr/0073-dicom-input-framing.md), accepted on 2026-12-13.
- [ ] **0.4.2 — Verify stored scalar values.** Check packed 1-bit, signed/unsigned 16-bit words, high-bit alignment and supported integer/IEEE paths against independent stored samples. Verify cursor and window readback. [Scalar tests](../crates/ritk-snap/src/dicom/loader/tests/scalar_precision.rs)
- [ ] **0.4.3 — Verify lossless encodings.** Compare reference samples for native/DEFLATE, RLE, classic lossless JPEG and JPEG-LS across file and byte imports, the installed Python wheel and the native viewer. [Syntax coverage](../backlog/RITK-SNAP-FORMAT-VIEWER-001.md)
- [ ] **0.4.4 — Verify JPEG 2000 and HTJ2K.** Cover supported packet orders, multipart tiles and every declared HT syntax. Pin signed and 38-bit grayscale outcomes and measure error for supported lossy profiles. [Interop tests](../crates/ritk-codecs/tests/jpeg2000_interop.rs)
- [ ] **0.4.5 — Verify color and unsupported inputs.** Check RGB multiframe layout and derive the syntax/SOP/layout matrix from source. Qualify RGB JPEG-LS separate, line-interleaved and sample-interleaved scans on installed targets; verify explicit rejection of unsupported color transforms and restart intervals.
- [ ] **0.4.6 — Exercise the installed Windows process.** Verify empty launch without a console, explicit diagnostic console, redirected output and startup errors. Record the unsigned preview and separately track publisher readiness. [#1157](https://github.com/ryancinsight/ritk/pull/1157)
- [x] **0.4.7 — Replay native Tools actions.** Reopen Basic, Strict and repaired copies. Verify the CT/MR menu action generates a separate preview and discards a fit after input closure. [Windows registration workflow](../.github/workflows/asterslice-registration.yml)
  - [x] [patch] The [Windows release-build run](https://github.com/ryancinsight/ritk/actions/runs/49289662317/job/151653468739) named each check as passed: Basic and Strict copies open the same acquisition, the 94-image MRI copy reopens with identical voxels and planes, the repaired copy reopens with identical voxels, the Tools action opens a separate preview, and closing an input discards the pending fit.
- [ ] **0.4.8 — Verify browser planes and reopen.** Capture axial, coronal and sagittal pixels against reference planes for a rotated rectangular input and a real study. Record engine and revision. [Plane verifier](../scripts/verify_web_ct_planes.py)
  - [x] [patch] Rotated rectangular input, revision `f4ae19da` (merged as #1563), Chromium through Playwright, PR merge ref `81471c08`: the [browser bundle job](https://github.com/ryancinsight/ritk/actions/runs/49233879664/job/151463977678) opened the 3 × 2 × 4 synthetic study acquired sagittally. Its sagittal, axial and coronal panes matched the independent LPS voxel oracle in `scripts/metis_pixels.py` (26 oriented voxel regions) and the expected displayed bounds, and the renderer's planes matched the golden PNGs.
  - [x] [patch] Real study, same revision: the [Chromium](https://github.com/ryancinsight/ritk/actions/runs/49233879664/job/151468144677) and Firefox saved-MRI jobs reopened the 94-image MRI four times and compared the axial, coronal and sagittal screen samples with the independent [reference planes](../scripts/fixtures/mri-dir-authored-window.json). The Safari 27.2 jobs on Intel and Apple silicon compared every displayed MRI plane pixel with Chromium. The scheduled main run on Dec 12 failed these checks on `f1abb074`; later commits changed the failing areas, and the next scheduled main run should confirm the fix.
  - [ ] [patch] Run the plane verifier on the retained five-series CT locally, since that study isn't redistributable and CI can't hold it.
- [ ] **0.4.9 — Accept the baseline.** Publish the syntax/host matrix, confirm the wheel and I/O candidate identities and close the candidate regressions before 0.5.0.

<a id="sprint-0-5"></a>

- [x] [minor] Check [binary closing](../gap_audit.md#binary-closing) with the serial feature set and compare sequential, parallel and adaptive execution with lattice membership. Keep 0.3.0 outside automatic publication until qualified.

### 0.5 · Stabilize geometry, calibration and resource contracts

- [ ] **0.5.0 — Assign contract ownership.** Trace stored/physical values, grid/space, affine, feature and re-export rules from the format owners through the viewer, CLI and Python. Identify public compatibility effects.
- [x] [patch] Check all axes of `Spacing<3>` at the finite positive boundary on main. Verify that failed `try_set` calls preserve the original bits. [Tests](../crates/ritk-spatial/src/tests_spacing.rs)
- [x] [major] Accept [ADR 0070](adr/0070-checked-voxel-spacing.md) and remove both unchecked spacing writes under [#1170](https://github.com/ryancinsight/ritk/issues/1170). Verify typed rejection and finite stride boundaries.
- [x] [patch] Exclude the stale VTK 0.5.0 entry from the automatic release plan. Check that all other entries still match their publishable manifests.
- [x] [major] Publish ritk-vtk 0.6.0 and its [flat cell storage](adr/0071-flat-mesh-cell-storage.md) after Spatial 0.7.0. Both reached crates.io in the 2026-12-13 cohort approved by [#1505](https://github.com/ryancinsight/ritk/pull/1505). Downstream consumers are checked by the clean registry consumer item under 0.4.0.
- [x] [major] Coordinate the versions of dependents that share spatial types with ritk-spatial 0.7.0. They published together in the 2026-12-13 cohort approved by [#1505](https://github.com/ryancinsight/ritk/pull/1505). The clean registry consumer item under 0.4.0 tracks the normalized-cohort check.
- [ ] **0.5.1 — Verify index/world geometry.** Round-trip landmarks with nonzero origin, anisotropy, obliquity and reflection. Pin ZYX order and the LPS/RAS boundary. [Coordinate mapping tests](../crates/ritk-core/tests/coordinate_mapping.rs)
- [ ] **0.5.2 — Verify series and frame geometry.** Assert mixed-orientation rejection, gantry/irregular spacing behavior, pixel aspect, and acquired versus interpolated frame positions. [Series geometry](../crates/ritk-io/src/format/dicom/reader/tests/geometry.rs)
- [ ] **0.5.3 — Verify intensity calibration.** Preserve raw samples and declared units through per-frame rescale and real-world mappings. Compare calibrated output once before narrowing. [Calibration ticket](../backlog/RITK-DICOM-CALIBRATION-UNITS-001.md)
- [ ] **0.5.4 — Verify precision and ownership.** Pin sign, rounding, finite/NaN policy, NumPy shape/stride/lifetime and measured copy/allocation behavior for owned and borrowed buffers.
- [ ] **0.5.5 — Bound JPEG 2000 working memory.** Measure output plus coefficient, band and scratch allocations. Verify fallible reservation and documented budget errors across owned and external decoder paths. [JPEG 2000 budget finding](../gap_audit.md#RITK-J2K-TILE-ALLOCATION-001)
- [ ] **0.5.6 — Bound format reads.** Verify header, detached payload and decompression budgets with the qualified corpus, and establish per-input and aggregate limits. [Parser coverage](../backlog/RITK-GAP-2026-08-20-02.md) · [Read budget](../backlog/SEC-446-05.md)
- [ ] **0.5.7 — Verify loss-aware and atomic outputs.** Assert incompatible metadata fails before replacement, temporary output is cleaned up, and in-place repacks preserve documented bytes and metadata.
- [ ] **0.5.8 — Reconcile fixtures and provider work.** Pin public fixture source/license/checksum, keep private CT evidence by digest, and reconcile unmatched raster and rescue work with crate owners. [Fixture retention](../backlog/RITK-FIXTURE-RETENTION-001.md) · [#1147](https://github.com/ryancinsight/ritk/pull/1147)
- [ ] **0.5.9 — Accept the image contract.** Replay sample and affine round trips across front doors, supported default/optional features and measured read budgets. Close regressions before 0.6.0.

<a id="sprint-0-6"></a>

### 0.6 · Qualify conversion, study access and exports

- [ ] **0.6.0 — Set the conversion contract.** Inventory supported read, write and repack operations per format and entry point. Record exact, scoped-loss and reject behavior for sample, affine and metadata cases.
- [ ] **0.6.1 — Qualify NIfTI and NRRD.** Compare qform/sform, NIfTI-2 and 4D/gzip framing, NRRD detached data and measurement frames against NiBabel/SimpleITK where applicable. [Conversion ticket](../backlog/RITK-NRRD-NIFTI-001.md)
- [ ] **0.6.2 — Qualify scientific-volume adapters.** Verify MetaImage endian/detached data, MGH/MGZ voxel centers, Analyze header/data, MINC scaling and MRtrix MIF offsets/gradients with independent readers. [Format owners](../backlog/RITK-FORMAT-CONVERSION-001.md)
- [ ] **0.6.3 — Qualify raster, VTK and mesh conversion.** Pin bit depth, layout, direction, topology and explicit metadata loss or unsupported geometry through the exposed entry points. [Raster](../backlog/RITK-RASTER-CONVERSION-001.md) · [VTK images](../backlog/RITK-VTK-IMAGE-CONTRACT-001.md)
- [ ] **0.6.4 — Qualify DICOM conversion and editing.** Verify DICOMDIR, SOP/series identity, required attributes, allowed tag edits, source hashes and independent decoded samples. [DICOM conversion](../backlog/RITK-DICOM-CONVERSION-001.md) · [Tag tools](../backlog/RITK-SNAP-NATIVE-TAGS-001.md)
- [ ] **0.6.5 — Verify Basic and Strict header rules.** Pin claimed PS3.15 options and PS3.3 attribute requirements. Check nested remapped UID references, private attributes, neutral filenames and reported pixel/overlay treatment. [Export qualification](../backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md)
- [ ] **0.6.6 — Qualify export verification and repair.** Prove failed/incomplete copies are rejected, sources are unchanged, reports omit identifiers and repaired output independently reopens. [Verifier findings](../gap_audit.md#RITK-DICOM-VERIFY-GATE-005) · [Repair findings](../gap_audit.md#RITK-DICOM-REPAIR-STUDY-002)
- [ ] **0.6.7 — Qualify actual download and reopen.** Compare native and Chromium exports plus Safari download and extracted-folder reopen on redistributable data. Record series, three displayed planes, header checks and screenshots. [Web export verifier](../scripts/verify_web_ct_export.py)
- [ ] **0.6.8 — Qualify archive and PACS scope.** Exercise claimed ZIP, local archive and query/retrieve routes against a scoped fixture or peer. Verify series identity, deduplication and explicit cancel/failure state. [PACS](../backlog/RITK-SNAP-NATIVE-PACS-001.md)
- [ ] **0.6.9 — Accept access and data exchange.** Run M-viewer-access, installed CLI and wheel format checks, and independent study export reopen on the candidate. Close applicable blockers before 0.7.0.

<a id="sprint-0-7"></a>

### 0.7 · Verify comparison, measurement and registration

- [ ] **0.7.0 — Set the patient-space contract.** Define plane orientation, correspondence, transform direction and fixture-specific coordinate/landmark tolerances before execution.
- [ ] **0.7.1 — Verify native orientation.** Assert anterior-up axial, superior-up coronal, sagittal labels and matching pixels during wheel navigation in non-square and oblique inputs. [Comparison checklist](manual/comparison-checklist.md)
- [ ] **0.7.2 — Verify linking and alignment.** Cover rotated receiving panes, 1:1 zoom limits, reversible sync, manual anchors, cross-reference intersections and patient-space cursor correspondence in both directions.
- [ ] **0.7.3 — Finish oblique MPR.** Close adapter/session prerequisites, then verify axes, gestures, out-of-volume behavior and restored session state. [Oblique chain](../backlog/RITK-SNAP-OBLIQUE-NATIVE-001.md)
- [ ] **0.7.4 — Verify measurement tools.** Create, edit, cancel and replay length, angle, Cobb and ROI annotations. Check calibrated and pixel units, contributing samples and statistics, with rendered native and browser evidence. [Measurement units](../backlog/RITK-SNAP-MEASUREMENT-UNITS-001.md)
- [ ] **0.7.5 — Verify resampler semantics.** Compare known fixed-to-moving transforms, inverses, composition, anisotropic sampling, outside fill and image/label interpolation across viewer and canonical Rust resampling. [Viewer resampler](../crates/ritk-snap/src/registration/resample.rs)
- [ ] **0.7.6 — Verify numerical registration.** Execute known motion and data-dependent RIRE/MRI-DIR and SimpleITK cases in scope. Record landmark TRE in mm, recovery and failure/capture bounds. Account for skips. [RIRE checks](../crates/ritk-registration/tests/rire_ct_mr_rigid_test.rs) · [Python parity](../crates/ritk-python/tests/test_ct_mri_registration_parity.py)
- [ ] **0.7.7 — Prove installed Windows CT/MR comparison.** Run Tools on the paired phantom, inspect registered overlay, assert preview grid and measured landmarks, and check that source and cancellation behavior hold. [Native menu tests](../crates/ritk-snap/src/presentation/native_session/tests/registration.rs)
- [ ] **0.7.8 — Qualify latency and memory.** Measure fit, resample, render, load/cancel/reopen and peak RSS with predeclared host budgets. Replay all browser scenarios on one revision, including repeated Chromium loads and Apple-silicon/Intel Safari. [Browser CI](../.github/workflows/metis-browser-dicom.yml)
- [ ] **0.7.9 — Accept comparison.** Run M-viewer-reading and M-viewer-compare with installed artifacts. Attach landmark results and three-plane readback and close patient-space and measurement regressions before 0.8.0.

<a id="sprint-0-8"></a>

### 0.8 · Qualify advanced native workflows

- [ ] **0.8.0 — Confirm advanced scope.** Map accepted tools to native, CLI, Python or Rust entry points, dependencies, fixture IDs, reference outputs and explicit exclusions.
- [ ] **0.8.1 — Qualify filtering and morphology.** Check spacing, boundaries and dtype against analytic/SimpleITK references, then verify native preview/reset and saved settings. [Filter work](../backlog/RITK-SNAP-NATIVE-FILTERS-001.md)
- [x] [patch] Segmentation 0.6.1. Check the [binary STAPLE contract](../gap_audit.md#binary-staple-patch) in Rust and the installed Python wheel.
- [x] [patch] Segmentation 0.6.1. Check both marker flood entry points with both connectivities, both line policies and all pairs of signed zeros and their positive neighbour ([#1478](https://github.com/ryancinsight/ritk/issues/1478)).
- [x] [patch] Segmentation 0.6.1. Verify SLIC whole-boundary merge choices and convergence up to a minimum size exceeding the voxel count ([#1194](https://github.com/ryancinsight/ritk/issues/1194)).
- [ ] [major] Decide the SimpleITK 2.5.8 compatibility target and qualify saved masks, label references and unrepresentable output IDs before adopting #1474 or #1475.
- [x] [patch] Exercise the segmentation importer against matching, mirrored, displaced and sparse grids, including five external SEG files (#1236).
- [x] [patch] Exercise [sparse label history](../gap_audit.md#label-strokes-patch) with 1,000 separate edits and remapped drag, release and interruption events (#1481).
- [x] [patch] Exercise [label controls](../gap_audit.md#workstation-label-controls-patch) with sparse IDs, hidden paint rejection, both redo chords and a held brush.
- [x] [minor] Verify the [Labels menu](../gap_audit.md#labels-menu-minor) with sparse IDs, independent visibility, paging and a panel change in the same event batch.
- [x] [minor] [Create labels](../gap_audit.md#adding-labels-minor) in fresh and imported maps. Verify selection, paint, undo and redo through the File menu and keyboard.
- [x] [minor] Check [brush size](../gap_audit.md#brush-size-minor) for paint, erase and history on anisotropic acquisitions. Reject physical units on unqualified grids.
- [x] [minor] Reject absent, mixed, duplicated or conflicting [SEG references](../gap_audit.md#seg-frame-identity-minor) without mutating label history.
- [x] [patch] Check the [installer version and binary identity](../gap_audit.md#windows-installer-identity-patch) against the viewer manifest.
- [x] [patch] Exercise the [installed Windows NIfTI and SEG pickers](../gap_audit.md#installed-label-import-patch) with cancellation, matching and displaced masks and missing or mismatched SEG frames.
- [x] [patch] Verify [installed visibility and brush history](../gap_audit.md#installed-label-import-patch) on three acquired planes in both formats. Distinguish the 2-voxel and 1 mm footprints.
- [ ] [minor] For the next release after [#1505](https://github.com/ryancinsight/ritk/pull/1505), require ritk-dicom ≥0.7.1 for ritk-io 0.11.0 and repeat the duplicate-frame rejection test from a clean registry consumer.
- [x] [patch] Verify AsterSlice 0.4.0 [segmentation pixels](../gap_audit.md#segmentation-slice-overlays-patch) under 16 transforms on all axes. Check the framebuffer after brush input and reject a mismatched grid.
- [x] [patch] Check colors, activation, paint and undo after importing sparse NIfTI IDs, preserve supplied metadata and require an editable default for empty masks ([#1480](https://github.com/ryancinsight/ritk/issues/1480)).
- [ ] **0.8.2 — Qualify segmentation and RT.** Check label identity/geometry, supported SEG and RT structures, and RT Dose scaling, units and frame offsets. Document unsupported paths. [Segmentation](../backlog/RITK-SNAP-NATIVE-SEGMENTATION-001.md) · [RT](../backlog/RITK-SNAP-NATIVE-RT-001.md)
- [ ] **0.8.3 — Qualify projections and 3D.** Compare supported MIP/minIP/mean/volume rendering against named phantom readback and replay cancel and navigation. [Projection](../backlog/RITK-SNAP-NATIVE-PROJECTION-001.md) · [Volume rendering](../backlog/RITK-SNAP-NATIVE-VR-001.md)
- [ ] **0.8.4 — Qualify PET and fusion.** Verify classic timing, Enhanced PET per-frame and concatenation calibration, SUV and gate/time selection. Record fused readback and measured/interpolated provenance. [Fusion](../backlog/RITK-SNAP-NATIVE-FUSION-001.md)
- [ ] **0.8.5 — Qualify dynamic and document workflows.** Verify time-intensity curves, DSA/frame order, report/PDF/video opening and explicit unsupported-object handling. [Dynamic](../backlog/RITK-SNAP-NATIVE-DYNAMIC-001.md) · [Documents](../backlog/RITK-SNAP-NATIVE-DOCUMENTS-001.md)
- [ ] **0.8.6 — Qualify diffusion and tractography.** Check gradient and tractogram frames, reference tracks and connectome identities through owning Rust libraries and installed CLI/Python operations. [Tractogram work](../backlog/RITK-TRACTOGRAM-CONVERSION-001.md)
- [ ] **0.8.7 — Complete the Métis cutover.** Verify controls, physical inputs and session reopen. Remove eframe feature, examples and production dependencies after the ports pass. [eframe work](../backlog/RITK-SNAP-EFRAME-REMOVAL-001.md)
- [ ] **0.8.8 — Qualify manual and examples.** Capture redistributable advanced-workflow screenshots, verify limits and run examples using installed package interfaces on supported targets.
- [ ] **0.8.9 — Accept advanced workflows.** Run M-viewer-advanced capability checks and mixed installed-workflow smoke. Close runtime blockers before 0.9.0.

<a id="sprint-0-9"></a>

### 0.9 · Freeze and qualify the release channels

- [ ] **0.9.0 — Review the freeze inventory.** Record Rust APIs/features, CLI output and exit codes, Python API/stubs and ABI targets, AsterSlice controls and session formats, and migration notes under ADR 0059.
- [ ] **0.9.1 — Align release membership.** Check all 32 registry libraries across SemVer gates, pending/manual publishing and tags, including block matching, image I/O, parcellation and the held I/O path.
- [ ] **0.9.2 — Validate dependency waves.** Resolve normalized archives using isolated consumers and intended registry sources. Dry-run package order, optional/target/build edges and auto-publication triggers.
- [ ] **0.9.3 — Verify Rust and viewer source API.** Compare each registry crate against its published baseline and the viewer against its source baseline. Check public types, traits, features and migration examples.
- [ ] **0.9.4 — Qualify installed CLI.** Verify help, version, errors, exit codes, machine-readable output and conversion, registration, repack and tract command results on supported hosts.
- [ ] **0.9.5 — Qualify installed Python.** Exercise wheels and sdist across the supported Python/NumPy/host matrix, both declared abi3 and abi3t channels, and independently provisioned parity data. [Python CI](../.github/workflows/python_ci.yml) · [Release workflow](../.github/workflows/release.yml)
- [ ] **0.9.6 — Qualify installed AsterSlice.** Verify macOS and Linux packages, exact publisher subject, Authenticode timestamp, Windows EXE/MSI and clean installation. Replay Windows startup and console behavior.
- [ ] **0.9.7 — Close docs and provider gates.** Run rustdoc without new warnings, dependency and license checks, manual provenance and staged publication workflow checks. Record source and artifact hashes.
- [ ] **0.9.8 — Close correctness and replay acceptance.** Run all milestones against the same candidate. Account for each skip and use independent covered lanes for mandatory data-dependent cases.
- [ ] **0.9.9 — Accept the preview line.** Obtain release authority on the supported graph, four compatibility surfaces and rollout order. Resolve blocking 0.9.10+ iterations before beta.

<a id="sprint-1-0"></a>

### 1.0 · Cut the release

- [ ] **1.0.0-beta.1 — Approve the freeze.** Record owner approval, migration/support matrix and candidate dependency graph. Verify staged consumer installs and all package channels.
- [ ] **1.0.0-rc.1 — Replay the exact candidate.** Execute every mandatory exit on the same source, including independent DICOM validation, registry consumers and signed Windows packages. Use a fresh RC number when the candidate changes.
- [ ] **1.0.0 — Verify and release.** Record the authority decision, exact stable/tag metadata, qualified dependency-order publication, clean public installs and reopen, artifact digests and remediation paths.

# RITK Gap Audit

The `dependency-alignment` gate now reads all-feature Cargo metadata without a platform filter. The original command passed with a transitive burn-std dependency behind an optional WebAssembly edge. The revised command rejects it and preserves the clean output. See [Atlas #1038](https://github.com/ryancinsight/atlas/issues/1038).

[minor] [PET selection](https://github.com/ryancinsight/ritk/issues/1899#issuecomment-8207066013) and [Gaia unit resolution](https://github.com/ryancinsight/ritk/issues/1920#issuecomment-8207066728) pass with the [published packages](docs/ritk-stable-qualification.md#ritk-io-0210-and-coordinated-libraries). [ADR 0076](docs/adr/0076-coordinated-geometry-release.md) records the two boundary conventions. [#1953](https://github.com/ryancinsight/ritk/pull/1953) reconciled the six overlapping versions before [publication](https://github.com/ryancinsight/ritk/actions/runs/52668709324). The 30 registry archives match the index checksums and the source manifests at `97592ff6b`.

[minor] [Enhanced PET fusion](https://github.com/ryancinsight/ritk/issues/1896) checks the ordered source frames in [0.20.0](docs/ritk-stable-qualification.md#asterslice-0200-enhanced-pet-comparison). [Measured study qualification](scripts/qualify_pet/README.md) uses lossless derived objects. The RIDER checks exposed [ignored CT intercepts](https://github.com/ryancinsight/ritk/issues/1938) and [nominal plane mismatch](https://github.com/ryancinsight/ritk/issues/1939). Compare measured origins, preserve [window settings on unavailable planes](https://github.com/ryancinsight/ritk/issues/1949) and refuse [unproven multiframe partners](https://github.com/ryancinsight/ritk/issues/1942). AppKit exposed [clipped status text](https://github.com/ryancinsight/ritk/issues/1950) and [measurement contrast](https://github.com/ryancinsight/ritk/issues/1951). The [IDC v26 scan](scripts/qualify_pet/discovery/README.md) rules out this snapshot for [scanner exports](https://github.com/ryancinsight/ritk/issues/1929). [Native read limits](https://github.com/ryancinsight/ritk/issues/1965) and [reader diagnostics](docs/ritk-stable-qualification.md#ritk-io-0221) have separate checks.

[patch] [Windows 11 tracing](https://github.com/ryancinsight/atlas/actions/runs/52528252617) showed 132 bytes read per file during a silent interval after switching stacks. Discovery probed all 16,384 extensionless paths before emitting the next image. [Ordered candidate checks](docs/ritk-stable-qualification.md#asterslice-0191-folder-progress) preserve indexed membership and withhold incomplete loose stacks. On Windows, overlap only file opens, with one outstanding request per worker. The reader retains exclusive control of prefix reads, admission and cancellation. The [public 0.19.1 executable](https://github.com/ryancinsight/atlas/actions/runs/52554564720) passed the original Windows 11 deadlines. Windows 10 and direct RadiAnt comparison remain open.
[minor] [Interactive fusion and PET SUVbw](docs/ritk-stable-qualification.md#asterslice-0180-interactive-fusion) closes the fixed-blend and missing measurement paths in [#1293](https://github.com/ryancinsight/ritk/issues/1293). Review exposed lost batched input, ambiguous source order, blocked reopening, manual window leakage, discarded edits, hidden measurements at narrow widths and stale phase measurements. The [remaining reader and region work](backlog/RITK-SNAP-NATIVE-FUSION-001.md) includes separate acquisition timings and quantitative regions on imported PET overlays. The live [patient mismatch](https://github.com/ryancinsight/ritk/issues/1905) also affected [PET imports](https://github.com/ryancinsight/ritk/issues/1906). Both reject incompatible identifiers before blending. The published 0.18.0 preview retains stored padding and rejects transverse drift above 0.0001 mm within a phase. [#1914](https://github.com/ryancinsight/ritk/issues/1914) reproduced a classic calibration persisting on an unmapped Enhanced PET gate constructed in memory. The correction landed in 0.19.0 source.
[minor] [AsterSlice 0.17.0 desktop consumer](docs/ritk-stable-qualification.md#asterslice-0170-desktop-consumer) replaces duplicate Mac window ownership and Linux capture-only startup. The previous comparison rejected `--fusion`. Review found [incorrect PET display units](https://github.com/ryancinsight/ritk/issues/1817), [padding and precision loss](https://github.com/ryancinsight/ritk/issues/1818) and [automatic replacement of derived panes](https://github.com/ryancinsight/ritk/issues/1819). Synthetic Part 10 and TCK checks also guard [independent clearing](https://github.com/ryancinsight/ritk/issues/1820), [import exclusion](https://github.com/ryancinsight/ritk/issues/1822) and [label restoration](https://github.com/ryancinsight/ritk/issues/1825). A [rejection test](https://github.com/ryancinsight/ritk/issues/1836) now checks the exact failure for each incompatible study pair and both source identities. The installed probes exercise selection, restoration and cancellation. The native build requires platform 0.7.1 for initial AppKit focus. Clinical validation remains separate.
## AsterSlice 0.16.0 · [minor] [Decoded review copies](docs/ritk-stable-qualification.md#asterslice-0160-desktop-preview) match the decoded source. The [CT and MRI reference](scripts/qualify_study/wavelet/README.md) separates 42,632 decoder rounding differences from export fidelity. Prior loss still prevents delivery.

[patch] Draft 2 verification replayed draft 1 files with the wrong layout. The [migration test](crates/ritk-subject/tests/migration.rs) reproduced an encoding mismatch with a file from ab92ce433. The new comparison replays the source layout, while commits always emit draft 2.

[minor] [#1607](https://github.com/ryancinsight/ritk/pull/1607) failed to compile with the integrated live transform evaluator and ITK text writer. Both exhaustively match the five published variants. Keep optimizer descriptions separate. The [consumer regression](crates/ritk-transform/tests/itk_compatibility.rs) checks the original enum and JSON bytes plus ordered mixed records. Local 0.7.1 to 0.8.0 comparison passed 196 checks with 57 skipped. The Windows NVIDIA gate must verify the same revision through the Atlas runner before merge.

[patch] The Apple silicon loader rejected the optimized Python extension with a misaligned LINKEDIT string pool. Keeping the symbol table for ritk-python changed the string offset from 24,754,500 to 24,811,704 bytes, divisible by eight. The installed release wheel passed the mixed-layout JSON test.

## AsterSlice 0.13.0 and ritk-io 0.19.0 · coded lossless conversion
[patch] [AsterSlice 0.13.1](docs/ritk-stable-qualification.md#asterslice-0131-desktop-preview) adopts the final library report. The [manual](docs/manual/dicom-workflow.md#if-the-image-opens-but-the-coded-export-stops) distinguishes decoding for display from admission to the coded export. The lossless requirement from [PR #1749](https://github.com/ryancinsight/ritk/pull/1749) still applies to all nine additional input encodings. All 131,858,432 stored samples matched across 409 CT and 94 MRI images. See the [verification procedure](docs/manual/development.md#lossless-conversion-of-full-studies) and [0.13.1 download and export checks](docs/ritk-stable-qualification.md#asterslice-0131-desktop-preview).

[minor] At `4eb01fe4c`, the two-field export regression fails with E0027 and E0063. A [separate report](crates/ritk-io/src/format/dicom/anonymize/coded_study/design.md) preserves the original result and counts only completed conversions. The minor API comparison with `asterslice-v0.12.1` passes 196 checks with 57 skipped.

[major] Annotation 0.9.0 depends on Spatial 0.10.0. The [28 published versions](CHANGELOG.md#ritk-libraries-for-ritk-io-0190) share those types. A [registry-only build](docs/ritk-stable-qualification.md#asterslice-0130-desktop-preview-and-ritk-io-0190) resolves one version per RITK library. All 30 consumer tests pass twice, including the 24 coded study tests.

[patch] The locked archive comparison found that adding raw mutual information shifted the two published registration normalization codes. The [public integer cast](crates/ritk-registration/tests/normalization.rs) gave `[1, 2, 0]` on `76a5efedb`. The [corrected release](https://crates.io/crates/ritk-registration/0.60.0) gives `[0, 1, 2]`. Model 0.7.0 retains its deprecated seeded API for the documented migration period.

[minor] Keep [#1337](https://github.com/ryancinsight/ritk/issues/1337) open for nonclinical receiver tests. Confirm CT delivery, MRI use and timing separately. Repeat the portable checks on Windows 10 and 11 and the browser download on Safari.

## PET region edits

[patch] At 5d1beef2d the first [PET rectangle](crates/ritk-snap/src/presentation/native_session/tests/pet_roi/edits.rs) displayed the mean but lost the maximum. A single label consumed the only free strip. Check the rectangle of both glyph rows against the same obstacles before drawing. Retain independent placement for separated free areas. A move, resize or undo must read the current raw and calibrated populations.

## Direct DICOM member selection

A selected CT file could fail the library load after the desktop had opened the same stack. Grouping only by UID also merged same-grid scouts. [Mixed-view tests](crates/ritk-snap/src/presentation/native_session/tests/streaming/mixed_views.rs) now select every member and compare every pixel. A wrong width inside an ordinary stack still fails.

## AsterSlice 0.12.1 desktop qualification
[patch] The Windows menu test checked an unfinished export after five seconds. Wait on the job under the existing 60-second limit and check the resulting path and stored samples. The [Windows verifier](scripts/qualify_study/coded.py) checks the new dialog geometry, masking default and each frame prompt.

At `8f1d78363`, the [portable Windows app](https://github.com/ryancinsight/ritk/actions/runs/51245811871) passed [all six coded readbacks](https://github.com/ryancinsight/ritk/actions/runs/51252812538). Each mode preserved 409 CT and 94 MRI payloads, removed 42,945 and 15,510 private elements and renewed 411 and 96 UIDs respectively. Basic and Strict passed. These unmarked phantoms measure preservation only.

The macOS arm64 ZIP reopened with a valid ad hoc signature and reproduced CT and MRI captures. The Chrome walkthrough verified all 409 CT payloads. Both apps contained the attributed OCR weights. Repeat checks on changed binaries. The [import checklist](docs/manual/dicom-workflow.md#check-the-copy-before-import) separates a completed export with a timing notice from a failed export. Receiving-system import remains open.

## AsterSlice 0.12.1 radiograph mask margins

[patch] Integrated main `691ba1b83` with the OCR preview `e4f3f1073` at
`2ae84931f`. The original public export regression failed to recover any
background. The [design](crates/ritk-io/src/format/dicom/anonymize/text_masking.md#reducing-excess-margins-on-projection-images)
limits refinement to unflagged CR and DX after selecting all lines and stamps.

- The [MIDI-B rerun](docs/manual/development.md#midi-b-results) compares
  53,517 matched images. All 13 clear overlaps remain, with 371,697 fewer
  pixels changed. All 72 reviewed fields stay obscured. The same CT index
  is lost. The 33 unresolved short marks and one uncertain overlap remain.
- All 19 Presidio boxes stay covered. Ten grayscale controls and 72 blended
  text controls pass exact stored-pixel checks. Both photometric polarities
  are represented. The public export regression also checks unchanged
  samples, no expansion, actual recovered background and a preserved MG
  comparison. The geometry tests include the display jump boundary.
- Native nextest for ritk-io and ritk-snap passes 2,245 tests with 39
  skipped. Doctests pass 30 with four ignored. Native and wasm32 Clippy,
  formatting, dependency alignment, release builds, Chrome exports and a
  macOS MRI preview capture pass. The AsterSlice patch API comparison
  passes 223 checks with 30 skipped. A fresh registry consumer cannot
  resolve ritk-io 0.18.0. This local preview remains unreleased.
- Validate isolated names, initials and mixed-intensity ink on independent
  data with a qualified reader. Evaluate preserved tissue separately from
  background. No held-out sensitivity or clinical tissue area is established.

## Local identifier OCR and frame review

[minor] AsterSlice 0.12.0 and ritk-io 0.18.0 extend the simplified study and Advanced
menus at `bb4c0a1d4`. AsterSlice runs both models locally. The unchanged
general line-based exports remain available. See the [design](crates/ritk-io/src/format/dicom/anonymize/text_masking.md)
and [operator workflow](docs/manual/dicom-workflow.md#mask-burned-in-text).

- Before implementation a requested review finished with three images written.
  The desktop test now checks an edited first frame, cancellation during the
  second, rollback and retry through the public viewer. Chrome verifies the
  three downloaded DICOMs and no download on cancellation. Both hosts preserve
  untouched samples. A nine-sample row reduced to five screen cells exposed an
  excluded edge sample. Mapping each cell by floor and ceiling fixes it.
- A prior date parser classified two indexed measurements as dates. Tests use
  the real OCR networks, adjacent name and birth date fields and a renal
  measurement. Invalid last-frame bounds fail both delivery paths. All 19
  Presidio boxes are covered. Ten external synthetic cases on a gradient pass
  exact ink and clinical-label checks across both polarities.
- The [paired MIDI-B rerun](docs/manual/development.md#midi-b-results) used
  53,517 SHA-256-matched inputs. After inspecting both splits we refined
  measurement parsing, column separation and bitmap isolation. Repeated all
  154 series reaching the changed OCR logic or containing planar images or
  previous masks. Other series hit unchanged admission or no-candidate paths.
  Both versions return 35,763 images. There are 24/24 fully obscured patient
  blocks, down from 20 residual blocks to zero. Useful label hits fall from
  141 to 1, visible anatomy from 59 to 13. Among patient blocks alone, 13
  overlap anatomy in each version. Short reference marks remain on all 33
  returned images. No official score or independent clinical validation.
- Local macOS checks pass with `cargo fmt --all -- --check`, dependency
  alignment, Clippy on both packages and all targets with warnings denied,
  2,238 nextest passes (37 skipped), 30 doctest passes (four ignored), release
  builds for macOS and wasm32 and Chrome packaged export tests. The ad hoc
  signed app reports 0.12.0. Against `bb4c0a1d4`, the minor semver comparison
  passes 196 checks per package with 57 skipped. A fresh unpatched consumer
  cannot resolve unpublished ritk-io 0.18.0 on crates.io.
- [minor] Obtain independent review of initials, source layouts, failed
  selections and masked anatomy, including CT and MR positive examples.
  Verify Windows, Safari, large-study browser memory and receiver compatibility.
  A masked copy still requires full review.

## Opt-in masking of burned-in text

[minor] AsterSlice 0.11.0 and ritk-io 0.17.0 build on the simplified study
workflow at `a695fc174`. See the [operator steps](docs/manual/dicom-workflow.md#mask-burned-in-text)
and [detector contract](crates/ritk-io/src/format/dicom/anonymize/text_masking.md).

- On the unchanged 0.10.0 application, the menu regression retained test ink
  at pixel 727 (241 instead of 0). The same test passes through off, on and
  off with the new setting. The original three menu actions remain in place.
- Chrome exercises the coded CT and MRI switch after code review. A new review
  is required. The ZIP retains the clock warning. Independent comparisons check
  every pixel in three-image studies with a known stamp and in Basic and Strict
  exports. The native tests cover idle progress, cancellation, rollback and reopening.
- [Presidio evaluation](docs/manual/development.md#test-burned-in-text-masking)
  covers 19 of 19 labeled rectangles across four instances. Of 14,703,552 pixels,
  157,497 changed and 86,003 of those fall outside labeled boxes. Those include
  margins and other candidate text. This count cannot distinguish benign labels
  from damaged anatomy. The central half of each axis is unchanged in these fixtures.
  A separate pydicom readback confirms the counts and checks all 409 CT and 94
  MRI-DIR T2 images from the masked coded export for exact Pixel Data and image
  position, assigned ID and changed SOP Instance UID. No phantom image changed.
- Local macOS checks pass with `cargo fmt --all -- --check`, `cargo run --locked -p xtask -- dependency-alignment`,
  `cargo clippy --locked -p ritk-io -p ritk-snap --all-targets -- -D warnings`,
  `cargo nextest run --locked -p ritk-io -p ritk-snap --lib --tests --no-fail-fast`
  (2,231 passed, 36 skipped), and `cargo test --locked -p ritk-io -p ritk-snap --doc`
  (30 passed, four ignored). Native and wasm release builds pass. The packaged
  browser passes `scripts/browser_window.py` in Chrome. The local app reports
  0.11.0, verifies with codesign and captures a 1280 × 800 MRI frame.
- Against the above revision, `cargo semver-checks check-release --release-type minor`
  reports 196 passed and 57 skipped per crate. The viewer comparison uses rustdoc
  JSON generated from both locked source trees. An independent unpatched consumer
  cannot resolve unpublished ritk-io 0.17.0 on crates.io.
- [minor] The [MIDI-B evaluation](docs/manual/development.md#midi-b-results)
  at `9e5197191` finds residual text on 20 of 24 exported patient blocks.
  Among 167 planar outputs, 49 lose useful labels and 47 show visible tissue
  or contour overlap. The groups overlap on 37 images. Among 12,367 coded
  CT and MRI outputs, 15 change, including one MRI with 483 non-text signal
  pixels lost. Neither modality supplies a clear patient block for recall.
- [minor] Retest whole-block removal and preservation of useful content on
  independent examples and the official keys when available. Review anatomy
  with a qualified reader. Check Windows, Safari and receiver compatibility.
  Masked images are unsuitable wherever original image values are mandatory.
  No clinical clearance, registry release or distribution is implied.

## AsterSlice 0.10.1 desktop launch

[patch] The [portable test](https://github.com/ryancinsight/ritk/actions/runs/51235028277) used the same SHA-256 as the [released executable](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.10.1). It exercised opening and scrolling during import, linking, cancellation and reloading exported copies on Windows Server 2025. All 409 CT and 94 MR coded payloads matched. Basic and Strict each preserved all 409 CT payloads. Windows 10, Windows 11 and a direct RadiAnt comparison remain open.

## AsterSlice desktop export verification

[patch] The first Windows comparison read the MR source before the 1004 × 704 client finished repainting. Its series card was already visible but the first image began at x=270 instead of x=276. The [desktop check](scripts/qualify_study/manual.py) now waits for both pane boundaries on source and reopen. It compares the same three image regions byte for byte. The [coded check](scripts/qualify_study/coded.py) also reads every file independently. All 409 CT and 94 MR pixel payloads matched, with 42,945 CT and 15,510 MR private elements removed from the public samples.

A cold Windows run spent 19m44s compiling standalone tests before rebuilding dependencies for the desktop. Independent jobs now keep separate caches and the existing deadlines. Packaging builds the pinned Métis CLI in a prerequisite job. [Desktop checks](docs/ritk-stable-qualification.md) cover the portable executable and the extracted Mac app.

## Study date and time provenance

[minor] AsterSlice 0.10.0 and ritk-io 0.16.0 on the 0.9.0 preview. [Decision](crates/ritk-io/src/format/dicom/anonymize/coded_study/design.md) · [Standards and operator steps](docs/manual/dicom-workflow.md#standards-and-guidelines-behind-the-checks).

- The earlier coded profile stopped when one study field was uniformly unknown. The new file and buffer regressions distinguish true midnight from a local substitute, reject mixed presence and invalid fields, verify the temporal marker and check rollback. A second regression caught an inherited UNMODIFIED assertion despite other cleared times.
- Both public phantoms already declare modified temporal information. Chrome shows a warning, reopens 409 CT and 94 MR images and preserves all stored payloads, study fields and spatial positions in independent pydicom comparisons. Separate exercises check unflagged clocks, the flagged download, missing date and time, and blocked partial input.
- Local checks pass for the 0.10.0 changes on `6bb6c6a94`. Formatting, Clippy with warnings denied, 2,221 nextest cases (36 skipped), 30 doctests (four ignored), native and browser release builds and the Chromium window test ran. The integrated branch at `686c4b9bd` passed the same checks. See the commands below.
- Review reproduced a stale desktop manifest against the 0.10.0 executable. The CLI identity test now compares the package version to the desktop manifest. It failed before the manifest correction and passes after it. Workspace dependency alignment passes. An outside consumer cannot resolve unpublished ritk-io 0.16.0 on crates.io.
- Review found that boxing a rewrite error masked the specific coded failure on disk. Both public export paths now report the same error for an invalid second image. Regression checks also compare the specific rejected field, parse cause, import progress and restored samples. The linked phantom exercise drives idle events with stall and total time bounds.
- Hosted Linux exceeded 60 seconds on full CT and MRI readback at `be7e8815a`. Local sampling identified decoding and histogram loops. Optimizing ritk-codecs and ritk-snap in the test profile reduced isolated readback from 26.01 to 10.49 seconds on Apple silicon. The test still compares all 131,858,432 voxels under the same deadline.
- The receiver must approve any substitute for the intended use. The original timing requirement remains unmet for these copies. Windows 10 and 11, Safari, independent CT and MRI receiver tests and the registry consumer remain open.

## Coded CT and MRI anonymization

[minor] AsterSlice 0.9.0 and ritk-io 0.15.0, local candidate on `7e3617e8f`. See the [source policy](crates/ritk-io/src/format/dicom/anonymize/coded_study/design.md) and [operator manual](docs/manual/dicom-workflow.md).

- The previous preview rejected a public MR Image Storage object without CT rescale fields. Its first menu command ran Basic. It also rejected a single malformed AS, and a later frame-count read could fail even after catalog admission. Regressions exercise the actual menu, scan, disk, byte-buffer and reopen paths. Strict Part 10 and general profile checks still reject the malformed age.
- Explicit zero-frame standalone overlay descriptors without data blocked import. The compatible viewer omits those descriptors from its working dataset. Payload-bearing or embedded groups retain normal checks. Original buffers remain unchanged.
- The direct reconstruction path charged the same moved volume twice. A two-plane example required 208 bytes against a 160-byte bound. Tests cover exact admission and one byte less, including independently rounded frame and volume masks.
- Native reopen compares 107,216,896 CT and 24,641,536 MRI voxel bit patterns. Chrome exports and reopens 409 CT and 94 MR images. Independent pydicom comparisons check all payloads, study clocks, positions and codes. Packaged Chrome tests cover editing, cancellation, malformed metadata, blocked downloads and the Advanced commands.
- `cargo fmt --all -- --check` and `cargo clippy --locked -p ritk-io -p ritk-snap --lib --tests --no-deps -- -D warnings` pass. `cargo nextest run --locked -p ritk-io -p ritk-snap --lib --tests --no-fail-fast -j 4` passes 2,216 with 36 skipped. Doctests pass 30 with four ignored. Apple silicon and wasm32 release builds pass. The locally signed app opens the public phantom.
- An independent registry consumer cannot resolve the unpublished ritk-io 0.15.0. Windows, Safari, release checks and receiver qualification remain open. No device import or clinical clearance follows from these checks. Case-specific review stays outside the repository.

## Coded export qualification

- [x] [minor] Confirm, edit or cancel one assigned code. Check automatic modality selection and reopen both [409-image CT and 94-image MRI examples](docs/manual/dicom-workflow.md#reopen-and-check-the-copy).
- [x] [minor] Check the five permitted encodings, reject prohibited encodings, and withhold a full selection for an unrecoverable field, invalid or partly missing study date or time, inconsistent study or positive annotation flag. [Public API tests](crates/ritk-io/tests/coded_study.rs).
- [x] [patch] Check removal of descriptions duplicated inside procedure code sequences and preserved lossless pixels. [Packaged browser test](scripts/browser_anonymization.py).
- [x] [patch] Reject partial or embedded overlay data during import. Verify that one structurally isolated unreadable age and an explicitly empty standalone overlay leave source bytes intact. Exercise the frame-count read and a strict readback.
- [x] [patch] Verify the directly decoded buffer fits exactly at its declared budget, with and without packed masks. Reject one byte below it.
- [x] [minor] Verify [date and time substitutions](crates/ritk-io/tests/coded_study/clock.rs) in files and buffers. Check the ZIP name, prior modification warning, real midnight and partial clock rejection.

## Viewer encoding evidence

- [x] [patch] Default scalar and RGB multiframe tests assert displayed RGBA values. The optional `independent_lossless_mr_encodings` test compares file and byte loading of pydicom’s RLE, JPEG-LS and JPEG 2000 MR encodings with every reference voxel and the complete axial frame.
- [x] [patch] The grayscale JPEG-LS codec matches all 450 samples of pydicom's 8-bit and all 500 samples of its 16-bit near-lossless fixtures. The default codec test pins an independently decoded two-band scan at NEAR 0 and 2 in both directions. Interleaved RGB JPEG-LS remains unsupported.
- [x] [patch] Extensionless scalar studies cover packed native frames, native integer and IEEE floating-point pixels, retired big-endian words, byte-padded binary RLE, per-frame uncompressed/DEFLATE packing, and the exact 38-bit grayscale JPEG 2000 cursor and window. See the [scalar import regressions](crates/ritk-snap/src/dicom/loader/tests/scalar_precision.rs) and [workflow limits](docs/manual/viewer.md).
- [x] [patch] Independent JPEG 2000 and HTJ2K frames cover all five packet orders, header packing, coding overrides and multi-part tiles. File and byte import cover all three HTJ2K transfer syntaxes, signed coefficients and 38-bit source values. The multi-frame writer emits all three HT syntaxes.
- [x] [patch] The Python CI [syntax matrix](crates/ritk-python/tests/test_dicom_syntax_matrix.py) compares `read_image` with GDCM for 18 grayscale cases: implicit, explicit and big-endian native, DEFLATE, RLE, baseline and 12-bit extended JPEG, lossless JPEG SV1, JPEG-LS lossless and near-lossless, JPEG 2000 lossless and lossy (including signed CT) and all three HTJ2K syntaxes. Lossless cases are exact; lossy cases stay within one stored unit. A separate case pins the #1526 sign-conflict policy against GDCM. Lossless JPEG .57, encapsulated uncompressed, deflated frames, JPEG XL and color inputs still lack an independent comparison.

## Viewer integration evidence

- [x] [major] Verify DICOM geometry, file round trips, activity by SOP class and SUV pixel units.
- [x] [major] Quantify Enhanced PET with the declared mapping and frame activity. Select temporal and gated volumes within one object.
- [x] [minor] Verify Enhanced PET concatenation order, geometry, per-frame SUV and measured, interpolated or edge-copied plane labels.
- [x] [patch] Verify interior-plane interpolation between complete concatenation members.
- [x] [patch] Resolve one published Aequitas 0.5.0 and Eunomia 0.12.1 in the public compatibility candidate.

## AsterSlice 0.4.0 export evidence

- [x] [patch] Export Basic and Strict copies of the downloaded MRI-DIR T2 phantom. All 94 source files match their original Git objects. Both copies preserve stored bytes, all 24,641,536 decoded samples and nested SOP relationships. [Reproduction](docs/manual/development.md#export-a-de-identified-study-or-series).
- [x] [patch] Open the source and both exported sets of 94 files in Chromium. Compare all three displayed image regions and inspect the Strict screenshot. [User manual](docs/manual/dicom-workflow.md#export-and-verify-a-strict-dicom-copy).
- [x] [minor] The Windows acceptance test reopens the verified Strict copy from the menu, compares the volume and presented image pixels, and rejects stale destinations. [Native tests](crates/ritk-snap/src/presentation/native_session/tests/anonymize/exported_copy.rs) · [Windows execution at 65a6d56f2](https://github.com/ryancinsight/ritk/actions/runs/45231092541/job/137891061990).
- [x] [patch] Export the retained 303-instance CT locally with both profiles. All 101 references between its five series resolve to the correct exported instances. Repeating with source SOP UIDs in filenames yields the same numbered output layout. The web viewer reopened all five series and matched all three views of the selected 67-image acquisition.
- [x] [minor] Stabilize default selection across Basic and Strict. On all three local catalogs the native disk loader and packaged Chromium opened series 2 (34 images) after rejecting series 1 (2 images). The native check matches all 8,912,896 voxels and three rendered planes. The browser check matches the three displayed regions. [Manual](docs/manual/dicom-workflow.md#export-and-verify-a-strict-dicom-copy) · [Repeat the checks](docs/manual/development.md#five-series-ct-initial-selection).
- [x] [patch] At `a9254733d`, Windows opened Basic and Strict through the Anonymize menu on a separate two-series study with missing Series Numbers and distinct pixel values. It also passed the unreadable-first and explicit-selection tests. All 6,659 executed Windows tests and nine hosted browser scenarios passed. The downloaded CT was exercised locally on macOS in Chromium and the native disk reader. [Windows test run](https://github.com/ryancinsight/ritk/actions/runs/45271498317/job/138032631607) · [Browser results](https://github.com/ryancinsight/ritk/actions/runs/45271503549).
- [x] [patch] Select the retained CT’s parent folder once through the web toolbar. Its nested 303 extensionless DICOM images open as five series with 34 initial slices. The same toolbar command opens fresh Basic and Strict folders with matching pixels in all three displayed planes. The refreshed in-app viewer opens all 94 MRI slices by folder. Shift-click opens an individual MRI instance. [User manual](docs/manual/viewer.md#launch-and-open-a-study).
- [x] [minor] Export both profiles through the Chromium Anonymize menu from the private five-series CT folder. Check 303 neutral names, 101 internal references, distinct UID sets, all 79,518,234 decoded samples, and the three initial displayed planes after both immediate reopen and extracted-folder reopen. [Local regression](scripts/verify_web_ct_export.py).
- [x] [patch] Open both Chromium-created CT downloads with the native disk reader. The original and both copies agree on the five-series inventory, initial acquisition, all 8,912,896 selected voxels, spatial geometry and three rendered planes. Windows CI separately passes the native menu tests. [Windows results](https://github.com/ryancinsight/ritk/actions/runs/45285847507/job/138082280584).

## Earlier coded CT anonymization

[minor] AsterSlice 0.8.0 and ritk-io 0.14.0. Local candidate on `727bb87c6`, following the 0.7.0 Windows qualification changes. See the [acceptance checklist](backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md) and [CT policy](crates/ritk-io/src/format/dicom/anonymize/coded_study/mod.rs).

- The original browser lacked the coded export. The menu regression timed out awaiting a download on 0.7.0. A second regression detected retained Procedure Code Sequence content. The candidate removes the complete optional procedure and scheduling sequences, retaining technical codes. The [browser scenario](scripts/browser_anonymization.py) checks editing, cancellation, ZIP contents, re-opening and rejection.
- The complete public MRI-DIR CT passes through the local Chromium bundle. An independent reader matches all 409 stored pixel payloads. The [native test](crates/ritk-snap/src/presentation/native_session/tests/anonymize/exported_copy.rs) reopens 409 × 512 × 512 samples and checks every bit pattern. A malformed age or missing Study Time prevents delivery of the selected set. The program cannot establish that an operator selected every source instance or that identifying pixels are absent.
- `cargo fmt --all -- --check` and `cargo clippy --locked -p ritk-io -p ritk-snap --lib --tests --no-deps -- -D warnings` pass. `cargo nextest run --locked -p ritk-io -p ritk-snap --lib --tests --no-fail-fast -j 4` passes 2,209 with 36 skipped. Doctests pass 30 with four ignored. Local release builds pass for Apple silicon and wasm32. The packaged browser test and the Mac executable's phantom capture pass.
- The preview lacks Windows picker, Safari, receiving-system and release qualification. An independent consumer requesting exactly ritk-io 0.14.0 cannot resolve it on crates.io. No publication or device import took place. Keep case-specific review outside the repository.

## Linked comparisons

[minor] [AsterSlice 0.7.0 desktop preview](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.7.0), application `161500e7ac87` based on `891dad7d7`. The [Windows package](https://github.com/ryancinsight/ritk/actions/runs/51157223522), Mac app and nine-page PDF match the public SHA-256 list. The downloaded Mac binary matches the installed app. All seven EXE icons match the pinned artwork. See the [design](crates/ritk-snap/src/dicom/study_open.md) and [checklist](docs/manual/comparison-checklist.md).

- The old picker discarded the active volume. A failed worker left permanent progress. The indexed reader delayed a complete interleaved UID. [Native regressions](crates/ritk-snap/src/presentation/native_session/tests/streaming/) check exact membership, early scrolling, retained buffers, independent publication, cancellation, retry and the final catalog. A missing index member prevents publication.
- A corrected CT grid was rejected for original table shear. Tilted planes at exact midpoints could select the upper neighbor. [Plane tests](crates/ritk-snap/src/geometry/patient_stack/tests.rs) check expanded extents, shifted origin, cursor, reformats, rejected metadata and lower ties. Four CT steps of 0.625 mm map to one MR step of 2.5 mm and back in MRI-DIR.
- Local Mac runs check real DICOMDIR import both with controlled headers and at normal speed. Early wheel and keyboard input changes the linked images, preserves position through the final append and works from a manually linked registration preview. Each card produces a distinct installed-app capture. Source hashes match. This checks navigation, without qualifying registration accuracy.
- `cargo nextest run --locked -p ritk-io -p ritk-snap --lib --tests --no-fail-fast` passes 2,203 tests with 36 skipped. Doctests pass 30 with four ignored. Workspace formatting, Clippy with warnings denied and the wasm32 viewer library check pass. Against the published desktop source `c103ccfaacaf`, `cargo semver-checks check-release --release-type minor` passes 196 checks per library with 57 skipped. A fresh registry consumer cannot resolve unpublished ritk-io 0.13.0. The Atlas planner rejects the old ritk-io 0.11.0 entry against this manifest, so the desktop integration removes it from the automatic release list.
- [Windows](https://github.com/ryancinsight/ritk/actions/runs/51158961369) passes 2,200 tests with 36 skipped and two separately selected GDCM cases. [Release mode](https://github.com/ryancinsight/ritk/actions/runs/51157229485) passes all 24 streaming regressions. Four [reference frames](https://github.com/ryancinsight/ritk/actions/runs/51157236161) match across Windows, macOS and Linux. [Server 2025 x64](https://github.com/ryancinsight/ritk/actions/runs/51165223769) runs the standalone EXE through six common dialogs. The driver waits for a new header after the first switch. Linked motion at 680 images survives idle progress to 788 and the last card at 16,393. Manual offset, Escape and reopening Basic and Strict copies pass. Each profile preserves all 409 CT payloads, removes 42,945 private elements and renews 411 UIDs. Windows 10 and 11 and the Mac system dialogs remain untested.

## Streaming desktop import

[minor] AsterSlice 0.6.0 and ritk-io 0.12.0, desktop build `c103ccfaacaf` on `b99772b7917f`. [Issue #1303](https://github.com/ryancinsight/ritk/issues/1303).

- Idle ticks show nine header changes through three series and two patients. Regional and full renders agree. The 94 MR and 409 CT images match parallel discovery. Interleaved files never expose a prefix. Selection, voxels and histogram bins survive appends. Incomplete imports block study export.
- The [mixed-view regressions](crates/ritk-snap/src/presentation/native_session/tests/streaming/mixed_views.rs) separate CT scouts and derived MR views, including a same-grid scout previously mixed into the volume. Scrolling moves its reference line from 7/12 to 5/12 of the scout height. Both export profiles preserve both groups. A scout-only export reopens one image.
- The [0.6.0 manual](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.6.0/AsterSlice-0.6.0-User-Manual.pdf) exercise preserves 409 pixel payloads per profile and removes 42,945 private elements. Check pixels and metadata before sharing.
- The desktop revision passes 2,189 tests, rising to 2,191 with two follow-ups and 36 skipped. All five mixed-view tests fail before the fix. Formatting, Clippy, wasm32, 30 doctests and 196 minor API checks per library pass. A fresh consumer cannot resolve unpublished ritk-io 0.12.0. [Windows tests](https://github.com/ryancinsight/ritk/actions/runs/51129559882) and [packaging](https://github.com/ryancinsight/ritk/actions/runs/51129431884) pass after building locked MSVC first. The [public packages](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.6.0) match local checksums. The EXE has seven icon sizes, requires the Visual C++ runtime and is unsigned. The Mac app uses ad hoc signing. Python and crate publishing were skipped.

## [minor] AsterSlice 0.5.0

Add a macOS Métis surface, local study plans and reproducible review. Render standalone images in the series bar at their physical aspect ratio (#1544). Scale the cyan slice handle with display density and separate it from the grayscale ramp, orientation letters and histogram (#1546). Report both contour volumes in cm³. Validate rectified CT geometry, correct superior orientation for NIfTI and previews, and check physical margins against the distance field. Both directions of the RIRE fixture pass all eight fiducial corners within one CT slice. Require case-specific registration, contour and pixel privacy review. The local macOS run covers 1,224 viewer tests. Eight external-fixture tests remain unrun. Release planning is held at #1547.

## [minor] ritk-io 0.11.0

Remove Scheduled Procedure Step ID and verify its original value across files and buffers. Enhanced selection exports count and skip known protocol images, secondary captures and documents. They reject positive or unreadable burned-in flags. All 754 I/O library tests pass. Manual inspection is still required for embedded text. Track wider confidentiality work in #1338 and #1363.

## Stored-series deadline

The [Linux timeout](https://github.com/ryancinsight/ritk/actions/runs/51217177813/job/158202624690) did not identify a fixture. The stored-series round trip now emits each relative fixture path and the start and end of decode, materialization, reconstruction and byte comparison. A killed process leaves the last open span in nextest output. On macOS, 16 reads and 15 complete round trips finished within the original limit. The one rejected input is RGB24. The historical cause remains unknown.

## ritk-nifti 0.6.1 [patch]

Decode unsigned 16-bit intensities with calibration and labels without scaling (#1536). Keep these versions outside the automatic publication cohort pending registry qualification.

## Physical distance transform [patch]

On `9a7a74775`, four of six [public regressions](crates/ritk-filter/tests/distance_envelope.rs) fail. The three sites in [#1535](https://github.com/ryancinsight/ritk/issues/1535) give squared distances 15.21, 25.29 and 26.01 mm² at the origin. Two equal start indices leave the second site active, moving the voxel outside a 5 mm expansion. Compare competing costs at the nearest sample and keep strictly increasing winning indices. The result is 3.9 mm.

Both measures now agree with direct enumeration across six permutations, adjacent spacings, storage ties, all 255 nonempty cube masks and a partial task group. For uniform masks SimpleITK 2.5.8 returns the maximum finite pixel value in squared mode and its signed square root otherwise. All 1,239 package tests and four executed doctests pass. Eleven doctests are ignored. The fresh registry consumer of 0.7.0 stops at the Leto bound below. Stage 0.7.1 separately from the published cohort.

## Import source framing [patch]

In [#1443](https://github.com/ryancinsight/ritk/pull/1443) C-STORE synthesized file meta but reported it as original both before and after decoding. The direct Part 10 and C-STORE routes now keep identical pixels and distinct origins through decode.

In Chrome, the packaged viewer offered a ZIP in all four negative cases. Basic and Strict exports of mixed studies, and Strict exports of mixed or native series now produce zero downloads and no reusable copy. Valid originals and restored preambles retain pixel bytes, remap the SOP instance and anonymize the patient ID. These checks do not qualify other browsers or the installed viewer.

Startup and Study Open previously included a source path in the error for a malformed acquisition. Framed and bare fixtures now reject a nonfinite b-value. A direction with one component instead of three reports the malformed attribute without identifying the synthetic folder or file. The live viewer remains unloaded. Explicit unknown-series lookup retains its caller-supplied identifier.

## Clean registry consumer [patch]

[patch] [#1917](https://github.com/ryancinsight/ritk/issues/1917) — At `fe9198a64`, [planning stopped](https://github.com/ryancinsight/ritk/actions/runs/52529559651) because fifteen versions differed from their manifests. The [independent clients](docs/ritk-stable-qualification.md#reviewed-registry-versions) now verify all 28 published pairs and the four packaged libraries. [Cartesian 0.6.3](https://github.com/ryancinsight/gaia/pull/470) resolves [#1920](https://github.com/ryancinsight/ritk/issues/1920).

On December 13, 2026 the coordinated cohort reached crates.io: `ritk-spatial` 0.7.0, `ritk-codecs` 0.9.0, `ritk-dicom` 0.7.0, `ritk-io` 0.10.0, `ritk-vtk` 0.6.0 and their dependents. A clean consumer that depends only on those five registry versions resolves one version of each of the 27 RITK crates in its graph, so 0.6 and 0.7 spatial types never mix. That graph failed in leto-ops 0.52.0 with Eunomia 0.12.2 (E0277) and passed with 0.12.1.

For [#1219](https://github.com/ryancinsight/ritk/issues/1219) main `4feda4cf5` rejects RGB16. The [reader test](crates/ritk-io/tests/png_precision.rs) on ritk-png 0.6.1 compares 196,608 channel codes and mixed-depth order exactly. A clean unpacked archive without Cargo.lock or overrides passes the same test against registry Spatial and Image 0.9.0, leto-ops 0.56.1 and Eunomia 0.13.13, then again locked. The 0.6.0 to 0.6.1 Rustdoc comparison passes 223 checks and skips 30.

## Windows installer identity [patch]

On `f1f837b1`, the package declares 0.3.0 while the executable reports 0.4.0. [The installer test](scripts/tests/test_aster_package.py) fails before packaging. Use the same 0.4.0 manifest as [#1157](https://github.com/ryancinsight/ritk/pull/1157). Keep signing and launch policy separate. The [0.4.0 package](https://github.com/ryancinsight/ritk/actions/runs/49098911121) on `76c6a134` matches the tree merged in [#1521](https://github.com/ryancinsight/ritk/pull/1521).

## Installed label import [patch]

For [#1480](https://github.com/ryancinsight/ritk/issues/1480), the [Windows Server 2025 run](https://github.com/ryancinsight/ritk/actions/runs/49101273635) installs the unsigned MSI on build 26100 at 96 DPI. It verifies registration and the installed executable SHA-256 `8948cea5167bae99337cddc76e86b8d4e06c39faf8258898921dd9461d71bfff` and removes the product. The [driver and generator](https://github.com/ryancinsight/ritk/tree/aa2bc50adf4e46edb8cb3b256525353bd49542f3/scripts/qualify_picker) use process-scoped window messages, native common dialogs and synthetic data.

- NIfTI displays IDs 2 and 7 with 2 active. Binary SEG displays IDs 1 and 2 with 1 active. Select the second entry by row in each viewer.
- Cancel before and after import. A one-column (0.5 mm) shift in either format fails the geometry check. A missing or unrelated SEG frame fails the identity check. Every rejection retains the second selection and identical bytes in the middle axial crop.
- Each 168 × 132 crop checks 22,176 RGB values. The 18 foreground voxels occupy 2,592 pixels. The label blend is (12 × label + 5 × CT) / 17 before rounding. Where the window annotation covers it, at least one 8-bit coverage value must explain both screenshots across all channels. Rounding can admit more than one value. The cancelled frame fails the import comparison.

The [installed editing run](https://github.com/ryancinsight/ritk/actions/runs/49102288458) repeats both imports on the same executable. The [brush driver](https://github.com/ryancinsight/ritk/blob/2ca59aa978b28c15b6e72a5a861c6e9882f112f2/scripts/qualify_picker/check_brush.py) checks hide/show, hidden paint rejection and refusal to replace pending edits. For each stroke compare all three axial crops after paint, undo, redo and the final undo.

With spacing 0.5 × 0.5 × 5 mm, squared distance in half-millimetre units is Δx² + Δy² + 100Δz². Include equality at the selected radius. On this fixture the 2-voxel and 1 mm sections agree only in the middle plane.

| Radius | First | Middle | Last |
| --- | ---: | ---: | ---: |
| Single centre | 0 | 1 | 0 |
| 1 voxel | 1 | 5 | 1 |
| 2 voxels | 9 | 13 | 9 |
| 1 mm | 0 | 13 | 0 |
| 2 mm | 0 | 49 | 0 |

Physical input delivery, signing and other display scales remain separate.

## Labels menu [minor]

At `ff5dc3482`, [three native menu regressions](crates/ritk-snap/src/presentation/native_session/tests/label_controls/list.rs) fail without direct label controls. For [#1480](https://github.com/ryancinsight/ritk/issues/1480) the menu pages through foreground entries in table order. It shows the palette RGB separately from overlay opacity. A row selects by ID and a separate button toggles visibility with undo.

A queued Tab or close followed by Hide initially changed label 7 in another study. [Panel routing](crates/ritk-snap/src/presentation/native_session/tests/series_browser/panel_routing/keyboard_sequence/focus.rs) now rejects a menu action when its original owner is no longer active.

## Brush size [minor]

At `e7a58c67e` the [native brush tests](crates/ritk-snap/src/presentation/native_session/tests/label_controls/brush.rs) paint seven voxels across three planes with a fixed brush. A 1 mm radius on a 5 × 0.5 × 0.5 mm acquisition includes exactly 13 centres on the acquired plane, even after display sorting.

Use the same closed ball for paint and erase. On orthogonal grids use the viewer's qualified measurement spacing, including its median slice pitch for admitted DICOM stacks. Reject missing or invalid pitch on moving axes and shear. A new volume resets the choice.

## Adding labels [minor]

At `5a1a7f506`, the [File menu tests](crates/ritk-snap/src/presentation/native_session/tests/label_controls.rs) find no editor on a fresh study and leave label 7 selected on a sparse import. See [issue 1480](https://github.com/ryancinsight/ritk/issues/1480) for sparse label selection.

Create the active panel's map on demand, allocate the first unused positive ID and use the annotation palette. The tests check the unchanged image before painting, two independent undo and redo steps, and preservation of imported entries and voxels. The [ID tests](crates/ritk-snap/src/label/tests.rs) cover all 256 subsets of IDs 1 through 8 with background and the largest ID present.

## SEG frame identity [minor]

[Issue 1512](https://github.com/ryancinsight/ritk/issues/1512) reproduced with equal grids and either a conflicting UID or a second UID shadowing the first. Both advanced the visual revision from three to four. Require a coherent source stack and a matching top-level SEG frame on the same parsed object used for pixels. Apply the existing grid checks separately. The workstation requires explicit frame evidence even when standalone decoding is possible.

The [admission tests](crates/ritk-snap/src/app/tests/seg_grid.rs) preserve prior edits on failure. Five external masks use generated Part 10 reference images and independently counted labels.

## Workstation label controls [patch]

With [slice rendering alone](https://github.com/ryancinsight/ritk/pull/1511), Ctrl+Z leaves the painted voxel in place and File cannot select label 7. The [workstation tests](crates/ritk-snap/src/presentation/native_session/tests/label_controls.rs) verify the menu, displayed pixels, undo, both redo shortcuts and rejection of replacement with pending redo. A mid-stroke undo previously lost the second voxel. Reject the shortcut without releasing capture. Hidden paint leaves the map unchanged.

The [installed picker](#installed-label-import-patch) feeds the grid-checked NIfTI and SEG readers.

## Segmentation slice overlays [patch]

At `d91abdf16`, a [sparse mask](https://github.com/ryancinsight/ritk/issues/1480) leaves a gray pixel at [89, 89, 89] instead of [135, 136, 132]. Painting also leaves the framebuffer unchanged. Compose visible labels on the same acquired plane as the intensity samples before applying the display transform. Exclude background, hidden labels and depth projections. Route single-canvas events to the rendered axis even when the initial view is coronal.

The [session tests](crates/ritk-snap/src/presentation/native_session/tests/label_planes.rs) compare every pixel across three axes, 16 transforms and both visibility states of label 7. They use a non-self-inverse axial permutation and the independent palette ratio 12/17. They also verify paint and erase and reject a different lattice of equal voxel count. File admission runs through the native test path. Installed import and label management remain open.

## DICOM candidate count [patch]

During [study import](https://github.com/ryancinsight/ritk/issues/1432) review, explicit paths, directory, selected file, DICOMDIR, named Part 10 bytes and C-STORE all admitted two candidates at a limit of one. Count inputs before filtering by series. A reachable, active DICOMDIR IMAGE requires a separate identity check even when its path repeats. Count those records before opening any member.

The first eight `candidate_ceiling` tests failed on the baseline. The six routes now decode the same ordered planes at two and reject at one. An over-limit count takes precedence over a missing indexed member or malformed selected file. Marking the missing reference inactive recovers the other two planes. Review exposed an additional failure when a malformed selection lay outside the admitted set. Explicit and indexed paths now reject nonmembers before parsing. Two more checks cover interleaved series and repeated references to a single plane. Keep the separate AsterSlice import and source preservation checks open.

## Native DICOM frame destinations [minor]

In [#1444](https://github.com/ryancinsight/ritk/pull/1444), a 512 × 512 plane of four-byte samples requires 1,048,576 bytes before allocator overhead. Moving the native decode into the final plane removes that temporary allocation. Signed five-bit test fields at bit positions 2 through 6 verify extraction, rescale and stored padding across all four supported byte widths.

For the 94-instance MRI, Chrome at 1440 × 761 and scale 2 grew by 17 WebAssembly pages on load three before direct reconstruction. It holds at 319,422,464 bytes from the end of load two through load four after the change. At scale 1 the same invariant holds at 1440 × 900 and 1440 × 813. Compare before, decoded and navigated capacities separately. These measurements cover the saved study, not arbitrary selections.

## Safari study setup [patch]

The [Intel study run](https://github.com/ryancinsight/ritk/actions/runs/48934857906/job/150508597520)
spent about 402 seconds building XcodeGen before XCTest. Patient position
passed. The 15-minute limit expired during the public reference study.
Use the [2.49.0 release](https://github.com/yonaskolb/XcodeGen/releases/tag/2.49.0)
and check its SHA-256 before extraction, then require both executable slices.
Local download, verification and project generation took 1.41 seconds.
Test bundles compiled for arm64 and x86_64. [Xcode 16.4 on Intel](https://github.com/ryancinsight/ritk/actions/runs/48937725720/job/150516258178)
requires the input before `-verify_arch`. With that order both slices
pass and an ARM-only executable fails the Intel check. The [Intel job](https://github.com/ryancinsight/ritk/actions/runs/48938398676/job/150518566597)
now generates the project in two seconds and finishes in 479 seconds.
Both architectures passed the picker and display comparison in the
[nine-case browser run](https://github.com/ryancinsight/ritk/actions/runs/48938398676).
The 15-minute job limit is unchanged.

## AsterSlice 0.4.0 shared session [patch]

The [native captures](https://github.com/ryancinsight/ritk/actions/runs/48934857839)
cover slice selection, length edits, calibration and annotations. Each of
the eight decoded comparisons to Linux has zero differing pixels. The
four contact sheets match the reviewed images from the preceding run.

The [default-feature suite](https://github.com/ryancinsight/ritk/actions/runs/48933487356/job/150501386764) exposed a stale editor assumption. Six grid tests required an editor before the first edit. This fails in the default reading session, while the compatibility shell creates labels on load. Place a radius-zero brush at the centre of voxel [0, 2, 4] and check its label, population and undo state before each import. All 1,040 default-feature library tests pass after the change, with four skipped.

The [#1414](https://github.com/ryancinsight/ritk/issues/1414) echo regression used Secondary Capture. Its MR modality string alone cannot identify a classic MR stack. Exercise the actual MR Image Storage class and verify both selected signals (10 and 200) through the catalog and direct path. A same-echo duplicate remains ambiguous.

## AsterSlice 0.4.0 initial contrast [patch]

Four [#1283](https://github.com/ryancinsight/ritk/issues/1283) regressions failed on `892ac32cb` ([#1448](https://github.com/ryancinsight/ritk/pull/1448)). A reverse-order three-file DX study exposed an axial window of 210.5/141 instead of coronal 250.5/381. The primary and secondary ranges are 140–280 and 60–440.

Prefer authored intervals or useful CT presets with compatible units. Otherwise trim floor(N/200) finite nonpadding samples per tail on admission. Exact rank selection uses constant storage. Ties retain the full range, constants map to mid-gray and empty support retains the protocol. File-follow and manual controls remain independent.

On macOS, `cargo nextest run --locked -p ritk-snap --lib` passed 697 tests by default and 1,119 with Metal and `--features eframe-shell`. Each skipped three external datasets. Seven new tests cover sorted ranks either side of 200 and 400, 1,025 samples, rendered files, padding, signed and extreme data, constants and CT presets. Strict feature Clippy passed. Default tests and WASM checks retain existing warnings. Installed-host gestures remain unverified.

## Native dataset recovery [minor]

[Stage two of #1432](https://github.com/ryancinsight/ritk/pull/1436) uses the
bounded native scanner. Without a hint, exactly one complete interpretation
must supply credible root SOP identities. A hint selects the encoding and
still requires the scan. Creating Part 10 metadata requires valid root UIDs.

On macOS, pydicom 3.0.2 generated one 2 × 3 CT dataset per native syntax.
Both pydicom and GDCM 3.2.6 recovered −32768, −1025, −1, 0, 257 and 32767
after the public recovery and Part 10 write. Pydicom also matched every
dataset value, including the nested reference, rotated orientation and
0.625 × 1.375 spacing. Removing the final byte, appending one byte or
omitting the instance UID failed for each encoding. The [opt-in repair](https://github.com/ryancinsight/ritk/pull/1440)
now handles mixed folders transactionally. Before the preservation fixes, repairing a live
time also changed historical 07:29 and rewrote protected sources. The
[preservation fixes](https://github.com/ryancinsight/ritk/pull/1445) keep
both framed and bare protected instances byte-identical. Only the live time
changes. Final malformed framed and bare inputs each roll back the earlier
copy. The command previously printed a source path or basename on these
failures. Both tests now require a DICOM reason with neither identifier.
Signature validity, ordinary import and installed third-party viewers
require independent qualification.

## Histogram intensity scale [patch]

On [#1484](https://github.com/ryancinsight/ritk/issues/1484) the midpoint of
[0, 1e−9] appeared at pixel 16 instead of 144 on a 256-pixel canvas. The
compatibility widget rounded 2.4 to 2. The native viewer rounded 0.003 to 0.
Both now use round-trip labels. The maps require finite positive spans and
preserve the two endpoints. Positive unit conversions cancel from the
normalized coordinate whenever the scaled differences remain representable.

For a range of four minimum subnormal steps, dividing by 256 first rounded
the width to zero. The midpoint entered bin 255 and the reported centre of
bin 128 was zero. Normalize before dividing the range into bins when the
width is below the normal range. The midpoint now enters bin 128, whose
exact centre of 2.0078125 steps rounds to two. Normal bin arithmetic stays
unchanged. Tests cover the old epsilon boundary and both adjacent values,
the rendered band and centre, and both viewers’ endpoint labels.

## Cine playback after a pause [patch]

On `8bc871725`, replaying a timestamp after a ten-second stall at 60 fps
advanced another 64 slices ([#1483](https://github.com/ryancinsight/ritk/issues/1483)).
Consume at most 64 steps and reset the clock only when another complete
frame is outstanding. At 16 fps the 64.5-frame case retains its half frame
and the 65.5-frame case starts a fresh period. Both cases check the
representable instants on either side of the next deadline. At 60 fps the
seven-slice study advances from 0 to 1, holds at 1 and advances to 2 with
the linked cursor. Host timestamps drive these tests without sleeping.

## Classic RGB display range [patch]

On `f1abb0742` the second instance still decoded as 12-bit when its `BitsStored` disappeared after inspection. The Part 10 file and cached-byte decoders now require the scalar precision from each instance. [#1390](https://github.com/ryancinsight/ritk/pull/1390) retains the series depth check and the exact stored codes. This check does not qualify the separate PNG reader.

## AsterSlice 0.4.0 display windows [patch]

On main `1e51baeb3`, the #1424 PET preset at 0.3/0.6 mapped all four test pixels to white. The new assertions also exposed the #1233 drag and histogram floors and a Metal MIP mapping error. File admission retains the [PS3.3 C.11.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.2.html) width constraints. The same resolved mapping supplies CPU and GPU.
A subunit default display interval uses the existing exact shader path. In [#1308](https://github.com/ryancinsight/ritk/issues/1308), scrolling the packaged viewer on `caf424f0d` retained 1200/2400 instead of 600/1200. With [#1385](https://github.com/ryancinsight/ritk/pull/1385) on `ed78946c0`, Chrome follows the selected plane, pins 600/1300 across a scroll and resumes following after key `0`. At calibrated signal 300 the six gray samples are 32, 64, 69, 69, 32 and 128.

On macOS arm64, `cargo nextest run --locked -p ritk-snap --lib` passed 690 tests. With `WGPU_BACKEND=metal` and `--features eframe-shell -j 4` it passed 1,112, including MIP and VR readbacks. Both runs exclude three external-data tests. Strict Clippy passed for the feature-enabled library and tests. The default build has existing unused-code diagnostics. The wasm32 library check passed with an unused helper warning. Installed Windows and PET preset interactions remain open.

With the same locked Métis revision and release WebAssembly bundles, the [#1233 replay](scripts/browser_window.py) fails three times on `1e51baeb3`. The automatic MR window opens at 600/1200 and both authored widths jump from 0.875 to 100.875 on a 25-pixel drag. On `69c49b09e`, the middle plane opens at 0.5/0.5, all 15 Canvas2D samples match independent RGBA values, and the final widths are 0.625 and 1.09375. Each increases by exactly 25%.

## DICOM provider migration [major]

Comparing the [#1444 decoder update](https://github.com/ryancinsight/ritk/pull/1444) to published ritk-dicom 0.6.0 under an explicit minor compatibility check flags fields added to constructible structs and variants added to an exhaustive enum. Both definitions are unchanged from main `64c9986bf`. Comparing the same candidate to that source passes 196 checks with 57 skipped. The default pre-1.0 version comparison runs no checks. The owner approved [ADR 0072](docs/adr/0072-dicom-frame-migration.md) and a publication hold for both providers. The planner rejected the stale ritk-codecs 0.8.0 entry. Excluding the two approved providers preserves every other enrolled version and all validation steps. Package release remains a separate decision.

## Shared rigid fits

[patch] The landmark path built two centered arrays. The shared fit borrows paired triples and the retained-index path gathers directly. Landmark transforms map moving to fixed. The trimmed estimator maps fixed to moving and averages the forward and negated reverse logarithms away from the half-turn cut. Camera alignment requires rank at least two to determine a rotation. [Check the fit and timing separately](docs/ritk-stable-qualification.md#rigid-registration).

## Scalar display range

[PR #1907](https://github.com/ryancinsight/ritk/pull/1907) mapped the middle of a symmetric full-range ramp to black. The unscaled difference overflowed. Scale both differences by the same power of two only when required. The [public filter regression](crates/ritk-filter/tests/native_colormap.rs) also checks the smallest subnormal limits, invalid samples and adjacent inputs at the first quantization boundary.

## Spatial validation [major]

[PR #1627](https://github.com/ryancinsight/ritk/pull/1627) on `ab7e561e8` updates NIfTI, Analyze and viewer callers for Gaia positions and tensor indices. The eight-crate run passes 3,343 tests with 39 skips. The two type-mismatch doctests reject physical points and reversed indices. The spatial and image suites pass eight doctests.

The published ritk-spatial 0.6.0 accepted JSON `[0,-2,1]`. The identical consumer rejected it on `428975df1`. Checked construction, decoding and mutation cover 11 values on each of three axes, including both signed zeros and their adjacent representable values. On `5e47e2541`, both unchecked writes compiled and four stride regressions admitted overflow. Under [ADR 0070](docs/adr/0070-checked-voxel-spacing.md), the [#1170](https://github.com/ryancinsight/ritk/issues/1170) writes fail with E0596, the six stride cases pass and all 1,355 Spatial, Filter and Image IO tests pass. The lock selects Serde 1.0.230 after 1.0.229 was yanked. The patch-mode API comparison reports 223 passes and 30 skips but misses this trait removal. The 0.7.0 comparison skips all 253 checks. The compiler establishes the break. Hold coordinated publication.

## VTK release dependency [patch]

After [#1459](https://github.com/ryancinsight/ritk/pull/1459), [the planner](https://github.com/ryancinsight/ritk/actions/runs/48941405474) rejected the stale VTK 0.5.0 entry on `17a641336`. The pinned Atlas planner reproduces the rejection. Packaging VTK 0.6.0 requires Spatial `^0.7.0`. Cargo cannot resolve that dependency while the newest registry version is 0.6.0. Fresh consumers independently fail to resolve Spatial 0.7.0 and VTK 0.6.0.

The pinned planner returns `count=0` with the stale VTK entry removed. All 29 remaining names and versions match the publishable manifests. The workflow triggers, permissions and all other job inputs are unchanged.

Hold VTK alongside [Spatial](docs/adr/0070-checked-voxel-spacing.md) until the provider is available and the [release checklist](docs/ritk-stable-qualification.md) passes. Keep the release validator and manual release gates unchanged.

## Incremental release baseline

Reviewed [ritk-snap 0.3.1](crates/ritk-snap/Cargo.toml) at [85280aa0b7ff](https://github.com/ryancinsight/ritk/tree/85280aa0b7ffb3b5376780ebf1cb2bae296fe83b). The viewer manifest disables Cargo publication. Verify the installed application separately from the format libraries.

The December 2 planning review used [main `fa8bd2e7`](https://github.com/ryancinsight/ritk/commit/fa8bd2e7dc0af31161e5042c83ea55902585f71c) with AsterSlice 0.4.0 in the manifest. The workspace I/O candidate was 0.10.0 and the local registry cache evidenced 0.9.1. The review confirms the source and inventory only. Candidate acceptance requires the execution receipts specified in the [sprint plan](docs/ritk-v1-sprint-plan.md) and [stable checklist](docs/ritk-stable-qualification.md#patch-sprint-checklist).

The expanded review mapped code and existing tests to individual sprint exits. Key gaps are temporary JPEG 2000 working allocations (0.5.5), independent real-data and installed Windows registration evidence (0.7.6–0.7.7), and release workflow membership (0.9.1). These are pending qualification. [Code and evidence review](docs/ritk-v1-sprint-plan.md#source-findings-and-qualification-gaps)

## 1.0 candidate verification

- [minor] At `7345e34c1` the downloaded CT showed grayscale at the expected coronal intersection on a sagittal pane. The shared viewer now projects the displayed planes. Chromium checks the corrected yellow pixel and moves the axial intersection across the 67-image reconstruction. The native loader verifies all 512 positions on each reformatted axis in both directions, plus 34 intersections on each axis. The held grid cursor still requires acquisition planes. [Comparison checklist](docs/manual/comparison-checklist.md)

- [patch] Firefox used F6 to move keyboard focus while linked navigation was toggled. The workstation now consumes that shortcut. The zoom regression compares the exact doubled image extent inside the browser, preserving binary64 precision across the WebDriver boundary.

- [minor] At baseline `b14e41148`, the web menu produced no DICOM download and selecting Coronal left the axial image displayed. Local Chromium now checks both actual CT downloads, both reopen paths and orientation in single, MPR and two-series layouts. The 303-instance retained CT stays local. [Export regression](scripts/verify_web_ct_export.py) · [Plane regression](scripts/verify_web_ct_planes.py).

- [patch] At PR #1112 revision `954e232ec`, a linked zoom-out enlarged a rotated 2 × 4 screen-pixel image to 15.625 × 31.25. The [browser regression](scripts/browser_comparison_display.py) exercises the receiving pane’s own 1:1 limit and checks zoom reversal and independent window linking.

The [release backlog](backlog.md#milestones) records the remaining milestone criteria and their owners. Completed reading-milestone records include [RITK-METAIMAGE-CONVERSION-INVENTORY-001](docs/verification/RITK-METAIMAGE-CONVERSION-INVENTORY-001.md), [RITK-MGH-CONVERSION-INVENTORY-001](docs/verification/RITK-MGH-CONVERSION-INVENTORY-001.md), [RITK-PYTHON-VTK-DIRECTION-001](docs/verification/RITK-PYTHON-VTK-DIRECTION-001.md).

- [patch] MGH 0.6.1 and AsterSlice 0.2.1 use FreeSurfer's voxel center and open both gzip suffixes. Three regressions fail on the baseline. All 629 MGH and viewer library tests pass on macOS. NiBabel independently confirms all 12 samples and the full affine through MGZ → NIfTI → MGH → compressed MGH → MGZ.
- [minor] CLI 0.3.0 preserves all decompressed bytes when repacking a supported NIfTI document. The boundary tests cover a calibrated two-volume NIfTI-2 integer file and truncated input with an existing destination.
- [patch] Verify Python VTK and Analyze physical coordinates against SimpleITK and reject unrepresentable Analyze stored headers. All 306 Analyze/VTK library tests pass.
- [patch] Preserve NIfTI gzip member boundaries on read by joining the expanded data and validating every document trailer. Two regressions failed on the baseline and all 106 NIfTI tests pass.
- [patch] Inventory MetaImage conversion fields and correct big-endian reads using the alternate header key. All 25 library tests pass, including 16 packaging/key combinations.
- [minor] Transfer decoded scalar DICOM pixels into the viewer with their resolved grid and release encoded inputs after decoding. Across seven affected packages, 1,666 Rust tests pass. All 196 applicable minor-release checks pass against the 0.8.0 source on main.
- [patch] Qualify the optimized macOS ARM64 Python wheel against SimpleITK 2.5.8 for patch denoising and ternary magnitude on the original numeric bounds.
- [minor] Verify the native Display menu half-turn and its inverse on Windows. The rectangular fixture compares every presented pixel. [Passing Windows job](https://github.com/ryancinsight/ritk/actions/runs/45063679762/job/137338722471)
- [minor] MGH 0.7.0 and the CLI repack FreeSurfer documents with exact header, frame, and footer bytes. Multi-frame signed integers, gzip trailer validation and in-place replacement are covered.
- [patch] Verify complete MGZ framing on scalar and multi-frame reads. All 2,853 affected Rust tests pass across eight packages.
- [patch] Apply NIfTI calibration before binary32 narrowing. Compare all 42,991,616 voxels in the four shared OpenNeuro MRIs with NiBabel and SimpleITK.
- [patch] Verify manual feature-branch documentation runs against the default-branch merge base, including when both branches have advanced.
- [patch] Remove the skull CT and paired MRI/CT collections from the candidate tree after verifying all 2,642 retained files against their Git objects.
- [patch] Verify the OpenNeuro ds000102 source, license and checksum and run the registration consumer from the shared fixture cache.
- [major] Record the four 1.0 compatibility surfaces in [ADR 0059](docs/adr/0059-release-scope-1-0.md). Compatibility qualification remains pending.

## Reopening de-identified DICOM exports
- [major] On `6ba084801`, two malformed instances after a skipped sidecar exposed identifying names in flat export diagnostics ([#1334](https://github.com/ryancinsight/ritk/issues/1334)). The regression now requires positions 1 and 2, two sanitized warnings and an empty destination. Verify failure rollback separately using a prohibited value in output 2. Detailed reports and opt-in source paths remain sensitive.
- [patch] On `ed78946c0` the file API overwrote a source alias and both gates left rejected files. The first #1415 cleanup also removed an existing destination. Now file verification precedes atomic replacement. Flat directory exports still publish before verification, then roll back only this call’s claims. Keep that directory private until success. [Diagnostic privacy](https://github.com/ryancinsight/ritk/issues/1334) remains separate.
- [patch] The web toolbar previously opened a file chooser. Supplying individual files in automated tests bypassed folder selection. The toolbar regression supplies one directory through Chromium’s file input and checks the decoded catalog. The retained CT parent includes nested extensionless instances, a DICOMDIR and PNG/JPEG previews. The embedded browser also reused an older script after a page reload. Packaged entry points now version the workstation script, stylesheet and WASM resources together by content.

- [minor] The Windows Anonymize menu previously required the reader to locate the destination again. It now opens the last successful export from the current study. A failed export clears that destination. Verification errors for residual identifying metadata previously displayed the matching value and filename. A regression also covers a structural issue listed before the identifying field when cleanup is incomplete.
- [patch] The downloaded MRI-DIR porcine phantom produced 94 numbered DICOM instances under each profile. The independent reader compares all 24,641,536 decoded samples per copy, the encoded pixel data, geometry and SOP references. The packaged Chromium viewer reopened source, Basic and Strict and returned matching image-region hashes on all three planes. The [user manual](docs/manual/dicom-workflow.md#export-and-verify-a-strict-dicom-copy) includes the Strict screenshot. Both profiles also passed on the locally retained 303-instance CT: all 79,518,234 decoded samples and all 101 references across its five series matched, and the source hashes were unchanged. Chromium reopened the full catalogs and matched all three image regions on the 67-image acquisition. At that revision remapped UIDs could change which series appeared first. The [qualification checklist](backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md) records the observed 34-to-67-image switch. The [Windows test suite](https://github.com/ryancinsight/ritk/actions/runs/45231092541/job/137891061990) exercised the verified-copy menu and compared the displayed MRI regions. [All nine hosted browser scenarios](https://github.com/ryancinsight/ritk/actions/runs/45230207468) passed on the same browser implementation.

- [minor] The baseline opened 34 images from the CT source and 67 from a fresh Basic export. The shared Series Number order selects 34 from the source and both exports. The native disk test compares every decoded sample, geometry and three rendered slices. Packaged Chromium compares all three presented image regions without selecting a series manually. Two additional local trials used the same 303 CT instances with Series Number either blank throughout or set to 7 throughout. In each trial, Chromium opened the same 67-image acquisition from the source, Basic and Strict, including when the file selection order was reversed. The three displayed image regions matched across each trio. The CT stays on the local machine. [Reproduction](docs/manual/development.md#five-series-ct-initial-selection).

## AsterSlice 0.4.0 stored padding [patch]

The [#1305](https://github.com/ryancinsight/ritk/issues/1305) file replay on `64c9986bf` produced histogram bounds 0 to 119980 for a measured range of 0 to 40. Exclude the same stored mask in the limit and counting passes. The 4 × 4 CT study has seven samples at each endpoint, two excluded and a population mean and deviation of 20. The eight cases include signed and unsigned stored values, singleton and inclusive range padding, and fully padded equivalents. Check the remaining encapsulated decoders separately because a consumer cannot restore a missing mask.

## Linked display settings and comparison cursor

- [minor] At `72a36fa76`, a 24-pixel pan moved the target zero pixels; Q did not select a grid cursor. The packaged Chromium regression now checks both screen rectangles, the target window after toggling, perpendicular slice selection, the rendered cursor color and its disappearance on release.
- [minor] Patient-space projection qualifies frame identity separately from the automatic or manually anchored scrolling group. The inverse uses the two stored orientation vectors and each selected slice’s spacing. The [comparison checklist](docs/manual/comparison-checklist.md) records host qualification. The first integrated revision passed 6,650 Windows tests (25 skipped) and all nine hosted browser scenarios, including both native Safari architectures. Follow-up coverage verifies different initial zoom factors, singleton images and rounded direction cosines. The Windows suite also caught a persistent orthogonal crosshair surviving grid entry. The corrected transition retains the selected cursor only across grid resizes. All 1,151 local viewer and I/O tests passed. [Windows tests](https://github.com/ryancinsight/ritk/actions/runs/45210371851/job/137817893297) · [Browser matrix](https://github.com/ryancinsight/ritk/actions/runs/45210377652)

## Manual alignment and cross-reference lines

At `7a2343c7e`, two series in different frames stayed at independent slice indices after the reader selected anatomical anchors. The shared workstation now preserves the selected positions and propagates signed physical travel in either direction. The paired-study browser test anchors 6 mm to 104 mm, then verifies both series after scrolling each one. On the same baseline an intersecting image sample was gray. The framebuffer test checks the yellow line at the computed patient position, its movement after scrolling, visibility after toggling, the reciprocal line after switching panes and its location after a quarter turn. At `247bc001b`, both native Windows input tests and all eight hosted browser scenarios passed. The native Safari file chooser opened the separate anchor and intersection fixtures. Safari verified bidirectional slice positions and sampled the displayed line after scrolling, toggling, switching source and rotating. [Windows tests](https://github.com/ryancinsight/ritk/actions/runs/45123805890/job/137523992803) · [browser matrix](https://github.com/ryancinsight/ritk/actions/runs/45123808988). The [comparison checklist](docs/manual/comparison-checklist.md) records linked display and cursor qualification.

## Binary STAPLE [patch]

The [binary STAPLE spec](https://github.com/ryancinsight/ritk/issues/1479) gave 1e-10 while the estimator clamps to 1e-6. The installed Python docstring omitted those bounds on the baseline. Three identical, balanced raters drive both estimates to the upper bound. Its distance from one in binary32 units below one is 2²⁴ / 10⁶, which rounds to 17. Check every rater and both output lengths. The four-noisy-rater fixture measures agreement on one sphere only.

## Watershed level order [patch]

The public marker flood on `8bc871725` placed the boundary at index 6 for
a mixed-sign zero valley. In [#1478](https://github.com/ryancinsight/ritk/issues/1478)
the only ridge is at index 4. Canonicalizing zero before unsigned key
construction preserves every strictly positive finite level. The 36 valley cases
and one asymmetric subnormal ridge in `watershed_order` check 74 complete label arrays. SimpleITK 2.5.8 gives
the same marked boundary and assigns the unmarked ridge to basin 2.

## Segmentation compatibility [major]

SimpleITK 2.5.8 reproduces [#1474](https://github.com/ryancinsight/ritk/issues/1474)
and [#1475](https://github.com/ryancinsight/ritk/issues/1475). Translating
a line with three isolated peaks from [0, 10] to [100, 110] selects every
voxel. Three disjoint single-label inputs return [1, 3, 4]. The candidate
follows [the upstream ITK revision](https://github.com/InsightSoftwareConsortium/ITK/commit/20e3f9ce) for the initial midpoint and per-input
collision queue. Both changes remain outside the patch target pending
a decision on migrating callers that rely on the documented behaviour.

In [#1489](https://github.com/ryancinsight/ritk/pull/1489) subtracting endpoints −2^62 and 2^62 panicked. Unsigned
half-spans preserve the lower and upper integer midpoint conventions.
The [Python comparator](crates/ritk-python/tests/test_sitk_cmake_corpus_extended.py)
retains the rounded integer control and exercises the original fractional inputs.
Compare both signed and shifted inputs exactly by rounding the reference
half away from zero before translating the integer minimum to zero.
Keep also assigns 2^24 + 1 after a collision at 2^24. The float image
rounds both labels to 2^24. A checked failure or different representation
requires an explicit API decision.

## Label strokes [patch]

At `42ab1a2db` one dab changed the backing allocation of a 256³ map. Undoing label creation selected a missing ID. The shared editor now retains one live volume and reversible edits in the existing undo stack. Each stroke records the previous and new ID at each changed coordinate. Reverse order inverts the assignment sequence. With a fixed brush ID, overlapping dabs skip already painted cells. Retained history scales with changes, has no depth cap, and keeps redo until a real edit. External snapshots can still incur copy-on-write.

The [editor regression](crates/ritk-snap/src/label/tests.rs) checks the same allocation through 1,000 independent dabs, undo and redo. A 256³ buffer occupies 64 MiB. On macOS arm64 the isolated test process peaked at 79,396,864 resident bytes under `/usr/bin/time -l`, below the [128 MiB target](https://github.com/ryancinsight/ritk/issues/1481). The remapped pointer test checks release, focus loss and cancellation. They preserve applied dabs and end the stroke. Installed controls remain on the native segmentation board.

## SLIC convergence [patch]

At `fc5f2c7c0` the first boundary hid the closest neighbour. In the [earlier connectivity patch](https://github.com/ryancinsight/ritk/pull/1489/commits/b7a916f99b730f700e04b9f49bd959b83be83a23) ten passes still left two 1,024-voxel regions below a 1,025-voxel minimum. Each pass now at least doubles the smallest unresolved region. A single region retains its membership and takes consecutive label zero, including when its input label is seven. The [public regressions](crates/ritk-segmentation/tests/slic_connectivity.rs) cover both sides of this boundary and repeat application. One candidate per component replaces sorting directed boundary pairs. A locked nextest run of ritk-segmentation on macOS arm64 passed all 499 tests without skips. The merge choices agree with that earlier patch on 10,000 deterministic fixtures of at most 240 voxels.

## Sorted brush planes [patch]

At `42ab1a2db` the [label brush](https://github.com/ryancinsight/ritk/issues/1462) painted plane 0 when Instance Number order displayed plane 2. For physical instances [2, 3, 1], the permutation [2, 0, 1] maps axial index 0 to 2. Applying it twice would give 1. The shared brush now maps once before indexing the canonical volume. Coronal and sagittal positions remain physical. The three-axis regression verifies the complete buffers after paint, erase, undo and redo. The comparison checks below cover the other reported consumers.

## Sorted comparisons [patch]

At `89d861b22` a reversed source and a cyclic target exposed five failures in [#1462](https://github.com/ryancinsight/ritk/issues/1462). Source x = 14 mm maps to target slot 1, while the original sync selected slot 0. The [native regressions](crates/ritk-snap/src/presentation/native_session/tests/series_browser/panel_routing/sorted.rs) also check signed travel, the brush voxel, two overlay colors and a stationary scrollbar. The registration worker must open a reversed eight-plane preview at physical 3 for fixed slot 4.

Use one mapping boundary on SnapApp (option B). Navigation, counters and snapshots retain browse slots. The image and patient stack stay in canonical order. For each panel, P maps slot to plane in constant time. The existing inverse search maps a physical target to its unique slot in O(depth) time with no extra storage. Orthogonal views use identity. Per-site conversions risk omissions, index newtypes would change more interfaces, and copying patient stacks on sort would break ordered distance search.

## Sorted annotations [patch]

Seven [native regressions](crates/ritk-snap/src/presentation/native_session/tests/series_browser/panel_routing/sorted/annotations.rs) fail on the [comparison fix](https://github.com/ryancinsight/ritk/pull/1509) before annotation ownership changes. In reversed order, slot 0 shows plane 2. At row 0, column 1 the stored sample is 170 and the rescaled value is 2 × 170 − 20 = 320. The point tool returned 0 from plane 0. A polygon could be removed from another file at the same slot.

The rendered frame carries the sampled plane alongside its navigation slot. A completed annotation and its calibration retain physical image identity. Navigation cancels displaced clicks, previews and pending anchors while preserving display adjustments. The session round-trip preserves the physical index without a format change. Older sessions contain no browse permutation, so an ambiguous saved index cannot be remapped automatically. Compare legacy marks against their source images before reuse.

## Segmentation patient grids [patch]

At `fc5f2c7c0` the [#1480](https://github.com/ryancinsight/ritk/issues/1480) mask with IDs 2 and 7 loads with only label 1 in its table. The editor now retains supplied entries, adds every missing foreground ID and selects the minimum positive ID. A background-only mask with no foreground entries gets an editable label 1.

For N voxels and K distinct IDs, `present_labels` takes expected O(N + K log K) time to collect and sort the IDs. With T supplied entries, `LabelTable::fill_missing` hashes the known IDs once, so completing the table takes expected O(T + K). Selecting the active ID takes O(T + K).

The [file tests](crates/ritk-snap/src/app/tests/seg_grid.rs) verify the sparse compressed mask, selection, painting, undo and the exact unsigned 32-bit ID 16,777,217. Before [#1492](https://github.com/ryancinsight/ritk/pull/1492) removed the compatibility renderer, its [overlay test](https://github.com/ryancinsight/ritk/blob/f7ce463a4db346c5a4969c65d5f2df59e912b6c8/crates/ritk-snap/src/app/tests/rt.rs) verified both rectangle positions, sizes and colors on axial slice 0. Installed native controls and pixel readback remain [open](backlog/RITK-SNAP-NATIVE-SEGMENTATION-001.md).

On `783eb71c0`, [#1236](https://github.com/ryancinsight/ritk/issues/1236) loses undo history for an equal-size reflected NIfTI and a displaced SEG. The NIfTI regression extracts the dialog's unchanged file operation to pass an actual path. Both readers now validate the decoded object before replacing the editor. No interpolation or implicit reorientation is performed.

- [NIfTI](https://raw.githubusercontent.com/NIFTI-Imaging/nifti_clib/master/niftilib/nifti1.h) uses the stored reader’s LPS affine, single-volume requirement and exact codes. Require an active transform. The stored reader accepts millimetres or the project’s unspecified-unit convention. Other units fail explicitly.
- [DICOM PS3.3 C.7.6.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html) supplies in-plane steps and each frame origin. Independent pydicom extraction finds four Highdicom planes at dense indices 0, 162, 163 and 164. Tests reject duplicate segment positions, half-plane ambiguity and shifts.
- macOS arm64 runs of `cargo nextest run --locked -p ritk-snap --lib` cover 701 tests by default and 1,118 with Metal and `--features eframe-shell`. Each skips three external datasets. Eleven admission tests include all five tracked external SEG fixtures. Installed dialog interaction and clinical qualification remain open.

## AsterSlice browser workspace

Before the navigation correction, a 24-pixel drag moved the fitted MRI 31.8342 pixels. Chromium now verifies exactly 24 pixels at two window sizes and four rotations. A downward 24-pixel drag changes fit zoom from 1 to 0.76. On a press followed directly by release, the baseline lost the entire displacement. The adapter now consumes the final host coordinate. At `07ee8349f`, scrolling a 2-mm stack from 4 to 6 mm left the 1-mm stack at 4 mm. Both Chromium renderers now select the 6-mm plane, keep the target fixed when linking is disabled and reject a mixed Frame of Reference. The geometry tests cover irregular intervals, ties and adjacent representable coordinates at the outer boundaries. Firefox delivered a text-input modifier terminator as an unidentified key, leaving Control held when the test selected Pan. Explicit key-up events reproduce the real shortcut sequence. Local Firefox and Chromium pass with both the public MRI and the 2×2 CT fixture. At `2b4f6ccaf`, the Windows suite passed and six hosted browser scenarios completed the journey. Safari stopped while opening the MRI and hosted Chromium WebGPU stopped before initialization. Local WebGPU passed at display scale factors 1 and 2. [Windows tests](https://github.com/ryancinsight/ritk/actions/runs/45105768737/job/137467394703) · [browser matrix](https://github.com/ryancinsight/ritk/actions/runs/45105771232)

At `6cc70fa41`, End on the already selected last series moved the public MRI from index 47 to 93. The shared workstation now resolves the series target from the catalog during event prediction and again against the active panel during dispatch. The Chromium CT/MR regression passed with software raster and WebGPU rendering. It checks that selecting an endpoint twice preserves both panel positions, switching endpoints changes only the active series, and single-series endpoints still reach images 0 and 93. The [manual comparison](docs/manual/features.md#reading-workstation-parity) and [tactical checklist](backlog/RITK-SNAP-RADIANT-UI-001.md) cover independent series browsing and physical synchronization.

The previous browser page implemented an independent HTML toolbar, sidebar and pane
layout. The standalone application now runs the Windows workstation compositor
and event reducer. Chromium reads the 94-image public MRI, navigates slices,
measures length, rotates the view and advances cine. The native series dialog
opens MR and CT volumes in independent panels. Sixteen displayed samples per
plane match the embedding renderer and each source plane matches the stored
RGBA digest. Raster and WebGPU produce byte-identical desktop screenshots.
The transformed embedding check selects voxel (47, 340, 173) and steps to
(46, 340, 173). All 1,139 macOS viewer and I/O library tests pass. The original
root failed the single-workstation acceptance test.

## Named DICOM admission

[patch] The pre-copy check in [#1443](https://github.com/ryancinsight/ritk/pull/1443) dropped parser context. Strict and compatible named scans now preserve the SOP instance and 370 bytes at the exact limit. At a 369-byte limit both reject the same input before copying it and report the declared size and ceiling.

[patch] [Run 48940848954](https://github.com/ryancinsight/ritk/actions/runs/48940848954) created no Windows job. A duplicate build and upload step split the import assertion and broke YAML parsing at line 129. The repaired workflow requires five exact Rust test results and retains the original registration, build and artifact steps.

[#1432](https://github.com/ryancinsight/ritk/issues/1432) remains open. The [repair change](https://github.com/ryancinsight/ritk/pull/1440) incorporates the signature and history safeguards from [#1445](https://github.com/ryancinsight/ritk/pull/1445). The ordinary import candidate shares its detector and retains the path-free repair errors. The new per-instance field breaks exhaustive struct construction in the published 0.10.0, so it ships in 0.11.0. [ADR 0073](docs/adr/0073-dicom-input-framing.md) records the accepted migration. Check the installed wheel and Windows import results on the integrated revision.

## Shared fixture inventory

The pre-retention RITK inventory records 3,191 tracked test-data files totaling 1,490,441,937 bytes. A local inventory records path, size, Git blob, available provenance, code references, and the names of selected populated DICOM fields. It parsed 1,980 DICOM headers. Identifying-field presence does not establish a subject’s identity or permission to redistribute.

The independently downloaded OpenNeuro ds000102 T1 volume agrees with the tracked copy. Its source record declares PDDL. The shared catalog resolves it into a local checksum-verified cache, and the inter-subject registration test runs from that cache. License and source records for the skull CT and paired MRI/CT collections remain unknown.

The owner authorized local retention and removal from new checkouts for the skull CT and paired MRI/CT collections. Before removing their index entries we verified 308 and 2,334 retained files respectively against their tracked objects, identical in the base tree at `71f94fc74`. Their total size is 1,134,385,072 bytes. The owner holds a private per-file SHA-256 inventory alongside the files. Prior Git history still contains the original objects.

## Documentation check range

A manually dispatched development-branch run supplied no event base. The job compared the candidate with the repository root and attributed historical images to the current branch. The job now uses the common commit with the default branch for this event. A diverged-branch regression reproduces the old failure and checks the default-branch, push, and PR comparisons.

## Browser GPU pixel verification

The gallery slice and window samplers requested a 2D context on a canvas already bound to WebGPU. On a real Chromium adapter this failed before sampling. Directly drawing the live GPU canvas into a second context also returned a cleared frame. Serializing its presented bitmap as lossless PNG yields the native-resolution RGBA samples. A six-pixel fixture with distinct color channels produced the same SHA-256 in both presentation modes and matched the independent input bytes.

The saved 94-slice MRI passes 50 slider actions with the Métis rejection-order correction. Each anatomical plane returns to its starting pixel digest. Native RITK validation accepts the three-canvas trace. The earlier macOS Chromium window-preset action timed out with the previous selection. The workspace’s keyboard-selectable preset list now passes the raster and WebGPU journeys on that MRI. Hosted Chromium offered no WebGPU adapter, and hosted WebKit could not read the selected files. These acceptance checks remain open.

## Scalar DICOM browser memory

Loading the same 94-slice, 512 × 512 MRI four times on Chromium increased WebAssembly memory from 403,832,832 to 502,464,512 bytes on the fourth load. The scalar viewer previously transferred the entire reconstructed volume into a tensor and copied it back. It now takes ownership of the decoder’s pixel allocation. The native image loader and viewer use the same decoder and read budget.

On the changed decoder, Chromium completed all four loads with 401,604,608 bytes after the first transfer. All three canvases passed native trace validation for each load. A separate attempt stopped when the coronal canvas reported an unexpected input type. Windows and hosted browser results remain qualification gates.

## Python denoising parity

Six failures in the macOS ARM64 optimized wheel traced to three numeric differences from SimpleITK 2.5.8. ITK converts floored Gaussian draws to unsigned coordinates before testing the boundary. Apple ARM64 saturates negative draws to zero. Apple libc++ selects float powers for spline weights, and Clang contracts two multiply-adds in the squared norm. Correcting these operations preserves the existing bounds. All 1,301 Python tests that ran as ordinary passing cases now pass, with eight skips and one unexpected pass. The eight affected Rust packages pass 2,851 tests. All 223 applicable patch compatibility checks pass against published RITK Filter 0.6.0.

## MGZ compute reader

The scalar and series readers previously stopped at the first gzip member. A member split inside a signed short returned a truncation error, and a footer extending past the declared read limit was accepted. Both regressions now pass. The compatibility check also verifies that the additional error variants preserve existing discriminants.

## MetaImage sample byte order

The reader decoded an `ElementByteOrderMSB = True` file containing −513 as −3.
Both spellings now select the declared order, including for zlib and detached
data. The [field inventory](docs/book/metaimage_format.md#conversion-inventory)
records remaining sample, calibration, geometry, and packaging work.

## Analyze stored header fidelity

The former stored writer admitted a header that rounded the source spacing,
origin or intensity scale. Its preflight now rejects that conversion before
opening either destination file. The independent VTK and Analyze Python
geometry checks exercise the representable signed-permutation case. The
legacy Analyze compute writer retains its documented quantization behavior.

## NIfTI compute intensities

In OpenNeuro ds000208 the first background sample decoded as −32,768 while NiBabel and SimpleITK both returned zero. The compute reader discarded the slope and intercept. Two independent regressions exercise signed-zero identity, invalid coefficients and integer cancellation above 2²⁴. Corrected compute reads agree with both libraries at every one of the 42,991,616 voxels in the four cataloged MRIs.

## NIfTI document conversion

Two gzip regressions reproduced a split header failing to read and a damaged
second member being accepted. The document reader now drains all members within
the expanded limit and the compute reader can decode samples spanning members.

The CLI previously sent same-format conversion through the single-volume
binary32 compute reader. This rejected a two-volume NIfTI-2 input and could
round wide integers in a single volume. The CLI now delegates this route
to the document transcoder. The [cross-format item](backlog/RITK-NRRD-NIFTI-001.md)
tracks the distinct requirements for NRRD interchange.

## FreeSurfer document repacking

The CLI rejected a two-frame MRI_INT input during a pure compression change.
The document path checks the declared payload and copies every expanded byte
through a temporary output. Coverage includes the four supported scalar types,
nonzero DOF, an unset RAS flag, padding, acquisition footer, corrupt trailers,
and the exact expanded-byte boundary.

## Capture optics

[patch] Use Consus Compression 0.6.2 for both the JPEG and HDF5 consumers. Combining their locks otherwise left the JPEG consumer pointing at a missing 0.6.1. Verify the integrated lock with `cargo metadata --locked --format-version 1`.

A model-only JPEG lost its camera name without a nested EXIF directory. [The capture test](crates/ritk-photogrammetry/src/capture.rs) reads that case and checks the focal estimate with known and invalid sensor widths. Regenerating the merged lock selects Aequitas 0.14.2 for the memory provider.

## FreeSurfer volume geometry

The MGH 0.6.0 reader and writer use the same displaced center and therefore pass a mutual round trip. The independent viewer fixture, hand-built header and emitted-header regressions all fail on `533f2e077`. Version 0.6.1 corrects both transforms. The [inventory](docs/book/mgh_format.md#conversion-inventory) identifies the remaining stored-sample and metadata work.

## Viewer dependency audit [patch]

The locked all-feature audit of the 2026-11-22 candidate clears the URL and RSA vulnerabilities. Updating the xtask progress bar to indicatif 0.18.6 removed number_prefix. The executor resolves to unyanked async-executor 1.14.1. The native chooser uses rfd 0.18.0, removing the three older portal findings on zbus_names 3.0.0, zvariant 4.2.0 and zvariant_derive 4.2.0. The chooser-enabled build passes on macOS.

`cargo deny --locked --all-features check advisories` still reports nine unmaintained package versions. Each remaining path has an owner and a verification requirement.

| Owner and entry point | Affected packages | Replacement and acceptance |
| --- | --- | --- |
| RITK I/O networking tests, independent dicom-ul 0.10.1 peer | chrono 0.4.45, encoding 0.2.33 | Move to a peer using maintained time and character-set implementations. Preserve real loopback C-ECHO, C-FIND and C-MOVE exchanges with an independent peer. |
| RITK native viewer, eframe accessibility through AccessKit and AT-SPI | derivative 2.2.0, instant 0.1.13, zbus_names 2.6.1, zvariant 3.15.2, zvariant_derive 3.15.2 | Qualify a maintained accessibility stack. zbus 6 owns the names, wire and derive APIs. Exercise Linux assistive technology and retain Windows accessibility. An eframe 0.37 resolution still includes the three standalone D-Bus crates. |
| RITK native viewer text, ab_glyph and owned_ttf_parser | ttf-parser 0.25.1 | Qualify a font stack using skrifa. Preserve text layout, glyph selection and exact input interactions across supported hosts. |
| RITK native rendering and image codecs | paste 1.0.15 | Coordinate all three paths through Windows AccessKit, wgpu’s Metal backend and the EXR codec’s pulp dependency. Retest accessible windows, Metal rendering and EXR decoding before retiring the final edge. |

## Saved-study browser qualification [patch]

Apple-silicon Safari decoded all 94 files but its default raster store raised
`InvalidStateError` on pixel readback. The workstation and embedded raster
presenters now request frequent reads when acquiring the first 2D context.
At a 1024 × 622 viewport the calibrated window legend can cover an anatomical
sample. The dual-Mac qualification compares the complete visible image rectangles,
including clinical overlays, against Chromium rendering the same saved study at
the measured dimensions. Separately it checks all three unannotated RGBA plane
hashes against the reviewed MRI oracle.

The [unchanged ARM baseline](https://github.com/ryancinsight/ritk/actions/runs/45122519167/job/137520557186) failed at the first workstation pixel read. After [#1116](https://github.com/ryancinsight/ritk/pull/1116), all nine scenarios passed on [main `407de02a7`](https://github.com/ryancinsight/ritk/actions/runs/45125986365). [Apple-silicon Safari](https://github.com/ryancinsight/ritk/actions/runs/45125986365/job/137531685370) and [Intel Safari](https://github.com/ryancinsight/ritk/actions/runs/45125986365/job/137531685361) each matched the full axial, coronal and sagittal reference digests and every visible image pixel at their native test viewport. Each job retains both browsers’ per-plane rectangles and RGBA digests in `displayed-planes.json`.

All eight scenarios passed on the [integrated candidate](https://github.com/ryancinsight/ritk/actions/runs/45110321950) and on [merged main `8550491eb`](https://github.com/ryancinsight/ritk/actions/runs/45111738624). Safari used the macOS Open panel for the workstation and its independent three-plane reference. Chromium completed four 94-file MRI loads on one page. The [release checklist](docs/ritk-stable-qualification.md) records CI and the nine outstanding dependency maintenance findings.

The [native Safari job](https://github.com/ryancinsight/ritk/actions/runs/45111738624/job/137486577976) opened the full 49,807,236-byte MRI through the macOS file chooser in both viewers. It compared three independent plane digests and visible samples, rejected all three out-of-bounds selections, exercised the reading tools and CT/MR comparison, and removed the registered listeners. The [file verification](https://github.com/ryancinsight/ritk/actions/runs/45098982271) matched all 94 checksums. The accepted Safari host used Intel macOS. A separate [ARM macOS 26 Safari run](https://github.com/ryancinsight/ritk/actions/runs/45103222522/job/137458583318) decoded the MRI and failed framebuffer readback.

[Hosted Chromium WebGPU](https://github.com/ryancinsight/ritk/actions/runs/45111738624/job/137486577964) presented the study on an actual adapter and matched the three reference planes. In [Chromium raster](https://github.com/ryancinsight/ritk/actions/runs/45111738624/job/137486577958), WebAssembly capacity stayed at 654,770,176 bytes before selection, after decoding and after navigation on loads three and four.

The decoder merged in [#1108](https://github.com/ryancinsight/ritk/pull/1108) at `db308af40`. Its packaged workstation passed a local Chromium replay with four consecutive 94-file selections on one page. Loads three and four used 654,639,104 WebAssembly bytes before selection, after decode and after navigation. All three planes matched the independent MRI values on every load. The [native macOS picker test](https://github.com/ryancinsight/ritk/actions/runs/45098982271) read all 94 files and matched each SHA-256. The full eight-scenario run on the integrated branch and the main replay are separate exits. The [integrated seven hosted passes](https://github.com/ryancinsight/ritk/actions/runs/45102420200) include Chromium WebGPU and Firefox. [Native Safari on Intel macOS](https://github.com/ryancinsight/ritk/actions/runs/45103222522/job/137458583614) passed the real MRI and CT comparison, rejected transfers and listener teardown. The ARM macOS 26 Safari runner still returns InvalidStateError when reading the presented raster. Chromium WebGPU stays on ARM macOS 26.

[Run 45079835823](https://github.com/ryancinsight/ritk/actions/runs/45079835823) exercised all eight scenarios on RITK `54140426b` with the head of ryancinsight/metis#588. Seven passed. Hosted Chromium WebGPU read the 94-file study, presented all three anatomical planes, passed the native cine-rate trace validator, removed its observer and closed the session. Both responsive scenarios, Chromium raster, the Chromium window and projection scenarios, and Firefox raster passed.

Safari 27.2 recorded a trusted selection of 49,807,236 bytes across all 94 files. macOS denied WebContent access to the first file before decoding. Byte-for-byte verification and filesystem permissions are recorded in the [Safari job](https://github.com/ryancinsight/ritk/actions/runs/45079835823/job/137389340300). The [qualification checklist](docs/ritk-stable-qualification.md) keeps Safari and the post-merge replay open.

The [replay at `a9bd623aa`](https://github.com/ryancinsight/ritk/actions/runs/45087220365) passed six scenarios, including hosted WebGPU. Safari again denied the first file read. Chromium raster completed four loads and cleaned up its listeners and file handles, but its WebAssembly memory grew from 403,832,832 to 502,464,512 bytes on the fourth load. The [existing decoder change in PR #1108](https://github.com/ryancinsight/ritk/commit/f701208ea2873d01fd89eb8b02789fe5700831b6) transfers ownership of the reconstructed pixels and records a passing four-load replay. Repeat the original capacity check on the integrated browser candidate.

## Classic PET SUV timing

The classic PET reader admits a common activity reference across instances
before the shared pointer and compatibility fusion paths display SUVbw.
The baseline disagrees with the decimal reference or reports SUV for
unavailable timing in 31 of the initial 50 Part 10 cases. Seven further
cases exercise single-valued Frame Reference Time and Decay Factor,
valid padding in decay mode, UTC offset and frame duration, and the
DICOM Integer String range. Coverage includes verified zero, one-hour
and dated midnight intervals, offset-aware clocks, and conflicting
frame timing.

Classic series with distinct frame-scale factors retain activity display
and need frame-specific normalization before interpolation to support
quantitative SUV. See [the qualification record](docs/ritk-stable-qualification.md#asterslice-0180-interactive-fusion).

## Binary closing

The new [direct lattice test](crates/ritk-morphology/tests/closing.rs) uses the inclusive ball for dilation and checks strict and inclusive erosion independently. It enumerates all 256 two-cube masks at radii 1 and 2 and checks radii 1 through 15 on a thin domain. The [native and Chromium comparison](https://github.com/ryancinsight/ritk/actions/runs/52441050006) at `4e58ed403` used the original lock. Repeat on the integrated dependency graph.

## DICOM multiframe geometry

Generic scalar and color headers and writer inputs carry typed lengths.
The scalar loader takes the first decoded frame's position and uses
the existing millimetre interpolation boundary. The oblique fixture
checks a missing plane and prevents a malformed coordinate token from
shifting later axes.

## DICOM series writer geometry

Native, Coeus, and metadata-preserving series writers share typed image
plane geometry. Writer regressions inspect signed patient coordinates,
anisotropic spacing, and depth progression in the emitted Part 10 tags
and reject an unrepresentable positive spacing before output.

<a id="ritk-native-dicom"></a>
## RITK-NATIVE-DICOM — Application cutover verified

- The RITK dataset, writer, frame dispatch, and DIMSE wrappers form one
  production graph. The `dicom-ul` test peer retains `dicom-core` and
  Chrono only in RITK’s development graph.
- Frame assembly uses Basic or Extended Offset Tables when supplied.
  An empty table supports one frame or one fragment per frame. Ambiguous
  multi-fragment layouts and unclassified transfer syntaxes report an error.
  The parity scope covers the former backend’s supported pixel layouts.
- Explicit big-endian Part 10 parsing, writing, and stored-sample decode
  are covered at the provider boundary. Higher-level RITK I/O series
  loaders retain their existing explicit big-endian policy.
- Borrowed catalog selection records at most one span per requested tag.
  With the encoded input resident, 32 frames (16,777,690 encoded bytes)
  use zero heap bytes for this selection and 16,790,724 bytes for an owned
  parse. The checks cover both explicit byte orders, implicit little
  endian, nested attributes, and truncation.
- The reconciled workspace resolves from an empty lockfile state with one
  registry Aequitas 0.4.0, Eunomia 0.12.1, Leto 0.51.0, and Coeus 0.13.0.
  Across all targets and features, Chrono appears only through the independent
  DIMSE test peer. The 650 focused DICOM, I/O, and Diffusion Scheme
  tests pass, including scanner bounds, numeric VR boundaries, and real
  DIMSE peers. Two opt-in tests remain outside this run.
- A fresh crates.io consumer writes a Part 10 CT slice and recovers all
  four calibrated voxel values exactly through the published I/O crate.
  Its dependency graph contains no Chrono.

<a id="RITK-REGISTRY-PUBLICATION-001"></a>
## RITK-REGISTRY-PUBLICATION-001 — Registry graph published

- All sixteen cutover versions are indexed with matching archive checksums
  and release tags. DICOM 0.5.0 and I/O 0.6.0 use the native writer released
  from merge 49dc944ed862. [Trusted publishing](https://github.com/ryancinsight/ritk/actions/runs/44667442964)
- Registration 0.56.0 publishes after Parcellation 0.2.0 and the other
  registry providers. [Registration release](https://github.com/ryancinsight/ritk/releases/tag/ritk-registration-v0.56.0)

<a id="PERF-432-01"></a>
## PERF-432-01: Revalidate the legacy MSE performance claim
- risk: June profiling may no longer describe the current backend and can select the wrong optimization target.
- evidence: prior profile claims predate backend and interpolation changes; no current-main reproduction is recorded.
- reopen: before changing MSE or B-spline performance, collect a new exact-main profile and replace or remove the stale claim.
- basis: 961e2bc62737367c1bd125dab0c3d35526a1feef

<a id="RITK-MIF-OFFSET-CONVENTION-001"></a>
## RITK-MIF-OFFSET-CONVENTION-001: `.mif` `file: . N` offset may not match MRtrix3
- risk: the reader counts N from the `END` line and the writer emits `file: . 0`; if MRtrix3 counts from file start and refuses 0, real MRtrix files misread here and ours fail there.
- evidence: raised from recall by the ritk#874 judge at 8081bafb6; no MRtrix source or fixture was available offline to confirm.
- reopen: before the next `.mif` reader or writer change, read MRtrix3 `core/formats/mrtrix.cpp` at a pinned commit and file a fix item with an MRtrix-written fixture if it differs.

<a id="RITK-ORIENT-RELABEL-DOCS-001"></a>
## RITK-ORIENT-RELABEL-DOCS-001: orient relabeling docs and tests overstate what is pinned
- risk: `OrientImageFilter` documents the physical object as unchanged, false for an oblique input that snaps; `SignedAxisPermutation::reexpress` documents "the input voxel that becomes output (0, 0, 0)", but a zero-extent grid has none and the corner index saturates to 0; no test orients an oblique input successfully and `orient_invalid_codes_error` asserts bare `is_err()`.
- evidence: filed findings A-F1 and B-F1 to B-F4 of the judges of ritk#887 and ritk#888, read at f4474d00c and 4eddccdd1; behaviour was not shown wrong, only unpinned or misdescribed.
- reopen: at the next change to `crates/ritk-filter/src/transform/orient.rs` or `crates/ritk-image/src/axis_permutation.rs`, or when the backlog has room, file the item: zero-extent origin test first, then the doc corrections.

<a id="RITK-J2K-TILE-ALLOCATION-001"></a>
## RITK-J2K-TILE-ALLOCATION-001: a budget-admitted JPEG 2000 frame can still abort on allocation
- risk: after ritk#876 the read budget bounds the `f32` output, but the tile buffers in `jpeg_2000/packet/reader.rs` allocate infallibly and the decode working set is about three times the output, so a frame the budget admits can end in an out-of-memory abort instead of a typed error.
- evidence: filed findings of the ritk#876 judge at fa9c3d733, by reading; no near-cap decode was run. The same verdict filed, in the files that PR touched: `decode_jpeg2000_fragment` omits the invalid-layout `Codestream` error under `# Errors`, `mod.rs` keeps an `# Arguments` section, `jpeg_2000/tests.rs` is 1206 lines with a banner comment, the encoder tests call the two-argument decode past the budget, and the regression test is 64-bit only.
- reopen: at the next change under `crates/ritk-codecs/src/jpeg_2000/`, or when the backlog has room, file the item: measure one admitted frame's peak allocation with dhat, then make the tile buffers reserve with `try_reserve_exact`.

<a id="RITK-DICOM-ANONYMIZE-STUDY-002"></a>
## RITK-DICOM-ANONYMIZE-STUDY-002: filed judge findings on the study export are open
- risk: a `create_dir_all` failure returns `Tree`; the anonymize `Retained` has no `#[source]`; `Instance` boxes `dyn Error`; emptied folders stay after a failed run; no export test reaches `Retained`; the I/O-error arm of `read_source` and the `source` of `Unreadable` are untested; a text file that begins with `DICM` is reported as unreadable; `reader/detection.rs`, `reader/dicomdir_bytes.rs` and `export_source.rs` each test for the `DICM` prefix.
- evidence: filed findings of the judges of ritk#914, #917, #919, #920, #921, #1131 and #1132, in each PR's verdict comments.
- reopen: at the next change under `crates/ritk-io/src/format/dicom/anonymize/`, `export_tree.rs` or `export_source.rs`.

<a id="RITK-DICOM-ANONYMIZE-META-004"></a>
## RITK-DICOM-ANONYMIZE-META-004: filed judge findings on group 0002 removal and frame sizing are open
- risk: a file with a short file meta group length exports with this library's implementation identifiers while other files keep the source's, and no record states the difference; group 0002 elements inside a defined-length UN value are never visited; the group 0002 tests use only the default profile, and one asserts a value that is `None` before anonymization; the `anonymize_dataset` Rustdoc omits the removal; the bytes-per-sample overflow of the frame-size check is untested; an object holding only Float Pixel Data can receive the frame-size report.
- evidence: filed findings in the judge verdict comments on ritk#1124 and #1129.
- reopen: at the next change to `anonymize/mod.rs`, `anonymize/file_meta.rs` or `anonymize/verify/geometry.rs`.

<a id="RITK-DICOM-VERIFY-GATE-005"></a>
## RITK-DICOM-VERIFY-GATE-005: filed judge findings on the export gate and its reports are open
- risk: `VerifyIssue::ResidualIdentifier` is public and nothing produces it; the `UidMismatch` doc names a Frame of Reference expectation no code checks; the `verify_dicom_file` `# Errors` section says it fails on a file that does not open, but it records `ParseFailure`; the prohibited-value scan does not read AS or TM elements and the field doc does not say so; an unreadable SamplesPerPixel is reported ahead of a zero Rows, and as "not a number" when it is a number outside `u32`; no test pins that an absent SamplesPerPixel counts as 1; the `files` field doc names a `report_all` option that does not exist; a file with a Study or Series mismatch does not register its SOPInstanceUID, so a later duplicate of it is not reported; the `Retained` messages say "written file(s)" for a target that may never have been written, and std maps two dropped-share errors to `NotFound`; `anonymize_dicom_directory` drops directory entries that fail to read; `_ritk/io.pyi` omits the unreadable-file error; no viewer test checks the status text for an unreadable file.
- evidence: filed findings in the judge verdict comments on ritk#1133, #1134, #1135, #1136 and #1138.
- reopen: at the next change to `anonymize/verify.rs`, `anonymize/verify/`, `anonymize/directory.rs` or `export_source.rs`.

<a id="RITK-PUSH-GATE-HOST-001"></a>
## RITK-PUSH-GATE-HOST-001: the pre-push gate times out on code pushes from the Windows host
- risk: the 600-second pre-push deadline ends the `ritk-snap` and `ritk-python` package gates, and the `ritk-io` gate while other builds hold the shared target; a retired run leaves its per-ref push lock; pull-request and push runs of hosted CI use an Ubuntu-only matrix, so the Windows-only `ritk-snap` tests run only on the scheduled and dispatched Windows job.
- evidence: the heads of ritk#1131 through #1136 and #1138 went up as rescue pushes after the gate was retired at its deadline, as the PR bodies of ritk#1133 through #1136 and #1138 and the verdict comments on ritk#1131 and #1132 record; the Atlas `scripts/git-hooks/pre-push` hook releases its push lock only from its exit trap and does not reclaim a holder on Windows.
- reopen: at the next change to the stack push gate, or at the next `ritk-snap` push.

## RITK-DICOM-MIXED-IOP-001

- The retained skull CT contains mixed orientations under the 2-, 89- and
  111-instance series UIDs. The 89-instance series mixes one coronal
  reformat with 88 sagittal planes. Projection onto the sagittal normal
  gives an apparent 207.360 mm span on a 2 mm grid, which previously
  produced 105 planes.
- A volume has one in-plane basis. The scalar and stored readers both
  check the two orientation vectors against the first known orientation
  at the existing component tolerance before reading pixel data.
- The regression checks rejection of the mixed file sets and exact
  calibrated pixels and geometry of the separately selected 88- and
  110-plane stacks.
- The stored-volume regression fails at the baseline. The candidate passes
  all 630 Rust tests in `ritk-io` and `ritk-python`, and all 26 geometry
  cases and 22 export and smoke controls on the locally rebuilt macOS
  ARM64 wheel.
- Release targets are `ritk-io` 0.9.1 and `ritk-python` 0.13.1. The
  post-merge skull CT matrix is the publication gate.

## RITK-DICOM-LJIF-001

- [patch] Compare each UID-selected original, basic and enhanced skull CT
  volume to independently decompressed source instances. The test compares
  every reconstructed voxel plus shape, origin, spacing and direction.
- The published Raster 0.5.0 dependency rejects the frame's LJIF APP0 marker
  after series selection. The crates.io 0.5.1 archive matches the Consus branch
  `fix/consus-raster-ljif` and the registry checksum. A fresh registry consumer
  reconstructs the expected 16-bit sample.
- The wheel switches the NumPy bridge and matching PyO3 series to crates.io.
  Its build dependencies resolve from the registry or the RITK workspace.
- A locally packaged Raster 0.5.1 build passes all 15 wheel cases on
  macOS arm64. Five real export cases and the explicit UID selection
  smoke test also pass. The wheel built with Raster 0.5.0 fails all 15
  compressed reads.
- The regression uses existing RITK reconstruction for its controls.
  Orthogonal orientations in three series remain a separate geometry issue.

<a id="RITK-DICOM-ANONYMIZE-EXPORT-003"></a>
## RITK-DICOM-ANONYMIZE-EXPORT-003: filed judge findings on the numbered export and the gate are open
- risk: `anonymize/study.rs` keeps a `map_or(target, ..)` fallback no input reaches; export names past 999,999 stop sorting numerically; the source-path mapping is tested for `PatientLeak` only; the non-image study test does not assert the report's StudyInstanceUID and SOPInstanceUID were replaced; the misplaced-element fixture uses Implicit VR and does not assert the stray values.
- evidence: filed findings in the judge verdict comments on ritk#931, #932, #933 and #934.
- reopen: at the next change under `crates/ritk-io/src/format/dicom/anonymize/`.

<a id="RITK-DICOM-REPAIR-STUDY-002"></a>
## RITK-DICOM-REPAIR-STUDY-002: filed judge findings on the repair export and viewer tools are open
- risk: `repair/study.rs` `failed` duplicates the anonymize helper and its `!=` against the default summary has a surviving `==` mutant; no test reaches `Instance`, `Write` or `Retained`; the viewer ends held gestures before a dialog the reader may cancel, and repeats the left-out sentence in two modules.
- evidence: filed findings in the judge verdict comments on ritk#926, #927, #928 and #929.
- reopen: at the next change under `crates/ritk-io/src/format/dicom/repair/`, `anonymize/file_meta.rs` or `crates/ritk-snap/src/presentation/native_session/{repair,deidentify}.rs`.

## DICOM geometry and isotope quantities [major]

Series and slice geometry and PET activity now have dimensional storage. The
viewer gates SUV calculation on classic PET activity-concentration pixels.
Compound time metadata outside spatial Enhanced PET quantification remains open.

## Enhanced PET quantitative voxels [major]

The spatial multi-frame reader applies frame-scoped real-world mappings,
retains diagnostic values separately, and routes body-weight SUV to the
pointer, linked cursor, and fusion. The native Metal suite exercises the
viewer alongside the Part 10 quantification regression. The temporal and gated reader is recorded below.


## Temporal and gated Enhanced PET [major]

The reader groups nonspatial DICOM indices and retains source frame identity. The Part 10 regression interleaves time, cardiac and respiratory gates and position, checking decay, lookup tables, origin and the decoded-byte limit. The eframe and Windows View selectors share the selection operation.
The Mac all-target build and 1,482 Metal checks passed. The Windows ring build requires SDK headers. See the [original platform record](https://github.com/ryancinsight/ritk/blob/7a282c087924c75385c9d1fa197523ec2909a681/gap_audit.md#temporal-and-gated-enhanced-pet-major).

## Enhanced PET concatenations [minor]

Selecting one member resolves its concatenation UID. Shuffled members preserve time, gates, local calibration, patient geometry, display samples and SUV. Reject overlap, missing first members and aggregate budget overruns. An optional [declared total](https://github.com/ryancinsight/ritk/issues/1966) below two is invalid. A larger total makes missing members detectable. Retained bytes remain decodable after source changes.

The Mac suite passed 1,483 tests including eight Metal reruns. [Windows CI](https://github.com/ryancinsight/ritk/actions/runs/44623546473) ran four reader and two viewer tests at `a14251cd8123119ded76ff72bbacca65b19579fe` with SDK 10.0.26100.0. The Métis 0.2.0 capture checked the actual 1028 × 749 client area for a 1280 × 800 request, overlay, selected gate values and body-weight SUV.

## Published providers and spatial PET slice gaps [patch]

A complete two-member concatenation can skip a spatial plane. Given 4, 7, 13 and
16 mm positions at nominal 3 mm spacing, both display and SUV samples at 10 mm
equal the mean of their neighbors. Trace irregular spacing. Missing SOP members
and unavailable time gates remain coverage errors. Record the source of every
resampled plane within the decoded-byte budget and label interpolation and copied
edges for the selected gate.

The [original provider matrix](https://github.com/ryancinsight/ritk/blob/7a282c087924c75385c9d1fa197523ec2909a681/gap_audit.md#published-providers-and-spatial-pet-slice-gaps-patch)
records 1,484 reader and viewer tests and eight Metal projection cases.
[Windows 44641586577](https://github.com/ryancinsight/ritk/actions/runs/44641586577)
and [Windows 44651506776](https://github.com/ryancinsight/ritk/actions/runs/44651506776)
passed five reader cases, two viewer cases and the provenance overlay test.
The corresponding Mac runs passed 21 and 27 cases. Those builds used bundled
provider revisions. Verify integrated provider versions before promoting a lock.

## Enhanced PET on native DICOM datasets [patch]

The AsterSlice rollout preserves the upstream native dataset parser,
source-qualified measurements, and frame codecs. PET dimension and
concatenation validation now read the native dataset. Stored pixel
calibration stays independent of display rescale. The decay path
validates full civil timestamps and computes offsets before converting
elapsed time into Aequitas time. [Windows](https://github.com/ryancinsight/ritk/actions/runs/52696010333) recovered the [interrupted download](https://github.com/ryancinsight/ritk/issues/1971) on attempt three. [PMOD](scripts/qualify_pet/pmod/README.md) marked both PET objects DERIVED. Both Mediso CT objects have empty Frame of Reference UIDs. [Larger native inputs](https://github.com/ryancinsight/ritk/pull/1970) reach the geometry and concatenation checks. The [registry client](https://github.com/ryancinsight/ritk/issues/1974#issuecomment-8217466653) and [desktop checks](https://github.com/ryancinsight/ritk/issues/1975#issuecomment-8218701832) agree. [Build attestations](https://github.com/ryancinsight/ritk/issues/1961) remain open.

The 0.5 lock uses public compatibility commits for Apollo, Coeus, and
Hephaestus. Locked all-feature metadata resolves one registry Aequitas
0.5.0. The 58 selected PET, geometry, measurement, and Metal projection
tests pass. Registry package promotion requires the published provider
archives, including a Gaia version that admits Aequitas 0.5.0.

## 2026-11-21 · Series geometry quantities

The directory and stored-instance readers share series finalization. Series
spacing follows tensor-axis order and patient origin follows XYZ. The scan
keeps lengths through assembly, and the tensor interface converts them to
millimetres. The oblique Part 10 fixture exercises measured and fallback depth.

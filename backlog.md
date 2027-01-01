# RITK execution backlog

- [patch] Verify the locked `dependency-alignment` gate in hosted CI before closing [Atlas #1038](https://github.com/ryancinsight/atlas/issues/1038).

[minor] ritk-dicom 0.12.0 and ritk-io 0.24.0 — The [published readers](https://github.com/ryancinsight/ritk/issues/1974#issuecomment-8217466653) pass the [PMOD checks](scripts/qualify_pet/pmod/README.md) from a fresh registry client. Keep [earlier consumers](docs/ritk-stable-qualification.md#ritk-io-0221) and the single Mesh type across Helios and VTK.

[patch] AsterSlice 0.20.1 — The [published desktop packages](docs/ritk-stable-qualification.md#asterslice-0201-native-dicom-admission) pass the open PMOD checks with the [bounded native reader](crates/ritk-snap/src/dicom/study_open.md#large-native-dicom-files). Retain [0.20.0 controls](docs/ritk-stable-qualification.md#asterslice-0200-enhanced-pet-comparison). The [IDC v26 search](https://github.com/ryancinsight/ritk/actions/runs/52689734967) found no Enhanced PET. Seek a [scanner-exported pair](https://github.com/ryancinsight/ritk/issues/1929) for [fusion](backlog/RITK-SNAP-NATIVE-FUSION-001.md).

[patch] AsterSlice 0.19.1 — [Desktop downloads and illustrated manual](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.19.1) include [streaming import](docs/ritk-stable-qualification.md#asterslice-0191-folder-progress), [direct file selection](gap_audit.md#direct-dicom-member-selection) and [PET edits](gap_audit.md#pet-region-edits). Check Windows 10 and compare directly with RadiAnt. Qualify ritk-io 0.21.0 separately under [#1899](https://github.com/ryancinsight/ritk/issues/1899).

[minor] AsterSlice 0.18.0 — [Fuse two series and read PET regions](docs/manual/viewer.md#fuse-two-series-and-read-pet-uptake). Both [desktop downloads](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.18.0) passed [qualification](docs/ritk-stable-qualification.md#asterslice-0180-interactive-fusion). The [Enhanced PET follow-up](https://github.com/ryancinsight/ritk/issues/1896) ships in 0.20.0.

[minor] AsterSlice 0.17.0 uses [shared desktop ownership](https://github.com/ryancinsight/ritk/issues/1813), [native picker cancellation](https://github.com/ryancinsight/ritk/issues/1814) and [a third fusion pane](https://github.com/ryancinsight/ritk/issues/1815). The [installed executable matrix](docs/ritk-stable-qualification.md#asterslice-0170-desktop-consumer) passes with platform 0.7.1. See [remaining viewer features](https://github.com/ryancinsight/ritk/issues/1383).

[minor] AsterSlice 0.16.0 — The study command creates [decoded review copies](crates/ritk-io/src/format/dicom/anonymize/coded_study/design.md#local-review-after-compression) automatically. All [503 images](docs/ritk-stable-qualification.md#asterslice-0160-desktop-preview) match the independently decoded JPEG 2000 sources in both modes. The [Windows verification](scripts/qualify_study/wavelet/README.md) checks exact exports and compares both irreversible decoder paths with the mathematical reference. Verify Windows 10 and 11 and test approved lossless copies on the receiving workstation.

[minor] ritk-subject 0.2.0 and ritk-transform 0.8.0 — [Sealed upgrades](crates/ritk-subject/README.md#sealed-draft-migration) and [ITK file exchange](scripts/qualify_itk/verify.py) passed [joint qualification](https://github.com/ryancinsight/ritk/pull/1909).

[minor] ritk-transform 0.8.0 — [ITK parity](https://github.com/ryancinsight/ritk/pull/1607) passed on Linux, Windows NVIDIA and macOS. The five existing descriptions remain compatible. Coordinate publication with consumers separately.

[patch] [AsterSlice 0.13.1](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.13.1) uses RITK I/O 0.19.0. The [public downloads and full-volume checks](docs/ritk-stable-qualification.md#asterslice-0131-desktop-preview) passed. Repeat the desktop tests on Windows 10 and 11. Verify CT delivery and MRI planning separately on the receiving workstation.

[patch] AsterSlice 0.12.1 and ritk-io 0.18.0 — Repeat the [desktop checks](backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md) on Windows 10 and 11 and verify image count, geometry and pixel values on the receiving system. [Local OCR and frame review](docs/manual/dicom-workflow.md#mask-burned-in-text) obscured all scored fields in [24 returned MIDI-B blocks](docs/manual/development.md#midi-b-results). Changed pixels fell 24.8% across [13 radiographs](docs/manual/dicom-workflow.md#datasets-and-validation), with overlap remaining in all 13. Before distribution, have a qualified reader check tissue, initials, isolated names, the CT index and faint, mixed-intensity or clipped lettering on independent scanner layouts.

[patch] AsterSlice 0.10.1 — [Windows launch and console checks](https://github.com/ryancinsight/ritk/actions/runs/51222451554) passed on Windows Server 2025. Repeat the [portable desktop checks](https://github.com/ryancinsight/ritk/actions/runs/51235028277) on Windows 10 and 11. Keep signing in separate review.

[minor] AsterSlice 0.13.0 and ritk-io 0.19.0 — [coded CT and MRI study export](backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md) converts nine lossless inputs and reports conversions separately from missing or previously changed study dates and times. The [desktop preview](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.13.0) passed [Windows Server 2025 verification](https://github.com/ryancinsight/ritk/actions/runs/51342924330). Verify Windows 10 and 11, Safari and separate nonclinical CT and MRI imports on the receiving workstation. Keep [#1335](https://github.com/ryancinsight/ritk/issues/1335), [#1336](https://github.com/ryancinsight/ritk/issues/1336), [#1337](https://github.com/ryancinsight/ritk/issues/1337) and [#1339](https://github.com/ryancinsight/ritk/issues/1339) open for the remaining qualification work.

[minor] AsterSlice 0.7.0 — Qualify the [desktop import workflow](backlog/RITK-SNAP-NATIVE-LOAD-001.md) on Windows 10 and 11.

[minor] AsterSlice 0.5.0 — Verify standalone previews (#1544) and slice navigation (#1546) on each desktop. Require case-specific registration, contour and pixel privacy review. The local macOS run covers 1,224 viewer tests. Eight external-fixture tests remain unrun.

[minor] ritk-io 0.11.0 — Manual inspection is still required for embedded text. Track wider confidentiality work in #1338 and #1363.

[patch] ritk-nifti — Use the [stored-series trace](gap_audit.md#stored-series-deadline) to identify the active file and operation if the 60-second deadline recurs.

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)

Target: AsterSlice and RITK 1.0.0. The [sprint plan](docs/ritk-v1-sprint-plan.md) assigns repository and crate versions, dependencies and acceptance criteria. The [stable qualification record](docs/ritk-stable-qualification.md) tracks the release gates. [Executed verification](gap_audit.md#10-candidate-verification) records completed checks.

[major] [PR #1752](https://github.com/ryancinsight/ritk/pull/1752) shipped [28 aligned versions](CHANGELOG.md#ritk-libraries-for-ritk-io-0190). All [registry checks](docs/ritk-stable-qualification.md#asterslice-0130-desktop-preview-and-ritk-io-0190) passed, including the RGB and grayscale precision test for ritk-png 0.7.0 (#1219).

[patch] [Shared colormaps](gap_audit.md#scalar-display-range) preserve finite endpoint contrast. Recheck [rigid fits](docs/ritk-stable-qualification.md#rigid-registration) for registration 0.62.0 and spatial 0.10.1 before release. Track remaining geometry and codec work in [#1875](https://github.com/ryancinsight/ritk/issues/1875) and [#1868](https://github.com/ryancinsight/ritk/issues/1868).

## Active release sequence

[patch] [#1917](https://github.com/ryancinsight/ritk/issues/1917) — All 28 released pairs and the fresh archive client pass [qualification](docs/ritk-stable-qualification.md#reviewed-registry-versions). Qualify the [next reader cohort](https://github.com/ryancinsight/ritk/issues/1899) separately.

[major] The external geometry consumer shares Spatial and Image 0.10.0 with Segmentation 0.9.0. Batch index order and remaining raw length APIs stay open in #1173 and #1174.

Begin at the AsterSlice 0.4.0 candidate. Each active minor has ten separately checked sprint exits, from its .0 opening gate through its .9 acceptance gate. Use .10+ for remaining required work before opening the next minor. [Patch-by-patch checklist](docs/ritk-stable-qualification.md#patch-sprint-checklist)

[minor] ritk-photogrammetry 0.2.0 — [Optical estimates](docs/adr/0075-capture-priors.md) use published Consus Raster and the merged Theia camera revision. Qualify the Theia registry version before packaging the consumer.

### Priority work

- [minor] ritk-model 0.7.0 — Maintain the seeded S6 API for one migration release. Verify downstream checkpoints before its planned removal in 0.8 (#1485).
- [minor] ritk-morphology 0.3.0 — [Qualify binary closing](gap_audit.md#binary-closing) before coordinated publication to the registry and verification of the filter and core consumers.
- [x] [patch] RITK Filter 0.7.1. Correct [nearest-site selection](gap_audit.md#physical-distance-transform-patch) at ties in physical space ([#1535](https://github.com/ryancinsight/ritk/issues/1535)).
- [major] RITK I/O 0.10.0. [Study repair](gap_audit.md#native-dataset-recovery-minor) recovers three native encodings and protects correction history. [Ordinary import](https://github.com/ryancinsight/ritk/pull/1443) follows the accepted [source framing decision](docs/adr/0073-dicom-input-framing.md). Verify strict parsing, five Windows cases, [export provenance](gap_audit.md#import-source-framing-patch) and installed viewers for [#1432](https://github.com/ryancinsight/ritk/issues/1432).
- [patch] Extend four-cycle MRI replay to Firefox. A failed replacement must retain the last accepted frame.
- [patch] Verify four [native session](https://github.com/ryancinsight/ritk/issues/1414) captures per platform and six default-feature grid tests with a real brush stroke. Track interactive host support separately.
- [patch] After the [Chrome MR replay](scripts/browser_window.py) of [per-image windows](https://github.com/ryancinsight/ritk/issues/1308), verify installed Windows controls and PET presets on both hosts. Track the opening plane’s [initial contrast](https://github.com/ryancinsight/ritk/issues/1283), [fractional display windows](https://github.com/ryancinsight/ritk/issues/1424) and [window controls](https://github.com/ryancinsight/ritk/issues/1233) for AsterSlice 0.4.0.
- [patch] Keep [VTK 0.6.0](docs/adr/0071-flat-mesh-cell-storage.md) with the [Spatial 0.7.0 release](docs/adr/0070-checked-voxel-spacing.md). Verify the packaged VTK crate against published Spatial before restoring automatic publication.
- [patch] Verify [stored padding](https://github.com/ryancinsight/ritk/issues/1305) through the remaining encapsulated codecs. The session histogram and rectangle tool now use the decoded mask for classic CT.
- [ ] [patch] Verify the packaged Segmentation 0.6.1 consumer with the [SLIC convergence fix](gap_audit.md#slic-convergence-patch) (#1194) and check compatibility with 0.6.0 before automatic enrollment.
- [ ] [major] Keep offset thresholding (#1474) and three-way label collisions (#1475) outside the patch release pending [compatibility review](gap_audit.md#segmentation-compatibility-major).

| Target | Backlog work and disposition |
| --- | --- |
| 0.4.x | [Encoded study qualification](backlog/RITK-SNAP-FORMAT-VIEWER-001.md), [JPEG Lossless CT verification](gap_audit.md#ritk-dicom-ljif-001) and [Windows launch #1157](https://github.com/ryancinsight/ritk/pull/1157). |
| 0.5.x | [major] Coordinate the downstream release of [checked voxel spacing 0.7.0](docs/adr/0070-checked-voxel-spacing.md) for [#1170](https://github.com/ryancinsight/ritk/issues/1170). [Calibration and units](backlog/RITK-DICOM-CALIBRATION-UNITS-001.md), [pixel aspect](backlog/RITK-DICOM-PIXEL-ASPECT-RESOLUTION-001.md), [JPEG 2000 working memory](gap_audit.md#RITK-J2K-TILE-ALLOCATION-001), [format read budgets](backlog/SEC-446-05.md), [parser coverage](backlog/RITK-GAP-2026-08-20-02.md), [fixture retention](backlog/RITK-FIXTURE-RETENTION-001.md) and [raster provider work #1147](https://github.com/ryancinsight/ritk/pull/1147). |
| 0.6.x | [patch] Verify [STAPLE probabilities](gap_audit.md#binary-staple-patch) in the packaged segmentation consumer. [Format conversion and participating adapters](backlog/RITK-FORMAT-CONVERSION-001.md), [open/launch](backlog/RITK-SNAP-NATIVE-OPEN-001.md), [export verification](backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md), [numbered export follow-ups](gap_audit.md#RITK-DICOM-ANONYMIZE-EXPORT-003) and [repair follow-ups](gap_audit.md#RITK-DICOM-REPAIR-STUDY-002). |
| 0.7.x | [Oblique MPR and its prerequisites](backlog/RITK-SNAP-OBLIQUE-NATIVE-001.md), [measurement convention](backlog/RITK-SNAP-MEASUREMENT-UNITS-001.md), [ROI behavior](backlog/RITK-SNAP-ROI-NATIVE-001.md), [CT/MR registration](.github/workflows/asterslice-registration.yml) and [large-study resource bounds](backlog/RITK-SNAP-LARGE-STUDY-001.md). |
| 0.8.x | [Advanced tools](#M-viewer-advanced), [mesh](backlog/RITK-MESH-CONVERSION-001.md) and [tractogram](backlog/RITK-TRACTOGRAM-CONVERSION-001.md) conversion, [native input](backlog/RITK-SNAP-NATIVE-INPUT-PARITY-001.md) and [eframe removal](backlog/RITK-SNAP-EFRAME-REMOVAL-001.md). |
| 0.9.x | [Stable qualification](backlog/ritk-stable-qualification.md), [release version history](backlog/RITK-GAP-2026-08-20-07.md), [lint/rustdoc floors](backlog/RITK-GAP-2026-08-20-06.md) and [CI gate](backlog/RITK-CI-MERGE-GATE-001.md). |

# Milestones
<a id="M-viewer-reading"></a>
## M-viewer-reading — 0.2.0 — read a single study on the native shell
- exit: `cargo nextest run -p ritk-snap -E 'test(pointer_bindings) or test(modifier_gesture) or test(native_annotation) or test(native_display) or test(native_view_transform) or test(native_overlay_text) or test(measure_set)'`
- [patch] One workstation serves Windows and the web. Chromium verifies real MR and CT comparison, measurements and the three MRI planes. The [reading checklist](backlog/RITK-SNAP-RADIANT-UI-001.md) records host verification and display-coordinate navigation against the [manual comparison](docs/manual/features.md#reading-workstation-parity).
- needs: none
- non-goals: PACS, archive, 3D rendering
<a id="M-viewer-compare"></a>
## M-viewer-compare — 0.7.0 — compare series by patient position
- exit: `cargo nextest run -p ritk-snap -E 'test(native_linked_display) or test(native_grid_cursor) or test(native_manual_alignment) or test(native_cross_reference) or test(native_scroll_matches_physical) or test(patient_stack) or test(native_load) or test(native_projection) or test(oblique)'`; `metis-browser-dicom.yml` green on chromium jobs
- [minor] In physical order, automatic slice linking, reference lines and the comparison cursor use the displayed planes, including qualified sagittal and coronal reformats. After [sorting](gap_audit.md#sorted-comparisons-patch), the brush, position links, reference lines, grid cursor and registration preview follow the displayed plane (#1462). Point measurements, calibration and [annotation edits](gap_audit.md#sorted-annotations-patch) follow the owning image across re-sorts. The [comparison checklist](docs/manual/comparison-checklist.md) records manual slice alignment, intersecting-plane overlays and per-pane 1:1 zoom limits. Linked display settings and the patient-space grid cursor share the desktop and browser implementation.
<a id="RITK-BROWSER-READ-001"></a><a id="RITK-BROWSER-WEBGPU-001"></a>
- [minor] The scalar reader transfers its pixel allocation to the viewer. All nine [saved-study browser scenarios](gap_audit.md#saved-study-browser-qualification-patch) passed on main, including four consecutive Chromium loads and hosted WebGPU. The [viewer checklist](docs/ritk-stable-qualification.md) records exact three-plane readback on native Apple-silicon and Intel Safari.
- needs: M-viewer-reading
- non-goals: fusion
<a id="M-viewer-access"></a>
## M-viewer-access — 0.4.0 — get studies in and images out
- exit: `cargo nextest run -p ritk-snap -E 'test(native_open) or test(native_tags) or test(native_export) or test(native_session_round_trip) or test(native_pacs) or test(native_archive)'`
- exit: `cargo nextest run -p ritk-snap -E 'test(=presentation::native_session::tests::anonymize::native_anonymize_basic_replaces_identifiers_and_instance_uids)'` (export a de-identified study copy)
- exit: `cargo nextest run -p ritk-snap -E 'test(=presentation::native_session::tests::repair::native_repair_writes_a_corrected_copy_and_leaves_the_source)'` (write a repaired study copy)
- [x] [major] Use counted ordinals and safe verification diagnostics in flat exports ([#1334](https://github.com/ryancinsight/ritk/issues/1334), [ADR 0068](docs/adr/0068-number-dicom-directory-exports.md)). Keep identifying path callbacks private.
- [minor] Open a verified export from the Anonymize menu. The [qualification checklist](docs/ritk-stable-qualification.md) covers folder opening in the browser, the downloaded MRI and stable initial selection on the five-series CT for both export profiles.
- [minor] Web Basic and Strict ZIP export and immediate reopen pass the retained five-series CT check. Repeat download delivery on Safari with the shared phantom.
- needs: M-viewer-compare
- non-goals: cloud storage
<a id="M-viewer-advanced"></a>
## M-viewer-advanced — 1.0.0 — advanced reading tools
- exit: `cargo nextest run -p ritk-snap -E 'test(native_filter) or test(native_vr) or test(native_fusion) or test(native_dynamic) or test(native_documents) or test(native_movie) or test(native_shell)'`
- exit: `cargo semver-checks` for `ritk-snap` against a source baseline and for the published Rust surface against registry baselines. Run `cargo publish --dry-run` for the publishable dependency closure. Verify the installed viewer through its application distribution.
- exit: `cargo doc` with no new warnings; zero open correctness items and verified compatibility for AsterSlice controls, the CLI, Python and published Rust crate APIs ([ADR 0059](docs/adr/0059-release-scope-1-0.md))
- [patch] The macOS ARM64 Python wheel passes the SimpleITK denoising and squared-magnitude comparisons. Cross-platform Python qualification remains open.
- needs: M-viewer-access
- non-goals: encrypted ZIP, optical disc burning, unlisted RadiAnt add-ons
- [patch] Manual documentation qualification compares a development branch against its merge base with the default branch.

# Items

## Viewer integration checklist
- [ ] [patch] Advance the lock to merged provider revisions and repeat native viewer and registry package verification on the integration head. [Completed integration checks](gap_audit.md#viewer-integration-evidence)

<a id="RITK-DICOM-MIXED-IOP-001"></a>- [RITK-DICOM-MIXED-IOP-001](gap_audit.md#ritk-dicom-mixed-iop-001) — Reject mixed orientations at DICOM volume import [patch] — RITK I/O 0.9.1 and RITK Python 0.13.1 candidate verified locally

<a id="RITK-DICOM-LJIF-001"></a>- [RITK-DICOM-LJIF-001](gap_audit.md#ritk-dicom-ljif-001) — Verify skull CT JPEG Lossless import [patch] — release qualification

<a id="ritk-stable-qualification"></a>- [RITK-STABLE-QUALIFICATION](backlog/ritk-stable-qualification.md) — qualify the 0.4.0 candidate and track release gates through 1.0.0 — todo
<a id="RITK-FORMAT-RESCUE-RECONCILE-001"></a>- [RITK-FORMAT-RESCUE-RECONCILE-001](backlog/RITK-FORMAT-RESCUE-RECONCILE-001.md) — Rehome format work from stale rescue branches — blocked
<a id="RITK-GAP-2026-08-20-02"></a>- [RITK-GAP-2026-08-20-02](backlog/RITK-GAP-2026-08-20-02.md) — Fuzz supported format parsers — todo
<a id="RITK-VTK-IMAGE-CONTRACT-001"></a>- [RITK-VTK-IMAGE-CONTRACT-001](backlog/RITK-VTK-IMAGE-CONTRACT-001.md) — Separate VTK image semantics — todo
<a id="SEC-446-05"></a>- [SEC-446-05](backlog/SEC-446-05.md) — Bound parser header counts by ImageReadBudget — todo
<a id="RITK-NRRD-NIFTI-001"></a>- [RITK-NRRD-NIFTI-001](backlog/RITK-NRRD-NIFTI-001.md) — Convert NRRD and NIfTI volumes — blocked
<a id="RITK-METAIMAGE-CONVERSION-001"></a>- [RITK-METAIMAGE-CONVERSION-001](backlog/RITK-METAIMAGE-CONVERSION-001.md) — Preserve MetaImage volume semantics — todo
<a id="RITK-MINC-CONVERSION-001"></a>- [RITK-MINC-CONVERSION-001](backlog/RITK-MINC-CONVERSION-001.md) — Preserve MINC volume semantics — blocked
<a id="RITK-MIF-CONVERSION-001"></a>- [RITK-MIF-CONVERSION-001](backlog/RITK-MIF-CONVERSION-001.md) — Preserve MRtrix image semantics — blocked
<a id="RITK-MGH-CONVERSION-001"></a>- [RITK-MGH-CONVERSION-001](backlog/RITK-MGH-CONVERSION-001.md) — Preserve MGH and MGZ volume semantics — todo
<a id="RITK-VTK-VOLUME-CONVERSION-001"></a>- [RITK-VTK-VOLUME-CONVERSION-001](backlog/RITK-VTK-VOLUME-CONVERSION-001.md) — Preserve VTK image-volume semantics — blocked
<a id="RITK-SNAP-OBLIQUE-SESSION-WIRING-001"></a>- [RITK-SNAP-OBLIQUE-SESSION-WIRING-001](backlog/RITK-SNAP-OBLIQUE-SESSION-WIRING-001.md) — Wire the oblique session pane — blocked
<a id="RITK-DICOM-CALIBRATION-UNITS-001"></a>- [RITK-DICOM-CALIBRATION-UNITS-001](backlog/RITK-DICOM-CALIBRATION-UNITS-001.md) — Preserve DICOM values and units — blocked
<a id="RITK-CI-MERGE-GATE-001"></a>- [RITK-CI-MERGE-GATE-001](backlog/RITK-CI-MERGE-GATE-001.md) — Gate pull requests through one CI check — todo
<a id="RITK-GIFTI-SURFACE-001"></a>- [RITK-GIFTI-SURFACE-001](backlog/RITK-GIFTI-SURFACE-001.md) — Preserve complete GIFTI surface documents — todo
<a id="RITK-MESH-CONVERSION-001"></a>- [RITK-MESH-CONVERSION-001](backlog/RITK-MESH-CONVERSION-001.md) — Convert supported mesh formats — todo
<a id="RITK-TRACTOGRAM-CONVERSION-001"></a>- [RITK-TRACTOGRAM-CONVERSION-001](backlog/RITK-TRACTOGRAM-CONVERSION-001.md) — Convert supported tractogram formats — todo
<a id="RITK-GAP-2026-08-20-01"></a>- [RITK-GAP-2026-08-20-01](backlog/RITK-GAP-2026-08-20-01.md) — Retire duplicate X and X_native APIs — todo
<a id="RITK-RASTER-CONVERSION-001"></a>- [RITK-RASTER-CONVERSION-001](backlog/RITK-RASTER-CONVERSION-001.md) — Convert PNG TIFF and JPEG rasters — blocked
<a id="RITK-SNAP-OBLIQUE-SESSION-MODULES-001"></a>- [RITK-SNAP-OBLIQUE-SESSION-MODULES-001](backlog/RITK-SNAP-OBLIQUE-SESSION-MODULES-001.md) — Separate native oblique session concerns — blocked
<a id="RITK-DICOM-CONVERSION-001"></a>- [RITK-DICOM-CONVERSION-001](backlog/RITK-DICOM-CONVERSION-001.md) — Convert DICOM series through RITK — blocked
<a id="RITK-FORMAT-CONVERSION-001"></a>- [RITK-FORMAT-CONVERSION-001](backlog/RITK-FORMAT-CONVERSION-001.md) — Convert supported formats through RITK — blocked
<a id="RITK-SNAP-OBLIQUE-NATIVE-001"></a>- [RITK-SNAP-OBLIQUE-NATIVE-001](backlog/RITK-SNAP-OBLIQUE-NATIVE-001.md) — Native oblique MPR — blocked
<a id="RITK-GAP-2026-08-20-04"></a>- [RITK-GAP-2026-08-20-04](backlog/RITK-GAP-2026-08-20-04.md) — Reconcile tracked imaging payload provenance — todo
<a id="RITK-GAP-2026-08-20-06"></a>- [RITK-GAP-2026-08-20-06](backlog/RITK-GAP-2026-08-20-06.md) — Raise lint and documentation floors — todo
<a id="RITK-GAP-2026-08-20-08"></a>- [RITK-GAP-2026-08-20-08](backlog/RITK-GAP-2026-08-20-08.md) — Complete registration and dispatch chapters — todo
<a id="RITK-SNAP-OBLIQUE-APP-TESTS-001"></a>- [RITK-SNAP-OBLIQUE-APP-TESTS-001](backlog/RITK-SNAP-OBLIQUE-APP-TESTS-001.md) — Verify oblique adapter boundaries — blocked
<a id="RITK-TEST-DATASET-RELAY-001"></a>- [RITK-TEST-DATASET-RELAY-001](backlog/RITK-TEST-DATASET-RELAY-001.md) — Externalize large public test datasets — blocked
<a id="RITK-SNAP-OBLIQUE-SESSION-TESTS-001"></a>- [RITK-SNAP-OBLIQUE-SESSION-TESTS-001](backlog/RITK-SNAP-OBLIQUE-SESSION-TESTS-001.md) — Verify oblique rendering and startup — blocked
<a id="RITK-SNAP-OBLIQUE-INTERACTION-TESTS-001"></a>- [RITK-SNAP-OBLIQUE-INTERACTION-TESTS-001](backlog/RITK-SNAP-OBLIQUE-INTERACTION-TESTS-001.md) — Verify complete native gestures — blocked
<a id="RITK-SNAP-OBLIQUE-MANUAL-001"></a>- [RITK-SNAP-OBLIQUE-MANUAL-001](backlog/RITK-SNAP-OBLIQUE-MANUAL-001.md) — Demonstrate oblique MPR in the user manual — blocked
<a id="RITK-FORMAT-BULK-DECODE-001"></a>- [RITK-FORMAT-BULK-DECODE-001](backlog/RITK-FORMAT-BULK-DECODE-001.md) — Decode sample buffers through one bulk path — todo
<a id="RITK-SNAP-INTERACTION-REGIONS-001"></a>- [RITK-SNAP-INTERACTION-REGIONS-001](backlog/RITK-SNAP-INTERACTION-REGIONS-001.md) — Separate interaction test families — todo
<a id="RITK-GAP-2026-08-20-05"></a>- [RITK-GAP-2026-08-20-05](backlog/RITK-GAP-2026-08-20-05.md) — Derive test budgets and remove dead filters — todo
<a id="RITK-GAP-2026-08-20-07"></a>- [RITK-GAP-2026-08-20-07](backlog/RITK-GAP-2026-08-20-07.md) — Restore the changelog version axis — todo
<a id="RITK-SNAP-OBLIQUE-APP-ADAPTER-001"></a>- [RITK-SNAP-OBLIQUE-APP-ADAPTER-001](backlog/RITK-SNAP-OBLIQUE-APP-ADAPTER-001.md) — Route oblique viewer actions — todo
<a id="RITK-SNAP-RADIANT-UI-001"></a>- [RITK-SNAP-RADIANT-UI-001](backlog/RITK-SNAP-RADIANT-UI-001.md) — Organize a multi-series DICOM viewer workspace — done [minor]
<a id="RITK-SNAP-OBLIQUE-ROUTING-001"></a>- [RITK-SNAP-OBLIQUE-ROUTING-001](backlog/RITK-SNAP-OBLIQUE-ROUTING-001.md) — Route native oblique input — blocked
<a id="RITK-BROWSER-TOOL-TRACE-001"></a>- [RITK-BROWSER-TOOL-TRACE-001](backlog/RITK-BROWSER-TOOL-TRACE-001.md) — Publish ROI results in the browser journey — todo
<a id="RITK-SNAP-EFRAME-REMOVAL-001"></a>- [RITK-SNAP-EFRAME-REMOVAL-001](backlog/RITK-SNAP-EFRAME-REMOVAL-001.md) — Remove the eframe shell — blocked
<a id="RITK-SNAP-NATIVE-ARCHIVE-001"></a>- [RITK-SNAP-NATIVE-ARCHIVE-001](backlog/RITK-SNAP-NATIVE-ARCHIVE-001.md) — Keep a local study archive — blocked
<a id="RITK-SNAP-NATIVE-DOCUMENTS-001"></a>- [RITK-SNAP-NATIVE-DOCUMENTS-001](backlog/RITK-SNAP-NATIVE-DOCUMENTS-001.md) — Display reports, PDFs and video objects — todo
<a id="RITK-SNAP-NATIVE-DYNAMIC-001"></a>- [RITK-SNAP-NATIVE-DYNAMIC-001](backlog/RITK-SNAP-NATIVE-DYNAMIC-001.md) — Add time-intensity curves and DSA — todo
<a id="RITK-SNAP-NATIVE-EXPORT-001"></a>- [RITK-SNAP-NATIVE-EXPORT-001](backlog/RITK-SNAP-NATIVE-EXPORT-001.md) — Export and copy displayed images — todo
<a id="RITK-SNAP-NATIVE-FILTERS-001"></a>- [RITK-SNAP-NATIVE-FILTERS-001](backlog/RITK-SNAP-NATIVE-FILTERS-001.md) — Apply image filters natively — todo
<a id="RITK-SNAP-NATIVE-FUSION-001"></a>- [RITK-SNAP-NATIVE-FUSION-001](backlog/RITK-SNAP-NATIVE-FUSION-001.md) — Fuse series and read SUV natively [minor]. Resolve the [large multiframe limit](https://github.com/ryancinsight/ritk/issues/1965) before testing registration with larger open studies.
<a id="RITK-SNAP-NATIVE-LOAD-001"></a>- [RITK-SNAP-NATIVE-LOAD-001](backlog/RITK-SNAP-NATIVE-LOAD-001.md) — [minor] 0.7.0 links ready series during indexed import. Windows folder selection passed. Verify the Mac folder dialogs next.
<a id="RITK-SNAP-NATIVE-INPUT-PARITY-001"></a>- [RITK-SNAP-NATIVE-INPUT-PARITY-001](backlog/RITK-SNAP-NATIVE-INPUT-PARITY-001.md) — Finish native input parity — todo
<a id="RITK-SNAP-NATIVE-OPEN-001"></a>- [RITK-SNAP-NATIVE-OPEN-001](backlog/RITK-SNAP-NATIVE-OPEN-001.md) — Open files, archives and drops natively — todo
<a id="RITK-SNAP-NATIVE-OVERLAY-TEXT-001"></a>- [RITK-SNAP-NATIVE-OVERLAY-TEXT-001](backlog/RITK-SNAP-NATIVE-OVERLAY-TEXT-001.md) — Draw clinical image overlays natively — todo
<a id="RITK-SNAP-NATIVE-PACS-001"></a>- [RITK-SNAP-NATIVE-PACS-001](backlog/RITK-SNAP-NATIVE-PACS-001.md) — Query and receive PACS studies natively — todo
<a id="RITK-SNAP-NATIVE-PROJECTION-001"></a>- [RITK-SNAP-NATIVE-PROJECTION-001](backlog/RITK-SNAP-NATIVE-PROJECTION-001.md) — Select projections from the native menu — todo
<a id="RITK-SNAP-NATIVE-RT-001"></a>- [RITK-SNAP-NATIVE-RT-001](backlog/RITK-SNAP-NATIVE-RT-001.md) — Show RT structures and dose natively — todo
<a id="RITK-SNAP-NATIVE-SHELL-001"></a>- [RITK-SNAP-NATIVE-SHELL-001](backlog/RITK-SNAP-NATIVE-SHELL-001.md) — Finish native shell integration — todo
<a id="RITK-SNAP-NATIVE-TAGS-001"></a>- [RITK-SNAP-NATIVE-TAGS-001](backlog/RITK-SNAP-NATIVE-TAGS-001.md) — Show searchable DICOM tags natively — todo
<a id="RITK-SNAP-NATIVE-VR-001"></a>- [RITK-SNAP-NATIVE-VR-001](backlog/RITK-SNAP-NATIVE-VR-001.md) — Render volumes in the native shell — todo
<a id="RITK-SNAP-NATIVE-SEGMENTATION-001"></a>- [RITK-SNAP-NATIVE-SEGMENTATION-001](backlog/RITK-SNAP-NATIVE-SEGMENTATION-001.md) — [minor] [Label selection](gap_audit.md#labels-menu-minor) and [brush sizing](gap_audit.md#brush-size-minor) work on the active panel. [Installer metadata](gap_audit.md#windows-installer-identity-patch) matches 0.4.0. [Installed Windows import](gap_audit.md#installed-label-import-patch) preserves the selected row on rejection.
<a id="SEC-MIF-DETACHED-DEVICE-NAME-001"></a>- [SEC-MIF-DETACHED-DEVICE-NAME-001](backlog/SEC-MIF-DETACHED-DEVICE-NAME-001.md) — Refuse device names as .mif detached data and pin the check's order — todo
<a id="RITK-MGH-ERROR-TEST-PINS-001"></a>- [RITK-MGH-ERROR-TEST-PINS-001](backlog/RITK-MGH-ERROR-TEST-PINS-001.md) — Pin the MGH error fields and limits that mutants survive — todo
<a id="RITK-SNAP-EFRAME-DELETE-001"></a>- [RITK-SNAP-EFRAME-DELETE-001](backlog/RITK-SNAP-EFRAME-DELETE-001.md) — Delete the eframe entry points — todo
<a id="RITK-SNAP-EFRAME-PORT-001"></a>- [RITK-SNAP-EFRAME-PORT-001](backlog/RITK-SNAP-EFRAME-PORT-001.md) — Port smoothing and segmentation filter ranges — todo
<a id="RITK-SNAP-EFRAME-PORT-002"></a>- [RITK-SNAP-EFRAME-PORT-002](backlog/RITK-SNAP-EFRAME-PORT-002.md) — Port morphology, geometry, CPR and pointwise filter ranges — todo
<a id="RITK-SNAP-EFRAME-PORT-003"></a>- [RITK-SNAP-EFRAME-PORT-003](backlog/RITK-SNAP-EFRAME-PORT-003.md) — Port filter labels and starting parameters — todo
<a id="RITK-SNAP-DICOM-GRAPHICS-001"></a>- [RITK-SNAP-DICOM-GRAPHICS-001](backlog/RITK-SNAP-DICOM-GRAPHICS-001.md) — Display DICOM graphic overlay planes — todo
<a id="RITK-SNAP-ROI-EDIT-001"></a>- [RITK-SNAP-ROI-EDIT-001](backlog/RITK-SNAP-ROI-EDIT-001.md) — Move and resize image regions — todo
<a id="RITK-SNAP-MARK-EDIT-001"></a>- [RITK-SNAP-MARK-EDIT-001](backlog/RITK-SNAP-MARK-EDIT-001.md) — Edit completed angles and drawn marks — todo
<a id="RITK-SNAP-ANNOTATION-TEXT-001"></a>- [RITK-SNAP-ANNOTATION-TEXT-001](backlog/RITK-SNAP-ANNOTATION-TEXT-001.md) — Position readable annotation labels — todo
<a id="RITK-SNAP-ANNOTATION-COPY-001"></a>- [RITK-SNAP-ANNOTATION-COPY-001](backlog/RITK-SNAP-ANNOTATION-COPY-001.md) — Copy and duplicate image annotations — todo
<a id="RITK-SNAP-US-REGION-001"></a>- [RITK-SNAP-US-REGION-001](backlog/RITK-SNAP-US-REGION-001.md) — Measure calibrated ultrasound regions — todo
<a id="RITK-SNAP-FORMAT-VIEWER-001"></a>- [RITK-SNAP-FORMAT-VIEWER-001](backlog/RITK-SNAP-FORMAT-VIEWER-001.md) — Exercise encoded studies in the viewer — todo
<a id="RITK-SNAP-CUSTOM-WINDOW-001"></a>- [RITK-SNAP-CUSTOM-WINDOW-001](backlog/RITK-SNAP-CUSTOM-WINDOW-001.md) — Retain precise custom window settings — todo
<a id="RITK-SNAP-LARGE-STUDY-001"></a>- [RITK-SNAP-LARGE-STUDY-001](backlog/RITK-SNAP-LARGE-STUDY-001.md) — Measure native study resource bounds — todo
<a id="RITK-SNAP-NAVIGATION-UNITS-001"></a>- [RITK-SNAP-NAVIGATION-UNITS-001](backlog/RITK-SNAP-NAVIGATION-UNITS-001.md) — Keep navigation in display coordinates — done [patch]
<a id="RITK-SNAP-IMAGE-FIT-001"></a>- [RITK-SNAP-IMAGE-FIT-001](backlog/RITK-SNAP-IMAGE-FIT-001.md) — Share continuous sample-aspect fitting — todo
<a id="RITK-SNAP-EFRAME-NAVIGATION-001"></a>- [RITK-SNAP-EFRAME-NAVIGATION-001](backlog/RITK-SNAP-EFRAME-NAVIGATION-001.md) — Paint pan and retain the press origin — todo
<a id="RITK-SNAP-ARROW-PROPERTIES-001"></a>- [RITK-SNAP-ARROW-PROPERTIES-001](backlog/RITK-SNAP-ARROW-PROPERTIES-001.md) — Edit arrow text and appearance — todo
<a id="RITK-SNAP-CALIBRATION-INPUT-001"></a>- [RITK-SNAP-CALIBRATION-INPUT-001](backlog/RITK-SNAP-CALIBRATION-INPUT-001.md) — Expose calibration sources and properties — todo
<a id="RITK-SNAP-MEASUREMENT-UNITS-001"></a>- [RITK-SNAP-MEASUREMENT-UNITS-001](backlog/RITK-SNAP-MEASUREMENT-UNITS-001.md) — Retain missing-spacing measurement units — todo
<a id="RITK-SNAP-ELLIPSE-CONSTRAINT-001"></a>- [RITK-SNAP-ELLIPSE-CONSTRAINT-001](backlog/RITK-SNAP-ELLIPSE-CONSTRAINT-001.md) — Constrain ellipse drawing to a circle — todo
<a id="RITK-SNAP-ELLIPSE-PIXEL-MASK-001"></a>- [RITK-SNAP-ELLIPSE-PIXEL-MASK-001](backlog/RITK-SNAP-ELLIPSE-PIXEL-MASK-001.md) — Show ellipse contributing-pixel outlines — todo
<a id="RITK-SNAP-ROI-NATIVE-001"></a>- [RITK-SNAP-ROI-NATIVE-001](backlog/RITK-SNAP-ROI-NATIVE-001.md) — Test native ROI creation and labels — todo
<a id="RITK-SNAP-ROI-LABEL-STATISTICS-001"></a>- [RITK-SNAP-ROI-LABEL-STATISTICS-001](backlog/RITK-SNAP-ROI-LABEL-STATISTICS-001.md) — Show complete ROI label statistics — todo
<a id="RITK-FIXTURE-RETENTION-001"></a>- [RITK-FIXTURE-RETENTION-001](backlog/RITK-FIXTURE-RETENTION-001.md) — Decide imaging fixture retention — blocked
<a id="RITK-DICOM-PIXEL-ASPECT-RESOLUTION-001"></a>- [RITK-DICOM-PIXEL-ASPECT-RESOLUTION-001](backlog/RITK-DICOM-PIXEL-ASPECT-RESOLUTION-001.md) — Resolve and retain pixel aspect on DICOM metadata — todo

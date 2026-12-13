# RITK v1.0.0 sprint plan

Baseline reviewed December 2, 2026 at [RITK main `fa8bd2e7`](https://github.com/ryancinsight/ritk/commit/fa8bd2e7dc0af31161e5042c83ea55902585f71c). The [execution backlog](../backlog.md) owns issue status, the [qualification checklist](ritk-stable-qualification.md) owns release sign-off, and the [gap audit](../gap_audit.md) holds dated receipts. [ADR 0059](adr/0059-release-scope-1-0.md) governs the four frozen surfaces and release authority. The [v1.0.0 readiness audit and roadmap](ritk-v1-roadmap.md) places every open issue and pull request on a numbered patch from 0.4.0 to 1.0.0.

## Baseline and priorities

| Finding | Consequence for the next sprint |
| --- | --- |
| AsterSlice is a **0.4.0 candidate**. The tree has DICOM access, empty startup and Windows CT/MR Tools wiring from [#1145](https://github.com/ryancinsight/ritk/pull/1145) and [#1146](https://github.com/ryancinsight/ritk/pull/1146). The recorded CT, MRI and Safari results span several older revisions. | Replay installed viewer workflows on the release revision. Confirm the Windows console and signed installer path in [#1157](https://github.com/ryancinsight/ritk/pull/1157), which was open at review. Real publisher enrollment remains an external Windows release dependency. |
| Main includes scalar precision fixes and general JPEG 2000/HTJ2K work from [#1148](https://github.com/ryancinsight/ritk/pull/1148), [#1149](https://github.com/ryancinsight/ritk/pull/1149) and [#1153](https://github.com/ryancinsight/ritk/pull/1153). The current I/O manifest is **0.10.0** while the last evidenced registry artifact is **0.9.1**. | Qualify codec-to-viewer behavior by syntax, sample representation and platform. Verify the staged I/O candidate and its downstream consumers before another I/O bump. |
| The manifests enumerate 43 members (32 registry libraries, three independently distributed products, seven internal imaging libraries and `xtask`). The tag/registry records and release gates have drifted from the manifests. | Confirm fresh registry and installed-wheel baselines. The explicit Rust release SemVer list omits `ritk-block-matching`, `ritk-image-io` and `ritk-parcellation`. PR SemVer also omits `ritk-image-io`. The automatic publication cohort excludes `ritk-io` pending explicit qualification. Reconcile [CI](../.github/workflows/ci.yml) and [Rust release](../.github/workflows/rust-release.yml) coverage before any 1.0 version bump. |
| The workspace still carries the optional eframe stack. The raster/Atlas overlay work in [#1147](https://github.com/ryancinsight/ritk/pull/1147) was open, with a reported local gate timeout. | Retain the owned native migration items. Reconcile the PR against the reviewed main revision and rerun affected gates on the integration revision. Restage unique work under existing owners when necessary. |
| The DICOM export checks demonstrate repeatable reopen and reference preservation for selected data. The audit still lists header, verifier, numbered export and repair findings. | Triage those findings against current main, close reproducible correctness defects and qualify actual header de-identification, source immutability and independent reopen. Record DICOM profile options and any excluded objects explicitly. |

## Source findings and qualification gaps

| Source finding at the review revision | Scheduled response |
| --- | --- |
| Main already has independent scalar and JPEG 2000/HTJ2K fixtures. The viewer's format item still identifies gaps in color/video, RT Dose and SOP-specific presentation. Existing format tests cover different boundaries, from codec samples to installed-app readback. | At 0.4.2–0.4.5, derive supported cases from codec/adapter code and record exact evidence at every claimed boundary. Recheck RT Dose scaling and offsets at 0.8.2. [Format viewer item](../backlog/RITK-SNAP-FORMAT-VIEWER-001.md) · [Codec interop](../crates/ritk-codecs/tests/jpeg2000_interop.rs) |
| The JPEG 2000 decoder reserves output fallibly. The packet reader still allocates transform and coefficient buffers separately. The current audit finding concerns total working-set memory. | Measure both persistent and transient allocations at 0.5.5 on a valid corpus. Gate compatible corrections on typed errors, peak memory and unchanged decode values. [Output check](../crates/ritk-codecs/src/jpeg_2000/decode.rs) · [Packet reader](../crates/ritk-codecs/src/jpeg_2000/packet/reader.rs) |
| The native registration menu test builds an 8×8×8 synthetic pair, drives UI events, checks a separate preview and checks cancellation. The resampler independently maps fixed-grid voxels into the moving image. The MRI-DIR Rust cases include ignored tests and the SimpleITK cases skip when their dependencies or data are absent. | Keep menu reachability (0.4.7), grid/direction (0.7.5), numerical recovery (0.7.6) and installed real-pair Windows evidence (0.7.7) as separate exits. Provision redistributable data and record skipped cases explicitly. [Menu tests](../crates/ritk-snap/src/presentation/native_session/tests/registration.rs) · [Rust MRI-DIR](../crates/ritk-registration/tests/ct_mri_dicom_registration_test.rs) · [Python parity](../crates/ritk-python/tests/test_ct_mri_registration_parity.py) · [Fixture inventory](../test_data/README.md) |
| The existing export checklist proves reopen for named CT and MRI revisions and lists Safari delivery as open. The verifier and repair audit still contain open findings. | Assign header rules, failure/repair verification and actual host delivery separate 0.6.5–0.6.7 sprints. Keep the local skull CT out of redistributable receipts. [Export checks](../backlog/RITK-SNAP-ANONYMIZATION-QUALIFICATION.md) · [Verifier findings](../gap_audit.md#RITK-DICOM-VERIFY-GATE-005) |
| Ordinary PR Rust CI uses affected-path selection. Several browser, Windows and Python-ABI checks use distinct workflows, triggers and fixture prerequisites. The unsigned Windows packaging path and the signing change in #1157 require different evidence. | Collect same-revision host receipts at 0.7.8 and 0.9.4–0.9.8. Include the installed Python ABI and signed Windows paths in beta/RC acceptance. [Rust CI](../.github/workflows/ci.yml) · [Browser CI](../.github/workflows/metis-browser-dicom.yml) · [Python CI](../.github/workflows/python_ci.yml) · [Signing change](https://github.com/ryancinsight/ritk/pull/1157) |

## Version and sprint rules

- Use the full patch sequence within each active minor: **0.y.0 → 0.y.1 → 0.y.2 → 0.y.3 → 0.y.4 → 0.y.5 → 0.y.6 → 0.y.7 → 0.y.8 → 0.y.9**. If an acceptance item is still open, assign the next patch number (.10, .11 and onward) and keep the minor open until the required work closes. Advance to 0.(y+1).0 after the prior minor exits.
- **x** changes the supported public contract. **y** enters a new capability or documented pre-1.0 breaking change. **z** numbers the work inside the minor. A shipped patch preserves its minor contract. If a sprint requires a public break, stage the incompatible change for the next minor or 1.0, preserve compatibility on the current line, and record the dependency in the sprint.
- Check off each patch sprint separately. Record both its plan number and actual package/artifact version. A test or qualification-only sprint can close against the existing exact artifact. Bump a package for a released correction, using the next unoccupied compatible version. Do not manufacture empty releases to fill historical numbering.
- Earlier 0.1.x–0.3.x are prior viewer lines. The source history records the [0.1.0 manifest](https://github.com/ryancinsight/ritk/blob/74804ed18/crates/ritk-snap/Cargo.toml) and [0.2.0 manifest](https://github.com/ryancinsight/ritk/blob/2fd2bee85/crates/ritk-snap/Cargo.toml). The [changelog](../CHANGELOG.md) records 0.2.1 and 0.3.0/0.3.1 viewer entries. Unobserved prior patch slots carry no release or qualification claim. Begin forward execution at the verified 0.4.0 manifest baseline.
- Graduate AsterSlice, CLI, Python and runtime libraries to 1.0.0 through the dependency waves below. Apply ADR 0059 to the public freeze. Keep the repository-tooling version independent.

## Repository release sequence

| AsterSlice sprint range | Dependency and milestone exit |
| --- | --- |
| [0.4.0–0.4.9+](ritk-stable-qualification.md#sprint-0-4) | Qualify the existing candidate by front door, sample encoding, host and selected-series/rendered output. Gate on reconciled I/O and wheel candidates. |
| [0.5.0–0.5.9+](ritk-stable-qualification.md#sprint-0-5) | After 0.4 acceptance, qualify typed image/coordinate/calibration, round-trip fidelity, bounded decode and fixture provenance. |
| [0.6.0–0.6.9+](ritk-stable-qualification.md#sprint-0-6) | After the image contract, qualify format conversion, DICOM header de-identification and repair, and independent access/reopen. |
| [0.7.0–0.7.9+](ritk-stable-qualification.md#sprint-0-7) | After 0.5 geometry and 0.6 data acceptance, qualify linked/oblique comparison, measurement, CT/MR registration and resource bounds. |
| [0.8.0–0.8.9+](ritk-stable-qualification.md#sprint-0-8) | After comparison gates, qualify advanced algorithms, native tools and the Métis cutover. |
| [0.9.0–0.9.9+](ritk-stable-qualification.md#sprint-0-9) | After runtime gates, qualify the four compatibility surfaces and every distribution channel on the same candidate. |
| [1.0.0-beta.1 → 1.0.0-rc.1 → 1.0.0](ritk-stable-qualification.md#sprint-1-0) | Freeze under ADR 0059, replay the exact RC and verify the stable delivery revision in publication order. |

## Member backlogs and version checkpoints

The crate manifests establish independent version lines. Apply the ten checkpoint roles to each listed minor and tailor the evidence using the member's acceptance cell. A member starts at its manifest version and proceeds through its remaining patch roles. If the next proposed minor is needed, start its .0 role after closing the current minor and repeat .1–.9 plus any needed extensions. For example, registration works through 0.57.1–0.57.9+ before opening 0.58.0–0.58.9+ if its next contract requires a minor.

The product-sprint column gives integration targets for each owner. A product can consume qualified compatible work from another member's active patch line. The product gate requires the exact dependency evidence it consumes. Source and registry revisions can differ, so reconcile occupancy and package receipts before changing any version. **R** designates a registry crate, **P** an independently distributed product, **I** an internal runtime library, and **T** repository tooling.

| Member patch role | Evidence required on the member's version line |
| --- | --- |
| .0 | Capture public surface, exact source/registry baseline, direct dependency/feature edges, supported inputs and positive/negative reference cases. For a new minor identify what changes. |
| .1 | Reproduce the highest-priority correctness or packaging gap in the owning crate and its immediate consumer. Check documented formats, modes or dispatch. |
| .2 | Pin scalar/shape/coordinate/numeric output or product behavior on deterministic fixtures, including applicable boundary values. |
| .3 | Exercise errors, out-of-scope inputs, cancellation or unsupported features, including documented diagnostics and unchanged inputs where applicable. |
| .4 | Validate independent interoperability or reference comparison at the member's real interface. Compare samples, coordinates, numerical tolerance, host behavior or package resolution as applicable. |
| .5 | Measure a representative workload and record resource/latency, copy/ownership and error bounds where meaningful. Pin a threshold before evaluating changes. |
| .6 | Verify the relevant default/optional/target flags, shipped operating systems and release-like build profile for the member and dependency closure. |
| .7 | Run the downstream boundary targeted by the product sprint. Cover actual installed CLI/Python/viewer or pure registry consumers as applicable. |
| .8 | Check SemVer, documented feature/support scope, examples and normalized package/artifact contents. Attach current source plus lock identity. |
| .9 | Replay all affected member exits on the candidate, resolve required findings or enter .10+, then approve the next minor under the same rules. |

| Member at review | Active remaining patch sprints | Proposed following line, if needed | Product integration minor | Release | Member acceptance |
| --- | --- | --- | --- | --- | --- |
| `ritk-spatial` 0.6.0 | 0.6.1–0.6.9 | 0.7.0–0.7.9 | 0.5, 0.7 | R · 1.0.0 | Typed index/world transforms, handedness, orientation and round-trip tolerance. |
| `ritk-wgpu-compat` 0.2.1 | 0.2.2–0.2.9 | 0.3.0–0.3.9 | 0.5, 0.7 | R · 1.0.0 | Supported adapters/features, deterministic fallback and CPU/GPU numeric comparisons. |
| `ritk-image` 0.6.0 | 0.6.1–0.6.9 | 0.7.0–0.7.9 | 0.5 | R · 1.0.0 | Grid and storage/value invariants, zero-copy view lifetime, owned conversion and loss accounting. Reconcile #1147. |
| `ritk-codecs` 0.8.0 | 0.8.1–0.8.9 | 0.9.0–0.9.9 | 0.4, 0.5 | R · 1.0.0 | Bit-plane, sign, layout and precision against independent decoders, with bounded working memory. |
| `ritk-diffusion-scheme` 0.5.0 | 0.5.1–0.5.9 | 0.6.0–0.6.9 | 0.5, 0.8 | R · 1.0.0 | b-values/gradient frames survive format exchange and reorientation. |
| `ritk-image-io` 0.2.0 | 0.2.1–0.2.9 | 0.3.0–0.3.9 | 0.5, 0.6 | R · 1.0.0 | Shared capability, calibration, conversion-loss and read-budget contract. |
| `ritk-annotation` 0.5.0 | 0.5.1–0.5.9 | 0.6.0–0.6.9 | 0.5, 0.7 | R · 1.0.0 | Patient-space units and editable/persisted length, angle and ROI provenance. |
| `ritk-tensor-ops` 0.4.0 | 0.4.1–0.4.9 | 0.5.0–0.5.9 | 0.5, 0.7 | R · 1.0.0 | Shape/stride checks and scalar/accelerated equality within declared bounds. |
| `ritk-statistics` 0.7.0 | 0.7.1–0.7.9 | 0.8.0–0.8.9 | 0.5, 0.7 | R · 1.0.0 | ROI/mask reductions, NaN/empty policy and units. |
| `ritk-morphology` 0.2.1 | 0.2.2–0.2.9 | 0.3.0–0.3.9 | 0.5, 0.8 | R · 1.0.0 | Connectivity, boundary and anisotropic-radius reference tests. |
| `ritk-core` 0.12.0 | 0.12.1–0.12.9 | 0.13.0–0.13.9 | 0.5, 0.9 | R · 1.0.0 | Public re-exports and errors agree with owner crates, with standalone consumer checks. |
| `ritk-dicom` 0.6.0 | 0.6.1–0.6.9 | 0.7.0–0.7.9 | 0.4, 0.6 | R · 1.0.0 | Supported syntax/SOP matrix, native and encapsulated samples, multi-frame order, geometry and quantitative metadata. |
| `ritk-nifti` 0.5.1 | 0.5.2–0.5.9 | 0.6.0–0.6.9 | 0.5, 0.6 | R · 1.0.0 | NIfTI-1/2, qform/sform, calibration before narrowing, gzip framing and 4D document round-trip. |
| `ritk-nrrd` 0.4.0 | 0.4.1–0.4.9 | 0.5.0–0.5.9 | 0.5, 0.6 | R · 1.0.0 | Attached/detached payload, space directions, measurement frame and loss reporting. |
| `ritk-metaimage` 0.4.1 | 0.4.2–0.4.9 | 0.5.0–0.5.9 | 0.5, 0.6 | R · 1.0.0 | Endian keys, MHA/MHD payload, transform, and typed conversion. |
| `ritk-mgh` 0.7.0 | 0.7.1–0.7.9 | 0.8.0–0.8.9 | 0.5, 0.6 | R · 1.0.0 | MGH/MGZ voxel-center affine, exact document/framing preservation and typed errors. |
| `ritk-analyze` 0.5.1 | 0.5.2–0.5.9 | 0.6.0–0.6.9 | 0.5, 0.6 | R · 1.0.0 | Paired header/payload, sample order, endianness and explicit affine-loss behavior. |
| `ritk-minc` 0.5.0 | 0.5.1–0.5.9 | 0.6.0–0.6.9 | 0.5, 0.6 | R · 1.0.0 | Supported storage, dimension order, scaling and spatial reference parity. |
| `ritk-mif` 0.4.0 | 0.4.1–0.4.9 | 0.5.0–0.5.9 | 0.5, 0.6 | R · 1.0.0 | Pinned MRtrix3 offset/layout parity, gradients and bounded detached reads. |
| `ritk-vtk` 0.5.0 | 0.5.1–0.5.9 | 0.6.0–0.6.9 | 0.5, 0.6 | R · 1.0.0 | Image-versus-mesh boundary, physical grid/direction, topology and unsupported-geometry errors. |
| `ritk-png` 0.4.0 | 0.4.1–0.4.9 | 0.5.0–0.5.9 | 0.5, 0.6 | R · 1.0.0 | Supported bit depth, channels, alpha and explicit metadata-loss rules. |
| `ritk-jpeg` 0.5.0 | 0.5.1–0.5.9 | 0.6.0–0.6.9 | 0.5, 0.6 | R · 1.0.0 | Raster provider consistency, color/layout and documented lossy bounds. |
| `ritk-tiff` 0.4.0 | 0.4.1–0.4.9 | 0.5.0–0.5.9 | 0.5, 0.6 | R · 1.0.0 | Supported page/layout/depth coverage and explicit orientation/spacing semantics. |
| `ritk-io` 0.10.0 | 0.10.1–0.10.9 | 0.11.0–0.11.9 | 0.4, 0.6 | R · 1.0.0 | Qualify 0.10.0 first. One study/format dispatch contract covering real DICOM decode, conversion, verified export and clean registry resolution. |
| `ritk-interpolation` 0.7.0 | 0.7.1–0.7.9 | 0.8.0–0.8.9 | 0.5, 0.7 | R · 1.0.0 | Interpolation/boundary policies, invariants and reference samples on anisotropic and oblique grids. |
| `ritk-transform` 0.4.0 | 0.4.1–0.4.9 | 0.5.0–0.5.9 | 0.5, 0.7 | R · 1.0.0 | Fixed/moving convention, composition/inversion, displacement and image-versus-label interpolation. |
| `ritk-filter` 0.6.1 | 0.6.2–0.6.9 | 0.7.0–0.7.9 | 0.5, 0.8 | R · 1.0.0 | Canonical resampler, SimpleITK/reference tolerance, units and memory budget. |
| `ritk-block-matching` 0.2.0 | 0.2.1–0.2.9 | 0.3.0–0.3.9 | 0.7, 0.8 | R · 1.0.0 | Known displacement, boundary behavior and standalone SemVer release coverage. |
| `ritk-registration` 0.57.0 | 0.57.1–0.57.9 | 0.58.0–0.58.9 | 0.7, 0.8 | R · 1.0.0 | Known-motion and real-pair landmarks, deterministic failure handling, transform provenance and CLI/Python parity. |
| `ritk-segmentation` 0.6.0 | 0.6.1–0.6.9 | 0.7.0–0.7.9 | 0.7, 0.8 | R · 1.0.0 | Label IDs and image geometry survive edits, resampling, reference tests and SEG/RT interchange where supported. |
| `ritk-model` 0.5.0 | 0.5.1–0.5.9 | 0.6.0–0.6.9 | 0.7, 0.8 | R · 1.0.0 | Model input/output shape, preprocessing, backend feature tests and repeatable reference inference. |
| `ritk-parcellation` 0.3.0 | 0.3.1–0.3.9 | 0.4.0–0.4.9 | 0.7, 0.8 | R · 1.0.0 | Label fusion, geometry and deterministic agreement, plus explicit release SemVer coverage. |
| `ritk-diffusion` 0.1.0 | 0.1.1–0.1.9 | 0.2.0–0.2.9 | 0.8 | I · 1.0.0 | Tensor-fit and scalar-map reference checks with declared gradient frame and finite-output behavior. |
| `ritk-tractography` 0.2.0 | 0.2.1–0.2.9 | 0.3.0–0.3.9 | 0.8 | I · 1.0.0 | Deterministic reference tracks, coordinate frame, termination and bounds. |
| `ritk-connectome` 0.2.0 | 0.2.1–0.2.9 | 0.3.0–0.3.9 | 0.8 | I · 1.0.0 | Label/edge identity, weighting, symmetry and downstream parity. |
| `ritk-trk` 0.2.0 | 0.2.1–0.2.9 | 0.3.0–0.3.9 | 0.8 | I · 1.0.0 | TrackVis transform/origin, per-point scalars and per-track properties round-trip. |
| `ritk-tck` 0.2.0 | 0.2.1–0.2.9 | 0.3.0–0.3.9 | 0.8 | I · 1.0.0 | MRtrix points, counts, data type, stream terminators and provenance. |
| `ritk-trx` 0.2.0 | 0.2.1–0.2.9 | 0.3.0–0.3.9 | 0.8 | I · 1.0.0 | Archive bounds, coordinate convention, offsets and groups round-trip. |
| `ritk-gifti` 0.1.0 | 0.1.1–0.1.9 | 0.2.0–0.2.9 | 0.5, 0.8 | I · 1.0.0 | Complete supported surface documents, intents, coordinate systems and topology. |
| `ritk-cli` 0.3.0 | 0.3.1–0.3.9 | 0.4.0–0.4.9, then 0.5.0–0.5.9 | 0.4, 0.6, 0.8 | P · 1.0.0 | Installed `ritk` on supported hosts, with stable commands, flags, exit codes, machine-readable output and conversion semantics. |
| `ritk-python` 0.13.1 | 0.13.2–0.13.9 | 0.14.0–0.14.9, then 0.15.0–0.15.9 | 0.4, 0.6, 0.8 | P · 1.0.0 | Installed PyPI `ritk`, signatures/stubs/types, array ownership and NumPy/ABI wheels, with public workload/reference tests. |
| `ritk-snap` 0.4.0 | 0.4.1–0.4.9 | 0.5.0–0.5.9 through 0.9.0–0.9.9 | 0.4–0.9 | P · 1.0.0 | Installed AsterSlice, public controls, persistence, real DICOM workflows, signed Windows package and supported native/browser hosts. |
| `xtask` 0.1.0 | 0.1.1–0.1.9 | Independent | 0.9 | T · independent | Validate release tooling against the 1.0 matrix. Keep its tooling lifecycle independent. |

## Publication order

Use the actual tag’s Cargo dependency graph, including optional and target-specific normal/build edges and packaged dev-dependency resolution. The baseline ordering below gives independent groups within a wave. Verify the previous wave’s exact releases from a clean registry client before continuing.

1. **Foundations:** `ritk-spatial`, `ritk-wgpu-compat`, `ritk-codecs`, `ritk-morphology`, `ritk-model`, `ritk-block-matching`.
2. **Image, metadata and geometry:** `ritk-image`, `ritk-diffusion-scheme`, `ritk-annotation` → `ritk-dicom`, `ritk-image-io`, `ritk-tensor-ops` → `ritk-statistics` and `ritk-core`.
3. **Adapters and numerical consumers:** format-specific libraries after their owning image/core contracts. The numerical chain runs `ritk-interpolation` → `ritk-transform` → `ritk-filter` → `ritk-segmentation`. Release `ritk-parcellation` after annotation, `ritk-registration` after its processing dependencies, and `ritk-io` after its adapters/filter.
4. **Products:** qualify internal imaging libraries inside the release builds. Distribute AsterSlice, the CLI and PyPI `ritk` through their approved artifact channels. Confirm each product consumes the same reviewed release graph.

Before enabling a cohort, verify the publish-pending allowlist, explicit release path and version/tag trigger behavior for each registry package. Stage dependent archives against an isolated package source or approved prereleases, then repeat publish dry-runs as actual registry predecessors become available. Use [Python Release](../.github/workflows/release.yml) and the [Métis package workflow](../.github/workflows/metis-package.yml) with their documented channel requirements. A docs-only planning update carries no release action.

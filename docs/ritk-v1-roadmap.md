# RITK v1.0.0 readiness audit and roadmap

Written December 13, 2026 against `main` at `2c8b80e`. This document maps open issues and pull requests onto every release from 0.4.0 to 1.0.0. The [sprint plan](ritk-v1-sprint-plan.md) keeps the checkpoint roles, the [qualification record](ritk-stable-qualification.md) owns sign-off, and [ADR 0059](adr/0059-release-scope-1-0.md) governs the freeze.

## Summary

ritk is at the start of its own 1.0 ladder: none of the 63 numbered release gates in `docs/ritk-stable-qualification.md` (0.4.0 through 1.0.0) is checked, and the product line it is numbered by, AsterSlice (`ritk-snap`), sits at 0.4.0. The repo already has a sound plan (ADR 0059, the Dec 2 sprint plan, the qualification record); what it lacks is the issue-to-milestone mapping, a few contract decisions that must land before any API freeze, and gate coverage that matches the crates it publishes.

- **Proposed path:** six 0.x minors (finish 0.4, then 0.5 to 0.9), each run as .0 to .9 patch sprints, then 1.0.0-beta.1, 1.0.0-rc.1 and 1.0.0. That is 65 numbered releases, 56 of them patches, each one reviewed and merged PR. Patches add and deprecate; only each minor's .0 breaks. This keeps the repo's existing ladder rather than inventing a new one.
- **Work in flight:** 68 open issues (25 labelled bug, 25 enhancement, 7 typing) and 6 open PRs. Only #1443 has green checks; #1323 and #1443 edit six of the same ritk-io DICOM files.
- **Pace:** in the last two weeks 150 issues closed and 141 PRs merged, but 218 issues were opened, so the open count is still growing.
- **Biggest blockers:** about 19 correctness bugs from Dec 6 that wait on design calls (the unit rule is now decided as millimetres (ADR 0074), which unblocks #1177, #1207 and #1326, and decision 7 now asks each algorithm to match its paper unless another is proven better; decision 6 still gates the diffusion, tractography and TRX rows), unit typing of every public API (decided; aequitas is pinned at 0.5.0 while 0.11.0 is out), and a public API that re-exports 0.x provider crates (Coeus), which caps how stable ritk 1.0 can honestly be.
- **Gaia:** grid, mesh and polyline work goes through Gaia. Meshes and streamlines are already on it; the gap is grid geometry, where gaia-cartesian's typed `Grid<T, D>` (0.2 and newer) replaces work ritk-spatial would otherwise do itself (patches 0.5.0 to 0.5.2).
- **Tyche and Consus:** statistics go through Tyche and HDF5, compression and ZIP through Consus. ritk already uses both; the gaps are hand-rolled means, quantiles and correlation (patch 0.8.2) and a hand-written HDF5 writer, gzip and zlib framed with flate2, and direct zip use (patches 0.6.1, 0.6.2 and 0.6.8).
- **Coeus:** an image is a Coeus tensor plus Gaia geometry, which is how ritk already stores it. The gap is compute: about 370 calls copy voxels out of the tensor into CPU buffers and back. Patch 0.8.0 moves that compute onto coeus-ops once the upstream fixes land (Leto #553 for f32 sums; Coeus #756, #757 and #758 for 3-D resize, morphology, and distance maps with level sets), instead of keeping ritk workarounds.

Repo read at `main` on 2026-12-13; issue, PR and registry figures were read the same day from GitHub and crates.io.

## The v1.0.0 bar for ritk

ADR 0059 already sets the 1.0 exit: SemVer checks, a clean publish dry-run, `cargo doc` with no new warnings, zero open correctness items, and four frozen surfaces (AsterSlice controls, the CLI, the Python API, and the public APIs of published Rust crates). The bar below keeps that and adds what a 42-crate scientific library needs before a freeze is safe.

1. **Correct science.** No open correctness bug in a published crate; every algorithm either matches its cited paper or documents the deviation.
2. **One unit convention.** Public spacing, radii, sigmas, steps and diffusivities carry aequitas types, in physical mm by default with typed voxel opt-ins, so a 1.0 caller cannot pass voxels where mm are meant.
3. **One owner per concept.** Morphology and affine transforms each live in one ritk crate, and histogram binning lives in ritk-statistics. Voxel storage and tensor math live in Coeus; grid geometry, meshes and polylines in Gaia; descriptive statistics (moments, quantiles, correlation) in Tyche; HDF5, compression and ZIP in Consus. ritk calls them instead of keeping its own copy.
4. **A deliberate generic shape.** Geometry, transform and interpolator types are generic over the scalar T before freeze (decision 4), because widening a frozen signature is a major change.
5. **Stable dependencies in the public API.** No 0.x provider type is re-exported from a 1.0 crate unless that provider is also stable; no git-pinned dependency in the published graph.
6. **Gates that cover every published crate.** SemVer (blocking at release), `missing_docs`, clippy floor and unwrap ratchet at zero for production code.
7. **Qualified channels.** Installed CLI, PyPI wheels and the signed Windows AsterSlice installer verified on the release candidate.
8. **Clear scope.** Every crate is either inside the 1.0 freeze or explicitly internal, with a written version policy.

## Audit: where ritk stands

ritk meets the bar on release mechanics and safety, partly on gates and docs, and not yet on correctness, units, ownership or scope.

| Bar item | Status | Evidence |
| --- | --- | --- |
| 1. Correct science | Not met | 25 open issues labelled bug. The Dec 6 batch (#1177 to #1246, about 19 issues) covers Demons units, joint label fusion, CSD, NODDI, Sato, MinMaxCurvatureFlow, level sets, LiThreshold, DICOM multi-frame order, PNG 16-bit, TRX format. Most wait on a design call. |
| 2. One unit convention | Not met | 7 open typing issues (#1173, #1174, #1326, #1347, #1523, #1524, #1525) plus #1284. Workspace pins `aequitas` 0.5.0; crates.io had 0.9.0 on Dec 13 and 0.11.0 on Dec 14. |
| 3. One owner per concept | Not met | Binary morphology in both ritk-filter (about 12.2k lines) and ritk-segmentation (about 3.2k), with different foreground rules (#1471). Histogram binning in about 10 places, none calling `ritk_statistics::histogram_from_slice` (#1468). Means, quantiles and correlation written again in ritk-connectome, ritk-tensor-ops reduction, temporal registration, histogram matching and five book examples, though Tyche provides them. Grid index↔world math is written again in registration (MIND, classical native), filter (CPR) and displacement fields instead of calling Gaia, and `ParcellationGrid` keeps its own fields and inverse cache (#1276). Four public types named `AffineTransform`. A second HDF5 writer in ritk-minc, gzip framed with flate2 in seven format crates plus zlib in ritk-vtk, and zip used directly in ritk-snap and xtask, beside consus-hdf5, consus-compression and consus-zip (#1279). |
| 4. Deliberate generic shape | Partly met | `Image<T, B, D>` is generic, but `Transform` and `Interpolator` take `Tensor<f32>`, and ritk-filter mentions `Image<f32` 684 times. ritk-spatial types are const-generic in D but f64-only (#1277), though Gaia's `gaia_cartesian::Grid<T, D>` is already generic over the float type. ritk-filter has about 175 public `apply` beside 143 `apply_native`. |
| 5. Stable public dependencies | Not met | `ritk-image` re-exports six `coeus_*` crates (0.14.0, while 0.15.0 is out). Lock holds git-pinned Metis, Moirai, Mnemosyne, Hermes, Melinoe, Themis, Apollo and Consus revisions beside registry copies of the same versions; `consus-raster` and Metis are git dependencies in the root manifest. |
| 6. Gates cover every crate | Partly met | Clippy pedantic is denied with a 73-class baseline of 15,430 sites (5,875 docs, 6,656 casts). Unwrap ratchet: 391 production sites; `.expect(` is unrestricted (about 2,700 in production src). `missing_docs` is denied in only 8 crates, none of the main libraries. PR SemVer gate omits `ritk-image-io`; release SemVer omits it plus `ritk-block-matching` and `ritk-parcellation`. PR SemVer is advisory, blocking only at release. |
| 7. Qualified channels | Partly met | Registry matches every manifest checked (core 0.13.0, io 0.10.0, registration 0.58.0, and others). Browser and Safari replays pass. Signed Windows launch is still draft PR #1157. 0 of 63 numbered gates are checked. |
| 8. Clear scope | Not met | 10 of 42 crates are `publish = false`, including diffusion, tractography, connectome and the trk/tck/trx/gifti formats. Versions run from 0.1.0 to 0.58.0 with no stated policy for what 1.0 means per crate. |
| Safety and hygiene | Met | `todo!`/`unimplemented!`: 0. `unsafe`: near zero (one `pub unsafe fn Spacing::new_unchecked`). No dependency cycles in normal deps. |

**Drift in the repo's own records.** The CHANGELOG still marks ritk-spatial 0.7.0 and ritk-filter 0.7.0 as unreleased although crates.io has both. The CI and release workflows call the Atlas SemVer gate at two different Atlas commits. ritk-core declares four ritk dependencies it never uses (morphology, annotation, tensor-ops, statistics). `.config/nextest.toml` says ritk-snap is outside the workspace; it is a member.

## Monomorphization opportunities and overlapping PRs

The largest monomorphization win is in ritk-filter, where kernels are stamped by hand for f32 and 3-D; the most urgent PR overlap is #1323 against #1443 in the ritk-io DICOM reader.

### Monomorphization opportunities

| Where | What is duplicated or dispatched at run time | Generic shape to consider |
| --- | --- | --- |
| ritk-filter kernels | 78 fns take `&[f32]`, 162 take `dims: [usize; 3]`; 24 `*_3d` and 9 `*_2d` pairs (for example `erode_3d`, `median_3d`, `checked_fft_shape_2d/3d`). | One kernel generic over scalar and `const D`. |
| ritk-filter and ritk-segmentation API | About 175 public `apply` beside 143 `apply_native`, often with identical bodies; 44 more pairs in segmentation. | One generic entry point; drop the twin. Breaking, so before the freeze. |
| Coeus round trips | About 370 calls in filter, segmentation, statistics and registration copy voxels out of the Coeus tensor into a Vec, loop on the CPU and rebuild the image. coeus-ops already has elementwise ops, reductions, 1-D to 3-D convolution, pooling, interpolation and fused expressions. | Run them as coeus-ops on the image tensor, so one generic path serves every backend and the apply/apply_native twins collapse into it. Where Coeus has no op yet (3-D resize #756, morphology #757, distance maps and level sets #758) or Leto sums lose f32 precision (#553), fix it upstream through the atlas plan instead of keeping ritk CPU loops. |
| ritk-spatial | `Point`, `Vector`, `Direction`, `Spacing`, `CartesianGridGeometry` are f64-only with public inner fields; `VoxelIndex` and `VolumeDims` are 3-D only; `CoordinateMap` ignores D, so a 3-D phased-array map can attach to a 2-D image. | Generic over T (#1277) by wrapping Gaia's `Grid<T, D>` and `OrthonormalGridFrame` instead of ritk's own f64 fields; private fields; D-typed `CoordinateMap`. |
| Copied geometry and linear algebra | About 20 grid structs with their own origin and spacing, 25 trilinear sampling functions, and private cross, normalize and 3×3 symmetric eigen code in about a dozen files (counted by the atlas plan's redundancy lane). | Grids on Gaia's Grid, vector math and eigen from Leto, one shared sampler; where the provider lacks it, fix it there first (patches 0.5.1 and 0.8.0). |
| Transform and Interpolator traits | Take `Tensor<f32, B>` though `Image<T, B, D>` is generic. | Generic over T before 1.0 (decision 4), in 0.7.0. |
| Binary morphology | Filter's 3-D-only `BinaryDilateFilter` versus segmentation's D-generic `BinaryDilation` that panics for D > 3 (#1471). | One D-generic implementation, likely in ritk-morphology. |
| Histogram binning | About 10 inline `min(bins - 1)` clamps (CLAHE, equalization, MI metric, Huang/Kittler/Li/Renyi, histogram matching, White Stripe) (#1468). | Route through ritk-statistics. Tyche has no histogram, so ritk-statistics stays the owner and takes its moments and quantiles from Tyche. |
| Const D with run-time branches | `fft_nd` matches D with a panic arm; ritk-transform branches on `D == 3`; SLIC and registration regularization panic on unsupported ranks. | Trait-per-dimension or sealed `D` bounds so bad ranks fail at compile time. |
| ritk-registration geometry | `AffineTransform(pub [f64; 16])` and a run-time `SpatialTransform` enum beside ritk-transform's generic `AffineTransform<B, D>`. | One transform type family. |
| ritk-vtk pipeline | `Box<dyn VtkSource/VtkFilter/VtkSink>` with `as_any_mut` downcasts. | Generic pipeline stages; the `&mut dyn BufRead/Write` uses in VTK and NIfTI I/O are deliberate and can stay. |

The reverse risk is compile-time bloat: `B::DeviceBuffer<f32>: CpuAddressableStorage<f32>` bounds repeat 169 times in filter and 78 in registration. Making more code generic should come with a pinned backend in products, as ritk-python already does with `type Backend = MoiraiBackend`.

### Open PRs and their overlaps

| PR | State on Dec 13 | Overlaps | Suggested order |
| --- | --- | --- | --- |
| #1443 Import recoverable native DICOM into AsterSlice | Ready, 31 checks passed | #1323 (6 ritk-io DICOM files plus `loaded_volume.rs`); #1157 (workflow, manual); #1449 (CHANGELOG, backlog, qualification record, gap audit) | Merge first after the judge review. |
| #1323 Reject ambiguous classic DICOM stacks (marked do-not-merge, partial) | Rustfmt and Rustdoc fail | #1443 | Rebase on #1443, then finish. |
| #1157 AsterSlice without a console, signed packages | Draft | #1443 | Rebase after #1443. |
| #1449 Preserve native RGB PNG channel depth (refs #1219) | Draft | #1443 (docs files), #1167 (root `Cargo.toml`) | Rebase after #1443. |
| #1167 Typed HU coordinates versus window intervals | 11 failing checks, including tests, clippy, rustdoc and lockfile | #1449 (root `Cargo.toml`); overlaps #1284 and #1174 in intent | Fold into the 0.5 typing work. |
| #1498 ssmmorph scan through Coeus (fixes #1485) | Draft | None open | Independent. |

Four of the six PRs touch CHANGELOG, backlog or the qualification record. Per-PR changelog fragments would remove that recurring conflict.

## Cross-repo dependencies with atlas, AsterSlice and Gaia

ritk cannot freeze before the Atlas providers it exposes in its own API, and Atlas cannot close its F18 consumer gate before ritk ships geometry, DICOM I/O and registration as separate qualified artifacts.

- **Incoming (Atlas providers to ritk).** `docs/atlas-v1-handoffs.md` lists gates F01, F02, F03, F04, F06, F09, F10, F11, F12, F13, F16 and F17: Eunomia, Aequitas, Themis, Melinoe, Mnemosyne, Hermes, Leto, Apollo, Horae, Gaia, Moirai, Consus, Coeus, Iris and Metis. Coeus (re-exported by ritk-image) and Aequitas (the typing work) are the two that shape ritk's public API.
- **Outgoing (ritk to Atlas).** F18 asks for ritk geometry, DICOM I/O and registration released independently, then AsterSlice open, orientation, measurement, de-identification, export and reopen on native and browser hosts (Atlas v0.5.8 and v0.6.0).
- **AsterSlice.** It lives in ritk as `ritk-snap` and numbers ritk's ladder. Its Métis shell pulls Metis from git, which brings git copies of Moirai, Mnemosyne, Hermes, Melinoe, Themis, Apollo and Consus into the lock. Publishing Metis and `consus-raster` to the registry, or getting those git revisions onto registry versions, removes the pins.
- **Gaia.** Gaia is ritk's geometry layer, and the plan routes grid, mesh and polyline work through it. Already on Gaia: streamlines are Gaia `Polyline`s, VTK meshes bridge to `IndexedMesh`, cells use `PackedRows` (#1358 closed Dec 12; about 30 ritk-vtk files), and ritk-spatial, ritk-image and `ParcellationGrid` call gaia-cartesian's `index_to_world` and `world_to_index`. Not yet: ritk pins gaia-cartesian 0.1.7, while 0.2.0 adds an owning, Aequitas-typed `Grid<T, D>` (origin, spacing and shape, generic over the float type) and `OrthonormalGridFrame` for direction, which covers most of what #1277 and #1174 would otherwise build inside ritk-spatial. Registration (MIND, classical native), filter (CPR) and displacement fields still do their own index↔world math, and 2-D contours in ritk-filter use a private f32 `ContourPoint` instead of a Gaia polyline. gaia-cartesian 0.3, gaia-mesh 0.9 and horae-time 0.6 all need aequitas 0.11, so they land together with the aequitas upgrade at 0.5.0. Gaia's `Grid` is axis-aligned today; Gaia #361 (open) already proposes one owning `Grid<T, D, Placement, Frame>`, and ritk-spatial should wrap that type once it lands rather than pair `Grid` and `OrthonormalGridFrame` itself.
- **Tyche.** Tyche is ritk's statistics layer. tyche-core 0.6.2 is the current release, and ritk-statistics, ritk-diffusion and the book examples already use its moments, quantiles and `EmpiricalProbability`. It covers mean, variance, quantiles, median, MAD, IQR, covariance, Pearson correlation, shape and sensitivity, but not histograms, so ritk-statistics stays the histogram owner (#1468). It depends only on Eunomia, so it does not move with the aequitas upgrade. Still hand-rolled: `mean` and `mean_of` in ritk-connectome, moments and correlation in ritk-tensor-ops reduction, normalized correlation in temporal registration, quantile landmarks in histogram matching, and a `floor_quantile` copied into five book examples.
- **Consus.** Consus is ritk's format layer for HDF5, compression and ZIP. ritk already reads HDF5 through consus-hdf5, but ritk-minc writes about 450 lines of HDF5 bytes by hand, seven format crates frame gzip with flate2 and ritk-vtk does the same for zlib, and ritk-snap and xtask use the zip crate directly (#1279). consus-compression already has `GzipCodec` and `ZlibCodec`, consus-hdf5 has a writer, and consus-zip reads and writes archives. consus-hdf5 0.6.1 needs no aequitas, so its upgrade at 0.6.0 does not wait on the 0.5 cohort.
- **Coeus.** An image is a tensor plus geometry, and ritk already builds it that way: `Image<T, B, D>` holds a Coeus `Tensor<T, B>` beside origin, spacing, direction and coordinate map. The plan keeps that split: Coeus owns the voxel values and tensor math, Gaia the geometry, Aequitas the units. Three gaps get fixed upstream in Leto and Coeus rather than worked around in ritk, and the atlas plan schedules them so ritk 0.8.0 can depend on them: reductions that accumulate in the element type (the f32 precision problem behind ritk #1176; Coeus #727 is the same root cause in `clip_grad_norm`), resize that stops at 2-D, and no ops for morphology, distance transforms or level-set steps. Once they land, ritk-tensor-ops' widened reductions and ritk's own 3-D resampling and morphology loops are deprecated, not kept. All three are now filed: Leto #553 for f32 sums and means, Coeus #756 for 3-D resize, Coeus #757 for morphology and Coeus #758 for distance maps with level sets. Because `Image` exposes the Coeus tensor and ritk-image re-exports `coeus_*`, Coeus is part of ritk's public API, which is decision 5.
- **Leto.** Leto is the linear-algebra layer, and ritk barely uses it today (only ritk-model and ritk-trk depend on it). The atlas plan's cross-repo redundancy lane counts ritk's copies of what Gaia and Leto already provide: about 20 grid structs that carry their own origin and spacing, 25 trilinear sampling functions, and private cross, normalize and 3×3 symmetric eigen code in about a dozen files across ritk-vtk, ritk-io, ritk-diffusion, ritk-spatial, ritk-snap and registration. Leto already has Euclidean vector geometry and an eigen solver. ritk's side retires in patch 0.5.1 (grids, vector math, eigen) and 0.8.0 (samplers), and Leto #553 fixes the f32 sums at the source.
- **Version lag against crates.io (Dec 13).** aequitas 0.5.0 → 0.9.0, coeus 0.14.0 → 0.15.0, apollo-fft 0.31.0 → 0.32.0, consus-hdf5 0.5.0 → 0.6.1, horae-time 0.4.0 → 0.5.0, gaia-cartesian 0.1.7 → 0.2.0, eunomia 0.12.1 → 0.12.2, j2k-native 0.11.3 → 0.15.0, wgpu 30 → 31.0.1, windows 0.62.2 → 0.101.0, criterion 0.5 → 0.8.2, zune-core 0.4 → 0.5.4. By Dec 14 aequitas was at 0.11.0, gaia-cartesian 0.3.0, gaia-mesh 0.9.0, horae-time 0.6.0, eunomia 0.13.2 and leto 0.53.0. Each 0.x minor jump is a breaking upgrade, so each belongs in a ritk minor, not a patch.

The sibling atlas audit should line its provider milestones up against the ritk minors below: Aequitas and Coeus by ritk 0.5, Consus by 0.6, Metis and Iris by 0.8, all providers in ritk's public API at a stable version by ritk 0.9.

## Roadmap: six 0.x minors to 1.0.0

Each minor keeps the repo's rule: ten patch sprints (.0 opening gate to .9 acceptance), .10 and up when work remains, and a breaking change only at a minor boundary. Every one of the 68 open issues and 6 open PRs is placed below; items marked with a decision wait on the list in the next section.

| Minor | Theme | Issues and PRs | Gaps from this audit | Exit criteria |
| --- | --- | --- | --- | --- |
| 0.4 (open now) | Installed baseline and study admission | PRs #1443, then #1323, #1157, #1449. Issues #1432, #1219, #1200, #1282, #1305, #1526, #1274. | Add `ritk-image-io`, `ritk-block-matching`, `ritk-parcellation` to the release SemVer list and `ritk-image-io` to the PR list. Run the consumer check for ritk-codecs 0.9.0 and ritk-dicom 0.7.0. | Sprints 0.4.0 to 0.4.9 checked; syntax and host matrix published; no open DICOM read bug that silently changes geometry or values. |
| 0.5 | Typed geometry, units and calibration | Typing #1173, #1174, #1284, #1326, #1347, #1523, #1524, #1525; PR #1167. Geometry #1179, #1196, #1221, #1276, #1277. | Upgrade aequitas to 0.11, gaia-cartesian to 0.3, gaia-mesh to 0.9 and horae-time to 0.6 together, then coeus to 0.15. Build ritk-spatial on Gaia's typed `Grid` and route every index↔world path through Gaia. Write the units ADR (ADR 0074). Make ritk-spatial generic over T with private fields, and `CoordinateMap` typed by D. | One unit rule in force across spatial, image, filter and registration signatures; SemVer report reviewed for every crate; Atlas F01, F02, F10 adopted. |
| 0.6 | Conversion, study access, de-identification and export | De-id #1335, #1336, #1337, #1338, #1339, #1362, #1363, #1364, #1365. Formats #1472, #1477, #1279. Access and export #1231, #1285, #1286, #1288, #1298. | Upgrade consus-hdf5 to 0.6; route gzip, zlib, HDF5 writing and ZIP through Consus. | Table E.1-1 profile actions generated with a per-row test; exported copies reopen independently; every format adapter reports conversion loss. |
| 0.7 | Comparison, measurement and registration | #1177, #1224, #1237, #1291, #1296, #1301, #1302, #1303, #1473. | Merge the registration and transform `AffineTransform` types into one family; make the transform and interpolator traits generic over T (decision 4). | Known-motion and real-pair landmark tests pass with physical units in CLI and Python; oblique MPR and measurements verified on installed hosts; large-study opening bounded and off the UI thread. |
| 0.8 | Algorithm fidelity, one owner per concept, Métis cutover | Algorithms #1178, #1180, #1191, #1207, #1212, #1215, #1220, #1223, #1245, #1246. Ownership #1468, #1471, #1485 with PR #1498. Viewer #1289, #1292, #1293, #1295, #1300, #1383, #1416, #1420. | Collapse `apply`/`apply_native`; make ritk-filter kernels generic over scalar and D; generic VTK pipeline. | Each algorithm matches its paper or documents the deviation; no duplicated morphology or histogram code; eframe removed. |
| 0.9 | Freeze and qualify channels | #1261. | `missing_docs` denied in every published crate; clippy and unwrap baselines at zero for production; `.expect` restricted; PR SemVer blocking; git pins gone; version policy written; CHANGELOG and ritk-core unused dependencies fixed. | All providers in ritk's public API stable; installed CLI, PyPI wheels and signed Windows installer verified on one candidate; Atlas F18 handoff closed. |
| 1.0.0-beta.1 → rc.1 → 1.0.0 | Freeze, replay, release | None new. | None. | ADR 0059 exits: SemVer, publish dry-run, clean `cargo doc`, zero open correctness items, exact RC replayed. |

0.6 and 0.8 carry 17 and 21 issues, so the patch plan below gives each an eleventh release (0.6.10 and 0.8.10). #1471 (fill-holes erasing 255-valued masks) is user-visible and can move up to 0.5 if it bites earlier.

## Patch plan: every release from 0.4.1 to 1.0.0

The plan has 65 numbered releases from 0.4.0 to 1.0.0: 6 minor openings, 56 patches, then beta, RC and 1.0.0. Each patch below is one reviewed, merged increment.

**How the three levels work together.**

- **Patch (0.y.z, z ≥ 1):** fixes, evidence, and new typed APIs added beside the old ones. Old APIs get `#[deprecated]`, so a patch never breaks a caller.
- **Minor (0.y.0):** the only release in a line allowed to break. It removes what the previous line deprecated and takes breaking provider upgrades.
- **Major (1.0.0):** the freeze. After 1.0, patches fix, minors add, and anything deferred waits for 2.0.

**Review and revision loop for every patch.**

1. Open one PR with a CHANGELOG entry tagged `[patch]` (or `[minor]` at .0).
2. A judge subagent checks for overlap with open PRs and monomorphization chances.
3. The required CI gate and SemVer report must show no breaking change for a patch.
4. Make one revision round for the judge and CI findings, then re-run.
5. Merge once green, and record the exit check in `gap_audit.md`.

The review focus column below names only what each patch adds to that loop. Evidence-only patches close against the existing artifact without a version bump, per the repo's own rule.

**Running lane from 0.5 to 0.9:** each patch PR may also burn one clippy-baseline class or one crate's `missing_docs`. That way 0.9 only has to flip the gates, not clear 15,430 lint sites at once.

### 0.4: installed baseline (open now)

| Patch | Lands | Review focus | Exit check | Order |
| --- | --- | --- | --- | --- |
| 0.4.0 | Add `ritk-image-io`, `ritk-block-matching`, `ritk-parcellation` to SemVer lists; mark published crates released in CHANGELOG; consumer check of ritk-codecs 0.9.0 then ritk-dicom 0.7.0 | Workflow diff only; both Atlas gate calls on one commit | SemVer jobs list all 32 published crates; fresh registry resolves codecs 0.9.0 and dicom 0.7.0 | Parallel |
| 0.4.1 | PR #1443 (native DICOM import, #1432) | DICOM import tests; overlap with #1323, #1157, #1449 | Single file, nested extensionless folder and DICOMDIR open; five-series CT selects 34 slices | First in DICOM lane |
| 0.4.2 | PR #1323 rebased on #1443; #1200 (descending Enhanced frames) | Rustfmt and Rustdoc fixed; frame-sort tests on head-to-feet stacks | Ambiguous classic stacks rejected; descending frames give correct spacing and orientation | After 0.4.1 |
| 0.4.3 | #1305 (pixel padding); PR #1449 (RGB PNG channel depth, refs #1219) | Padding through encapsulated codecs; RGB16 PNG reads without rescale | Padding voxels excluded from ROI stats and slabs; 8-bit and 16-bit RGB PNG values unchanged | Parallel with 0.4.2 |
| 0.4.4 | #1526 (JPEG 2000 signedness on CT); lossless and JPEG 2000/HTJ2K matrix | Reference samples per syntax | Every claimed syntax matches an independent decoder | Parallel |
| 0.4.5 | #1274 (ultrasound cine, Baseline YBR); #1282 (VOI LUT fallback) | Cine treated as time, not slices | Cine opens as frames; VOI LUT series falls back to Window Center/Width | Parallel |
| 0.4.6 | PR #1157 (no Windows console, signed packages) rebased after #1443 | Shared workflow and manual with #1443 | Empty launch has no console; diagnostic console and startup errors work | After 0.4.1 |
| 0.4.7 | Native Tools replay (evidence) | None beyond the loop | Basic, Strict and repaired copies reopen; CT/MR preview is separate | After 0.4.1 to 0.4.6 |
| 0.4.8 | Browser planes and reopen (evidence) | None beyond the loop | Axial, coronal and sagittal pixels match reference planes | After 0.4.1 to 0.4.6 |
| 0.4.9 | Accept the baseline | Replay 0.4.1 to 0.4.8 on one revision | Syntax and host matrix published; 0.4 checklist closed | Last |

### 0.5: typed geometry, units and calibration

| Patch | Lands | Review focus | Exit check | Order |
| --- | --- | --- | --- | --- |
| 0.5.0 | Breaking cohort: aequitas 0.11, gaia-cartesian 0.3, gaia-mesh 0.9 and horae-time 0.6 land together (each needs aequitas 0.11; helios-analysis must also be republished on aequitas 0.11, because AsterSlice's dose analytics passes aequitas values to it), then coeus 0.15 (eunomia 0.12 and 0.13 coexist until coeus moves to 0.13); units ADR (ADR 0074); ritk-spatial generic over T with private fields (#1277), built on Gaia's `Grid<T, D>` and `OrthonormalGridFrame`; `CoordinateMap` typed by D | One PR per provider plus one for spatial; SemVer report reviewed for every dependent crate | Workspace builds on new providers; ADR merged; Atlas F01, F02, F10 adopted | First |
| 0.5.1 | #1179 (tensor-ops keeps `CoordinateMap`); #1276 (`ParcellationGrid` drops its own fields and inverse cache for `CartesianGridGeometry` over Gaia); index↔world in registration (MIND, classical native), filter (CPR) and displacement fields moved onto Gaia, old helpers deprecated; 2-D contours as Gaia polylines beside `ContourPoint` (no issue yet); the other grid structs the atlas redundancy lane counts fold onto Gaia's Grid, and private cross, normalize and 3×3 symmetric eigen code moves to Leto, old helpers deprecated | No index↔world or affine grid math left outside Gaia; no private grid struct, cross, normalize or 3×3 eigen copy left outside Gaia and Leto | Landmarks round-trip with origin, anisotropy, obliquity and reflection | After 0.5.0 |
| 0.5.2 | #1173 (typed points and index orders); #1174 (aequitas spacing, origin, angles, transform DTOs; spacing and origin come typed from Gaia's `Grid`) | New typed APIs beside raw ones, raw ones deprecated | Series and frame geometry tests pass through typed paths | After 0.5.0 |
| 0.5.3 | PR #1167 rebased (typed HU); #1284 (AsterSlice measurement and calibration types) | Fix #1167's 11 failing checks first | Raw samples and units survive rescale and real-world mapping | Parallel with 0.5.2 |
| 0.5.4 | #1326 (ritk-filter mm versus voxel sigmas, MarchingCubes axis order, SUV) | Typed APIs state mm defaults; raw APIs keep their behaviour and are deprecated | Filter parameters follow ADR 0074 | After 0.5.2 |
| 0.5.5 | #1347 (diffusion units); #1196 (dw_scheme frame, MRtrix syntax) | Gradient frame tests against MRtrix and FSL files | b-values and gradients survive exchange and reorientation | Parallel |
| 0.5.6 | #1523 (block-matching bandwidth radius); #1525 (statistics spacing and perimeter) | Separate crates, one PR each, released together | Metres-versus-mm clamp gone; Hausdorff checks spacing against images | Parallel |
| 0.5.7 | #1524 (parcellation and connectome units); #1221 (Python `Parcellation` direction) | Python stubs match getters | Python lookups match Rust in x, y and z order | After 0.5.1 |
| 0.5.8 | JPEG 2000 working memory; format read budgets (backlog SEC-446-05) | Thresholds pinned before code changes | Peak memory under the pinned budget on the corpus | Parallel |
| 0.5.9 | Accept the image contract | Replay 0.5.1 to 0.5.8; remove nothing yet | Raw APIs only deprecated, not removed; checklist closed | Last |

### 0.6: conversion, study access, de-identification and export

| Patch | Lands | Review focus | Exit check | Order |
| --- | --- | --- | --- | --- |
| 0.6.0 | Remove APIs deprecated in 0.5; consus-hdf5 0.6; conversion inventory per format | Migration notes for each removed API | Every format lists read, write and repack support | First |
| 0.6.1 | #1279 part 1: seven format crates use consus-compression's `GzipCodec`, and ritk-vtk's XML blocks use its `ZlibCodec` | One shared framing path | NIfTI, NRRD, MGZ gzip and VTK XML zlib round-trip unchanged; no format crate depends on flate2 directly | After 0.6.0 |
| 0.6.2 | #1279 part 2 and #1477: MINC uses consus-hdf5 for writing and reads chunked, deflated images | Compare against `mincinfo` output | Chunked MINC2 opens; no hand-written HDF5 bytes | After 0.6.1 |
| 0.6.3 | #1231 (exports honour spacing); #1288 (image export, clipboard, print) | Pixel aspect in every export path | Coronal 0.7 × 0.7 × 5 mm export keeps aspect | Parallel |
| 0.6.4 | #1472 (DICOM-SEG FRACTIONAL and LABELMAP) | Round-trip against an independent reader | Soft maps keep scale; LABELMAP read as labels | Parallel |
| 0.6.5 | #1365 with #1362, #1363, #1364 (profile actions generated from Table E.1-1) | Generator plus one test per table row | Every Table E.1-1 row has an action and a passing test | Parallel |
| 0.6.6 | #1335, #1336, #1337 (SUNRISE-II profile, Table B retention, transfer syntax allowlist) | Profile checked against the protocol text | Profile export passes `anonymize::verify` | After 0.6.5; waits on SUNRISE scope |
| 0.6.7 | #1338, #1339 (series exclusion, burned-in gate, wizard, PHI-safe logs) | Logs scanned for identifiers | Wizard exports, reopens and logs no PHI | After 0.6.6 |
| 0.6.8 | #1285 (ZIP through consus-zip, single file, drag-and-drop; ritk-snap and xtask drop the zip crate); #1298 (local archive, search, CSV) | Archive bounds and malformed ZIP tests | Each claimed route opens the scoped fixture | Parallel |
| 0.6.9 | #1286 (PACS query and retrieve, C-STORE, C-GET in ritk-io) | Peer test against a reference PACS | Retrieve and send verified against the peer | After 0.6.8 |
| 0.6.10 | Accept access and data exchange | Replay 0.6.1 to 0.6.9 | Installed CLI, wheel and viewer reopen exports | Last |

### 0.7: comparison, measurement and registration

| Patch | Lands | Review focus | Exit check | Order |
| --- | --- | --- | --- | --- |
| 0.7.0 | Remove APIs deprecated in 0.6; one `AffineTransform` family across ritk-transform and ritk-registration; transform and interpolator traits generic over T (decision 4); patient-space contract | Every consumer of the old registration types migrated; f32 and f64 tests through the same trait | One transform type; contract states plane, direction and transform conventions | First |
| 0.7.1 | #1296 (stored 60xx overlays); native orientation checks | Overlay bit planes against reference renders | Overlays display; anterior-up axial and superior-up coronal verified | Parallel |
| 0.7.2 | #1302 (configurable four-corner overlay, comparison panes) | Overlay text identical across panes | Linked panes keep overlay and 1:1 zoom limits | Parallel |
| 0.7.3 | #1291 (interactive oblique MPR, linked axes) | Session save and restore of oblique planes | Oblique axes, gestures and out-of-volume behavior verified | After 0.7.1 |
| 0.7.4 | #1301 (text annotations, arrows, copy and paste, ratios, ellipsoid volume, ultrasound calibration) | Units come from the 0.5 types | Length, angle, Cobb and ROI create, edit and replay | After 0.7.0 |
| 0.7.5 | #1177 (Demons force and displacement in one unit) | Anisotropic-spacing test with known displacement | Demons step matches on 1 × 1 × 3 mm grids | After 0.7.0 |
| 0.7.6 | #1224 (CLI deformable spacing and `--sigma-fixed`); #1237 (Python registration geometry) | CLI and Python outputs compared with Rust | Known-motion and RIRE/MRI-DIR cases pass in all three front doors | After 0.7.5 |
| 0.7.7 | Installed Windows CT/MR comparison (evidence) | None beyond the loop | Registered overlay and preview grid verified on the phantom pair | After 0.7.6 |
| 0.7.8 | #1303 (study opening off the UI thread); #1473 (parallel loops that actually run in parallel) | Thresholds pinned before measuring | Load, cancel and reopen within the host budgets | Parallel |
| 0.7.9 | Accept comparison | Replay 0.7.1 to 0.7.8 | M-viewer-reading and M-viewer-compare pass on installed artifacts | Last |

### 0.8: algorithm fidelity, one owner per concept, Métis cutover

| Patch | Lands | Review focus | Exit check | Order |
| --- | --- | --- | --- | --- |
| 0.8.0 | Remove APIs deprecated in 0.7; collapse `apply` and `apply_native` onto one Coeus path, with elementwise, convolution, pooling, reduction, resize, morphology, distance and level-set filters calling coeus-ops; the 25 trilinear samplers collapse onto the one sampler the atlas redundancy lane settles on; deprecate ritk-tensor-ops' widened reductions; one binary morphology owner (#1471) on Coeus ops | Judge subagent checks every collapsed pair for behavior changes | No twin entry points; fill-holes keeps 255-valued masks | First; waits on Leto #553 and Coeus #756 to #758 |
| 0.8.1 | #1215 (Perona–Malik and CurvatureFlow time step); #1246 (MinMaxCurvatureFlow); #1191 (level-set gradients and spacing) | Stability tests at 0.5 mm spacing | Fronts merge; no noise growth at sub-mm spacing | After 0.8.0 |
| 0.8.2 | #1468 (histogram binning through ritk-statistics, its moments and quantiles from Tyche); connectome, tensor-ops reduction, temporal registration and the book examples call Tyche for mean, quantile and correlation, old helpers deprecated (no issue yet); #1180 (LiThreshold); #1245 (Sato) | Histogram callers listed in the PR | One binning function; no mean, quantile or correlation code outside Tyche; Sato and Li match references | After 0.8.0 |
| 0.8.3 | #1178 (joint label fusion) | Compare against Wang 2013 on a published dataset | Weights no longer collapse to one atlas | Parallel |
| 0.8.4 | #1292 (volume rendering camera, presets, clipping); #1289 (cine and 3-D movie export) | Phantom readback for each projection | MIP, minIP, mean and VR match named phantoms | Parallel |
| 0.8.5 | #1293 (PET-CT and MR fusion, SUV ROI); #1295 (SR, PDF and video objects) | SUV against hand-calculated values | Fusion and SUV verified; documents open or fail explicitly | Parallel |
| 0.8.6 | #1220 (CSD constraint); #1223 (NODDI extra-neurite model) | Reference fits on Zhang and phantom data | x-fibre peak within tolerance; ODI and f_iso match references | Parallel; waits on 6 |
| 0.8.7 | #1207 (tractography steps in mm); #1212 (TRX conformance or removal) | Read and write with trx-python and DIPY | Streamlines straight on 2 × 2 × 4 mm voxels; TRX files interoperate | After 0.8.6; waits on 6 |
| 0.8.8 | #1485 with PR #1498 (ssmmorph scan through Coeus); #1300 (shell features); #1416 (Métis app manifest) | Benchmark before and after #1498 | `metis dev/build/serve` replaces manual packaging | Parallel |
| 0.8.9 | #1420 (remove the eframe shell) | Every eframe feature has a Métis owner | eframe stack gone from the lock | After 0.8.8 |
| 0.8.10 | Close #1383 (RadiAnt parity); manual and examples; accept advanced workflows | Screenshots redistributable | M-viewer-advanced passes on installed artifacts | Last |

### 0.9: freeze and qualify the channels

| Patch | Lands | Review focus | Exit check | Order |
| --- | --- | --- | --- | --- |
| 0.9.0 | Remove APIs deprecated in 0.8; stop re-exporting `coeus_*` from ritk-image or adopt stable Coeus; drop ritk-core's four unused dependencies; freeze inventory | Inventory covers Rust APIs, CLI output, Python stubs and AsterSlice controls | Freeze inventory reviewed by the owner | First; waits on 5, 6 |
| 0.9.1 | Version policy; PR SemVer gate made blocking; #1261 (finish or retire the held Atlas cleanup items) | Policy matches decision 1 | Every published crate under a blocking SemVer gate | After 0.9.0; waits on 1 |
| 0.9.2 | Git pins removed (Metis, consus-raster); every dependency at its current release | Lock has no git sources | Isolated consumers resolve the whole graph from the registry | Parallel |
| 0.9.3 | Flip `missing_docs` to deny in every published crate | Only the gate flip should remain, thanks to the running lane | `cargo doc` clean, no new warnings | Parallel |
| 0.9.4 | Clippy baseline at zero for production; unwrap ratchet at zero; restrict `.expect` | Same: only the flip should remain | Lint floor holds with no allowed classes in production | Parallel |
| 0.9.5 | Installed CLI (evidence) | Help, exit codes, machine output | Installed `ritk` passes on every supported host | After 0.9.0 to 0.9.4 |
| 0.9.6 | Installed Python (evidence) | Wheels and sdist across the Python and NumPy matrix | PyPI `ritk` passes public workload tests | Parallel with 0.9.5 |
| 0.9.7 | Installed AsterSlice (evidence) | Publisher subject and timestamp | Signed Windows, macOS and Linux packages verified | Parallel with 0.9.5 |
| 0.9.8 | Correctness replay | All milestones on one candidate | Zero open correctness items; Atlas F18 handoff closed | After 0.9.5 to 0.9.7 |
| 0.9.9 | Accept the preview line | The owner gives release authority | Supported graph, four surfaces and rollout order approved | Last |

### 1.0: freeze, replay, release

| Release | Lands | Review focus | Exit check | Order |
| --- | --- | --- | --- | --- |
| 1.0.0-beta.1 | Freeze approval and migration guide | Any beta finding opens beta.2, not a patch | Owner approval and support matrix recorded | After 0.9.9 |
| 1.0.0-rc.1 | Exact candidate replay | Any finding opens rc.2 | Every mandatory exit passes on one source revision | After beta |
| 1.0.0 | Publication in dependency order | Clean registry consumer per wave | ADR 0059 exits all met | Last |

After 1.0.0, 1.0.z patches carry fixes only, 1.y.0 minors add features, and anything breaking waits for 2.0.0.

### What runs in parallel and what waits on you

- **Can start now, no decision needed:** 0.4.0, 0.4.1 (then 0.4.2 and 0.4.6), 0.4.3, 0.4.4, 0.4.5, and the running lint and docs lane.
- **Serialized by shared files:** the ritk-io DICOM reader lane (0.4.1 → 0.4.2), the Consus lane (0.6.1 → 0.6.2), de-identification (0.6.5 → 0.6.6 → 0.6.7), registration units (0.7.5 → 0.7.6), and tractography after diffusion models (0.8.6 → 0.8.7).
- **Decision 2 (unit rule) is settled:** physical mm everywhere, so 0.5.0, 0.5.4, 0.7.5 and 0.8.1 no longer wait on it.
- **Decision 3 (typing depth) is settled:** all public APIs, so 0.5.0 and 0.5.2 no longer wait on it.
- **Decision 4 (genericity) is settled:** generic over T before 1.0, so 0.5.0, 0.7.0 and 0.8.0 no longer wait on it.
- **Decision 7 (algorithm fidelity) is settled:** match the paper unless a better method is proven, so 0.8.1, 0.8.2, 0.8.3 and 0.8.6 no longer wait on it. The fixes merge one algorithm at a time.
- **Waits on decisions 5 and 6:** 0.9.0, 0.8.6, 0.8.7. **Decision 1:** 0.9.1. **SUNRISE-II scope:** 0.6.6.

No decision gates the 0.5.0 opening any more.

## Decisions waiting on the owner

Seven decisions gated the roadmap. Decisions 2, 3, 4 and 7 are settled, so 0.5 is clear; 1, 5 and 6 gate later minors.

| # | Decision | Options | Blocks |
| --- | --- | --- | --- |
| 1 | What "ritk 1.0.0" means | (a) AsterSlice, CLI, Python and published crates at 1.0 together, per ADR 0059; (b) align every published crate to one workspace version at 1.0 (registration jumps from 0.58); (c) keep independent crate versions after 1.0. | 0.9 version policy |
| 2 | One unit rule for sigmas, radii, steps and spacing | **Decided 2026-12-14: physical mm everywhere, with typed voxel opt-ins.** Settles the unit question behind #1177, #1207, #1215, #1224, #1237 and #1326. ADR 0074 records it. | None (decided) |
| 3 | How far aequitas typing goes before freeze | **Decided 2026-12-14: all public APIs** (#1173, #1174, #1284, #1326, #1347, #1523 to #1525), not boundary DTOs only. Needs the aequitas 0.5 to 0.11 upgrade in 0.5.0. | None (decided) |
| 4 | Scalar and dimension genericity | **Decided 2026-12-14: generic over T before 1.0.** ritk-spatial and the transform and interpolator traits become generic over T (#1277) and the `apply_native` twins are dropped before freeze, building on Gaia's `Grid<T, D>`. ritk-spatial is already const-generic in D, and 0.5.0 types `CoordinateMap` by D. | None (decided) |
| 5 | 0.x providers in ritk's public API | Wait for Coeus and Aequitas to reach 1.0, or stop re-exporting `coeus_*` from ritk-image and wrap the types. `Image` holds a Coeus tensor, so this decides whether Coeus is part of ritk's 1.0 API or sits behind a ritk wrapper. | 0.9 |
| 6 | Scope of the 10 unpublished crates | Bring diffusion, tractography, connectome and trk/tck/trx/gifti into the freeze, or mark them internal. Also: conform ritk-trx to the TRX spec (#1212) or drop it. | 0.8, 0.9 |
| 7 | Algorithm fidelity versus output stability | **Decided 2026-12-25: match the published method**, even when outputs change (#1178, #1220, #1223, #1245, #1246). The exception is an algorithm we can prove to be more optimal or mathematically more accurate. Fixes merge incrementally. | None (decided) |

Two smaller calls: whether the SUNRISE-II de-identification profile (#1335 to #1339) is part of the 1.0 scope, and whether Metis and consus-raster get registry releases so AsterSlice can drop its git pins.

## Sources

- [ritk repository](https://github.com/ryancinsight/ritk), `main` on 2026-12-13: `docs/ritk-v1-sprint-plan.md`, `docs/ritk-stable-qualification.md`, `docs/adr/0059-release-scope-1-0.md`, `docs/atlas-v1-handoffs.md`, `backlog.md`, `CHANGELOG.md`, root `Cargo.toml`, `Cargo.lock`, `.github/workflows/ci.yml` and `rust-release.yml`.
- [Open issues](https://github.com/ryancinsight/ritk/issues) and [open pull requests](https://github.com/ryancinsight/ritk/pulls), read through the GitHub API on 2026-12-13.
- [crates.io](https://crates.io) latest versions for ritk crates and dependencies, read 2026-12-13.
- Source counts (pub items, `.expect`, `apply`/`apply_native`, `Image<f32`) are ripgrep approximations over non-test source.

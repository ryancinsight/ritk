# SimpleITK Parity

RITK is developed against ITK's algorithm surface as exposed by SimpleITK.
This chapter states, with sources, how much of that surface RITK covers, how
the coverage is tested, where it is only partial, and which divergences are
known. It is a coverage statement, not a benchmark: figures for other
projects are their own published numbers, and every RITK figure below is
traceable to a file in this repository.

Basis: this tree at commit `05d2a866` (2026-12-27); figures recounted
2026-12-27. Comparison points: SimpleITK 2.6.0's 298
`Code/BasicFilters/json/*.json` filter definitions, and
[`sitk` 0.0.4](https://crates.io/crates/sitk) (2026-12-15), a pure-Rust
SimpleITK port that advertises 3,545 CPU tests pinning behaviour to ITK v6.

## Headline numbers

| | RITK (this tree) | sitk 0.0.4 | SimpleITK (reference) |
|---|---|---|---|
| Shape | 42 workspace crates (+ `xtask`); 29 library packages published to crates.io, 10 members `publish = false` | 1 umbrella crate | 1 generated facade over ITK C++ |
| BasicFilters coverage | 296 of 298 definitions have a differential parity test (see caveats) | "over 250 filters" (project README) | 298 filter definitions (SimpleITK 2.6.0) |
| Tests | 8,332 Rust `#[test]` functions under `crates/`, plus 212 Python parity test functions | 3,545 CPU tests (project README) | ITK's own CTest suite (not comparable) |
| Image IO | 14 format crates (DICOM, NIfTI, MetaImage, NRRD, PNG, TIFF/BigTIFF, MGH/MGZ, VTK, JPEG, MINC, Analyze, MIF, GIFTI) | uncompressed MetaImage, raw NRRD, uncompressed NIfTI-1 wired in the umbrella crate | 21 registered ImageIOs |
| Applications | AsterSlice DICOM viewer, CLI with 11 subcommands, Python bindings | none | none (library only) |

The Rust test count is a `grep` count of `#[test]` attributes under
`crates/` at the commit above; it counts test functions, not executed cases
(parameterised tests count once).

## How parity is tested

The parity suite is differential: `crates/ritk-python/tests/test_simpleitk_parity.py`
(5,213 lines, 212 test functions) runs the RITK Python bindings and a live
SimpleITK install on the same inputs and compares outputs numerically. It
runs in CI (`.github/workflows/python_ci.yml`). The cross-reference of all
298 BasicFilters definitions against that suite lives in
`crates/ritk-python/tests/SITK_CMAKE_COVERAGE.md`. It is generated against
SimpleITK main's definition set and reports **297 / 298 covered** there,
with `CoherenceEnhancingDiffusion` the one definition not covered. Against
the SimpleITK 2.6.0 release set the figure is **296 / 298**: the release
set adds `WeightedAdd` (new in 2.6.0, not covered) and does not include
`ContourExtractor2D`, a main-only definition that RITK covers.

What "covered" means here — and what it does not:

- The suite skips wholesale when SimpleITK is not importable
  (`pytest.importorskip("SimpleITK")` at the top of the test module), so
  coverage holds where the CI environment installs SimpleITK.
- A minority of covered names are compared against a non-SimpleITK oracle,
  as the coverage document itself notes: FFT filters against NumPy, noise
  filters are non-deterministic, and RITK's `Shrink` is a box-mean equal to
  SimpleITK's `BinShrink`, not to SimpleITK's `Shrink`.
- Several covered names live only in the Python binding layer, not the Rust
  core: `JoinSeries` and `Tile` are implemented in
  `crates/ritk-python/src/filter/transform/slice_tile.rs` with no Rust-core
  counterpart, and `LabelVoting` has no implementation under that name —
  the parity test instead asserts that RITK's majority-vote atlas fusion
  (`crates/ritk-registration/src/atlas/label_fusion/mv.rs`) reproduces
  `sitk.LabelVoting`.
- The coverage document's closing paragraph, as written, describes whole
  families (label-map algebra, complex-FFT component ops, registration
  variants, image sources, object morphology, projections) as "not
  implemented in ritk" under its own 297/298 headline. Several of those
  families appear in its covered list. Read the 297 as "has a differential
  test in the suite", not as "has a like-for-like Rust implementation of
  the ITK filter".
- Parity results quoted here were produced against the SimpleITK 2.5
  line. SimpleITK 2.6 changes the test environment: array views of
  SimpleITK images are read-only and no longer force a unique copy,
  single-component vector images expose a trailing component axis,
  and `LabelIntensityStatisticsImageFilter` no longer accepts
  signed-integer inputs, so oracle results for such inputs cannot be
  produced under 2.6.

## Coverage by category

| Category | Verdict | Basis and reservations |
|---|---|---|
| Filtering | Covered | Strongest category: smoothing, anisotropic diffusion, edges, FFT and deconvolution, denoising, vesselness, distance maps, intensity, rank filters, image sources (`crates/ritk-filter`). Reservations under Known divergences. |
| Segmentation | Covered, with a label-map reservation | All 15 automatic thresholds, region growing, level sets, watersheds, STAPLE/MultiLabelSTAPLE, SLIC (`crates/ritk-segmentation`). Label operations exist as image-level operations (`labeling/`) and Python-layer coverage. ITK's LabelMap/LabelObject object model is `ritk_segmentation::LabelMap` (#1611): run-length encoded label objects on the image grid, conversions both ways, per-object shape and intensity attributes from the `ritk-statistics` functions, and relabel, keep-N and aggregate over objects. It has no Python binding or SimpleITK differential tests yet, and the other label-map filters still run on label images. (`ritk-annotation::LabelImage` is the dense label image for the viewer's label editor.) |
| Morphology | Covered | Binary morphology in `ritk-filter` and `ritk-segmentation` shares one core with a typed foreground predicate. Grayscale morphology, reconstruction, top-hats, H-minima/H-maxima, and thinning are also covered. `ritk-morphology` provides structuring elements. See Known Divergences for binary output and viewer limitations. |
| Registration | Partial | Methods are broad — classical rigid/affine, B-spline FFD, the Demons family, SyN, LDDMM, groupwise atlas building, learned TransMorph/SSMMorph — but there is no SimpleITK-style `ImageRegistrationMethod` facade. The classical engine offers 4 optimizers (gradient descent, L-BFGS, Nelder–Mead, exhaustive) against SimpleITK's 12. A Mattes mutual-information estimator exists in `ritk-statistics::information` and is consumed by the classical engine; there is no ANTs-named neighbourhood-correlation metric (LNCC is the closest equivalent). As of SimpleITK 2.6.0 the binary distributions also bundle SimpleElastix (`ElastixImageFilter` / `TransformixImageFilter`); RITK has no elastix equivalent. That is a gap against the distributed 2.6 surface, though it sits outside the BasicFilters count above. |
| Transforms | Partial | Translation, Rigid, Affine, Scale, Versor, BSpline, DisplacementField, and composition (`crates/ritk-transform`). Missing: Similarity2D/3D, the Centered transform family, ScaleVersor / ScaleSkewVersor, and kernel transforms (thin-plate spline, elastic body spline). Transform file IO is JSON only — no ITK `.tfm`, `.h5`, or `.mat`. |
| Interpolation | Partial | Nearest, Linear, BSpline, and Lanczos-windowed Sinc (`crates/ritk-interpolation`). Missing: Gaussian and LabelGaussian interpolators; Lanczos is the only windowed-sinc window. |
| Image IO | Broad | 14 format crates, and DICOM far deeper than SimpleITK's registered IOs (below). Legacy SimpleITK IOs for BMP, GIPL, and HDF5 images are absent. |

## Known divergences

These are open issues, named here so the coverage figures above are not
read as equivalence:

- **#1246** — min/max curvature flow deliberately differs from released ITK
  (5.4.8), which divides the time step by R² and, in 3-D, samples its threshold
  at angles that are not perpendicular to the gradient. RITK steps by
  `time_step` and samples across the gradient. `sitk` with `R²` times the step
  gives the same 2-D result.
- **#1215** — curvature flow, min/max curvature flow and Perona–Malik split a
  step that is too long for the voxel spacing into stable parts, so fine voxels
  are smoothed for the time asked for. ITK takes the step whole and diverges.
  Below that limit (on 1 mm voxels, 1/4 mm² for curvature flow and 1/6 mm² for
  Perona–Malik) the results match.
- **Binary morphology output** — [#1616](https://github.com/ryancinsight/ritk/pull/1616)
  resolved [#1471](https://github.com/ryancinsight/ritk/issues/1471) with a shared
  core and a typed foreground predicate. RITK emits only the background and
  foreground values; ITK can preserve nonforeground pixel values.
  [#1623](https://github.com/ryancinsight/ritk/issues/1623) tracks AsterSlice's
  legacy filter fields separately. With the previous filter dispatcher retired,
  those viewer variants are not currently executed.
- **#1472** — DICOM-SEG FRACTIONAL handling: the writer omits required
  attributes and the reader ignores `MaximumFractionalValue`, so soft
  probability maps read back roughly 3.7× too large; LABELMAP objects are
  misread as BINARY.
- `HessianToObjectnessMeasure` does not exist under that name; Frangi and
  Sato vesselness cover the use case. `RandomImageSource` likewise has no
  namesake; the noise filters cover it.

## Beyond SimpleITK

Parity is the floor, not the whole surface. RITK also ships things
SimpleITK has no equivalent for:

- **DICOM depth**: PS 3.15 Annex E de-identification profiles with an
  export-time verification gate (`anonymize::verify`), DICOM SEG and
  RTSTRUCT read/write (`crates/ritk-io/src/format/dicom/seg/`,
  `.../rt_struct/`), multiframe and Enhanced objects, and pure-Rust pixel
  codecs — JPEG Baseline/Extended/Lossless, JPEG-LS, JPEG 2000, JPEG XL,
  RLE (`ritk-codecs`, `ritk-dicom`). The AsterSlice viewer is built on
  this stack.
- **Diffusion and tractography**: acquisition schemes, DTI/DKI/NODDI/
  Q-ball/CSD models, deterministic tractography, TCK/TRK/TRX tractogram
  IO, GIFTI surfaces, parcellation and connectome graph measures. Several
  of these crates are in the workspace but not yet published to crates.io
  (they are among the `publish = false` members).
- **Cross-library voxel checks**: RITK, SimpleITK, and NiBabel agree on
  all 42,991,616 calibrated voxels of the four catalogued OpenNeuro MRIs
  (`backlog/RITK-TEST-DATASET-RELAY-001.md`).
- **Typed physical quantities**: the workspace depends on `aequitas` for
  physical dimensions and units rather than passing raw floats for
  measured quantities.
- **Applications**: the `ritk` CLI (11 subcommands, including `dwi`,
  `tract`, and `parcellate`) and PyO3 Python bindings with packaged type
  stubs — the same bindings the parity suite above is written against.

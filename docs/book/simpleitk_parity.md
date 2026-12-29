# SimpleITK Parity

This chapter compares RITK at [`062399e85`](https://github.com/ryancinsight/ritk/commit/062399e851251e43421a3f2af5f4dae3d7e9c87a)
with the [298 BasicFilters definitions in SimpleITK 2.6.0](https://github.com/SimpleITK/SimpleITK/tree/v2.6.0/Code/BasicFilters/json).
The separate comparison with [`sitk` 0.0.4](https://crates.io/crates/sitk) uses that project's published test count.

## Headline numbers

| | RITK (this tree) | sitk 0.0.4 | SimpleITK (reference) |
|---|---|---|---|
| Shape | 44 crates plus `xtask`. 12 members including `xtask` disable publication | 1 umbrella crate | 1 generated facade over ITK C++ |
| BasicFilters coverage | 295 of 298 names matched in Python test sources | "over 250 filters" (project README) | 298 filter definitions (SimpleITK 2.6.0) |
| Tests | 8,377 Rust `#[test]` functions under `crates/`, plus 212 Python parity test functions | 3,545 CPU tests (project README) | ITK's own CTest suite (not comparable) |
| Image IO | 14 format crates (DICOM, NIfTI, MetaImage, NRRD, PNG, TIFF/BigTIFF, MGH/MGZ, VTK, JPEG, MINC, Analyze, MIF, GIFTI) | uncompressed MetaImage, raw NRRD, uncompressed NIfTI-1 wired in the umbrella crate | 21 registered ImageIOs |
| Applications | AsterSlice DICOM viewer, CLI with 11 subcommands, Python bindings | none | none (library only) |

The Rust count includes each `#[test]` attribute under `crates/` once,
including ignored cases. It does not count individual parameter sets.

## How parity is tested

The 212 test functions in `crates/ritk-python/tests/test_simpleitk_parity.py`
compare Python binding outputs with live SimpleITK results. The test
requirements pin SimpleITK to `>=2.5.5,<2.6`.

To reproduce the coverage count, use the name matching rules in
`crates/ritk-python/tests/_gen_sitk_coverage.py` with the JSON filenames
from the 2.6.0 tag. The script scans all `test_*.py` files for `sitk.`
references, including class and procedural forms. A match can occur in a
comment, a skipped test or an alternative comparison.

Three names have no match. `HuangThreshold` uses an independent definition
in `test_threshold_definitions.py`. The other two are `WeightedAdd` and
`CoherenceEnhancingDiffusion`. The older `SITK_CMAKE_COVERAGE.md` survey
used a different upstream definition set and an earlier test tree. Its
297 matches included `ContourExtractor2D`, absent from the release set.

The [2.6.0 release notes](https://github.com/SimpleITK/SimpleITK/releases/tag/v2.6.0)
describe array-view and vector-image changes. They also restrict
`LabelIntensityStatisticsImageFilter` to unsigned **label** images.
The intensity image has a separate pixel type.

### Interpreting the comparisons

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
## Coverage by category

| Category | Verdict | Basis and reservations |
|---|---|---|
| Filtering | Covered | Strongest category: smoothing, anisotropic diffusion, edges, FFT and deconvolution, denoising, vesselness, distance maps, intensity, rank filters, image sources (`crates/ritk-filter`). Reservations under Known divergences. |
| Segmentation | Covered, with a label-map reservation | All 15 automatic thresholds, region growing, level sets, watersheds, STAPLE/MultiLabelSTAPLE, SLIC (`crates/ritk-segmentation`). Label operations exist as image-level operations (`labeling/`) and Python-layer coverage. ITK's LabelMap/LabelObject object model is `ritk_segmentation::LabelMap` (#1611): run-length encoded label objects on the image grid, conversions both ways, per-object shape and intensity attributes from the `ritk-statistics` functions, and relabel, keep-N and aggregate over objects. It has no Python binding or SimpleITK differential tests yet, and the other label-map filters still run on label images. (`ritk-annotation::LabelImage` is the dense label image for the viewer's label editor.) |
| Morphology | Covered | Binary morphology in `ritk-filter` and `ritk-segmentation` shares one core with a typed foreground predicate. Grayscale morphology, reconstruction, top-hats, H-minima/H-maxima, and thinning are also covered. `ritk-morphology` provides structuring elements. See Known Divergences for binary output and viewer limitations. |
| Registration | Partial | Methods are broad — classical rigid/affine, B-spline FFD, the Demons family, SyN, LDDMM, groupwise atlas building, learned TransMorph/SSMMorph — but there is no SimpleITK-style `ImageRegistrationMethod` facade. The classical engine offers 4 optimizers (gradient descent, L-BFGS, Nelder–Mead, exhaustive) against SimpleITK's 12. A Mattes mutual-information estimator exists in `ritk-statistics::information` and is consumed by the classical engine; there is no ANTs-named neighbourhood-correlation metric (LNCC is the closest equivalent). The [Elastix parameter-map API](elastix_parameter_maps.md) registers supported stages and applies saved transforms to images or points. [Issue #1859](https://github.com/ryancinsight/ritk/issues/1859) tracks comparison with SimpleElastix. That work falls outside the BasicFilters count. |
| Transforms | Partial | Translation, Rigid, Affine, Scale, Versor, BSpline, DisplacementField, and composition (`crates/ritk-transform`). Missing: Similarity2D/3D, the Centered transform family, ScaleVersor / ScaleSkewVersor, and kernel transforms (thin-plate spline, elastic body spline). RITK supports JSON and a subset of the ITK text format (`.tfm`) through `CompositeTransform::read_tfm` and `write_tfm`. HDF5 and MATLAB transform files remain unsupported. |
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

# RITK — Rust Image Toolkit

[![crates.io](https://img.shields.io/crates/v/ritk-io.svg)](https://crates.io/crates/ritk-io)
[![docs.rs](https://docs.rs/ritk-io/badge.svg)](https://docs.rs/ritk-io)
[![CI](https://github.com/ryancinsight/ritk/actions/workflows/ci.yml/badge.svg)](https://github.com/ryancinsight/ritk/actions/workflows/ci.yml)
[![Book](https://img.shields.io/badge/book-mdBook-blue)](https://ryancinsight.github.io/ritk/)

A high-performance medical image processing and registration toolkit built in
Rust, inspired by ITK concepts and integrated with the Coeus and Leto compute
stack.

**SimpleITK coverage.** CI compares the Python bindings with SimpleITK 2.5.
At `062399e85`, our test sources reference **295 of 298** BasicFilters
definitions from SimpleITK 2.6.0. This count measures name matches. The
[parity chapter](https://ryancinsight.github.io/ritk/simpleitk_parity.html)
explains which comparisons run, which use other references and where results
differ.

## Documentation

- [AsterSlice 0.20.1 desktop preview](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.20.1) for [Apple silicon](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.20.1/AsterSlice-0.20.1-macOS-arm64.zip) and [Windows x64](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.20.1/AsterSlice-0.20.1-Windows-x64.exe). The [0.19.1 illustrated PDF](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.19.1/AsterSlice-0.19.1-Anonymization-Manual.pdf) shows how to open a series during import, link panes and anonymize a CT or MR study. Pages 5–10 demonstrate masking, export and independent review. The Mac app has an ad hoc signature without notarization. The Windows executable is unsigned.
- [DICOM anonymization manual](docs/manual/dicom-workflow.md) for preparing a CT or MRI study, reviewing one assigned code and verifying the saved copy.
- [DICOM viewer manual](docs/manual/viewer.md) for Windows controls,
  measurements, annotation editing, and current screenshots.
- [AsterSlice web viewer](crates/ritk-snap/README.md#browser-host) for opening the browser workspace and building its standalone web bundle.
- [Viewer developer reference](docs/manual/development.md) for generated fixtures,
  browser procedures, and historical capture records.
- [RITK medical imaging book](https://ryancinsight.github.io/ritk/) — hosted
  GitHub Pages mdBook with algorithms, runnable Rust examples, and filter and
  registration figure examples.
- [Book source](docs/book/) — Markdown chapters, source-linked examples, and
  figure-generation commands.

## Overview

RITK provides a comprehensive framework for medical image analysis:

- **Backend-Parametric Compute**: Coeus tensor and autograd contracts execute
  over Leto-owned storage; current RITK entry points use deterministic
  sequential or Moirai-parallel CPU backends
- **Deep Module Hierarchy**: Strict DIP/SSOT/SoC/SRP architecture across workspace crates
- **Broad Format Support**: DICOM, NIfTI, MetaImage, NRRD, PNG, TIFF/BigTIFF, MGH/MGZ, VTK, JPEG
- **Classical & Deformable Registration**: Rigid, affine, B-Spline FFD, Demons, SyN, LDDMM, Atlas/Groupwise
- **Deep-Learning Registration**: TransMorph and SSMMorph through Coeus
  autodiff
- **Image Processing Pipeline**: Filtering, segmentation, statistics, normalization
- **CT Visualization Support**: Bed separation filter for CT foreground/body masking
- **AsterSlice DICOM Viewer**: the `asterslice` executable from the `ritk-snap`
  package, with DICOM folder/DICOMDIR launch, MPR viewports, overlays, and
  measurements; [feature coverage](docs/manual/features.md) distinguishes
  Windows controls from optional-shell and library capabilities
- **Python Bindings**: PyO3 + maturin with NumPy bridge, packaged type stubs, and `py.typed`
- **CLI**: `ritk` binary with `convert`, `filter`, `register`, `segment`, and `stats` subcommands

## Crate Structure

| Layer | Crates | Responsibility |
|---|---|---|
| Domain contracts | `ritk-spatial`, `ritk-image`, `ritk-transform`, `ritk-interpolation`, `ritk-annotation` | Physical coordinates, typed images, transforms, interpolation, and annotation state |
| Operations | `ritk-filter`, `ritk-segmentation`, `ritk-morphology`, `ritk-statistics`, `ritk-tensor-ops` | Image algorithms and shared Coeus host-buffer operations |
| Registration | `ritk-registration`, `ritk-model`, `ritk-block-matching` | Classical, deformable, differentiable, and learned registration |
| Diffusion & tractography | `ritk-diffusion-scheme`, `ritk-diffusion`, `ritk-tractography`, `ritk-parcellation`, `ritk-connectome` | Validated acquisition schemes, DTI/DKI/NODDI/Q-ball/CSD models, streamline tracking, parcellations with the FreeSurfer surface formats, and parcellation graph measures |
| Format owners | `ritk-dicom`, `ritk-codecs`, `ritk-nifti`, `ritk-nrrd`, `ritk-metaimage`, `ritk-mgh`, `ritk-analyze`, `ritk-png`, `ritk-jpeg`, `ritk-tiff`, `ritk-minc`, `ritk-vtk`, `ritk-mif`, `ritk-gifti` | Validated byte-level codecs and format-specific image I/O |
| Tractogram formats | `ritk-tck`, `ritk-trk`, `ritk-trx` | MRtrix3 `.tck`, TrackVis `.trk`, and TRX streamline I/O |
| Integration | `ritk-io`, `ritk-core`, `ritk-wgpu-compat` | Unified I/O dispatch, public facade contracts, and graphics interop |
| Deliverables | `ritk-cli`, `ritk-snap`, `ritk-python` | CLI, native viewer, and thin PyO3 bindings |

All 42 workspace crates appear above; `xtask` is the build-automation member and
is not a library crate.

Dependencies point inward toward domain contracts. Format crates own byte-level
parsing, `ritk-io` owns cross-format dispatch, and applications and bindings
depend on those contracts without moving domain logic into their boundaries.

Provider ownership follows the same hierarchy. Each provider repository owns
its implementation, Atlas owns repository checkout revisions, and RITK owns
only its versioned consumption contracts. The root manifest maps transitive
provider Git sources onto the same sibling path packages used directly, so one
crate identity carries each trait and type through the graph. This prevents
parallel provider types, makes superseded consumer code deletable, and leaves
`Cargo.lock` as a projection of one source graph rather than a second topology.

Domain-neutral normalized color laws and fixed lookup-table construction come
from the public [Iris](https://github.com/ryancinsight/iris) provider.
`ritk-snap` retains medical windowing, UI state, and GPU resource ownership;
`ritk-vtk` retains VTK mapping and serialization. Both consume the same Iris
`NamedColorMap` contract without local color interpolation.

### AsterSlice viewer (`ritk-snap`)

Use **F4** to [compare complete acquisitions](docs/manual/viewer.md#compare-series)
during desktop import. The viewer links compatible slices by patient position.
**Align here** captures a manual reference for other positioned stacks.

AsterSlice launches through `asterslice [PATH]` directly against a DICOM folder,
a single DICOM file, a `DICOMDIR` file, or a NIfTI, MetaImage, NRRD, or FreeSurfer volume (including `.mgz` and `.mgh.gz`). The viewer keeps DICOM
I/O in `ritk-io` and presentation logic in `ritk-snap`, with a vertical module
split for input path normalization, hanging-protocol selection, series
discovery, metadata row construction, session snapshot persistence, rendering,
and tools. AsterSlice 0.20.1 uses Métis for Windows, macOS and Linux.
The [native reader](crates/ritk-snap/src/dicom/study_open.md#large-native-dicom-files) applies a 320 MiB limit per DICOM file.
[Compare PET, CT and MR series](docs/manual/viewer.md#fuse-two-series-and-read-pet-uptake)
with independent display settings, [frame-qualified Enhanced PET](scripts/qualify_pet/README.md) and calibrated SUVbw region measurements.
Linux supports X11 and Wayland. Install Zenity for file and folder dialogs.
See [desktop startup and three-pane comparison](crates/ritk-snap/README.md).
To capture a deterministic frame, run

```console
cargo run --locked -p ritk-snap -- \
  path/to/study --metis-native --capture window.png
```

Launching AsterSlice from its Windows shortcut or running `asterslice` with no
arguments opens an empty viewer. Choose **File → Open Study...** or press
**Ctrl+O** when you are ready to select a study folder. Use the series browser to choose another acquisition
interactively. The native viewer shows live slice, series and patient counts.
You can open a completed series while the remaining folders scan.
An unattended `--capture` of a multi-series folder requires
`PATH` and `--series-instance-uid` to select its acquisition explicitly.

The default Windows viewer provides series selection, orthogonal MPR,
window presets and color maps, slice rails and cine, linked crosshairs,
length/calibration, angles, regions, polygons, arrows, and pencil marks.
The [user manual](docs/manual/viewer.md) describes the reachable
controls. The [RadiAnt comparison](docs/manual/features.md) distinguishes
implemented workflows, library computations, missing controls, and tests.

Shell-only controls that were not ported — clinical distribution export,
RT plan/dose overlay and DICOM SEG loading, and the image-filter panel —
were removed with the shell; the
[feature comparison](docs/manual/features.md) records them under release
exclusions.

The rendering domain also exposes a validated `ReslicePlane` contract for
anisotropic and oblique scalar planes. It carries patient-space basis vectors,
explicit nearest or trilinear interpolation, and typed maximum/minimum/average
slab reduction; native and browser host wiring remains an adapter concern.

### Browser / WASM (Métis host)

`ritk-snap` exposes a wasm entrypoint for browser hosting:

- `ritk_snap::start_web(canvas_id: String)` (wasm-only, exported via
  `wasm-bindgen`; asynchronous wrapper for the Métis canvas workflow)
- `ritk_snap::start_web_canvas(canvas_id: String)` and
  `ritk_snap::stop_web_canvas()` (wasm-only, direct single-slice canvas workflow)
- `ritk_snap::start_web_orthogonal_canvases(axial_id, coronal_id, sagittal_id)`
  (wasm-only, direct three-canvas axial/coronal/sagittal workflow)
- `ritk_snap::start_web_orthogonal_canvases_with_projection(axial_id, coronal_id,
  sagittal_id, projection_id, statistic)` (wasm-only, three interactive planes
  plus one display-only scalar projection; `statistic` is `0` MIP, `1` MinIP,
  or `2` average)

The native binary (`asterslice`) remains desktop-only. For browser execution,
build the `ritk-snap` library target for `wasm32-unknown-unknown` and run
`wasm-bindgen` at the version resolved in [Cargo.lock](Cargo.lock) over
`ritk_snap.wasm`:

```powershell
cargo build --locked -p ritk-snap --lib --target wasm32-unknown-unknown --release
wasm-bindgen target/wasm32-unknown-unknown/release/ritk_snap.wasm `
  --target web --no-typescript --out-dir target/wasm-bindgen/ritk-snap
```

Load the generated JS/WASM bundle in a page with both a `#metis-app` host
element and a `<canvas>`, then invoke `start_web("<canvas-id>")`. The async
entrypoint delegates to the Métis canvas workflow. Métis owns browser file
handles and bounded named-byte transfer; RITK owns DICOM classification,
scanning, decoding, and viewer state.

`start_web_canvas` is the synchronous form of the same single-canvas workflow.
The `start_web_orthogonal_canvases` entrypoint renders the three RITK
orthogonal slices into three named canvases using the same handoff. None of
these entrypoints moves DICOM parsing or viewer state into the GUI framework.

Minimal JS bootstrap pattern:

```javascript
import init, { start_web } from "./pkg/ritk_snap.js";

await init();
// The page must contain #metis-app and the canvas named below.
await start_web("ritk-snap-canvas");
```

## Features

### Core contracts

**Spatial types** — `Point<D>`, `Vector<D>`, `Spacing<D>`, `Direction<D>` built on
`leto::FixedVector` / `leto::FixedMatrix` (`ritk-spatial`).

**Image** — `ritk_image::Image<T, B, D>` carries typed Coeus storage plus
origin, spacing, and direction metadata with index-to-physical and
physical-to-index transforms.

**Transforms**

| Transform | Description |
|---|---|
| Translation | Pure translation |
| Rigid | Rotation + translation |
| Affine | Full affine (12 DOF in 3-D) |
| Scale | Axis-aligned scaling |
| Versor | Unit-quaternion rotation (3-D) |
| BSpline | Free-form deformation on a control-point lattice |
| DisplacementField | Dense voxel-wise displacement |
| ChainedTransform | Sequential composition of transforms |
| CompositeTransform | Named composite with JSON serialization |

**Interpolation**

| Method | Notes |
|---|---|
| Linear | Supports 1-D through 4-D |
| Nearest Neighbor | Supports 1-D through 4-D |
| BSpline | Cubic B-spline kernel |
| Tensor Trilinear | Optimized separable 3-D path |

**Filters**

| Category | Algorithms |
|---|---|
| Smoothing | Gaussian, Recursive Gaussian (Deriche), Median, Bilateral |
| Diffusion | Anisotropic Diffusion (Perona–Malik) |
| Edge Detection | Gradient Magnitude, Laplacian, Sobel, Canny, Laplacian of Gaussian |
| Vesselness | Frangi (Hessian-based) |
| Morphology | Grayscale Erosion, Grayscale Dilation |
| Bias Correction | N4 Bias Field Correction (B-spline fitting) |
| Resampling | Downsample, Resample, Multi-Resolution Pyramid |
| Distance Transform | Euclidean Distance Transform (Meijster et al. 2000) |

**Segmentation**

| Category | Algorithms |
|---|---|
| Thresholding | Otsu, Multi-Otsu, Li, Yen, Kapur, Triangle |
| Binary Morphology | Erosion, Dilation, Opening, Closing, Skeletonization, Fill Holes, Morphological Gradient |
| Labeling | Connected Components (Hoshen–Kopelman) |
| Region Growing | Connected threshold, Confidence connected, Neighborhood connected |
| Clustering | K-Means |
| Watershed | Marker-controlled watershed |
| Level Sets | Chan–Vese, Geodesic Active Contour, Shape Detection, Threshold Level Set, Laplacian Level Set |

**Statistics & Normalization**

| Category | Functions |
|---|---|
| Descriptive | Min, Max, Mean, Variance, Percentile (masked support) |
| Comparison | Dice, Hausdorff Distance, Mean Surface Distance, PSNR, SSIM |
| Normalization | Min-Max, Z-Score, Histogram Matching, Nyúl–Udupa, White Stripe (Shinohara 2014) |
| Noise | MAD-based noise estimation |

### I/O (`ritk-io`)

| Format | Read | Write |
|---|---|---|
| DICOM (series) | ✓ | ✓ |
| NIfTI (.nii/.nii.gz) | ✓ | ✓ |
| MetaImage (.mha/.mhd) | ✓ | ✓ |
| NRRD | ✓ | ✓ |
| PNG | ✓ | ✓ |
| TIFF / BigTIFF | ✓ | ✓ |
| MGH / MGZ (FreeSurfer) | ✓ | ✓ |
| VTK legacy structured points (`.vtk`) | ✓ | ✓ |
| JPEG (`.jpg`, `.jpeg`) | ✓ | ✓* |

*JPEG write support is limited to 2-D grayscale images represented in RITK as shape `[1, height, width]`.

`ritk-dicom` owns DICOM datasets, File Meta Information, the Part 10
reader and writer, and transfer-syntax dispatch. Its bounded parser
supports implicit and explicit little endian, explicit big endian, and
deflated explicit little endian. The pixel codecs cover RLE, JPEG
Baseline/Extended/Lossless, JPEG-LS, JPEG 2000, and JPEG XL. The scanner
borrows catalog values and native little-endian pixel data from the input.
DIMSE sends the native writer’s dataset bytes in the negotiated syntax.
See [ADR 0063](docs/adr/0063-native-dicom-dataset.md).

#### DICOM de-identification and export verification

`ritk-io` ships a PS 3.15 Annex E de-identification toolset with an
export-time metadata integrity gate — the piece that stops corrupt or leaking
metadata from silently shipping to a destination PACS:

- `AnonymizationProfile` — `Basic`, `BasicReplaceUids`, `Aggressive`, and
  `Enhanced` profiles implementing selected Annex E Table E.1-1 rules, with
  deterministic SHA-256–derived UUIDv8 UID remapping in the UID-replacing
  profiles. Treat the salt as secret when protecting against linkage to known
  source UIDs. Basic retains source entity UIDs.
- `format::dicom::anonymize::CodedStudyProfile` — one classic CT or MRI
  study, one assigned code and verified stored samples by default.
  [Automatic conversion](docs/manual/dicom-workflow.md#automatic-conversion-to-uncompressed-dicom)
  writes eligible JPEG 2000 images to uncompressed DICOM. AsterSlice limits
  lossy and mixed-mode copies to local review. The delivery profile rejects them.
  See the [limits and review steps](docs/manual/dicom-workflow.md).
- `anonymize_dicom_file` / `anonymize_dicom_directory` — single-object and
  directory-batch de-identification with per-run statistics and optional
  pixel-data / private-tag cleaning. Directory mode, also exposed as
  `ritk.io.anonymize_dicom_dir`, scans immediate files and exports copies as
  `000001.dcm`, `000002.dcm`, and so on. It skips occupied names and rejects
  the input directory as a destination. A DICOMDIR counts as a per-file
  error. Pass the folder containing the actual instances. Batch errors carry the one-based input
  ordinal and a sanitized reason. Rust callers that need identifying paths can
  opt into `anonymize_dicom_directory_with_source_paths`.
- `anonymize::verify` — the export gate:
  - re-parse check (the exported file must open as a conformant Part 10 object),
  - Study/Series/SOP Instance UID presence, DICOM-conformant format (Frame
    of Reference UID where present), and cross-file Study/Series consistency
    with unique SOPInstanceUIDs,
  - geometry coherence (native PixelData holds at least one frame: `Rows ×
    Columns × Samples` bits rounded up to a byte at BitsAllocated 1,
    otherwise that sample count times `ceil(BitsAllocated / 8)` bytes),
  - the file meta Media Storage SOP Instance UID equal to the data set's
    SOPInstanceUID, when the data set has one,
  - prohibited-value leak scan for the exact identifiers the pipeline scrubbed,
    through nested sequence items: as a whole word in text, as a whole value
    in UIDs and dates,
  - `verify_dicom_instances` for an export spanning several series: unique
    SOPInstanceUIDs and one study per series.
- `anonymize_dicom_file_verified` / `anonymize_dicom_directory_verified` —
  run anonymization followed by the export gate. Directory verification scans
  the destination, including any DICOM files already there.
- `anonymize_dicom_study` — de-identifies every instance under a study folder
  into a separate empty folder as `000001.dcm`, `000002.dcm`, ..., copying
  no source folder or file name, then runs the export
  gate over the whole set with the source patient names and IDs prohibited;
  on any failure the run tries to remove the files it wrote and leaves an
  output folder it created in place; a file it could not remove can remain.

Filename protection and metadata rules address different sources of identifying
information. Pixel bytes are preserved by default. The optional pixel cleaning
zero-fills readable flat pixel data. Separately, the selection and buffer exports
with `_with_text_masking` detect and overwrite high-contrast text lines locally.
AsterSlice uses the `_with_editor` exports to select likely identifiers with
local OCR and optionally review each frame before writing.
See the [masking controls and limits](docs/manual/dicom-workflow.md#mask-burned-in-text)
and [validation datasets and results](docs/manual/dicom-workflow.md#datasets-and-validation).
Every copy requires review. These operations make no claim of full PS3.15 Annex E conformance.

See `crates/ritk-io/examples/anonymize_pacs_export.rs` for the complete
PACS-bound export pipeline.

**Repair (`ritk-io::format::dicom::repair`)**:
- `repair_values` — rewrites date, time and UID text values spelled outside
  their value representation's grammar (ACR-NEMA `YYYY.MM.DD`, `HH:MM`,
  `HH:MM:SS` and `HH:MM:SS.frac`; UIDs with surrounding spaces or leading
  zeros) in a data set and every nested item, and reports how many values
  changed. Values with no known rewrite are left as they are; a data set
  nesting deeper than 254 sequences is refused unchanged.


### Registration (`ritk-registration`)

**Metrics** — MSE, NCC, LNCC, NGF, and DL losses in `ritk-registration`; histogram Mutual Information (Standard / Mattes / NMI) in `ritk-statistics::information`, consumed by the classical engine and the Python bindings.

**Optimizers** — the autodiff gradient-descent driver in `ritk-registration::metric::autodiff`, plus the Coeus optimizers (SGD with momentum, Adam, AdamW, AdaGrad, RMSProp).

**Regularization** — Bending Energy, Curvature, Diffusion, Elastic, Total Variation.

**Registration Algorithms**

| Algorithm | Category |
|---|---|
| Kabsch SVD | Classical rigid alignment |
| MI-based rigid/affine | Classical iterative |
| Thirion Demons | Deformable |
| Diffeomorphic Demons | Deformable |
| Symmetric Demons | Deformable |
| Greedy SyN | Diffeomorphic |
| Multi-Resolution SyN | Diffeomorphic |
| BSpline SyN | Diffeomorphic |
| BSpline FFD | Deformable |
| LDDMM | Diffeomorphic |
| Groupwise Atlas | Template building (iterative SyN) |
| Joint Label Fusion | Multi-atlas segmentation (Wang 2013) |
| Majority Voting | Multi-atlas label fusion baseline |

### Deep-Learning Models (`ritk-model`)

| Model | Description |
|---|---|
| TransMorph | Transformer-based deformable registration |
| SSMMorph | Statistical shape model registration |

### Python Bindings (`ritk-python`)

PyO3 + maturin package exposing:

- Filters including Gaussian, median, bilateral, Canny, Frangi, and N4
- Segmentation spanning Otsu methods, morphology, connected components,
  watershed, and level sets
- Classical and deformable registration, atlas construction, and label fusion
- Descriptive statistics, similarity metrics, noise estimation, and
  normalization
- Validated NumPy ↔ `Image` conversion at the PyO3 ownership boundary
- Composite transform JSON I/O (`read_transform`, `write_transform`)
- Packaged `.pyi` type stubs and `py.typed`
- Format I/O for all supported formats

### CLI (`ritk-cli`)

```
ritk convert   <input> <output>          # Format conversion
ritk viewer    <input> [opts]            # Inspect a DICOM study using the viewer core
ritk filter    <input> <output> [opts]   # Apply filters
ritk register  <fixed> <moving> [opts]   # Run registration
ritk segment   <input> <output> [opts]   # Run segmentation
ritk stats     --input <path> [opts]     # Summary and comparison metrics
ritk resample  <input> <output> [opts]   # Resample to a new voxel spacing
ritk normalize <input> <output> [opts]   # Normalize intensities (histogram-match, nyul, zscore, minmax, white-stripe)
ritk dwi       <subcommand> [opts]       # Diffusion-weighted image processing
ritk tract     <subcommand> [opts]       # Streamline tractography
ritk parcellate <subcommand> [opts]      # Label a brain by anatomical region
```

`ritk dwi tensor` fits one diffusion tensor per voxel from a DWI series and its
FSL sidecars, and writes the scalar maps requested:

```
ritk dwi tensor --dwi sub-01_dwi.nii.gz \
                --bval sub-01_dwi.bval --bvec sub-01_dwi.bvec \
                --fa fa.nii.gz --md md.nii.gz --ad ad.nii.gz --rd rd.nii.gz
```

Voxels below `--background-fraction` of the b = 0 signal's upper percentile are
not fitted, because a tensor fitted to noise is strongly anisotropic and would
otherwise trace a bright rim around the skull. Fits outside the physical
diffusivity bounds are rejected rather than written; see
`ritk_diffusion::maps::DiffusionMapsConfig` for the derivations.

Both commands read `--bvec` by FSL's convention, which reverses x for an image whose
affine has a positive determinant. Pass `--bvec-axes voxel` for vectors that are
stated along the voxel axes.

`ritk tract dti` fits the same field and tracks streamlines through it, writing
MRtrix `.tck` in the image's physical frame:

```
ritk tract dti --dwi sub-01_dwi.nii.gz \
               --bval sub-01_dwi.bval --bvec sub-01_dwi.bvec \
               --output tracks.tck
```

Streamlines are short by the standards of a tuned pipeline — on a single-shell
b = 700 acquisition the median track runs about 16 mm against an anatomical
30–150 mm. That is the data and the nearest-neighbour direction lookup, not a
threshold to loosen; the command reports why each track stopped so the two can
be told apart.

`ritk parcellate atlas` labels a subject by registering one or more labelled
atlases onto it and fusing their votes, which is what turns a tractogram into a
connectome — the streamline endpoints need regions to land in:

```
ritk parcellate atlas --subject sub-01_T1w.nii.gz \
                      --atlas-intensity atlas1.nii.gz --atlas-labels atlas1_dseg.nii.gz \
                      --atlas-intensity atlas2.nii.gz --atlas-labels atlas2_dseg.nii.gz \
                      --output sub-01_dseg.nii.gz --agreement agreement.nii.gz

ritk tract connectome --tractogram tracks.tck --labels sub-01_dseg.nii.gz \
                      --output matrix.json --measures measures.json
```

Every atlas must already lie on the subject's grid; a registration recovers a
deformation, never a resampling, and the command rejects a mismatch rather than
producing labels for a differently sized brain. `--agreement` writes the
fraction of atlases that voted for each winning label, which is low exactly at
the parcel boundaries where streamline endpoints land — so it is the map to
consult before trusting an edge weight.

Current `ritk segment --method` coverage includes:

- Thresholding: `otsu`, `multi-otsu`, `li`, `yen`, `kapur`, `triangle`
- Region / labeling: `connected-threshold`, `connected-components`
- Morphology: `fill-holes`, `morphological-gradient`, `skeletonization`
- Region growing: `confidence-connected`, `neighborhood-connected`
- Clustering / topology: `kmeans`, `watershed`, `distance-transform`
- Level sets: `chan-vese`, `geodesic-active-contour`, `shape-detection`, `threshold-level-set`, `laplacian-level-set`

Selected method-specific options:

- `connected-components`: `--connectivity`
- `chan-vese`: `--mu`, `--nu`, `--lambda1`, `--lambda2`, `--epsilon`
- `geodesic-active-contour`: `--initial-phi`, `--propagation-weight`, `--curvature-weight`, `--advection-weight`, `--edge-k`, `--sigma`, `--dt`, `--level-set-max-iterations`
- `shape-detection`: `--initial-phi`, `--propagation-weight`, `--curvature-weight`, `--advection-weight`, `--edge-k`, `--sigma`, `--dt`, `--level-set-max-iterations`, `--tolerance`
- `threshold-level-set`: `--initial-phi`, `--lower-threshold`, `--upper-threshold`, `--propagation-weight`, `--curvature-weight`, `--dt`, `--level-set-max-iterations`, `--tolerance`
- `confidence-connected`: `--seed`, `--multiplier`, `--max-iterations`
- `neighborhood-connected`: `--seed`, `--lower`, `--upper`, `--neighborhood-radius`

## Usage Example

```rust,no_run
use ritk_io::{read_image_native, write_image_native};

fn main() -> anyhow::Result<()> {
    let image = read_image_native("input.nii.gz")?;
    write_image_native("roundtrip.nrrd", &image)?;
    Ok(())
}
```

## Dependencies

First-party Atlas stack providers:

| Crate | Role |
|---|---|
| `coeus-core` / `-tensor` / `-ops` / `-leto` / `-autograd` / `-nn` / `-optim` | Tensor, backend, and autodiff contracts |
| `leto` / `leto-ops` | Array storage, linear algebra, and numerical operations |
| `eunomia` | Scalar and numeric trait vocabulary |
| `aequitas` | Physical dimensions, units, geometry, and PET activity |
| `apollo-fft` / `apollo-sht` | FFT and spherical-harmonic transforms |
| `moirai` | CPU parallelism and task execution |
| `mnemosyne` | Workspace allocator |
| `consus-hdf5` / `-core` / `-compression` / `-io` / `-onnx` | Pure-Rust HDF5 (MINC), compression, and ONNX parsing |
| `gaia` | Polyline and mesh geometry for tractography |
| `iris` | Normalized color laws and lookup-table construction |

Third-party:

| Crate | Role |
|---|---|
| `tiff` / `image` | Pixel codecs behind `ritk-tiff` and `ritk-png` |
| `consus-raster` / `jxl-oxide` | Shared JPEG raster provider and JPEG XL pixel decode; JPEG migration follows [ADR 0048](docs/adr/0048-jpeg-provider.md) |
| `wgpu` | Viewer rendering and graphics interop |
| `onnx-ir` | ONNX graph import for DL registration |
| `pyo3` / `numpy` | Python bindings |
| `clap` | CLI argument parsing |
| `serde` / `serde_json` | Serialization (transform I/O) |
| `anyhow` / `thiserror` | Error handling |
| `tracing` | Structured logging |

Header, geometry, and metadata parsing is first-party throughout: `ritk-nifti`,
`ritk-nrrd`, `ritk-metaimage`, `ritk-mgh`, `ritk-analyze`, `ritk-minc`,
`ritk-vtk`, `ritk-mif`, and `ritk-codecs` own their byte-level readers and
writers. No supported path requires a C or C++ library.

## Building

```bash
# Build all crates (release)
cargo build --release

# Run all tests through the committed nextest profile
cargo nextest run --workspace

# Build Python extension / install into current environment
cd crates/ritk-python && maturin develop --release

# Install CLI
cargo install --path crates/ritk-cli
```

Hosted workflows normally check out RITK at `ritk/` and resolve providers from
their `git + version` sources. Required Rustdoc instead uses a pinned Atlas
parent with RITK at `atlas/repos/ritk`, so the bounded documentation phase and
push gate share the exported candidate and package selection under
[Atlas ADR 0064](https://github.com/ryancinsight/atlas/blob/e3057c43f610f2bbb5dfda31f953dbe72a8984ae/docs/adr/0064-shared-build-source-identity.md#build-entry-points-and-cargo-applicability).
RITK declares no sibling path dependencies or `[patch]` sections; provider URLs
and revisions have one home in `Cargo.toml` and `Cargo.lock`.

### Rust package distribution

RITK has 32 libraries on crates.io. The [release workflow](.github/workflows/rust-release.yml)
selects reviewed package versions after a merge to main. It verifies the packaged
sources, checks their public APIs against the last published archives, and uses
trusted publishing in dependency order. Each published version gets a Git tag.
Photogrammetry, SfM, camera models, dense stereo, and MVS live in
[`ryancinsight/theia`](https://github.com/ryancinsight/theia) (the redundant
unpublished `ritk-photogrammetry` crate and `ritk-spatial::{sfm, tracks, rays}`
modules were removed).

When using `ritk-io` 0.21.0 with other RITK libraries, follow the
[version table](CHANGELOG.md#ritk-libraries-for-ritk-io-0210) to share one
image and geometry type throughout the application.

Ten workspace members carry `publish = false` and are not crates.io packages:
`ritk-cli`, `ritk-snap`, `ritk-python`, `ritk-diffusion`, `ritk-tractography`,
`ritk-connectome`, `ritk-tck`, `ritk-trk`, `ritk-trx`, and `ritk-gifti`. Python wheels use
the separate `v<version>` maturin release workflow.

Two provider packages carry a registry name that differs from their import
path, because crates.io reserves `iris` and the name `gaia` belongs to an
unrelated crate. They are published as `iris-viz` and `gaia-mesh`, and the
workspace maps them back with Cargo's `package` key, so every `use iris::…`
and `use gaia::…` in RITK is unchanged. A consumer depending on those
providers directly needs the same mapping.

## Development

### Release history

Release history and per-package changes live in [CHANGELOG.md](CHANGELOG.md).

## Testing

```bash
# Native test suite through the committed time budgets
cargo nextest run --workspace --lib --tests

# Documentation tests
cargo test --workspace --doc

# Focused package test suites
cargo nextest run -p ritk-core
cargo nextest run -p ritk-io
cargo nextest run -p ritk-registration
cargo nextest run -p ritk-model
```

The Python script suite supports the Python 3.9–3.13 binding matrix. Use the
lock-pinned Métis checkout as a sibling, create its `output` directory, and
install the script requirements before running the suite:

```bash
python -m pip install -r scripts/requirements-test.txt
PYTHONPATH=../metis/scripts python -m unittest discover -s scripts/tests
```

The lock parser uses `tomllib` on Python 3.11+ and the declared Tomli
dependency on older supported interpreters. Gallery JSON writers retain UTF-8
and LF output on every supported version.

## Future Work

- [x] Sinc interpolation (Lanczos-windowed, in `ritk-interpolation`)
- [x] MINC format reader/writer (via [consus](https://github.com/ryancinsight/consus) pure-Rust HDF5)
- [x] Analyze format reader/writer
- [x] Diffeomorphic Demons exact inverse (`ritk-registration` `demons::inverse` and `demons::exact_inverse_diffeomorphic`)
- [x] Curvature anisotropic diffusion (Alvarez et al. 1992)
- [x] Sato line / Hessian blob detection (Sato 1998)
- [x] Confidence / neighborhood connected region growing
- [x] Skeletonization (hole filling remains)
- [ ] Longitudinal analysis pipeline
- [ ] WGSL/compute-shader kernels for critical filters

- [x] ONNX model import for DL registration (RITK 0.20.1+, `onnx-ir` parsing, initializers, graph validation)
- [ ] Expand Python bindings to cover model inference
- [x] Publish to crates.io and PyPI (32 library packages on crates.io; `ritk-python` wheels on PyPI via Trusted Publishing)

## License

RITK is dual-licensed under either of the following, at your option:

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT License](LICENSE-MIT)

## Contributing

Contributions are welcome. Requirements:

- Follow the existing deep-hierarchy architecture (DIP, SSOT, SoC, SRP)
- Include tests with analytically derived expected values
- Update documentation alongside implementation changes
- No namespace bleeding or unnecessary wrapper types

## Acknowledgments

- The shared JPEG encoder includes an IJG-derived transform: this software is
  based in part on the work of the Independent JPEG Group.
- Inspired by [ITK](https://itk.org/) (Insight Segmentation and Registration Toolkit)
- Uses Coeus and Leto for tensor, linear-algebra, and numerical execution

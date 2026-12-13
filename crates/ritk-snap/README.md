# AsterSlice

AsterSlice is the RITK medical-image viewer. The `ritk-snap` package provides
the `asterslice` executable. On Windows and macOS the Métis host is the default desktop shell. The
dependency graph has no eframe, egui, or rfd dependency; the legacy eframe
shell and its `eframe-shell` feature were removed. The shell migration is described in
[ADR 0026](../../docs/adr/0026-viewer-presentation-migration.md);
[ADR 0061](../../docs/adr/0061-asterslice-executable.md) records the executable name.

RITK owns DICOM opening, decoding, geometry, and medical display semantics.
The `presentation` module exposes a validated format-neutral RGBA frame for a
Métis host and translates native input into format-neutral events; the host
does not parse DICOM or retain viewer state.
The Métis-facing path renders through RITK's neutral RGBA carrier and applies
orientation before the host boundary.
Each `PresentationFrame` also carries a validated `PresentationSpacing` value,
so native placement and browser aspect semantics consume one axis-ordered
geometry value while Metis remains format-neutral.
`PresentationSnapshot` is the matching host-neutral value projection: native
and browser adapters consume the same loaded-state, slice, window/level, cine,
viewport, interaction-tool and completed-annotation state without receiving
DICOM identifiers or pixel storage. Annotation state is bounded to a count and
the latest kind/value summary; RITK retains the measurement math and units.

A calibrated display width between zero and one uses exact linear mapping
when the default is LINEAR. A file declaring LINEAR must still have width
at least one. At exactly one, LINEAR is a threshold. A window drag moves
by 1% of the initial width per pixel, up to four units per pixel. A long
left drag tapers below half the starting width so the range stays positive.

For downstream VTK work, `LoadedVolume` implements
`TryFrom<&LoadedVolume> for ritk_vtk::VtkImageVolume`. The conversion reorders
the RITK `[depth, row, column]` geometry into VTK `[x, y, z]` order without
copying the scalar allocation. DICOM parsing and clinical semantics remain in
RITK; `to_vtk_image_data` is an explicit copy boundary only for legacy VTK
serializers and filters.

From a standalone RITK checkout, open a study directory with:

```console
cargo run --locked -p ritk-snap -- path/to/study
```

The [synthetic DICOM workflow](../../docs/manual/development.md) explains
the deterministic study used to check real file decoding, coordinates, and
rendered slice pixels. The [native slice and annotation guide](../../docs/manual/dicom-workflow.md#try-the-windows-slice-and-annotation-tools)
covers the current scrollbar, measurement, polygon editing, deletion, and
Escape-cancellation behavior; gallery images remain dated records tied to
their provenance files.

Select a DICOM instance to choose its acquisition in a mixed-series folder.
Scripted launches from a mixed directory require `--series-instance-uid`;
the native window retains the discovered series list so the reader can switch
series or open several in comparison panels. DICOMDIR file sets use their
referenced members. Session restore retains the selected UID and files and
validates them before replacing the current study.
Public caller changes are in the
[selection migration guide](../../docs/migration_selected_dicom.md).

For scripted or Métis-native launches, select the acquisition explicitly with
its SeriesInstanceUID. RITK discovers the path, verifies the requested UID and
re-scans the exact member list before decoding; an unknown UID fails without a
fallback:

```console
cargo run --locked -p ritk-snap -- path/to/study \
  --series-instance-uid 2.25.20260905001 --metis-native
```

To capture the rendered Métis window and exit, select the native host
explicitly:

```console
cargo run --locked -p ritk-snap -- \
  path/to/study --metis-native --capture window.png
```

The Métis capture is the complete `1280x800` RITK content framebuffer, so
PNG dimensions are fixed and belong in the capture provenance.

For a mixed folder, keep `--series-instance-uid` on the same command so the
capture waits for that selected RITK acquisition to load. A supplied study must
load successfully; capture failure returns an error. To run the same loaded
study through the Windows Métis host, use:

```console
cargo run --locked -p ritk-snap -- path/to/study --metis-native
```

To compare two acquisitions from one discovered folder, select the primary and
comparison SeriesInstanceUIDs. The native Métis window opens both in separate
side-by-side panels; selecting a series in the left study-and-series preview
bar replaces only the active panel:

```console
cargo run --locked -p ritk-snap -- path/to/study \
  --metis-native \
  --series-instance-uid 2.25.20260905001 \
  --compare-series-instance-uid 2.25.20260905002
```

Each panel keeps independent slice, window/level, zoom, pan and cine state.
Choose a one-to-twenty panel layout in the Window menu, then drag a series card
into a panel or click a card to load it into the active panel. Ctrl-click opens
the series in the next available panel. Press F4 to filter and select several
series for simultaneous opening; Ctrl+M maximizes or restores a panel, Ctrl+F4
closes the active panel, and Shift+F4 closes all panels. The single-series
workspace remains the three-plane MPR view. Comparison panels display the image
number and count, window width and centre, and source pixel dimensions in
the RadiAnt-clone image corners.

On Windows, choose **File → Import NIfTI labels** or **Import DICOM SEG**
on a loaded panel. SEG import requires a shared Frame of Reference UID
across the source images and the segmentation. Check
that the mask belongs to this study. The viewer checks the voxel grid and
refuses to replace edits or redo history.

Open **Labels** on a loaded panel. Click a colour swatch or name to select
the paint target. The highlighted row is active. **Hide** and **Show** change
visibility without changing the selection. Use **Next labels** and
**Previous labels** for longer lists. Background has no row.

Choose **Labels → Add label** or **File → Add label** to select a new foreground ID without painting.
A fresh study starts with label 1, so the first addition creates label 2.
Imported tables use the smallest unused positive ID, even when their labels
have gaps. Creation and painting undo separately. Use **File → Next label** to cycle
through foreground IDs and **Toggle label visibility** to hide or show the
active ID. Show it before painting. **Tools → Label Paint** and **Label Erase**
edit the map in memory. Undo a completed edit with Ctrl+Z and redo with
Ctrl+Y or Ctrl+Shift+Z. Switching studies discards the panel's label map.

Under **File**, choose **Single voxel** or a radius of **1** or **2** voxels
or millimetres. Paint and erase include voxel centres on the boundary and
can reach adjacent slices. Millimetres require qualified spacing and
orthogonal axes. A rejected choice preserves the previous brush. Each new
study starts with a radius of one voxel.

Drag the cyan handle to the right of the grayscale strip to browse slices.
Click the track to jump within the stack. Single-slice images and projection
panes have no slice scrollbar.

Use the Tools menu to draw a length, angle, rectangular or elliptical region,
or intensity probe. Completed measurements appear on the slice where they
were placed, including in comparison views. The clinical overlay toggle
controls the image readouts separately from measurement marks.

Choose **Open Polygon** from **Tools** or press **O**. Click to add vertices
and double-click or press **Enter** to measure the path in millimetres.
Switch tools to discard an unfinished path. **Escape** cancels a
pending vertex edit. Choose **Closed Polygon** with **G**
and click the starting vertex, double-click, or press **Enter** to close it
and measure area and perimeter.
With **Pan** selected, click a polygon edge to show its handles. Press
**Delete** to remove the selected polygon from that image; drag a handle to
move a vertex or press a selected segment away from its handles to insert a
node and drag it immediately.

The [Windows shortcuts](../../docs/manual/dicom-workflow.md#windows-tool-shortcuts)
list the current measurement and drawing keys.

On Windows and macOS the same command works without `--metis-native`; the flag remains an
explicit spelling for scripts and existing workflows.

On Windows the Métis session owns the HWND, bounded event wait, framebuffer presentation,
resize/minimize and terminal cleanup. RITK owns DICOM opening, decoded volume
state, slice rendering, window/level and viewer actions. A deterministic hidden
host capture closes after its first idle event batch:

```console
cargo run --locked -p ritk-snap -- path/to/study --metis-native --capture window.png
```

The PNG is the complete 1280 × 800 RITK content framebuffer: axial, coronal,
and sagittal panels from left to right. RITK performs DICOM opening, slice
rendering, physical-aspect placement, and input routing; Métis owns the native
surface and receives only the bounded framebuffer. The visible session remains
open until the user closes it.

To show the same loaded scalar study with a RITK scalar projection, select one
of the native four-panel presentations:

```console
cargo run --locked -p ritk-snap -- path/to/study \
  --metis-native --metis-native-layout orthogonal-with-mip \
  --capture mip-frame.png --capture-application
```

Use `orthogonal-with-minip` for the minimum statistic or
`orthogonal-with-average` for the arithmetic mean. RITK remains responsible
for DICOM decoding, window/level, colormap and scalar reduction. Métis receives
only the bounded RGBA framebuffer: axial, coronal, and sagittal occupy the
first three panels and the display-only projection is in the lower-right
panel. Color volumes reject every projection mode because the typed RITK
contract is scalar-only.

The reviewed capture is shown in the [DICOM workflow manual](../../docs/manual/development.md#present-validated-ritk-views-through-m%C3%A9tis).

The native host also provides a responsive layout that selects one, two or
four panes from the current surface extent:

```console
cargo run --locked -p ritk-snap -- path/to/study \
  --metis-native --metis-native-layout responsive \
  --capture responsive-frame.png --capture-application
```

The thresholds are 640 × 480 for two panes and 960 × 640 for four panes. The
four-pane arrangement adds the typed axial MIP; every visible plane keeps the
RITK physical-aspect placement and only the orthogonal planes receive input.
Library callers can select the same host policy with
`run_responsive_native_app_with_options`; the existing exhaustive
`NativePresentationMode` API remains unchanged.

For host-neutral scalar slab work, use the validated RITK projection contract:

```rust
use ritk_snap::render::{ProjectionStatistic, SlabProjection};

let request = SlabProjection::try_new(&volume, 0, centre, half_width)?;
let plane = request.compute(&volume, ProjectionStatistic::Maximum)?;
```

The request validates the axis-aligned inclusive range and rejects malformed
or RGB volumes. `ProjectionPlane::dimensions` and `pixels` follow the existing
slice order, so each host can apply its own presentation carrier without
duplicating voxel indexing. Oblique resampling and GPU slab dispatch are not
implied by this contract.

API reference: `cargo doc --locked -p ritk-snap --no-deps`.

### Opening downloaded CT studies

Open the folder containing the image files, or select a series in the study
browser. The browser lists CT images at a single repeated position separately.
It also separates CT secondary captures with missing positions, such as dose
sheets and screenshots. A single-volume import still requires a spatial stack.
An explicit DICOMDIR remains authoritative. Embedded directory records named
`DIRFILE` are recognized by their storage class and skipped during image scans.

A single monochrome CT with a malformed Series Instance UID or a supported
ACR-NEMA 2.0 CT file (`.acr`) opens with a warning. Each image gets its own
browser entry. AsterSlice leaves the source untouched and never combines
images using a malformed UID. This display fallback does not repair files
for export.

For monochrome JPEG 2000, a sign conflict means that the encoded samples
disagree with DICOM Pixel Representation. AsterSlice uses each frame’s
codestream signedness and keeps the original metadata. Check quantitative
measurements against a trusted reference before using the displayed values.
The regression test uses pydicom 3.0.2’s `J2K_pixelrep_mismatch.dcm`.
Set `RITK_PYDICOM_TEST_FILES` to its containing directory and run
`cargo test -p ritk-snap --lib jpeg2000_pydicom_pixelrep_mismatch -- --ignored`.

Classic and Enhanced CT use Image Orientation (Patient), Image Position
(Patient) and Pixel Spacing to place each plane. The viewer reports the
nominal gantry tilt and avoids rotating an already corrected series. When
parallel planes with common pixel spacing shift in-plane, the reader expands
the field of view, applies bilinear interpolation and marks the uncovered
margins as padding. It then handles uneven depth intervals. The viewer labels
reconstructed slices and withholds exact stored samples for those pixels.
Missing geometry can limit measurement and linking. Check the load message
before interpreting physical distances.

To reproduce the public [CT regression test](src/dicom/loader/tests/ct_compatibility.rs)
from the RITK root, run the following commands with Git and Cargo available.

```sh
git clone https://github.com/neurolabusc/dcm_qa_ct.git ../dcm_qa_ct
git -C ../dcm_qa_ct checkout 8209e86f0374cd651cedba1bfc179ccf3451eba9
DCM_QA_CT=../dcm_qa_ct
export DCM_QA_CT="$(cd "$DCM_QA_CT" && pwd)"
cargo test --locked -p ritk-snap --lib downloadable_ct_geometry -- --ignored
```

For manual checks use `In/GE` and `In/Philips/S21610/S2010` in this
dataset. Its top-level DICOMDIR refers to a different directory layout.

To test standalone viewing, set `GDCM_DATA` to the absolute directory
containing `CT-MONO2-8-abdo.dcm` and `CT-MONO2-12-lomb-an2.acr` from
GDCMData revision `9b38ac7`. Run
`cargo test --locked -p ritk-snap --lib gdcm_standalone_ct -- --ignored`.

### De-identified export

In the native viewer, select a series in the Series Browser or click a populated
pane. From the **Anonymize** menu, choose **Active study** to export all cataloged
series in that study, or **Active series** to export only the chosen image set.
Choose **Basic** or **Strict** for either scope. Pick an empty destination folder
outside the source folder. The viewer writes a separate copy and keeps the
source files untouched. Both profiles use `ritk-io`
anonymization profile (`BasicReplaceUids` and `Enhanced`; the elements each acts
on are listed in `ritk-io`'s `anonymize/profile.rs`): the patient name and ID
are replaced, and the study, series and SOP instance UIDs are replaced with
values derived from a salt drawn fresh for each export. Basic keeps the study,
series, acquisition and content dates and times and the study and series
descriptions; strict empties those dates and times and removes those
descriptions.

The copy is flat: instances are written as `000001.dcm`, `000002.dcm`, ... in
the order their source paths sort, so no source folder or file name reaches it.
The file meta group loses its application entity titles and private
information. Pixel data is copied unchanged, so a patient name burned into the
pixels stays in the copy. The selection comes from the Series Browser catalog,
which uses the referenced instances when it opens a DICOMDIR. After writing, RITK re-reads
every exported file and scans it for each source patient name and ID that
differs from its replacement; if that check or any earlier step fails, RITK removes the files it wrote and the status line shows the error.
Folders it created may remain, and a file it could not remove stays and is
counted in that error. After a successful export, choose **Anonymize → Open
exported copy** to inspect the result on either host. The [reader manual](../../docs/manual/dicom-workflow.md#export-and-verify-a-strict-dicom-copy)
shows the same Strict MRI copy reopened in the web viewer.

### Repaired copy

On Windows, File > Repair Study Copy writes a copy of the open study to a
folder you pick. If no study is open, choose the source folder first. It
corrects these encoding defects in each recognized instance: ACR-NEMA dates
(`YYYY.MM.DD`) and times (`HH:MM`, `HH:MM:SS`, `HH:MM:SS.frac`) rewritten to the
DICOM forms, UIDs with
surrounding spaces or leading zeros in a component rewritten, and the file meta
Media Storage SOP Class UID and SOP Instance UID set to the data set's SOP Class
UID and SOP Instance UID where those are conformant UIDs. A value with no known
rewrite is copied as stored. The folder must be empty and outside
the study, and the displayed study is not modified. The repair command also
recovers bare native datasets without Part 10 file metadata when the encoding
(Implicit VR Little Endian, Explicit VR Little Endian, or retired Explicit VR
Big Endian) is uniquely supported and the SOP identities exist or can be
repaired losslessly. It preserves the original encoding, does not guess a
compressed codec or missing UID, and constructs Part 10 metadata in the copy.
Unrecognized sidecars and DICOMDIR indexes are counted and left out; an
unrecoverable intended instance or malformed framed file stops the export and
rolls back its written files. The status line reports reconstructed headers,
rewrites and unresolved values. Open the repaired folder to view its images.
Repair keeps existing Original Attributes Sequence history. It copies instances
with signature or MAC information byte for byte, including any missing framing,
and counts them separately. It does not validate signatures or IOD conformance.

Ordinary image import supports recoverable native datasets with valid SOP
identities without writing a copy. The viewer identifies reconstructed file
metadata and restored preambles. Encoded dataset bytes remain unchanged.
Use explicit repair for repairable invalid identities. File anonymization
still requires Part 10 input.

On any native platform, the same recovery provider is available through
`cargo run --locked --release -p ritk-io --example repair_dicom_study --
INPUT OUTPUT --recover-native`. Add `--locations` only when detailed relative
file and tag locations are needed; filenames may identify patients. The
default programmatic and headless repair policy remains Part 10 only.

## Browser host

The standalone AsterSlice application runs the Windows workstation renderer and
input controls in WebAssembly. **Open Study…** opens a local DICOM folder and its subfolders. Shift-click **Open Study…** to pick individual files.
The native series rail shows real previews. Use **Open multiple series** to
compare acquisitions, **Split screen** to select a layout, and **Display** to
change presentation. Wheel navigation, measurements, keyboard shortcuts and
cine use the same event handling as Windows. **Anonymize** downloads a verified Basic or Strict ZIP in the browser.
Use **Open exported copy** to inspect it immediately or extract it and open its
folder later. Use **View → Axial / Coronal / Sagittal** to change the selected
image pane. Study repair uses the Windows filesystem picker.

The directory index and historical `gallery.html` address open one workstation.
Canvas2D is the default. Use `?renderer=webgpu` for WebGPU,
`?layout=responsive` for adaptive panes, or `?projection=mip|minip|average|vr`
with one projection name.

The workstation and embedded raster viewers request a readable Canvas2D
backing store. Let RITK acquire each canvas first. If an embedding host creates
the context itself, pass `{willReadFrequently: true}` on its first
`getContext("2d", options)` call. The browser retains that context and its
original options for subsequent pixel reads.

After generating the WASM module as described below, package and serve the
application from the RITK checkout using the Métis revision in `Cargo.lock`:

```sh
python3 scripts/package_browser.py --metis-root ../metis target/wasm-bindgen/ritk-snap target/asterslice-web
python3 -m http.server --bind 127.0.0.1 --directory target/asterslice-web 8000
```

Open [the local viewer](http://127.0.0.1:8000/). The browser CI build also
produces the same standalone directory in the `asterslice-web` artifact.

With Chrome installed, run `uv run scripts/browser_window.py target/asterslice-web`
from the repository root. The script serves the packaged app on a temporary
loopback port and loads four synthetic MR series. It verifies the opening
window, five bands of Canvas2D pixels per series, and the result of a
25-pixel drag for automatic, LINEAR_EXACT and SIGMOID windows. A fourth
series has identical pixels and three distinct windows in reverse file
order. Scrolling follows the displayed plane until a drag pins the window.
Pressing `0` restores that plane’s window and resumes following.

### Embedding individual image views

```javascript
import init, { start_web } from "./ritk_snap.js";

await init();
await start_web("ritk-canvas");
```

`start_web` retains the asynchronous JavaScript contract while delegating to
the same single-canvas workflow as `start_web_canvas`. Browser DICOM opening
therefore uses the same RITK path as desktop pathless input. The host never
receives a filesystem path and never decides whether a payload is DICOM.
After each browser presentation, RITK publishes bounded `data-ritk-*`
attributes on the named canvas for consumer workflow assertions. They expose
load/frame state, axis, slice bounds and pixel dimensions without patient
identifiers, DICOM metadata or pixels.

The direct canvas migration slice uses the same host and byte handoff without
starting a desktop shell. It renders one selected RITK slice through the borrowed Métis
canvas seam:

```javascript
import init, { start_web_canvas, stop_web_canvas } from "./ritk_snap.js";

await init();
start_web_canvas("ritk-snap-canvas");
// Call stop_web_canvas() when the page or route is torn down.
```

`start_web_canvas` is a presentation increment, not a second DICOM
implementation: RITK owns classification, parsing, metadata, geometry,
window/level and viewer state. The default path uses the reviewed raster
surface; `start_web_canvas_gpu` is an explicit asynchronous WebGPU variant and
returns setup errors without falling back. A real browser GPU visual run and
resource profile remain open evidence work.

The direct three-view browser entrypoint uses three canvases ordered axial,
coronal, sagittal:

```javascript
import init, {
  start_web_orthogonal_canvases,
  stop_web_canvas,
} from "./ritk_snap.js";

await init();
start_web_orthogonal_canvases(
  "ritk-snap-axial",
  "ritk-snap-coronal",
  "ritk-snap-sagittal",
);
// Call stop_web_canvas() when the page or route is torn down.
```

An embedded viewer can opt into the asynchronous WebGPU surface with
`start_web_orthogonal_canvases_gpu` (or the single-canvas
`start_web_canvas_gpu`). These entrypoints wait for adapter/device setup and
surface a typed JavaScript error when WebGPU is unavailable; they never switch
to raster implicitly. The standalone workstation presents its completed framebuffer through the selected browser surface.

The three canvases receive RITK-owned axial, coronal and sagittal
`PresentationFrame` values from one bounded drop batch. Métis remains the
format-neutral browser host and receives no DICOM state. The reviewed
three-canvas runtime capture is in the [DICOM workflow manual](../../docs/manual/development.md#inspect-the-browser-orthogonal-visual-capture).

Consumers that want the native scalar projection panel can opt into the
four-canvas entrypoint. The first three canvases retain their interactive
listeners; the fourth is display-only. The statistic index is `0` for MIP, `1`
for MinIP and `2` for arithmetic average:

```javascript
import init, {
  start_web_orthogonal_canvases_with_projection,
  stop_web_canvas,
} from "./ritk_snap.js";

await init();
start_web_orthogonal_canvases_with_projection(
  "ritk-snap-axial",
  "ritk-snap-coronal",
  "ritk-snap-sagittal",
  "ritk-snap-projection",
  0,
);
// Call stop_web_canvas() when the page or route is torn down.
```

The projection canvas publishes `data-ritk-role="projection"`,
`data-ritk-projection-statistic`, load/frame state, dimensions and physical
display aspect. RITK computes the typed scalar slab and applies the same
window/level and colormap policy as the orthogonal planes; Métis receives only
the resulting borrowed RGBA frame. The asynchronous
`start_web_orthogonal_canvases_gpu_with_projection` entrypoint selects WebGPU
explicitly and reports setup errors without raster fallback.
For a consumer-owned adaptive page, mount the responsive raster workflow on a
trusted container. The container's rendered CSS extent drives the same native
thresholds. Hidden axes are reconstructed without Métis input listeners, and
the projection canvas remains display-only:

```javascript
import init, { start_web_responsive_canvases, stop_web_canvas } from "./ritk_snap.js";

await init();
start_web_responsive_canvases(
  "ritk-responsive-container",
  "ritk-snap-axial",
  "ritk-snap-coronal",
  "ritk-snap-sagittal",
  "ritk-snap-projection",
  0,
);
// Call stop_web_canvas() when the page or route is torn down.
```

The entrypoint publishes `data-ritk-pane-layout`, `data-ritk-pane-role` and
`data-ritk-pane-visible` for CSS and accessibility assertions. Existing fixed
three-canvas and four-canvas entrypoints, including their explicit WebGPU
variants, remain unchanged.

Trusted pointer and wheel positions use the measured local canvas content box,
excluding borders and padding and accounting for invertible 2D ancestor CSS
transforms. Fractional positions and event-time dimensions preserve voxel
selection through resizing. See [the embedding contract](../../docs/adr/0032-browser-semantic-snapshot.md)
for supported geometry and browser regression coverage.

Browser controls can call `select_web_slice(axis, index)` with zero-based axis
(`0` axial, `1` coronal, `2` sagittal) and slice index after loading a study.
RITK rejects invalid coordinates without changing the selection. A changed
selection renders on the next animation frame; controls observe the canvas
`data-ritk-slice-index` and `data-ritk-slice-count` attributes to synchronize their
position with selection, wheel navigation and cine playback.

To produce the browser module, build the library target and run
`wasm-bindgen` at the version resolved in the [workspace lockfile](../../Cargo.lock) over
`target/wasm32-unknown-unknown/release/ritk_snap.wasm`:

```powershell
cargo build --locked -p ritk-snap --lib --target wasm32-unknown-unknown --release
wasm-bindgen target/wasm32-unknown-unknown/release/ritk_snap.wasm `
  --target web --no-typescript --out-dir target/wasm-bindgen/ritk-snap
```

The generated web module exports the RITK-owned launch functions; DICOM bytes
and viewer state remain inside RITK.

### Local study registration and review

Use `asterslice study --study-plan plan.json` for rigid registration, strict study
export and reviewed contours. Use `asterslice image.nii.gz --review review.json` to
open a location with optional labels. See the [plan format and verification rules](src/presentation/native_session/plan/design.md).
The macOS desktop uses a native AppKit window. A macOS capture writes the
shared RITK framebuffer offscreen. Inspect the interactive surface separately.

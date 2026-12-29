# AsterSlice

AsterSlice is the RITK medical-image viewer. The `ritk-snap` package provides
the `asterslice` executable. In the desktop viewer, open a completed stack
and scroll while the next series imports. Press **F4** to compare stacks.
Use **F5** to toggle position sync or **Shift+F5** to link two chosen slices.
The [viewer guide](../../docs/manual/viewer.md) covers fusion, PET region
edits, and the difference between scrolling together and registration.

On Windows, macOS and Linux the desktop shell
uses Métis. Linux requires a working X11 or Wayland session and Zenity for
interactive dialogs. File paths also work directly on the command line.
The shell migration is described in
[ADR 0026](../../docs/adr/0026-viewer-presentation-migration.md);
[ADR 0061](../../docs/adr/0061-asterslice-executable.md) records the executable name.

[AsterSlice 0.19.1 desktop preview](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.19.1) for
[Apple silicon Macs](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.19.1/AsterSlice-0.19.1-macOS-arm64.zip)
and [Windows x64](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.19.1/AsterSlice-0.19.1-Windows-x64.exe).
The Mac app has an ad hoc signature without notarization. The Windows
executable is unsigned. Use the [checksums](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.19.1/SHA256SUMS) to verify your download.

The [illustrated manual](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.19.1/AsterSlice-0.19.1-Anonymization-Manual.pdf) covers the assigned study code,
optional local OCR, per-frame edits and import checks. **Mask burned-in text**
starts off. Inspect each exported image and header. Masks can miss identifiers
and obscure anatomy. See the [validation results](../../docs/manual/dicom-workflow.md#datasets-and-validation)
and [model attribution](models/README.md).

The [coded CT and MRI workflow](../../docs/manual/dicom-workflow.md)
[automatically converts](../../docs/manual/dicom-workflow.md#automatic-conversion-to-uncompressed-dicom)
nine additional lossless encodings, including JPEG 2000 Lossless Only,
to uncompressed DICOM. The same command converts supported lossy and
mixed-mode images for local review only. Leave masking off to preserve every
decoded sample. Decompression cannot recover information lost earlier.

The [native import workflow](../../docs/manual/viewer.md#launch-and-open-a-study)
shows the slice, series and patient counts as DICOM headers arrive.
Select a complete series while other folders scan. The
[import design](src/dicom/study_open.md) describes membership, cancellation
and presentation on idle ticks.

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
rendered slice pixels. The [native slice and annotation guide](../../docs/manual/viewer.md#try-the-windows-slice-and-annotation-tools)
covers the current scrollbar, measurement, polygon editing, deletion, and
Escape-cancellation behavior; gallery images remain dated records tied to
their provenance files.

Select a DICOM instance to choose its acquisition in a mixed-series folder.
Scripted launches from a mixed directory require `--series-instance-uid`;
the native window retains the discovered series list so the reader can switch
series or open several in comparison panels. DICOMDIR file sets use their
referenced members. In the 0.7.0 desktop build, a complete indexed acquisition
can open before the remaining series finish. **F4** retains selected images.
See [linked scrolling and registration](../../docs/manual/viewer.md#compare-series).
Session restore retains the selected UID and files and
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

Use `--capture window.png` to save the selected frame and exit.
For a mixed folder, keep `--series-instance-uid` on the same command so the
capture waits for that selected RITK acquisition to load. A supplied study must
load successfully; capture failure returns an error. To run the same loaded
study through the interactive Métis host, run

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

Drag the scrollbar on the right edge of an image pane to browse its slices.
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

The [Windows shortcuts](../../docs/manual/viewer.md#windows-tool-shortcuts)
list the current measurement and drawing keys.

Press F4 to choose two series and use [View → Fusion](../../docs/manual/viewer.md#fuse-two-series-and-read-pet-uptake)
to overlay either series on the other. Alternatively, add `--fusion`
to the two-series command. Both paths keep both originals and open an
additional overlay at 50% opacity aligned by patient coordinates. This requires
a shared frame of reference, a matching plane and overlapping samples.
No registration is estimated. Draw a rectangle or ellipse on the
primary grid. Separate SUVbw labels identify each measured PET source. Explicit synchronization settings still apply to navigation.
Import PET and tracts on a source pane. Clearing these layers leaves the
fusion intact. Unmatched planes in the derived pane remain blank.
See [geometry and display units](src/presentation/native_session/fusion/design.md).

Desktop launch selects Métis by default. The `--metis-native` flag remains
available for scripts. Métis owns the window, bounded event wait and
resize/minimize and terminal cleanup. RITK owns DICOM opening, decoded volume
state, slice rendering, window/level and viewer actions. A capture uses a hidden window on Windows and an offscreen surface on
other hosts. It closes after its first idle batch.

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

### De-identified export

In the native viewer, select a series in the Series Browser or click a populated
pane. Use **Anonymize → Anonymize study...** for an authorized coded CT
or MRI copy. Verify the detected modality, series count and assigned code.
The command retains known study fields and, by default, original pixels. Read the report
for dates or times filled with 1900-01-01 or 00:00:00. These local defaults
cannot establish original timing or qualify a trial export. Confirm permission
to retain dates and review all images. MRI planning copies require independent
receiver qualification. The SUNRISE-II trial instructions specify CT.

For general copies, open **Anonymize → Advanced...**. Choose **Active study** to export all cataloged
series in that study, or **Active series** to export only the chosen image set.
Choose **Basic** or **Strict** for either scope. Pick an empty destination folder
outside the source folder. The viewer writes a separate copy and keeps the
source files untouched. Both profiles use `ritk-io`
anonymization profile (`BasicReplaceUids` and `Enhanced`; the elements each acts
on are listed in `ritk-io`'s `anonymize/profile.rs`): the patient name and ID
are replaced, and the study, series and SOP instance UIDs are replaced with
values derived from a salt drawn fresh for each export. Basic keeps the study,
series, acquisition and content dates and times. Strict empties those fields.
Both remove study and series descriptions.

The copy is flat: instances are written as `000001.dcm`, `000002.dcm`, ... in
the order their source paths sort, so no source folder or file name reaches it.
The file meta group loses its application entity titles and private
information. By default a name burned into pixels stays in the copy.
The study dialog and Advanced menu share a [Mask burned-in text switch](../../docs/manual/dicom-workflow.md#mask-burned-in-text).
It uses [embedded OCR models](models/README.md) to locate likely identifiers
in the copy. **Review each frame** lets you correct masks before saving. Check every
image for missed identifiers and altered anatomy. The selection comes from the Series Browser catalog,
which uses the referenced instances when it opens a DICOMDIR. After writing, RITK re-reads
every exported file and scans it for each source patient name and ID that
differs from its replacement; if that check or any earlier step fails, RITK removes the files it wrote and the status line shows the error.
Folders it created may remain, and a file it could not remove stays and is
counted in that error. After a successful export, choose **Anonymize → Open
exported copy** to inspect the result on either host. The [reader manual](../../docs/manual/dicom-workflow.md#export-and-verify-a-strict-dicom-copy)
shows how to check both public phantom volumes and reopen the copy.

### Export corrected geometry

Choose **File → Export Corrected Series** in the native viewer and select a
destination folder. For an attached PET volume, use **File → Export Corrected PET**.
Each export creates a new `Corrected-*` folder. Patient identifiers are retained.
To run the same export from a terminal, supply an existing destination directory.

```sh
asterslice ./input-series --export-corrected ./exports
```

The files contain the selected scalar reconstruction before windowing, labels or
overlay blending. AsterSlice writes derived single-frame DICOM
instances with patient-space geometry, new series and instance UIDs, source
references where available, and a derivation description. CT and PET keep
separate grids. Export each and reopen the CT with the exported PET overlay.
The original study and frame identifiers must be valid and consistent.

AsterSlice selects one storage class for the entire series. MONOCHROME2 CT
uses CT Image Storage. MR Image Storage requires consistent scanning sequence
and variant codes and unsigned integral intensities that need no rescale.
Static emission PET with one source per plane, consistent series timing,
known frame timing and nonnegative samples can use PET Image Storage.
The PET rescale intercept stays zero. Other supported reconstructions use
Secondary Capture, including interpolated PET and fractional MR. Check
SOP Class UID (0008,0016) to identify the class in another viewer.

Export normalizes small direction-cosine rounding errors. Mixed value units,
unverified plane mappings and genuine shear are rejected. The derivation
description identifies interpolated and copied planes on mapped grids.

The writer uses 16-bit stored samples and quantizes fractional values using
a per-plane rescale. Padding has a separate stored code. This is a
derived copy for viewing, not an archive of scanner acquisition metadata.
Some readers ignore spatial or quantitative extensions to Secondary Capture.
PET outputs preserve Bq/mL or body-weight SUV as applicable. The copy omits
injection history and does not derive SUV from an exported activity series.

AsterSlice can export a fitted MR position when the remaining measured planes
support the fitted grid. The derivation description records the inference.
Preview mosaics, unplaced stacks, and enhanced PET requiring per-frame
calibration cannot be exported this way. Use **Repair Study Copy** for
encoding-only repairs that retain the original instances.

### Repaired copy

File > Repair Study Copy writes a copy of the open study to a folder you pick,
with these encoding defects corrected in every instance: ACR-NEMA dates
(`YYYY.MM.DD`) and times (`HH:MM`, `HH:MM:SS`, `HH:MM:SS.frac`) rewritten to the
DICOM forms, UIDs with
surrounding spaces or leading zeros in a component rewritten, and the file meta
Media Storage SOP Class UID and SOP Instance UID set to the data set's SOP Class
UID and SOP Instance UID where those are conformant UIDs. A value with no known
rewrite is copied as stored. The folder must be empty and outside
the study, and the displayed study is not modified. Files read and found
without the `DICM` prefix (at byte 0 or 128), a data set stored without the
Part 10 header among them, and a DICOMDIR index are left out. A file that
carries the prefix and does not open, such as a truncated instance, or that
cannot be read at all, stops the copy, and the status line names it. The
status line reports how many instances were written and
how many values were rewritten.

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

The direct canvas path uses the same host and byte handoff. It renders one selected RITK slice through the borrowed Métis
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

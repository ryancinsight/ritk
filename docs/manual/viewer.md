# AsterSlice viewer guide

[Download the desktop manual (PDF)](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.7.0/AsterSlice-0.7.0-User-Manual.pdf) · [Apple silicon and Windows x64 downloads](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.7.0)

Page 5 shows how to link two series. Pages 7–8 demonstrate **Anonymize** with the public CT phantom, from the menu to the reopened Basic and Strict copies. [Open the DICOM anonymization manual](dicom-workflow.md#desktop-anonymization-exercise).

Use AsterSlice to browse a study and measure or mark an image on Windows, macOS or in your browser.
The executable is `asterslice`; its Cargo package is `ritk-snap`. This manual
covers the 0.7.0 desktop build. The
[feature comparison](features.md) covers the supplied RadiAnt 2021.2 manual,
the current Windows controls, the tests, and the work needed for parity.
The [developer reference](development.md) contains reproduction procedures
and historical captures.

The worked examples use two CT datasets. The cranial CT in the repository at
`test_data/3_head_ct_mridir/DICOM` has 409 axial slices of the MRI-DIR porcine
head phantom (512 × 512, 0.625 mm slice thickness) and needs no download.
The downloaded five-series skull CT (folder `2_skull_ct`, 303 instances)
shows series selection and study export. Both are phantom data, not patient
data. [MRI-DIR, The Cancer Imaging Archive](https://doi.org/10.7937/K9/TCIA.2018.3f08iejt) · [Ger et al., Medical Physics (2018)](https://doi.org/10.1002/mp.13090) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Launch and open a study

On an Apple silicon Mac, expand `AsterSlice-0.7.0-macOS-arm64.zip`, move
`AsterSlice.app` to Applications and open it. On Windows x64, double-click
`AsterSlice-0.7.0-Windows-x64.exe`. Use the release's `SHA256SUMS` to check
your download. This preview has an ad hoc Mac signature without notarization
and an unsigned Windows executable. Follow your organization's software policy
if your system blocks the app.

The Windows icon is part of the EXE. If the system reports a missing
`VCRUNTIME140.dll`, use the [Microsoft Visual C++ x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170).
On macOS open the complete app bundle so Finder can read the icon.

The viewer opens with empty image panes. When you are ready to add images,
choose **File → Open Study...** or press **Ctrl+O** and select a DICOM folder.
Select the folder containing the slices even when their names have no extension
(for example, `IM000001`). AsterSlice recognizes DICOM Part 10 files from their
headers. Cancel returns to the viewer. Use the same command to open another study.

On the desktop, watch the status bar as a folder opens. It counts slices,
series and patients in the current import. For multiple series it also shows
the count for the series being read. Multiframe files contribute frames.
When the frame count is unknown, the status counts objects. Preview cards
count the stacks available for browsing. A single series ID can produce
several cards, for example when an MR acquisition repeats the same planes.
A **localizer** is a reference image that may have different dimensions from
the main stack. Select its own card to view it. For reconstructed images
marked **MPR view**, each card contains a separate orientation group.
If a selection fails, check the active image label before measuring. A
thumbnail can come from a single file even when the full stack is invalid.

Page 3 of the desktop manual shows the public 409-slice CT ready to browse
while 36 of 94 MR slices have arrived. The status shows 445 slices and two
series. The scan finishes with 503 slices. The preview keeps the selected CT.

Select a series in **Series preview** as soon as its card appears. You can
scroll that series while other images import. AsterSlice first verifies all
DICOMDIR references. It can then open each indexed series when its last
member arrives. In a folder without a verifiable membership list, it checks
all headers first. This keeps interleaved slices together. Switching
cards in the single-pane workspace keeps the previous image visible until
the next one opens. You can browse the image while its histogram is calculated.

Choose **File → Add Study...** to keep the current study and add series.
Press **Escape** to stop the import. Completed series remain available.
If the status reports an incomplete import, reopen the entire folder with
**Open Study...** before exporting the whole study.

Use the series browser to select an acquisition from a study containing several series. For
the downloaded five-series CT on Windows, select **2_skull_ct/DICOM**.
The directory index one level above it has an invalid final root record.

In the web viewer, click **Open Study** and choose the study folder itself.
For the RITK test data, select **2_skull_ct** or **2_head_mri_t2**. The viewer
reads DICOM images from its subfolders, including files without an extension.
If the browser asks to upload the folder, confirm the selection. AsterSlice
reads the files locally in the browser. To choose individual files instead,
hold **Shift** while clicking **Open Study**.

### MR stacks and reconstructed slices

When several classic MR images share a slice position, open a DICOM instance from the desired echo or temporal position using a startup path. The reader uses its echo numbers and temporal identifier to select matching files. In the browser, use **Shift + Open Study** to choose the files for one stack. A mixed selection with coincident planes produces a stack-selection error.

For a classic series with missing or unevenly spaced slices, the viewer reports resampling at load. On the original stack axis, **Interpolated slice** marks a blend between two acquired planes. **Copied slice** marks an output plane filled from a source at another position. The **Stored** readout remains available on acquired planes when the source provides exact samples.

### Scalar pixel formats

For native DICOM, AsterSlice reads packed 1-bit pixels and byte-aligned integer containers with signed or unsigned stored values. This includes 12-bit CT in 16-bit words and full signed or unsigned 16-bit MR. Native multi-frame bits run continuously across frame boundaries. Encapsulated Uncompressed and Deflated Image Frame Compression start each frame in a separate fragment. The separate native Float Pixel Data and Double Float Pixel Data elements carry IEEE binary32 and binary64 samples.

On acquired voxels, the **Stored** readout preserves wide integers and floating-point source values before modality rescale. Orthogonal slice windowing uses that source precision when available. Resampled volumes, registration, projections and quantitative operations on the working volume use `f32`. The verified header-anonymization export checks the native byte count across all frames, including floating-point frames.

Compressed-image compatibility depends on the transfer syntax and codec precision. The lossless JPEG tests cover a signed 12-bit CT stored in 16-bit words. Binary RLE decodes the byte-padded sample in each segment. Monochrome JPEG 2000 and HTJ2K read the precision and sign from the codestream, including up to 38 stored bits. AsterSlice opens all five packet orders, multi-part tiles and all three HTJ2K transfer syntaxes. The **Stored** readout and slice windows retain wide JPEG 2000 values. The scalar reader also accepts retired Explicit VR Big Endian and normalizes wire words by VR. External Pixel Data Provider URLs and table-based VOI LUT presentation are outside this support. A study can also require SOP-specific geometry, color, segmentation or parametric-map semantics beyond scalar pixel decoding.

The reference rules are in [DICOM PS3.5 §8.1](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/chapter_8.html), [§8.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_8.2.html), [A.4.11](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.11.html) and [A.4.13](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.13.html).

For a known example, use the public cranial CT included in the repository.

```powershell
cargo run --locked -p ritk-snap -- test_data/3_head_ct_mridir/DICOM
```

![The repository cranial CT open in the web viewer, showing the axial plane of the 409-slice MRI-DIR phantom](images/dicom-metis-real-browser-ct-axial-initial.png)

AsterSlice rendering of the repository cranial CT. [Capture provenance](images/dicom-metis-real-browser-ct-slice.json) · MRI-DIR, The Cancer Imaging Archive · CC BY 4.0.

A startup path can also name a DICOM instance or DICOMDIR. To select a series
explicitly from a study folder, add `--series-instance-uid UID`. The [launch reference](../../crates/ritk-snap/README.md)
describes startup selection and capture options.

- [Adjust the image display](#adjust-the-image-display)
- [Compare series](#compare-series)
- [Export and verify a Strict DICOM copy](dicom-workflow.md#export-and-verify-a-strict-dicom-copy)
- [Scroll through a slice stack](#scroll-through-a-slice-stack)
- [Measure and calibrate image-plane geometry](#calibrate-measurements-on-one-image)
- [Measure angles and regions](#measure-an-angle-or-a-region-of-interest)
- [Draw and edit polygons](#trace-an-open-path-and-a-closed-outline)
- [Draw an arrow or a freehand mark](#draw-an-arrow)
- [Windows tool shortcuts](#windows-tool-shortcuts)

When DICOM orientation is available and the in-plane anatomical directions are unambiguous, axial images open with anterior at the top and patient right on the left. Coronal images show superior at the top and patient right on the left. Sagittal images show superior at the top and anterior on the left. Rotate and flip operate on this reading orientation. In a comparison grid, hold the Crosshair tool and drag in any positioned plane to locate the same patient point in other eligible panes.

## Adjust the image display

Click an image pane, then open **View** and choose **Axial**, **Coronal** or
**Sagittal**. Scroll to move through slices in that plane. For a single large
image choose **Split screen → 1 × 1**. In a comparison grid each populated
pane keeps its own plane. In **Three-plane MPR**, choosing a plane exchanges
its position with the selected pane so all three views remain visible.
Plane names follow the volume’s orientation. Oblique acquisitions keep their
native tilt. In a comparison grid, position sync and yellow reference lines
follow the plane shown in each pane. Reconstructed planes need consistent pixel
spacing and a regularly positioned DICOM stack. The held 3D cursor uses the
acquired planes.

Use **W/L**, **Pan**, or **Zoom** on the toolbar to choose the left-button
gesture. Drag within the image to apply it. On Windows, the active drag stays
captured until release, including when the pointer leaves the viewer. The
**Display** menu offers the loaded modality's window presets, inversion, and
color maps. Keys **1–9** apply available modality presets. Choose
**Display → Default file window** or press **0** to restore the active
acquired image's own DICOM window and resume following it. This affects only
the active pane, even when window settings are linked. Until you adjust the
window, scrolling through acquired slices follows each image's file window,
including the shared window of a single-file multi-frame object. A window
drag, preset, or other adjustment keeps that window while you scroll. If the
image has no supported file window or the pane shows a reformat, the viewer
keeps the current window and reports why. **I** inverts
and **Shift+C** cycles the color map. Custom presets currently last for the
running application.

Pan follows the pointer in display pixels at any fit or rotation. Dragging zoom
down by 24 pixels multiplies the initial zoom by 0.76 within the zoom limits.
Window/level uses the same display axes. Measurements stay anchored to the image.

Press **H** or **V** to flip the image horizontally or vertically.
**R** rotates clockwise by 90 degrees and **Shift+R** rotates the other way.
**Shift+O** restores image orientation. **Ctrl+0** fits the image to its pane;
the **Display → Zoom 1:1** preset maps the slice's largest physical pixel
spacing to one screen pixel. Square pixels therefore map one image texel to
one screen pixel, while anisotropic pixels retain their physical aspect.
The measurement and orientation overlays follow the displayed image.

In three-plane MPR, **View → Toggle clinical overlay** shows or hides the
corner text. **View → Toggle anonymized overlay** hides the identity text in
those corners without changing the DICOM files. To write a separate
de-identified copy, follow the [Strict export steps](dicom-workflow.md#export-and-verify-a-strict-dicom-copy).
**File → Repair Study Copy...** is a separate action that corrects metadata.

## Compare series

1. Open **Window → Open multiple series...** or press **F4**. Hold **Fn**
   with the function key if macOS uses it for a system control.
2. Move through the list with the arrow keys. Mark each series with **Space**
   and press **Enter**. Include the one you are reading to keep your place.
   Use **Compare...** to choose another group. A new group clears manual anchors.
3. Choose **Window → Panel layout...** to arrange the panes. Click a pane
   or use **Tab** and **Shift+Tab** to change focus. Scroll over any image or
   drag its slice rail, even while another pane loads.
4. Look for **Linked** on the other panes. The label means that the pane is
   displaying the matching plane for the current reference. A compatible
   series that finishes later joins at your current position. If a panel
   fails, check the listed panel number and the source files, then retry.
   The other panes remain available.

With multiple series available, **Left/Right** select the previous or next
series in the active pane. **Home/End** select the first or last series.
If that series is already displayed, its current image stays in place.
With just one series, **Home/End** take you to its first or last image.

Use **Ctrl+M** to maximize or restore the active pane, **Ctrl+F4** to close
it, or **Shift+F4** to close all panes. Choose **Window → Three-plane MPR**
to return to the axial, coronal, and sagittal views.

Choose **Tools → Crosshair**, then click an image to place a visible linked
cursor in all three MPR panes. Choose **Pan** to move without hiding the cursor.

When you scroll a comparison pane or move its slice rail, AsterSlice shows the
nearest slice in other visible classic DICOM stacks from the same study and
Frame of Reference. Each stack needs consistent geometry and the planes must
be within 5° of parallel. Click **Auto link** to turn linking off. Click
**Link slices** to match the other panes to the active one immediately.
**View → Toggle position sync** and **F5** perform the same toggle.
Cine playback remains independent.

To try this with the downloaded five-series CT, press **F4**, mark the 34-
and 67-image reconstructions with **Space**, and press **Enter**. Click each
pane in turn and choose **View → Sagittal**. Scroll either pane to follow the
same patient position in the other. Repeat with **Coronal**. With automatic
sync enabled, changing a pane to a matching plane also aligns the other pane
to the one you just changed.

AsterSlice compares the patient coordinates of the source image center with the
target planes. At equal distances it chooses the lower physical plane index.
Beyond the outer half-slice interval, the other pane keeps its reading position.

**To align two series manually**, turn off automatic synchronization with **F5**
if needed. Scroll each pane to the same anatomical landmark. Click **Align here**,
choose **View → Align current slices** or press **Shift+F5**. Both images stay at their chosen
slices. Scrolling either series transfers the distance travelled in millimetres
to the other. Each series needs consistent DICOM geometry and identifiers.
The studies and Frames of Reference can differ, and the planes can be up to
30° apart. Repeat **Shift+F5** to capture new landmarks after positioning the
panes independently. Replacing a series or switching its plane clears that pane’s anchor.
Select the landmarks again to resume manual linking. **F5** turns manual
linking off. Pressing **F5** again restores automatic linking.

**To compare a reconstruction with its localizer**, press **F4**, mark the
stack and its **localizer** card with **Space**, then press **Enter**.
Click the stack and scroll. The scout stays in place while the yellow line
tracks each intersecting slice. If the line is missing, check **View →
Cross-reference lines**, the Frame of Reference and the image orientations.
A scout can share a series number with its stack.

**Cross-reference lines** are on by default. A yellow line in an inactive pane
shows where the active image plane intersects its visible image. Select another
pane to change the source. For example, leave one CT pane sagittal and switch
the other to axial. Scroll the axial pane and watch its yellow line move across
the sagittal image. Perpendicular panes keep their own slice positions. This
requires a shared, verified Frame of Reference and intersecting planes.
Manually aligned series in different frames can scroll together but have no
shared plane intersection. **View → Cross-reference lines** or **Ctrl+F12**
toggles the overlay independently of slice synchronization.

### Register two series on macOS or Windows

Manual alignment links scrolling without moving image pixels. Use registration
when you need an image resampled into the reference coordinates.

Open the fixed reference in **P1** and the moving series in **P2** using **F4**.
For CT–MR comparison, put the CT in P1 and the MR in P2. Choose **Tools →
Rigid registration (P2 to P1)**. Both inputs must be scalar 3D volumes with
usable geometry. You can continue viewing or press **Esc** to cancel the fit.

AsterSlice estimates rotation and translation with normalized mutual information
in physical coordinates, then resamples the moving image on the reference grid.
A separate pane labeled **Rigid registration preview** opens when the fit
finishes. A manual anchor in P1 also applies to the preview. Scroll the
preview to compare it with P1. Inspect corresponding landmarks throughout the overlap in the axial,
coronal and sagittal planes. The preview exists in this session. For
de-identified DICOM files, use **Anonymize** on the original series or study.
To review de-identified scans, reopen the Strict copies before registration.


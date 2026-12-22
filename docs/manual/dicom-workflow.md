# AsterSlice user manual

[Download the desktop manual (PDF)](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.7.0/AsterSlice-0.7.0-User-Manual.pdf) · [Apple silicon and Windows x64 downloads](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.7.0)

Page 5 shows how to link two series. Pages 7–8 demonstrate **Anonymize** with the public CT phantom, from the menu to the reopened Basic and Strict copies. [Follow the exercise below](#desktop-anonymization-exercise).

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

In Windows builds from 0.7.1, opening the viewer leaves the command window
closed. To collect diagnostics, run `./asterslice.exe --console` in PowerShell.
The 0.7.0 download predates this option.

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
- [Export and verify a Strict DICOM copy](#export-and-verify-a-strict-dicom-copy)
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
de-identified copy, follow the [Strict export steps](#export-and-verify-a-strict-dicom-copy).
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

## Desktop anonymization exercise

Use the public CT in [the MRI-DIR folder](../../test_data/3_head_ct_mridir/DICOM).
The desktop manual shows the actual menu and the reopened copies on pages 7–8.

1. Choose **File → Open Study...**, select the CT folder, and wait for all
   409 slices. Click the CT image. **Active study** covers the selected
   study's cataloged series. **Active series** exports the current acquisition.
   For a CT with a localizer, **Active study** keeps both cards.
   **Active series** on the scout exports just that view.
   A partially imported study must be reopened in full for study export.
2. Choose **Anonymize → Active study (Strict)...**. Select a new empty
   destination outside the source tree. Keep it separate from the original.
3. Check the status for 409 exported instances and zero omitted presentations
   in this example. Strict excludes secondary captures such as saved screens.
   Review all omissions and errors before using any copy.
4. Choose **Anonymize → Open exported copy**. Check for **ANONYMOUS**,
   **ID: ANON001**, and **Date N/A**. To return later, use **Open Study...**
   on the destination. Reopen the original before trying **Active study (Basic)...**
   in a second empty folder.
5. Check the copied files in a local DICOM header reader. Inspect all the
   pixels for identifying text and recognizable features before sharing.
   **View → Toggle anonymized overlay** only hides text in the viewer.
   Both exports preserve the stored pixels, including any burned-in labels.

| Observed on the 409-image phantom | Original | Basic | Strict |
| --- | --- | --- | --- |
| Patient ID | MRI-DIR-zzmeatphantom | ANON001 | ANON001 |
| Study date | 19900202 | 19900202 | Empty |
| Study description | Porcine Phantom | Porcine Phantom | Removed |
| Private tags across all images | 42,945 | 0 | 0 |
| Images with matching pixel bytes | 409 source images | 409 of 409 | 409 of 409 |

The comparison pairs files by Instance Number, unique in this phantom.
Both copies replace all study, series and image UIDs. These results describe
this exercise. A successful export alone cannot establish anonymity.

## Export and verify a Strict DICOM copy

1. Click **Open Study** and choose **2_skull_ct**. The series list should
   contain five acquisitions, with the 34-slice CT open. Click its image pane.
2. Choose **Anonymize → Active study (Basic)...** or **Active study (Strict)...**.
   Both include all five series. Choose **Active series** to export only the
   acquisition in the selected pane. The table below lists what each profile keeps.

![The Anonymize menu over the cranial CT: Active study and Active series in Basic and Strict, and Open exported copy](images/dicom-browser-ct-anonymize-menu.png)
3. In the browser, save **AsterSlice-Basic.zip** or **AsterSlice-Strict.zip**.
   The ZIP contains 303 numbered DICOM files for the complete CT, named
   `000001.dcm`, `000002.dcm`, and so on in source path order, so no source
   folder or file name reaches the copy. In Windows, choose an empty
   destination folder outside the source; AsterSlice refuses a destination
   that overlaps the source or already holds files. Both viewers keep
   the source files in place.
4. Choose **Anonymize → Open exported copy** to inspect the copy immediately.
   The browser opens the verified DICOM bytes from the download. Windows
   reads the destination folder. The series list should show **ANONYMOUS** and
   **ANON001**. A Strict export also clears the study date.
5. To return to the saved browser copy later, extract the ZIP and choose its
   folder with **Open Study**. To compare profiles, reopen the original
   **2_skull_ct** folder before exporting the other profile.

Before a copy is delivered, AsterSlice re-reads every exported instance and
scans it for the source identifiers: the patient name and ID, the name
components of three characters or more, the other patient IDs and names, and
the accession number. The scan covers free-text fields and byte payloads
(OB, OW, OF, UN) as well as nested sequence items; it does not scan the pixel
data itself. If the scan or any earlier step fails, the export fails as a
whole: Windows removes the files the run wrote and the status line shows the
error, and the browser delivers no ZIP. A file the viewer could not remove
stays in place and is counted in the error it reports.

When you open a whole study, AsterSlice tries acquisitions in **DICOM Series
Number** order, lowest first. A series with an empty or invalid number follows
the numbered series. Ties use modality, then the larger number of instances,
then the first filename in source path order. Both viewers number the exported
files in that same path order. Both viewers skip acquisitions they cannot
display as a volume. On Windows, opening a specific instance or requesting a
Series Instance UID at startup selects that acquisition explicitly.

For example, the five-series CT opens on **series 2, with 34 images**, in the
source, Basic and Strict copies. Series 1 contains two differently oriented
images. They cannot form one volume. You can still use the series list to
choose another acquisition.

| What to check | Basic copy | Strict copy |
| --- | --- | --- |
| Patient name and ID | Replaced with ANONYMOUS and ANON001 | Replaced with ANONYMOUS and ANON001 |
| Study, series and instance UIDs | Remapped for this export | Remapped for this export |
| Study, series, acquisition and content dates and times | Retained | Cleared |
| Study and series descriptions | Retained | Removed |
| Private tags | Removed | Removed |
| Stored overlay planes (groups 6000–601E) | Removed | Removed |
| File meta information | Fresh envelope with RITK identifiers | Fresh envelope with RITK identifiers |
| Stored pixels | Preserved | Preserved |

The viewer's two profiles are the middle and top of the four profiles the
RITK library applies. **Basic** in the viewer is the library's
BasicReplaceUids profile, and **Strict** is its Enhanced profile. Every
library profile, Basic included, removes private tags and the stored overlay
planes, and acts on the identifying attributes listed in DICOM PS 3.15
Annex E, Table E.1-1. The library's own Basic profile additionally retains
the study, series and instance UIDs; an Aggressive level between
BasicReplaceUids and Enhanced empties the dates and times and removes the
descriptions without the Enhanced level's further removals. The
[developer reference](development.md#export-a-de-identified-study-or-series)
lists the profiles in full.

**A copy makes no de-identification claim of its own.** If a source file
carries Patient Identity Removed (0012,0062), De-identification Method
(0012,0063) or De-identification Method Code Sequence (0012,0064), the copy
removes them and writes none of its own: a scoped export does not attest to
identity removal or to PS 3.15 Annex E conformance. The source file's
Implementation Class UID and Implementation Version Name never reach the
copy either; the fresh file meta envelope carries RITK's own identifiers.

**Review the pixels before sharing.** Both profiles retain burned-in text and
recognizable anatomy. Hiding viewer overlays only changes what appears on screen.
Use a local DICOM header inspector to check which fields a copy contains.
The developer reference explains how to repeat the pixel and metadata comparison
for this phantom. [Export verification](development.md#export-a-de-identified-study-or-series) · [DICOM Clean Pixel Data Option](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_E.3.html).

## Try the Windows slice and annotation tools

Open the public cranial CT at `test_data/3_head_ct_mridir/DICOM` in the default
Windows viewer. The steps below also work on another multi-slice DICOM
series with image spacing. Use **Window → Three-plane MPR** to show axial,
coronal, and sagittal views together.

### Scroll through a slice stack

1. Grab the scrollbar thumb at the right edge of an image pane and drag it
   toward the bottom. Watch the pane's image number and the anatomy change.
2. Drag above the track and release. The pane stops at its first slice.
   Drag below the track to reach the last slice.
3. Click the track away from the thumb to jump to that position. In the
   three-plane layout, repeat in another pane and compare the slice readouts.
   The scrollbar changes the slice of its own pane without panning the image.

The image corners show the image count, window width and centre, and
displayed frame dimensions. When clinical text runs out of room, the viewer shortens long
corner labels with an ellipsis. Resize the window to compare the corner
readouts and orientation letters in wide and narrow panes. Colorbar values
have their own rows. Measurement labels stay inside the pane and move clear
of clinical text, colorbars, histogram controls, completed marks, edit
handles, other labels, and the mark currently following the pointer.

![The repository cranial CT in the AsterSlice web viewer: axial, coronal and sagittal panes, each with its own slice scrollbar at the right edge](images/dicom-browser-ct-mpr.png)

### Measure a length and a deviation

1. Choose **Tools → Length** or press **L**. Hold the left button on a
   landmark, then drag toward another landmark in the same image. The line follows the
   pointer while the button is down. Release to show the length in millimetres
   beside the line.
2. Try the same length as two left clicks. You can make a display adjustment
   with a button assigned to **W/L**, **Zoom**, or **Pan** between the clicks.
   The first endpoint stays in place. You can also drag after placing the
   first endpoint to complete the measurement.
3. Choose **Tools → Pan** or press **M**. Drag either endpoint of a completed
   length to change the measurement. Drag the line away from its endpoint
   handles to move the complete mark without changing its measured value or
   image calibration. The preview follows the pointer; release to keep it or
   press **Esc** to retain the last committed position.
4. Choose **Tools → Deviation** or press **D**. Drag a slanted segment
   in the image and release. The overlay shows the segment and its reference along the closer
   image axis. Its label gives the perpendicular offset in millimetres and
   the angle from that axis in degrees.
5. Scroll to another slice and back. The measurements appear on the slice
   where you drew them.

![A length drawn on the cranial CT axial pane, labelled 86.6 mm, with the Length tool active in the toolbar](images/dicom-browser-ct-length.png)

### Calibrate measurements on one image

1. Measure a reference of known length with **Tools → Length**.
2. Choose **Tools → Calibrate last distance…**. Enter the known distance,
   then click **mm**, **inches**, or **French**. **Tab** cycles units;
   **Shift+Tab** cycles backwards. Press **Enter** to apply or **Esc** to cancel.
   [French sizes](https://nurses.uroweb.org/guidelines/indwelling-catheterisation-in-adults-urethral-and-suprapubic/chapter/equipment-and-products) describe outer diameter: 3 French equals 1 mm.
   One [inch](https://www.nist.gov/pml/owm/si-units-length) equals 25.4 mm.
   Applied measurement labels use millimetres.
3. Check the labels on that image. If a 5 mm reading is calibrated to
   10 mm, image-plane lengths, deviations, and perimeters double while
   rectangular, elliptical, and closed-polygon areas become four times as
   large. Angles and intensity statistics do not change.
4. Scroll to another slice and back. Choose **Tools → Reset length
   calibration** on the reference image to restore image-spacing readings.

![The Calibrate last distance dialog over the cranial CT, with the known distance 100 entered and mm selected](images/dicom-browser-ct-calibration.png)

Calibration lasts for the loaded study and applies only to the source image.
It rescales image-plane Length, Deviation, Open Polygon, Closed Polygon,
ROI Rect, and ROI Ellipse labels without changing the saved annotations.
Patient-space lengths remain the Euclidean distance between their validated
DICOM patient-coordinate endpoints and are never rescaled by this control.
Reopen the study or use **Reset length calibration** to restore image-spacing
readings. Source-specific calibration colors remain
[calibration work](features.md#reading-and-annotations).

Axial measurements require reliable
[DICOM `(0028,0030) Pixel Spacing`](https://dicom.nema.org/Medical/dicom/current/output/chtml/part03/sect_10.7.html)
on every retained source slice. Reconstructed planes additionally require
complete, consistent Image Position and Image Orientation values, adjacent
centre steps aligned with the slice normal under the reader's 1e-3 Euclidean
direction policy, and uniform projected gaps. This inherited direction limit
is an admission approximation, not a floating-point error bound. Missing,
conflicting, or laterally sheared source geometry and grid-changing filters
leave display geometry available but reject new physical measurements with an
explicit status. Existing session records retain stored values, and
patient-space lengths retain validated endpoints.

### Measure an angle or a region of interest

1. Choose **Tools → Angle** or press **A**. Click a point on the first arm,
   the vertex, and a point on the second arm. Read the included angle in degrees.
2. Choose **Tools → ROI Rect** or **ROI Ellipse**. **E** also selects ROI
   Ellipse. Drag between opposite corners of the bounding box and release. The
   overlay shows mean intensity, standard deviation, and area in square millimetres.
3. Choose **Tools → HU Point** and click a voxel to mark its numeric intensity.

### Measure a Cobb angle

Choose **Tools → Cobb Angle** or press **C**. Drag the first line and release.
Drag a second line on the same slice. The viewer draws both lines and reports
the smaller angle between their physical directions in degrees. Press **Esc**
to cancel an unfinished measurement. **Shift+C** cycles the display colormap.

### Trace an open path and a closed outline

1. Press **O** or choose **Tools → Open Polygon**. Click at least two
   landmarks along a path, then press **Enter**. The label gives the sum of
   the segment lengths in millimetres. **Shift+O** resets image orientation.
2. Choose **Tools → Closed Polygon** or press **G**. Place at least three
   vertices around an outline and press **Enter**, or click near the
   starting vertex to close it. The overlay reports area in square
   millimetres and perimeter in millimetres.

Double-click the final vertex to finish either path after placing its minimum
number of vertices. Choose another tool to discard an unfinished path.

### Select, move, and delete a polygon

1. Choose **Tools → Pan** or press **M**, then left-click the edge of a completed polygon
   without holding a modifier key. Cross-shaped handles appear at its
   vertices. You can select a closed polygon by its closing edge.
2. Press and drag one handle. The outline previews the new shape. Release
   within the image to keep the new shape and update the length or the
   area and perimeter. Press **Esc** during the drag to keep the
   original shape. The same happens if pointer capture is lost.
3. Press an already-selected segment away from its handles to insert a node
   on the projected segment. Keep holding the button to drag that new node;
   release commits the updated measurement. Pressing a handle takes priority,
   and endpoint clicks do not add duplicate nodes.
4. Scroll off the source slice and return to it to see that the mark stays
   with its image. Select its edge again and press **Delete** to remove it.
   Marks on other slices stay in place.

### Draw an arrow

Choose **Tools → Arrow** or press **Y**. Drag from the tail to the tip and
release. Press **Esc** during the drag to cancel. Scroll off the image and
back to see that the completed arrow belongs to the image where you drew it.

### Draw a freehand mark

Choose **Tools → Pencil** or press **P**. Hold the left button and trace
a feature. Release to keep the mark on that slice. Press **Esc** during
the drag to discard the unfinished stroke.

### Windows tool shortcuts

| Key | Tool |
| --- | --- |
| **M** | Pan |
| **L** | Length |
| **D** | Deviation |
| **A** / **C** | Angle / Cobb Angle |
| **E** | ROI Ellipse |
| **O** / **G** | Open Polygon / Closed Polygon |
| **Y** | Arrow |
| **P** | Pencil |
| **Shift+C** | Cycle the display colormap |

![The cranial CT after calibration: the length now reads 100.0 mm, with a polygon annotation measured on the same axial slice](images/dicom-browser-ct-annotations.png)

The steps above and the figures use the repository cranial CT in the web
viewer; the native Windows viewer presents the same session and menus. The
capture submitted the first 48 of the study's 409 files, so the reconstructed
coronal and sagittal planes are coarser than a full-study load. See the
[capture record](images/dicom-browser-ct-capture.json).

## Feature and test coverage

The [feature comparison](features.md) records current native workflows,
processing-only capabilities, missing controls, and required tests against
RadiAnt 2021.2. Use it when checking a capability before relying on the
viewer for a particular workflow. Capture and test commands are in the
[developer reference](development.md#run-the-reference-checks).

### Compare a patient location across series

In a comparison grid, pan and zoom follow the active pane when automatic or manual synchronization links the series. Pan moves by the same screen displacement. Zoom applies the same magnification ratio, preserving each pane’s starting fit. Use **View → Link pan and zoom** (F6) to adjust the panes independently. **View → Link window settings** (Shift+F6) copies the next window center and width adjustment or preset. Window linking starts off. Changing either option preserves the current displays.

Each pane fits its oriented image into its own viewport using the DICOM row and column spacing. Each receiving pane applies the source zoom ratio up to its own limits. The receiving range includes its own **Zoom 1:1** scale, even when that scale falls outside the usual drag range. At the limit, further motion in that direction holds the scale. Reversing direction moves away from the limit.

Select **Tools → 3D cursor** (Q), then press and drag in the image. Holding Ctrl+Shift while pressing the left button also works with another tool selected. Panes with the same DICOM Frame of Reference show the nearest slice and mark the projected point in cyan. Red indicates that the nearest plane is beyond its recorded half-thickness, or beyond the sampled stack when thickness is unavailable. Points outside a target image leave that pane alone. The cursor is unavailable during cine in the source pane. Releasing restores the previous cross-reference line setting. [RadiAnt 3D Cursor](https://www.radiantviewer.com/dicom-viewer-manual/3d-cursor.html)

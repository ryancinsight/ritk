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

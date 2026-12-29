# AsterSlice comparison fusion

`asterslice study --metis-native --series-instance-uid A --compare-series-instance-uid B --fusion`
opens two selected DICOM series and an independently navigable third pane.
Replace A and B with distinct UIDs. Add `--capture frame.png` for the composed
frame. Omitting `--fusion` retains ordinary side-by-side comparison.

## Interactive source selection

After loading two series with F4, choose View → Fusion → P2 over P1 or
P1 over P2. Both orders use the selected primary's current physical plane.
The secondary may show a different slice in its own pane. Select the
derived pane to switch order. Each choice starts a new blend from the
two source panes. Validate the pair before changing layout or replacing a
blend. Refuse replacement if it would drop measurements, a live tool,
calibration, label history or a saved preset. Never remap an annotation
to the other grid by reinterpreting its indices.

## Ownership and admission

The two source panels retain their catalog entries, samples, browse order,
windows and navigation state. The derived panel has no catalog entry. It owns
an independent primary viewer and a secondary overlay, sharing immutable
voxel storage with the selected sources. Measurements and annotations in
that panel refer to the primary image. Replacing its volume drops the overlay.
The overlay travels with its viewer through maximize, restore and close.
Import PET and tracts on a source pane. Clearing these layers leaves the
fusion intact. On unmatched planes, suppress image layers including segmentation. Keep
the map and its undo history so returning to a matched plane restores the
label composition.
Storing a one-off bitmap would lose the blend on the next refresh.

Check each incoming Patient ID during parsing. Reject a series containing
different values in either scan order. Keep the original identifier out of
generic preserved tags and diagnostics. Before combining sources, compare
the series IDs and the issuer on every instance. Match exactly after
trimming space padding, including whether the value is present. If both
keys are blank the study and frame checks still apply. A matching key
alone cannot establish corresponding anatomy.

Before expanding the grid, require source-qualified spacing, one explicit
study and frame of reference across every instance in both series, parallel
coincident selected planes and at least one mapped secondary sample outside
the stored padding mask. A frame UID alone cannot establish absence of
motion. This display path does no registration, interpolation between planes
or clinical validation.

## Sampling and display

For each primary voxel center x, map to the secondary lattice by
`inverse(secondary_affine) * primary_affine * x`. Use the primary physical
plane after its browse permutation. Match the same axis in the secondary
grid and resolve its own acquired window or VOI table. Both the direct
fusion renderer and the pane use `render::fusion::AlignedPlane` for geometry,
nearest-sample selection and channel blending.

The native overlay and each scalar source pane use the same display operation.
Apply file windows and VOI tables in decoded modality units, including Bq/mL
for calibrated PET. For a window, compute the offset from its center in source
precision when exact samples are available. Padding contributes no coverage.
A genuine black secondary pixel still contributes its selected weight. Standalone
fusion retains its explicit SUVbw window for qualified PET.

The pane blends the secondary into the primary native-size RGBA image.
A covered channel is `round(((4-k)p + ks) / 4)` for display bytes p and s.
The default k is 2. F advances k modulo 5. The numerator is at most 1020,
so binary32 represents both products, the sum and the quotient exactly.
Changing the weight of a sample cannot change whether the grids overlap.
The state belongs to the derived pane so it survives layout changes and
cannot affect another pair. Repeated keydown events do not advance it. An uncovered pixel keeps its primary value. Apply the primary
reading orientation and physical spacing once, after the blend. Scrolling
beyond the shared field produces an explicitly unavailable pane until
a matching plane is selected. The original panels remain accessible.

## Secondary display settings

Use a manual width and level in the secondary modality's own units. Start
from the window of the mapped acquisition, falling back to the secondary
opening window when there is no numeric file window. Hold this setting
across navigation. Restoring the file VOI removes the override, including
on slices with a lookup table. The selected palette and minimum code are
independent of file following. Reject a nonfinite or unrepresentable
change before modifying the previous setting.

After the VOI, suppress display codes below the inclusive minimum and
palette-map the rest. Unlike an overlap test, this comparison acts on the
display byte. Suppressing every secondary pixel still leaves the primary
visible. Thresholding calibrated activity directly would mix acquisition
units with a generic display control and would change the ROI population.

## Measurement population

The annotation mask is the existing viewer rectangle or ellipse on one
physical plane. A source PET measurement samples each admitted pixel
once. For a PET secondary, map each selected primary pixel center through
the same `AlignedPlane` transform as the display. A coarser secondary
voxel can therefore contribute more than once. This is a two-dimensional
primary-grid statistic, distinct from a volumetric PET segmentation.

Require PET identity and calibrated body-weight SUV from the existing
reader. Exclude padding, uncovered and nonfinite samples. With no usable
sample or no conversion, report unavailable. Accumulate in g/mL through
the statistics library and carry the mean and maximum as typed mass
densities. At 350 MBq and 70 kg with ADMIN correction the test's 5000
Bq/mL corresponds to exactly 1 g/mL. Values 1, 1.5, 0 and 0.8 give a
mean of 0.825. A missing column changes the count, never the denominator
of the admitted mean.

Cache the visible population by source allocations, phase, availability
and annotation geometry including plane and slice. This avoids rescanning
a large ROI when only the display transfer changes. Project raw values
for the displayed Enhanced PET phase without overwriting the annotation
recorded at acquisition. The S numbers in the pane header are one-based
catalog rows, secondary over primary. They survive panel reordering.

## Enhanced PET selection

A concatenation member can span several times and gates. Its instance
position cannot qualify a phase grid. Admit either role only when the
selected frames supply patient geometry and a common study, series and
frame that agree with the scanned objects. Bind the proof to the decoded
sample allocation and affine. Manual selections and display defaults do
not establish patient coordinates.

The derived pane snapshots both selections. Change time or gate in a
source pane, then explicitly recreate the fusion to compare another
reconstruction. Never step the derived primary in place. Reprojecting a
measurement on each source change could silently change its physical
support or calibration. A new selection must pass admission again and
cannot replace a pane with edits. In each pane identify the selected
volume using one-based dimension ordinals. Use a unique volume index
when the complete key would exceed the available label budget.

Given a concatenation with plausible member positions, changing only a
gate's frame positions must move its overlap or reject it. With missing
functional groups, refuse fusion even if the member positions coincide.
With a measured region on the existing blend, stepping the source must
leave its displayed identifiers, voxels and SUV values unchanged.
Check each origin against the normal through the first plane in patient
order. For a unit normal n and displacement d the transverse error is
‖d × n‖. Use the reader’s existing collinearity limit. Projected depth
alone would silently discard shear. Whole-grid translations remain valid.

Reconstruction orders samples, padding and quantitative data together.
The reader retains each packed mask in that same order and charges its
word storage to the decoded-byte budget. The selected index addresses
the same phase for all three. Unavailable calibration cannot identify
padding. Use stored exclusions for raw statistics even when no SUV exists.

## Resize and selection

Place measurement text at detail size and then annotation size. When a line
is too wide, split it at word boundaries and place all rows as one block.
Keep glyphs inside the pane and avoid existing overlays. If no block fits,
maximize the pane to read the measurement. Verify both complete strings
and painted glyphs during resize. A label clipped after composition could
otherwise appear to pass a command-only check.

A selection that would replace a derived pane must first check the pane
that owns the edits, even when hidden or maximized. Recheck at installation
after a background load. An explicit close relinquishes that pane.

## Synthetic verification

`scripts/metis_synthetic.py --native target/debug/asterslice` generates
distinct CT series with reversed filenames, asymmetric samples and
slice-specific windows. The primary middle plane at x = 12 mm intersects
the first secondary plane, while the second source displays its own middle
plane at x = 14 mm. A 1 mm posterior offset at 0.5 mm per column leaves
exactly two covered columns. Check opaque pixels in every oriented cell
of both the two- and three-panel captures. Rejected inputs must report the
specific failure and produce no capture. Session tests also exercise real
wheel events, reordered slices, independent navigation, maximizing, restoring
and closing the derived pane. Capture qualification is separate from
visible desktop host qualification. Synthetic Part 10 session tests compare
PET window and table output to analytic byte values, distinguish adjacent
integers around 2^40 on every axis and reject padding-only overlap.

### Acquired slice positions

A median pitch describes a reconstruction. It cannot recover the position
of an individual acquired frame. For example, translating only the middle
plane of a three-plane stack changes neither endpoint nor the median of
the two gaps. Native axial comparisons involving Enhanced PET therefore
use acquired origins on both sides. Withhold an acquired multiframe partner
that lacks those positions, including indexed Enhanced MR ([#1942](https://github.com/ryancinsight/ritk/issues/1942)). A resampled volume
keeps its reconstructed grid. Reformats and caller-supplied transforms
keep their affine semantics.

For slice k, use the measured patient position as origin and evaluate the
plane at local depth zero. Choose the secondary plane closest to the
primary centre by ordered depth along the secondary normal. Restore its
index after transforming into local secondary coordinates. The same
mapping checks the centre, corners, every blended pixel and ROI visit.
Use the retained classic position in millimetres only when it reproduces
the decoded position in metres. Compute the origin difference before
adding a pixel offset. This avoids moving a signed half-pixel tie across
the field boundary by rounding an intermediate patient position.
Require a valid mapped sample for a manual window adjustment just as at
admission. An unavailable plane cannot replace the last window.
The coincidence bound is unchanged. A change in acquired positions
invalidates the common-grid annotation path even at identical pitch.
The [open series](../../../../../../scripts/qualify_pet/README.md) and
the opposite median-pitch cases exercise both false admission and false
rejection.

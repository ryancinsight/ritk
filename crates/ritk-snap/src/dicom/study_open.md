# Streaming desktop DICOM import

The Métis loop delivers idle ticks. RITK owns discovery, stack partitioning,
decode and the catalog. A progress update observes one admitted image header.
A later member can add a plane, split an echo or change geometry, so a header
alone never authorizes a volume. Finish a directory's candidate set or
certify the exact membership of a UID using a validated DICOMDIR. Preserve
ranking within each delivered group. Traverse sets in deterministic path order.
Explicit UID selection, capture and scripted review require the complete input.

Count named patients by Patient ID. Anonymous series have separate patient
nodes. Count Series Instance UIDs within each set, then include additional
selectable stacks after exact partitioning. Count single-frame images as source
slices. Use frames for multiframe data and objects for unknown frame counts.
Never infer a decoded volume depth or a completion percentage from these totals.
The reader lends identifiers to the local grouping callback. Only counts go
to the progress display. Add Study counts the incoming scan separately from
the retained catalog, which excludes exact duplicate acquisitions.

Keep the most recent counters and every completed acquisition. Consume updates
after input, including Escape, before deciding to repaint. Replace the prior
workspace only with a decoded first readable volume and its matching catalog.
Subsequent rows append without reordering any active pane, selection or scroll
offset. A cancelled or failed import keeps any published rows, signals an
incomplete catalog and disallows whole-study export. A replacement gets a new
worker channel. An old worker cannot install rows in the new session.

A single-pane card click starts a decode owned by the current catalog.
Keep the old selection and pixels together until the new decode succeeds.
A newer click, a layout change or a replacement catalog retires that receiver.
Only the current receiver can publish. A full composition handles catalog
and image changes. For counts alone, redraw the status region where possible.

The interactive viewer displays pixels independently of the two histogram
passes. Each panel owns a worker handle for its current volume. Samples and
packed padding bits are shared read-only. A replacement drops the old handle
and clears its bins before exposing the new image. Only the current handle
can publish its finite, non-padding population. Synchronous captures use
the same measurement on the calling thread so the saved frame is complete.

Verify through native idle ticks, rendered pixels, intermediate counters,
selection and cancellation during discovery, malformed later files, duplicate
additions and exact synthetic pixel comparisons. Compare the observed reader
with ordinary discovery on the same inputs.

## Mixed views under one Series Instance UID

A preview can decode one image even when the series includes an incompatible
localizer. Filtering it out would lose images on study export. Relaxing the
full-volume checks would silently combine different pixel grids. Instead
partition explicitly labelled classic CT and MR localizers and derived MPR
views in the existing catalog before repeat detection. Retain each member
exactly once. Use both direction vectors and the reconstruction reader's
orientation tolerance. Incomplete or contradictory geometry still goes
through exact member validation. A shared UID alone cannot select one view.

For a direct file open, resolve the member in its containing directory’s
display catalog before decoding. This also separates scouts sharing the
stack’s dimensions and orientation. An explicit member selects its own
view. Keep UID-only ambiguity and exact geometry checks. An Enhanced MR
file can own several frame stacks, so keep its initial-frame selection in
the reader. A catalog cannot authorize an unlisted file or a symbolic link.

The mixed-view regressions exercise real Part 10 objects. Given an axial
pair and an interleaved localizer with a different width, both cards open.
Given two differently oriented MR reformats, the parallel planes stay together.
Switching away and back restores the original pixels in each case. Forcing
the mixed-width files into one exact scan must still fail.

When the first file is a localizer with the same grid as the stack, its
DICOM Image Type still separates it. Reopen Basic and Strict exports and
compare every voxel. Study export includes both views. A series export on
the scout contains only that image. In the two-scout example the shared
Frame of Reference lets the viewer project the active plane onto the
coronal scout. Its row centers are at 1 and 4 mm. With superior displayed
at the top, scrolling from 2 to 3 mm moves the line from 7/12 to 5/12 of
the image height. The [native regressions](../presentation/native_session/tests/streaming/mixed_views.rs)
check the rendered pixels at both positions.

## Comparing a live catalog

An append preserves every existing catalog index. A new comparison validates
the entire selection first, moves retained reader state by that index and
starts only missing decodes. Reopening every member would clear the reader's
position, display settings and annotations while an unrelated card loads.
A new group clears previous manual correspondences. Explicitly disabled links
stay disabled. A failed decode is terminal for progress and retryable.

For automatic links, project the current image centre onto each compatible
target stack's unit normal. Choose the nearest physical plane inside the
acquired half-gap bounds, breaking ties toward the lower plane. Never chain
through a coarser pane. A late result follows a previously displayed pane,
preferably the active one, without moving any previously displayed image.
With manual anchors transfer signed travel relative to the selected pair.
The registered preview inherits the fixed grid and its reference anchor.
Unsupported geometry, unrelated automatic frames and localizers with a
single image remain independent. Check these invariants through the native
event loop in the streaming, panel routing and registration tests.

## Rectified CT comparison

In a tilted acquisition the scanner table may move laterally between images.
The decoder translates the pixels onto a wider grid. A validated source map,
matching dimensions, origin, spacing and direction qualify that grid for
comparison. Preserve measured normal distances when the correction is purely
in-plane. An interpolated depth uses the output pitch. Raw measurements retain
their own admission checks. In parallel stacks with equal in-plane bases, an
exact midpoint of the original decimal positions remains a midpoint after
projection. Apply the lower physical index tie rule without adding a tolerance.

## Indexed acquisition boundaries

For a DICOMDIR, validate the complete record graph, membership, file identities
and budgets before any card. Record each actual Series Instance UID while
validating. The number of distinct indexed paths per UID is then an upper
bound and a completion certificate. While reading headers in path order,
check each identity again and decrement the corresponding remaining count.
Publish only when it reaches zero, after applying the regular stack partitioner
to all members of that UID. A repeated path counts once. Do not infer membership
from sibling position, contiguous filenames, or the parent SERIES record.

Interleaving does not change the proof. A later UID may finish first and earlier
rows retain their indices. A file change aborts the scan and marks any published
catalog incomplete. If membership cannot be certified, retain the entire set
until the scan ends. Ordinary directories still require all headers. Snapshot
consumers retain the global deterministic order. The indexed test exercises
interleaving, duplicate references, an unlisted neighbor and a missing member.

## Large native DICOM files

Open a file or study normally. The desktop applies a 320 MiB per-member
parser ceiling across discovery, selection, reload and comparison. It
does not retry failed imports with successively larger budgets. The
reader retains the default 1 GiB encoded limit per file set and 1 GiB
decoded workspace per load. These are separate limits. Concurrent panes,
the current study, temporary parser storage and graphics resources can
require additional memory. The browser, thumbnail previews and generic
reader defaults keep their previous limits.

The display catalog owns no raw CT or PET buffers. Selection revalidates
membership and identity, then decodes the admitted bytes. A decoded disk
volume releases the encoded payload while retaining its calibration,
geometry, source identities and padding. Reopening a registered workspace
also checks the original digest and classic SOP restrictions. Successful
file admission never proves registration or quantitative validity.

Large disk selections share a process-local decode permit. A worker waits
before acquiring its scan buffers. A selection above 64 MiB, a stack of
128 or more files, an unknown directory load or a verified workspace reopen
uses this permit. Filesystem hints only affect scheduling. The actual reads
always enforce handle-based byte limits. Discovery does not hold the permit
while delivering callbacks, and a cancelled worker can leave the queue
without waiting for its predecessor to decode every plane. Completed panels
retain their decoded images independently. Separate viewer processes have
independent workspaces.

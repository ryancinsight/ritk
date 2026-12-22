# Registered viewer workspaces (format 4)

AsterSlice and OpenSDT can use `ritk_snap::session::ViewerSessionSnapshot`
and `session::workspace::open_registered_workspace` on a native filesystem.
This is an offline persistence and admission boundary, not a replacement
viewport, registration solver, capture engine, or treatment planning API.

- Unversioned and versions 1–3 remain readable and serialize exactly as format
  3 when no registered workspace is present. A registered workspace writes
  format 4; format 4 requires the graph and older readers reject it.
- The primary source is the snapshot's existing StudySource. The workspace
  adds secondary references, one canonical integer NIfTI label map with the
  primary grid and label table, optional surfaces and directed physical
  transforms. It stores no duplicated image pixels.
- Paths are absolute or relative to the manifest directory; exact encoded-byte
  SHA-256 revisions cover every file. DICOM requires exact selected Part 10
  members and series UID, classic single-frame scalar CT/MR, measured geometry,
  and FrameOfReferenceUID. Enhanced/multi-volume stacks, split-file formats
  and unscaled captures are excluded rather than guessed.
- Physical coordinates are right-handed LPS millimetres (Aequitas); tensor
  indices are [z,y,x] (RITK/Gaia). Each nonroot frame has exactly one directed
  parent toward the primary. Matrices are row-major homogeneous, multiply a
  column vector, and map from the declared source to destination. Rigid means
  proper rotation plus translation; affines must be invertible and
  orientation-preserving. A missing chain never becomes identity.
- Registration preview pull transforms map fixed to moving. Export their
  inverse for a moving-to-reference edge; do not infer a pose from the preview.
- NIfTI must explicitly declare millimetres and patient orientation. The
  single-document calibrated decode uses binary64 geometry and the calibrated f32 viewer buffer
  does not replace original stored source samples. The single canonical map
  uses the existing segmentation grid guard and stored integer decoding.
  A view's point is mapped to the canonical map, not a per-view mutable copy.
- Meshes are already normalized physical LPS/mm surfaces. Existing RITK
  VTK/Gaia parsers receive verified bytes. #1646 and Atlas #983 own fitting,
  capture-scale evidence and independent pose QA.
- save_to_file validates graph and revisions before atomic manifest
  replacement, never opening references for writing. load_from_file checks
  graph and revisions but does not decode assets. open_registered_workspace
  decodes verified bytes and returns an aggregate only when every asset passes
  admission. Use the latter for restoration. A digest is not a signature or
  provenance certification.
- #1571 owns the future shared grid congruence policy; this patch reuses the
  existing segmentation guard without introducing another tolerance policy.

ritk-snap remains unpublished. Native shell/database wiring, viewport fusion
controls (#1293), 3D display (#1292), and registration-result lifecycle
integration are separate presentation changes. This patch does not claim
those controls have been implemented.

## Qualification

`cargo test --locked -p ritk-snap --lib session::workspace::tests`

Independent dyadic anisotropic CT/MR geometry, a rotation and translation,
noncommuting surface-to-MR-to-CT chain, asymmetric UInt32 labels (including
16,777,217), OBJ triangles and classic synthetic DICOM. Negative cases cover
source tampering, missing mesh, source overwrite, unknown units, legacy
migration, ambiguous/cyclic/missing edges and invalid matrices. Offline
synthetic data only.

## Registered native viewer adapter

`ritk_snap::render::registered_slice::RegisteredViewer` admits a format-4
manifest and owns the immutable, revision-verified `OpenedWorkspace`, a
prepared sampling transform for every acquisition and independent settings
for three MPR panes. OpenSDT and AsterSlice can instantiate the same adapter;
failed subject admission does not replace the current subject. Use `render_frame`
for the physically spaced and reading-oriented result (including its input
coordinate transform), or `render` for acquisition-order pixels. Neither is
an image writer or registration solver. Primary CT geometry remains the
reference lattice regardless of which image is selected. Secondary volumes
are sampled at mapped primary voxel centres using the prepared directed
inverse chain, nearest-neighbour intensity sampling and their own display
window. Samples outside the source centre domain or classified as padding
are absent. Blending uses independent source windows and opacity; the canonical
label map is drawn on that same grid from exact integer IDs and table colors.

The native adapter restores navigation from the verified snapshot; panes
expose independent image selection, overlay selection, opacity and canonical
label visibility/opacity. Source data and labels remain read-only. A registered
surface scene uses the same declared frames, a single physical coordinate
system and shared CPU depth buffer. It is an orbitable surface preview, not
volume raycasting. Triangle polygons and strips are supported; arbitrary
polygons require a qualified triangulation pipeline. Nonlabelled meshes are
not assigned segmentation identities. Secondary window controls, PET SUV
ROI controls, advanced GPU volume presets/clipping and treatment delivery
are outside this increment (#1292/#1293 remain open).

The current pane mixing state is runtime state; manifest format 4 is unchanged
and remains exactly compatible with the persistence-only API. No patient data
are used in tests or captures. Native qualification is run by hosted Linux,
Windows and macOS jobs in the registered workspace workflow.

## Local patient database

OpenSDT and AsterSlice can use `session::patients::PatientDatabase::open` with
a private application directory. Assign an opaque lowercase ASCII ID (letters,
digits and hyphens, 1–64 bytes). Call `append(id, 0, source_manifest)` to
create a record. Use `list()` for the latest revision per ID and pass the
selected revision as the expected value when appending a new snapshot.
A competing writer cannot overwrite an existing revision. Reopen a specific
revision with `restore(id, version)` and pass it to
`RegisteredViewer::from_workspace`, or select the JSON returned by
`manifest(id, version)` in File → Open Registered Workspace.

Each revision is a regular format-4 viewer session. Imports convert local
references to absolute paths and verify the staged record before publication.
Keep the corresponding asset files unchanged and accessible. This database
does not copy image bytes or authenticate patient identity. Treat the entire
directory as sensitive, including paths, labels and annotations. The host
owns access controls, identity mapping, retention and backup.

### Native Patient tab

On Windows or macOS run
`cargo run -p ritk-snap --example opensdt_patient -- <private-directory>`
or call `ritk_snap::presentation::run_native_patient_viewer`. Add a registered
JSON workspace to create a numbered local record. Refresh discovers the
latest revision of each record. Previous and Next change the selection only.
Open verifies the selected revision before switching the viewer. Close an
ordinary editable study before loading a patient. An import creates a new
local ID even if the same manifest was imported previously. This entry point
has no patient demographic matching, planning or device controls.

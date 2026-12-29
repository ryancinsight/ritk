# Draft embedded subject document

The unpublished #1852 document stores one subject with the physical mappings from #1856.
On Unix and Windows use `create`, `replace`, `open_verified` and `amend`
for file publication (#1853). Raw `write` still requires a fresh private
sink. Discard on error and never truncate a committed file. Logical object
attestation (#1854) and stable diagnostic codes (#1855) remain separate.
This is an experimental schema for synthetic interchange. Standalone
ITK files use ritk-transform (#1606).

## Publication

* `create` refuses collisions. `replace` explicitly authorizes overwriting.
  `amend` pins and verifies the source before returning an in-memory edit.
  Modify it through `subject_mut()`, then consume it with `commit()`.
  Dropping the edit abandons it. Reopen after a conflict.
* Publication streams into a hidden Consus sibling. The writer checks
  the HDF5 extent and replays the validated model against the staged
  encoding with bounded scratch. It stores a physical SHA-256 checksum
  over every file byte with the contiguous u8[32] payload of
  `/commit_sha256` replaced by zeroes. Only after reading the stamp back
  does it request file sync, guard validation and publication.
* `open_verified` and `amend` require this seal and a reproducible encoding
  under the source draft. Raw `read` accepts existing drafts without checking a seal.
  Do not automatically migrate unverified files. This checksum detects
  damage. It supplies neither authentication nor a logical Merkle root.
* Follow the consus-io staged publication contract. Use a trusted directory
  on a local filesystem with cooperating writers. Restrict access to
  crash orphans. The replacement has fresh file permissions. The returned
  `Published` distinguishes successful sync, Windows file-only sync and
  a visible commit with failed directory sync. Never retry the latter
  as an unpublished write. Process termination tests cannot certify
  hardware power-loss durability.

## Contract

* `/meta` is a rank-one u8 UTF-8 JSON manifest, version `ritk-subject-draft-2`.
  It contains subject identity, named agents and grids, image and point references,
  and ordered transforms. Each grid binds a timepoint and a physical frame to
  dimensions, origin, spacing and direction. Lists preserve duplicate declarations
  until validation. IDs are case-sensitive ASCII letters, digits, underscores or
  hyphens, 1–128 bytes per namespace.
* `/images/<id>` is a tensor-order f32 array. `/points/<id>` is an N by D
  f64 physical point array linked to a grid and its annotating agent.
* `/transforms/<id>/<index>` holds a step, numbered from zero in application
  order. The manifest records from/to **grid IDs** which resolve the two frames.
  The steps are Translation (offset), Rigid (rotation and translation),
  Affine (homogeneous matrix), Displacement and Cubic. The last two have
  their own sampling grids and one f64 dataset per tensor-order component
  named 0 through D−1. Shapes and numeric types are checked before decoding.
  Numeric data is contiguous. The reader parses the original JSON geometry number tokens as finite f64 values.
  This preserves the writer’s round-trip decimals without changing f32 parsing in other crates.
* Physical points and origin use LPS x,y,z in mm. Shape, spacing and component
  planes follow z,y,x, with x fastest. Drop z in 2D. Direction rows are physical
  and columns are tensor axes. Components are physical displacements stored in
  reverse axis order. They are never rotated with the lattice. Cubic coefficients
  are supplied directly. The last cell includes the upper endpoint. Identity applies outside
  the complete cubic support. Dense fields retain either the native
  replicate boundary or ITK zero displacement outside the half-voxel bounds.
* Subject::read takes an aggregate decoded array budget in bytes. It includes
  the manifest, capped separately at 16 MiB. The budget does not include object
  overhead, parser scratch or file metadata. Readers retain all declared payloads.
  Subject::write borrows these buffers and streams them through Consus.
  The draft covers scalar f32 images and physical point annotations. Logical
  content addressing and inventory of undeclared paths remain separate.

The integration test in tests/embedded.rs constructs a complete synthetic example.

## Sealed draft migration

Re-encoding a draft 1 manifest as draft 2 changes its length and bytes even
if every numeric dataset is identical. Comparing that encoding to the original
would reject a valid seal. Skipping the comparison could admit noncanonical
metadata. Instead, verify the seal, decode under the original byte limit and
replay the same deterministic encoder with the source manifest layout.
Omit the fields absent from draft 1 only for this comparison. Check every byte
and the exact file length. A read or an abandoned edit never upgrades a file.
Use `amend` and commit the validated edit to publish draft 2, or `create`
at a new path to keep both versions. Corrupt and unsealed files fail verification.

The [migration test](tests/migration.rs) reads a 1,529-byte synthetic fixture
written by `Subject::create` at ab92ce433. It has two grids, a 2 × 3 × 5
image containing 0 through 29 and a translation by (0.5, −1.25, 3).
The test checks exact sample and point values, a dropped edit, an explicit
upgrade, insufficient read budget and a changed identity byte.

## Timepoints and curation

The writer emits draft 2. An old draft 1 file remains readable. Its timepoints
are inferred from grids and its history starts empty. Draft 2 requires a
timepoints array of ID and nullable label pairs and a history array.
An editor can declare a named timepoint before any grid. For compatibility
the first grid with a new timepoint ID creates an unnamed entry automatically.
Readers reject draft 2 grids referring to absent timepoints. Draft 1 readers
will reject draft 2 files.

History preserves insertion order. Each statement names an agent, an existing
typed target and an action. The type distinguishes images, points, mappings,
timepoints, grids and the whole subject. No statement overwrites a previous one.
This is a provenance record, with no claim of tamper evidence.

Catalog revision 1 in [codes.json](data/codes.json) defines the construction and
relationship diagnostics. Downcast an insertion error to Diagnostic for its
code, path and message. The reader uses the same insertion checks. Transport,
JSON syntax and HDF5 errors retain their existing sources. Reserve new codes
in a new revision and never reuse a code. Full validation levels and integrity
diagnostics belong to #1855 and #1854.

Each insertion counts just its new manifest entries and delimiters before
mutation, including implicit timepoints. This enforces the 16 MiB limit
without repeatedly serializing the document or copying numeric payloads.
The final encoder checks that the actual and accounted byte lengths agree.

The draft-2 edge flag `itk_dense_boundary` preserves ITK's identity rule
outside the dense displacement domain. Draft-1 uses replicated edges.

# Draft embedded subject document

The unpublished #1852 document stores one subject with the physical mappings from #1856.
The caller owns a fresh staging sink. Discard that sink on any write error. Never open
the destination for truncation. Atomic publication and amend (#1853), attestation
(#1854), and stable diagnostic codes (#1855) remain separate. This is an experimental
schema for synthetic interchange. Standalone ITK files use ritk-transform (#1606).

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
  the complete cubic support. Dense fields use the RITK
  replicate boundary, which can differ from ITK outside the field.
* Subject::read takes an aggregate decoded array budget in bytes. It includes
  the manifest, capped separately at 16 MiB. The budget does not include object
  overhead, parser scratch or file metadata. Readers retain all declared payloads.
  Subject::write borrows these buffers and streams them through Consus.
  The draft covers scalar f32 images and physical point annotations. Integrity
  verification and inventory of undeclared paths remain separate.

The integration test in tests/embedded.rs constructs a complete synthetic example.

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

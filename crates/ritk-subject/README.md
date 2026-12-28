# Draft embedded subject document

This unpublished slice of #1852 supplies the evaluation and persistence contract for #1856.
The caller owns a fresh staging sink. Discard that sink on any write error. Never open
the destination for truncation. Atomic publication and amend (#1853), attestation
(#1854), and stable diagnostic codes (#1855) remain separate. This is an experimental
schema for synthetic interchange. No standalone ITK file behavior changes (#1606).

## Contract

* `/meta` is a rank-one u8 UTF-8 JSON manifest, version `ritk-subject-draft-1`.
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
  The draft covers scalar f32 images and physical point annotations. It does
  not provide a general curation history, integrity verification or path inventory.

The integration test in tests/embedded.rs constructs a complete synthetic example.

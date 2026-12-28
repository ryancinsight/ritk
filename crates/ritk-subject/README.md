# Draft embedded subject document

This unpublished slice of #1852 supplies the evaluation and persistence contract for #1856.
On Unix and Windows use `create`, `replace`, `open_verified` and `amend`
for file publication (#1853). Raw `write` still requires a fresh private
sink. Discard on error and never truncate a committed file. Logical object
attestation (#1854) and stable diagnostic codes (#1855) remain separate.
This is an experimental schema for synthetic interchange. No standalone
ITK file behavior changes (#1606).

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
  under the current draft codec. A changed encoder may require explicit
  migration. Raw `read` accepts existing drafts without checking a seal.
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
  not provide a general curation history, logical content addressing or path inventory.

The integration test in tests/embedded.rs constructs a complete synthetic example.

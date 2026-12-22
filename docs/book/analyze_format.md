# Analyze 7.5 Format Boundary

Analyze 7.5 stores one logical dataset in two files with the same stem:

```text
brain.hdr   348-byte binary header
brain.img   contiguous binary voxel payload
```

The original format description is the
[Analyze 7.5 File Format specification](https://analyzedirect.com/documents/AD_AnalyzeImage75_File_Format.pdf),
especially the header organization and image-dimension definitions on pages
3–8. The header gives dimensions, scalar type, bit depth, spacing, and payload
offset. The payload contains no delimiters: its expected length follows from
the dimension product and bits per voxel.

## RITK's supported subset

RITK deliberately reads a narrow, unambiguous subset:

| Property | Accepted contract |
|---|---|
| Byte order | little-endian |
| Logical shape | one 3-D volume |
| Header | exactly 348 bytes |
| Scalar types | `u8`, `i16`, `i32`, `f32`, or `f64` |
| Returned voxels | `f32` |
| Payload offset | finite, non-negative whole-byte offset |
| Payload length | exactly offset plus declared voxel bytes |

Big-endian files, four-dimensional series, complex values, RGB values, and
negative per-image offsets are rejected with contextual errors. Rejecting an
unsupported variant is preferable to decoding it with the wrong byte order or
geometry.

The extensions are not sufficient format identification. A paired NIfTI-1
dataset uses `ni1\0` at header bytes 344–347 and commonly includes the four-byte
extension indicator after the shared 348-byte header. RITK reports that case as
paired NIfTI instead of decoding NIfTI affine fields as Analyze history fields.
Use the `.nii` single-file form with RITK's NIfTI reader. The
[NIfTI-1 FAQ](https://nifti.nimh.nih.gov/nifti-1/documentation/faq.html)
documents the shared pair layout and extension indicator; the
[SimpleITK I/O list](https://simpleitk.readthedocs.io/en/main/IO.html)
documents `NiftiImageIO` as the standard handler for these extensions.

The public API is backend-bound but format behavior is shared:

```rust,ignore
use coeus_core::SequentialBackend;
use ritk_analyze::{read_analyze, write_analyze};

let backend = SequentialBackend;
let image = read_analyze("brain.hdr", &backend)?;
write_analyze("copy.hdr", &image, &backend)?;
```

Passing `brain.img` to `read_analyze` is equivalent; the reader derives both
sibling paths from the stem.

## Axis order and byte order

The file describes dimensions as `[x, y, z]`. X varies fastest in the payload:

```text
file_index(x, y, z) = x + nx·y + nx·ny·z
```

RITK stores a three-dimensional image with shape `[z, y, x]` and the same
X-fastest flat order:

```text
ritk_index(z, y, x) = z·ny·nx + y·nx + x
```

The flat sequences are identical, so reading does not transpose or copy an
intermediate volume. The header spacing does require a semantic reorder:
file `[sx, sy, sz]` becomes RITK tensor-axis spacing `[sz, sy, sx]`.

## Scalar conversion and scaling

`datatype` selects the stored scalar and `bitpix` must match it. RITK checks
that pair before calculating payload bytes. Each stored value is converted to
`f32`; integer values outside binary32's exact integer range and finite `f64`
values can round under that explicit output contract.

The historical `funused1` field is used by several Analyze-derived writers as
an intensity scale. RITK applies a finite nonzero scale after scalar decoding;
zero means one. This convention is not uniform across every Analyze variant,
so a foreign pipeline should verify representative values rather than infer
calibration from the filename.

## Spatial metadata limits

Analyze `pixdim[1..3]` carries voxel spacing. Non-finite values are rejected;
legacy zero or negative spacing is normalized to unit spacing for compatibility.

That normalization deliberately differs from the NIfTI reader, which reports a
non-positive `pixdim` as a scoped spatial loss. NIfTI has `sform`/`qform`
alternatives and can still describe the volume when `pixdim` is unusable;
Analyze has no other spatial field, so a loss would leave the volume with no
geometry at all. Normalizing is the only outcome that returns an image, so the
divergence is a property of the formats rather than an inconsistency between
the readers.

The original header defines `originator` as ten history bytes, not a complete
world-space transform. RITK's writer uses the common five-`i16` convention and
stores the nearest voxel coordinates. The format has no direction matrix.
SPM, nibabel (`Spm99AnalyzeHeader`, `default_x_flip`), FSL and ITK's
SPM-flavour Analyze IO read a pair in the RAS affine `diag(-sx, sy, sz)` with
1-based voxel `originator` at world zero. RITK converts that to its LPS world
with `diag(-1, -1, 1)`, exactly as ritk-nifti converts a sform, so without a
sidecar the reader returns `ritk_analyze::analyze_direction()`: file X
advances `+x`, file Y `-y` and file Z `+z`, and voxel 0 sits at
`(-(o1 - 1)·sx, +(o2 - 1)·sy, -(o3 - 1)·sz)`. The MNI 2 mm template
(`originator = 46 64 37`) therefore has voxel 0 at LPS `(-90, 126, -72)`,
RAS `(90, -126, -72)`. Before ritk-analyze 0.7.0 file Y advanced `+y`, which
mirrored such images front to back (#1675).

SPM99/SPM2 and nibabel's `Spm99AnalyzeImage` solve both limits with a sidecar:
`<name>.mat`, a MATLAB file holding the full 4 × 4 voxel-to-world affine as
`mat` (RAS, shifted for 1-based voxels) and `M` (the same before SPM's default
left-right flip). Both RITK writers emit it, as a Level 4 MAT-file exactly as
nibabel does, plus `ritk_affine`, the 0-based affine that keeps an origin
between voxels bit-exact; both readers prefer it to the header, taking `mat`,
else `M`, as nibabel does, and an empty `.mat` leaves the header in force. An
origin between voxels, an origin beyond the `originator` range and an oblique
or sheared direction therefore read back exactly through SPM, nibabel and
RITK. The sidecar is read and written in the same frame as the header, so a
pair reads the same with or without its `.mat`, and the same as the image
saved as NIfTI by nibabel; its matrices hold no `-0.0`, so they match
nibabel's bit for bit. The header still holds the nearest whole-voxel approximation for readers
without sidecar support (FSL, ITK): the compute writer relabels the grid onto
the signed axis permutation of `analyze_direction()` nearest its direction, so
every voxel keeps its world point and a signed permutation, identity
included, lands exactly on the header's axes.

The [NIfTI-1 rationale](https://nifti.nimh.nih.gov/dfwg/presentations/nifti-1-rationale.html)
explains why NIfTI retained the 348-byte pair layout while adding explicit
coordinate-system semantics. Because both formats can use `.hdr` and `.img`,
select the reader from an authoritative source; extensions alone do not prove
which format is present.

## Bounded decoding and writing

Before allocating output, the reader validates signed dimensions, checked
voxel and byte products, datatype/bit-depth agreement, finite metadata, offset,
and exact file length. It then fallibly reserves the final `Vec<f32>` and
streams conversion through an 8 KiB fixed buffer. Peak decoder-owned storage is
therefore the returned `f32` volume plus constant scratch, not the complete
encoded payload plus the returned volume.

The writer validates dimensions, value count, checked byte size, finite spacing
representable in the header's `f32` fields and a direction with a
voxel-to-world affine before creating any file. Header spacing can round from
RITK's `f64` metadata to `f32` and the `originator` saturates at the `i16`
range; the sidecar keeps both exact. The writer streams little-endian voxel
bytes through an 8 KiB buffer, writes the sidecar, and publishes the header
last; it does not construct a second volume-sized byte vector.

## Failure behavior

Reading returns no partial image when any contract fails. Errors identify:

- invalid or unsupported dimensionality;
- unsupported endianness or scalar type;
- paired NIfTI presented through the ambiguous `.hdr`/`.img` extensions;
- mismatched `datatype` and `bitpix`;
- non-finite spacing, scaling, or offset;
- offset and byte-count overflow;
- truncated or trailing payload data;
- allocation, seek, read, or image-construction failure.

Writing rejects zero or oversized dimensions, storage/shape disagreement,
a direction that is not a signed axis permutation, and invalid spatial metadata before
creating output.
I/O failures remain visible with their source chain.

## Checked conversion matrix

Each row maps one Analyze pair property to the observable RITK behavior, the
representable-or-lossy verdict, and the value test that pins it. Tests are
identified as `path::test` relative to `repos/ritk`; run them with
`cargo test -p ritk-analyze` (and `-p ritk-io` for the dispatch row).

| Property | RITK behavior | Typed verdict | Value test |
|---|---|---|---|
| Pair atomicity — preflight | Validation runs before any file is created; a rejected write leaves no `.hdr`, `.img` or `.mat`. | consistent pair, or no destination | `crates/ritk-analyze/src/writer.rs::writer_rejects_invalid_input_before_creating_files`, `...::writer_rejects_a_degenerate_direction_before_creating_files` |
| Pair atomicity — commit order | The `.img` payload is written and flushed first, then the `.mat` sidecar; the `.hdr` is published last and is the commit marker. A failure after the payload leaves an inert orphan `.img`, never a header without its payload. | consistent pair, or orphan payload (recovery: re-run the write) | `crates/ritk-analyze/src/tests.rs::analyze_writer_publishes_the_header_only_after_the_payload` |
| Overwrite behavior | A write to an existing stem replaces both files; the `.img` is truncated to the new volume rather than appended to. | last write wins | `crates/ritk-analyze/src/tests.rs::analyze_writer_overwrites_an_existing_pair` |
| Scalar types — read | `u8` (2), `i16` (4), `i32` (8), `f32` (16), `f64` (64) decode to `f32`; `bitpix` must equal the datatype width; other codes are rejected before allocation. | narrowing to `f32`; `u16`/`u32`/`i64`/`u64` unrepresentable | `crates/ritk-analyze/src/tests.rs::analyze_reader_decodes_every_supported_scalar_with_scale`, `...::analyze_reader_rejects_invalid_geometry_and_bit_depth_before_allocation` |
| Scalar types — write | Emits `DT_FLOAT` (16) only. | `f32` → stored `f32` is exact | `crates/ritk-analyze/src/tests.rs::analyze_roundtrip_preserves_shape_spacing_origin_and_values` |
| Intensity scale | `funused1` (`0 → 1`) multiplies every decoded voxel; a non-finite value is rejected. | linear calibration folded into samples | `crates/ritk-analyze/src/tests.rs::analyze_reader_decodes_every_supported_scalar_with_scale`, `...::analyze_reader_rejects_non_finite_metadata_and_invalid_offsets` |
| Byte order — read | Little-endian only; a big-endian header is identified by name and rejected, not reported as corruption. | big-endian unrepresentable | `crates/ritk-analyze/src/tests.rs::analyze_reader_rejects_invalid_geometry_and_bit_depth_before_allocation` (asserts `"big-endian"`) |
| Byte order — write | Emits little-endian header fields and little-endian `f32` payload; output is byte-stable for a fixed logical image. | deterministic | `crates/ritk-analyze/src/tests.rs::analyze_writer_output_is_byte_stable_for_native_image` |
| Spacing | File `pixdim[1..3] = [sx, sy, sz]` is reversed to RITK tensor-axis `[sz, sy, sx]`; the writer reverses the relabeled grid's spacing back. | exact through the `.mat` sidecar; header `pixdim` rounds to `f32` | `crates/ritk-analyze/src/tests.rs::analyze_writer_emits_pixdim_in_file_axis_order`, `...::analyze_roundtrip_preserves_shape_spacing_origin_and_values` |
| Spacing — legacy zero/negative | Non-finite spacing is rejected; `pixdim ≤ 0` falls back to unit spacing. The fallback is load-bearing: without it a legacy file panics in `Spacing::new`. | normalized to 1.0 mm | `crates/ritk-analyze/src/tests.rs::analyze_reader_falls_back_to_unit_spacing_for_non_positive_pixdim` |
| Origin | Read from the `.mat` sidecar when present, else as `-(originator[i] - 1) × step[i]` with LPS steps `(sx, -sy, sz)`. The writer stores it exactly in the sidecar and as the nearest `i16` voxel in `originator`, saturated at the field range and moved one voxel off the all-zero "unset" value. | exact through the sidecar; header quantized to the nearest voxel | `crates/ritk-analyze/src/tests/spm_mat.rs::an_off_grid_origin_round_trips_through_the_compute_writer`, `...::an_origin_beyond_the_originator_range_saturates_the_header`, `crates/ritk-analyze/src/tests/spm_originator.rs::origin_rounding_to_an_unset_originator_moves_one_axis` |
| SPM `.mat` sidecar | Found as `<name>.mat`, or `<NAME>.MAT` beside an upper-case `<NAME>.HDR` (SPM `read_extras`); every pair member follows the case of the given extension. Read: `mat`, else `M` with the x-flip, Level 4 or Level 5 (v6, or v7 with compressed elements), either byte order; empty means absent; neither variable, a non-affine matrix or an unreadable file is an error. Written: `M`, `mat` and `ritk_affine`, little-endian Level 4. | nibabel/SPM parity | `crates/ritk-analyze/src/tests/spm_mat.rs::a_nibabel_sidecar_overrides_the_header`, `...::empty_and_invalid_sidecars`, `crates/ritk-analyze/src/tests/spm_mat_guard.rs`, `crates/ritk-analyze/src/tests/upper_case.rs` |
| Direction | The header has no direction field; its axes are SPM's default frame. The reader returns the sidecar's direction, else `analyze_direction()`; the writer relabels the grid onto the nearest signed axis permutation of it and writes the exact direction to the sidecar. | world points exact for every signed permutation in the header, and for oblique directions through the sidecar | `crates/ritk-analyze/src/tests/axes.rs::a_hand_built_analyze_axes_advance_their_world_axes`, `...::every_signed_permutation_round_trips_world_positions`, `...::an_identity_image_writes_its_depth_axis_as_file_x`, `crates/ritk-analyze/src/tests/spm_mat.rs::an_oblique_image_round_trips_through_the_sidecar` |
| Frame parity | One geometry as NIfTI (sform), as a header-only pair and as a pair with a nibabel `.mat` puts each voxel at the same LPS point. | nibabel/SPM/FSL/ITK parity | `crates/ritk-analyze/src/tests/frame.rs::nifti_and_analyze_with_and_without_a_sidecar_agree` |
| Payload length and offset | `vox_offset` must be a finite non-negative whole byte count; the `.img` length must equal `vox_offset + voxel_count × width`. | exact | `crates/ritk-analyze/src/tests.rs::analyze_reader_requires_exact_payload_and_honors_offset`, `...::analyze_reader_rejects_non_finite_metadata_and_invalid_offsets` |
| Format identification | A paired NIfTI-1 (`ni1\0`) header is reported as NIfTI rather than decoded as Analyze. | routed to the NIfTI reader | `crates/ritk-analyze/src/tests.rs::analyze_reader_identifies_paired_nifti_header` |
| Dispatch contract | `ritk-io`'s `AnalyzeReader`/`AnalyzeWriter` round-trip a `[2, 3, 4]` volume under `SpatialFidelity::SpmAnalyze`. | shared contract parity | `crates/ritk-io/src/format/tests_native_readers.rs::native_analyze_writer_reader_contract_round_trips` |

A round trip alone cannot prove the axis order, because a self-consistent
transposition would pass it. `analyze_writer_emits_pixdim_in_file_axis_order`
therefore reads the raw header bytes at offsets 80, 84, and 88 and pins
`pixdim[1..3] = [3.75, 2.5, 1.25]` for core spacing `[1.25, 2.5, 3.75]`.

### Stored conversion preflight

The stored-series writer checks that decoding the prepared `.mat` sidecar
recovers the source spacing and origin exactly, so an origin between voxels or
a spacing outside binary32 is written rather than refused. The direction must
be `analyze_direction()`, because stored samples are not relabeled, and the
intensity scale must be exactly representable as binary32. A rejected write
leaves every destination file intact.
[Header precision tests](../../crates/ritk-analyze/src/stored_series/tests/precision.rs)

## Next

The [Analyze round-trip example](examples/analyze_roundtrip.md) uses a shared
display scale and a separate absolute-difference panel so visual similarity is
not mistaken for proof of equality.

# ritk-nifti

NIfTI-1 and NIfTI-2 image I/O for RITK. Read and write volumes, series and
label maps as single files (`.nii`) or paired files (`.hdr` and `.img`),
with optional gzip compression.

## Stored documents

`NiftiDocument` validates and preserves the original bytes for all ten fixed-
width scalar datatypes: `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`,
`f32`, and `f64`. It keeps integer values and IEEE 754 bit patterns unchanged
when transcoding between `.nii` and `.nii.gz`. The image convenience readers
decode all ten types into `f32`. This can round large integers and binary64
samples. Use `to_stored_series` for exact typed values. Image calibration uses
a fused binary64 multiply-add before narrowing. Zero or nonfinite slope disables
both coefficients. Label reads ignore scaling and retain the existing `u32`
label contract, rejecting Int8, Int64, Uint64 and Float64 inputs.

```rust,no_run
use ritk_nifti::{NiftiDocument, NiftiDocumentError};

fn inspect(path: &str) -> Result<(), NiftiDocumentError> {
    let document = NiftiDocument::read(path)?;
    let sample_bytes = document.sample_bytes();
    let sample_width = usize::from(document.header().bits_per_sample / 8);
    assert_eq!(sample_bytes.len() % sample_width, 0);
    Ok(())
}
```

See the [NIfTI format manual](https://github.com/ryancinsight/ritk/blob/main/docs/book/nifti_format.md)
and [API reference](https://docs.rs/ritk-nifti/latest/ritk_nifti/).

## Header fields and extensions

`read_nifti_with_metadata` returns the image and a `NiftiMetadata` with every
header field the image does not carry (intent, `descrip`, `aux_file`, display
range, `dim_info`, slice timing, units, transform codes, `pixdim[4..=7]`) and
the header extensions. `write_nifti_with_metadata` writes them back; an
unchanged grid keeps its qform and sform exactly. Ranks 1–7 are read; the
`f32` image readers refuse axes past `dim[4]` with `NiftiRankError`.

```rust,no_run
use coeus_core::SequentialBackend;
use ritk_nifti::{read_nifti_with_metadata, write_nifti_with_metadata, NiftiText};

fn relabel(input: &str, output: &str) -> anyhow::Result<()> {
    let (image, mut metadata) = read_nifti_with_metadata(input, &SequentialBackend)?;
    metadata.annotations.descrip = NiftiText::new("smoothed by ritk")?;
    write_nifti_with_metadata(output, &image, &metadata, &SequentialBackend)
}
```

### Extension payload access (0.7.0)

`NiftiDocument` retains a single immutable byte stream. Extension payloads
are views of that stream, and cloning a document shares the stream. Cloning
its metadata or an extension makes a detached copy of only the payloads,
so metadata can outlive the document without retaining its voxel buffer.

The former public `NiftiExtension::data` vector is now accessed with
`data()` for an exact byte slice, `data_mut()` to edit or resize, and
`replace_data(Vec::new())` to replace without copying old bytes.
`NiftiExtension::new(code, vec)` remains available. Metadata extension
order and the public code are editable as before. A 64 MiB budget bounds
extension **descriptors**, not payload bytes, for hostile streams with
millions of empty blocks.

## Converting stored samples

`NiftiDocument::from_stored_series` builds a NIfTI-1 or NIfTI-2 document from
RITK's shared stored-value model. It preserves each supported scalar sample's
bits while encoding the payload in NIfTI's little-endian order. The caller
provides the source-format identifier and any scoped source metadata losses
that the shared model cannot carry; preparation rejects reported losses and
target-incompatible series before a destination path is opened.

```rust
use ritk_codecs::SampleBuffer;
use ritk_image::ImageMetadata;
use ritk_image_io::{IntensityCalibration, SeriesAxis, StoredSeries, StoredVolume};
use ritk_nifti::{NiftiDocument, NiftiVersion};
use ritk_spatial::CoordinateMap;

fn make_document() -> Result<(), Box<dyn std::error::Error>> {
    let volume = StoredVolume::new(
        [1, 1, 2],
        SampleBuffer::from_samples(vec![12_i16, 34]),
        ImageMetadata::default(),
        CoordinateMap::Cartesian,
        IntensityCalibration::Identity,
    )?;
    let series = StoredSeries::new(vec![volume], SeriesAxis::SingleVolume)?;
    let document =
        NiftiDocument::from_stored_series("nrrd", &series, NiftiVersion::Two, [])?;
    assert_eq!(document.header().dimensions, [3, 2, 1, 1, 1, 1, 1, 1]);
    Ok(())
}
```

NIfTI-1 stores spatial and scaling fields as 32-bit floats; construction
rejects an affine that becomes singular after this narrowing. NIfTI-2 stores
them as 64-bit floats. Both versions store voxel samples without converting
their scalar type. A singleton ordered acquisition axis remains rank 4.

## API roles

- [`NiftiDocument`] and [`transcode_nifti_document`] validate and transport a
  complete single-file document without rewriting its uncompressed bytes.
- [`read_nifti`] and [`read_nifti_from_bytes`] read one supported image volume.
- [`read_nifti_series`] and [`read_nifti_series_from_bytes`] read ordered
  acquisition volumes.
- [`read_nifti_labels`] reads a label map as `u32` values.
- [`write_nifti`] and [`write_nifti2`] write one image volume.
- [`write_nifti_series`] and [`write_nifti2_series`] write acquisition volumes.
- [`NiftiDocument::from_stored_series`] constructs a document from shared
  typed samples, geometry, calibration, and acquisition-axis metadata.
- [`write_nifti_labels`] and [`write_nifti2_labels`] write label maps.

## Paired files

Pass either member to a path-based reader. It checks for the same compression
first. A fallback requires one unambiguous header and image. The
`ni1` or `ni2` magic distinguishes these files from Analyze 7.5, which belongs
to `ritk-analyze`. Byte-only readers require a complete single-file stream.

A writer given `scan.hdr` or `scan.img` creates both files. Append `.gz` to
compress both, or use `document.write_pair("scan.hdr.gz", "scan.img")` for
mixed compression. Ordinary writes remain create-only. To replace an existing
pair with a validated document, supply both existing filenames explicitly.

```rust,no_run
use ritk_nifti::NiftiDocument;
# fn update() -> anyhow::Result<()> {
let next = NiftiDocument::read("revised.nii.gz")?;
next.replace_pair("scan.hdr.gz", "scan.img")?;
# Ok(())
# }
```

Replacement requires a valid pair of regular files with unambiguous names.
Writers stage and sync both files, move the previous header out of view,
save the old image and install the new image before publishing its header.
RITK readers take a shared lock and writers take an exclusive lock. Keep the
empty `scan.ritk-pair-lock` file in place. Imported pairs remain readable in
read-only directories without a lock file.

After a process interruption, call
`NiftiDocument::recover_pair("scan.hdr.gz", "scan.img")` with the exact
destination names. This restores the previous pair before the header commit,
or keeps the new pair after it. Recovery may be repeated. Inconsistent files
require inspection. Keep the `scan.ritk-pair-txn` directory and its backups
intact until recovery succeeds.

Use a trusted directory on a filesystem supporting file locks and local
renames. Two independent filenames cannot change atomically for other
software. Close external readers such as NiBabel and exclude external
writers during publication and recovery. The recovery guarantee covers
process interruption. It does not cover power loss or storage failure.

`NiftiDocument` normalizes paired input to single-file framing in memory.
Its voxel offset refers to that stream. The reader skips the pair's declared
offset in the decompressed image. Pair output starts at zero and preserves
stored bytes, byte order and header extensions. Image prefix padding and the
absence of an optional four-byte extension indicator are not retained.

## Spatial conventions

RITK tensors use `[Z, Y, X]` with LPS physical coordinates; NIfTI stores
`[X, Y, Z]` with RAS affines. Image APIs perform the axis and coordinate
conversion. A rank-3 file is one volume; rank-4 input is an ordered acquisition
series and single-volume readers reject multiple volumes.

An internal affine maps `[depth, row, column]` to LPS. NIfTI affine columns map
`[x, y, z]` to RAS, so the writer reorders the internal columns and changes
the first two physical axes from LPS to RAS at the format boundary.

## Differential tests

Install `nibabel==5.3.2` and `numpy==2.2.6` for Python 3.12 and run
`cargo test --locked -p ritk-nifti --test nibabel -- --ignored --nocapture`.
The hosted NIfTI workflow runs this explicitly. It compares decoded grids and
pixels, stored samples and calibration, document bytes including extensions,
and independently loaded image and label outputs. Both paired versions
include a 4D voxel comparison.

Malformed qforms have separate expectations. The image reader follows
`nifti_clib` by taking the sign of finite qfac and replacing nonpositive
spacings with one. NiBabel repairs invalid qfac to positive one and takes
absolute values of negative spacings. A valid active sform takes precedence.

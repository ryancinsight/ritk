These synthetic MINC2 files (no clinical data) were written by libhdf5 1.10.10
through `generate.py`, which calls the same libhdf5 entry points libminc uses
for a compressed image: `H5Pset_chunk` and `H5Pset_deflate` on the dataset
creation property list (`micreate_volume_image` in libminc
`libsrc2/volume.c`). They carry libhdf5's own superblock, v1 object headers,
symbol-table groups and v1 B-tree chunk index.

| File | Shape | Chunks | Filter |
|---|---|---|---|
| `chunked.mnc` | 4 × 6 × 40 | 2 × 3 × 20 | none |
| `chunked-deflate.mnc` | 4 × 6 × 40 | 2 × 3 × 20 | deflate 4 |
| `chunked-deflate-edge.mnc` | 3 × 9 × 41 | 2 × 5 × 21 (partial edge chunks) | deflate 4 |

The `int16` voxels are `index * 7 % 101` with `valid_range` [0, 100] and
per-slice `image-min` / `image-max` datasets, chunked the same way. The tests
in `src/tests_storage.rs` compare each file with the same volume written
contiguous by consus-hdf5 (`src/scaled_fixture.rs`).

Run `python3 -I generate.py <output-dir>` on a host with
`libhdf5_serial.so.103`. libhdf5 is a fixture generator only, not a RITK build
or runtime dependency. Object modification times make regenerated files differ
byte for byte, not in content.

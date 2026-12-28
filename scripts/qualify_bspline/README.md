# Transform qualification

Run in a fresh build directory at the RITK root with the Rust wasm32-unknown-unknown target installed.
Python 3.12 or later needs SimpleITK, Playwright with a Chromium installation, h5py and NumPy.
Set CHROMIUM to a headless Chromium executable if using a separate installation.

```bash
set -e
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo test --locked -p ritk-transform -p ritk-subject --tests
cargo test --locked -p ritk-interpolation --lib -- --include-ignored
cargo build --locked -p ritk-transform -p ritk-subject --release
cargo build --locked -p ritk-transform -p ritk-subject --release --target wasm32-unknown-unknown
bash scripts/qualify_bspline/build.sh
python scripts/qualify_bspline/storage.py
for run in 1 2 3; do
  "$CARGO_TARGET_DIR/probe"
  python scripts/qualify_bspline/verify.py
done
```

Each process rebuilds the synthetic fixtures. Mode 0 is a rotated 6×7×8 cubic
lattice. Mode 1 applies a nonidentity affine and a varying displacement before it.
Both platforms reload the mode 1 chain from a Consus subject, check 1,024 points bitwise and use that reloaded chain for the oracle and timing. Mode 2 exercises a 64³ cubic lattice. Mode 3 covers a 2D lattice, including ULP
boundary probes. SimpleITK consumes physical x,y,z coefficient blocks and the
reverse composite queue. RITK consumes tensor-order blocks and application order.
The maximum Euclidean error must stay below 1e-11 mm in each oracle mode (0,1,3).
A separate Rust test requires exact output bits across embedded round trips.

Mode 0–2 timings use the same Rust loop with one warm-up then eleven timed
batches of 200,000 points, including point generation and checksum reduction.
Report every sample. The browser instantiates the raw Rust module. Unused host
function imports trap if called. This measures the evaluation loop, excluding
startup, JS marshalling per point, file IO and rendering. No memory growth is
allowed after warm-up. The native global allocator tracks requested heap sizes,
excluding stack, allocator overhead and OS caches. Measurement code stays
outside the workspace libraries. The native storage probe links release-profile
libraries, writes to fresh scratch files and checks size-scaled allocation bounds.

#!/usr/bin/env bash
# Exercise the executable that will ship, including the post-link icon or
# bundle signature. Keep the open acquisition outside all artifact folders.
set -euo pipefail
app=${1:?expected packaged executable}
scratch=$(mktemp -d .pmod.XXXXXXXX)
trap 'rm -rf "$scratch"' EXIT
archive=$scratch/study.zip

# Fetch while the existing native suite compiles its fixture writer. Reuse
# the same locked debug dependency graph for the independent reader probe.
bash scripts/qualify_pet/pmod/download.sh "$archive" &
fetch=$!
status=0
python scripts/metis_synthetic.py --native "$app" || status=$?
wait "$fetch"
if [[ "$status" != 0 ]]; then exit "$status"; fi

cargo build --locked -p ritk-snap --example qualify_pmod
probe="${CARGO_TARGET_DIR:-target}/debug/examples/qualify_pmod"
if [[ "$RUNNER_OS" == Windows ]]; then probe+=.exe; fi
# Exact refusal text excludes optional Rust backtraces. All diagnostics
# remain on stderr. Only the two aggregate outcomes go to the job log.
RUST_BACKTRACE=0 RUST_LIB_BACKTRACE=0 python scripts/qualify_pet/pmod/verify.py \
    "$app" "$probe" "$archive"

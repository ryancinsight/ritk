#!/usr/bin/env bash
set -euo pipefail
# Run from workspace root, optionally specifying CARGO_TARGET_DIR.
out=${CARGO_TARGET_DIR:-target}
src=scripts/qualify_bspline/probe.rs
for arch in native wasm32-unknown-unknown; do
    opts=()
    if [[ $arch == native ]]; then
        dir=$out/release
        opts+=(-o "$out/probe")
    else
        dir=$out/$arch/release
        opts+=(-L dependency="$out/release/deps" --target "$arch" --crate-type=cdylib -o "$out/probe.wasm")
        if [[ -n ${WASM_SYSROOT:-} ]]; then opts+=(--sysroot "$WASM_SYSROOT"); fi
    fi
    io=("$dir"/deps/libconsus_io-*.rlib)
    spatial=("$dir"/deps/libritk_spatial-*.rlib)
    [[ ${#spatial[@]} == 1 && ${#io[@]} == 1 ]] || { echo "Use a clean target directory"; exit 1; }
    rustc -O --edition 2024 "$src" -L dependency="$dir/deps" --extern ritk_subject="$dir/libritk_subject.rlib" --extern consus_io="${io[0]}" --extern ritk_transform="$dir/libritk_transform.rlib" --extern ritk_spatial="${spatial[0]}" "${opts[@]}"
done

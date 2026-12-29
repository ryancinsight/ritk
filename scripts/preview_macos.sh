#!/usr/bin/env bash
# Run on a fresh Apple silicon runner with both pinned checkouts.
set -euo pipefail
[[ $(uname -m) == arm64 ]]
cd -P ritk
version=$(python3 scripts/preview_identity.py)
cargo build --locked --release --manifest-path ../metis/Cargo.toml -p metis-cli
mkdir package
(
    # Warm the same target and flags as the packager's bounded Cargo build.
    export CARGO_BUILD_TARGET=aarch64-apple-darwin
    export RUSTFLAGS="--remap-path-prefix=$HOME=/build --remap-path-prefix=$PWD=/src/ritk"
    cargo build --release --locked --target "$CARGO_BUILD_TARGET" -p ritk-snap --bin asterslice
    ../metis/target/release/metis package "$PWD/metis.json" "$PWD/package/mac"
)
bundle=AsterSlice.app
mv package/mac/org.ritk.snap.app "$bundle"
executable=$bundle/Contents/MacOS/asterslice
[[ $(jq -er '.application.version' package/mac/inventory.json) == "$version" ]]
expected=$(jq -er '.files | select(length == 1 and .[0].destination == "asterslice") | .[0].sha256' package/mac/inventory.json)
[[ $(shasum -a 256 "$executable" | cut -d' ' -f1) == "$expected" ]]
plutil -insert NSHighResolutionCapable -bool YES "$bundle/Contents/Info.plist"
codesign --force --sign - --timestamp=none "$bundle"
ditto -c -k --norsrc --keepParent "$bundle" macos-arm64.zip
ditto -x -k macos-arm64.zip extracted
codesign --verify --deep --strict "extracted/$bundle"
codesign --display --verbose=4 "extracted/$bundle" 2>&1 | grep -Fx 'Signature=adhoc'
check="extracted/$executable"
[[ $(lipo -archs "$check") == arm64 ]]
[[ $(plutil -extract CFBundleShortVersionString raw "extracted/$bundle/Contents/Info.plist") == "$version" ]]
[[ $("$check" --version) == "asterslice $version" ]]
cmp "$executable" "$check"
python3 scripts/metis_synthetic.py --native "$check"

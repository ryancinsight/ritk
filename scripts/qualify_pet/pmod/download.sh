#!/usr/bin/env bash
# Fetch only the archive pinned by verify.py. Both consumers check SHA-256
# before extraction. A partial archive must never be reported as success.
set -eu
destination=${1:?destination required}
archive=$(mktemp "${destination}.part.XXXXXX")
trap 'rm -f "$archive"' EXIT
url=https://zenodo.org/api/records/3968290/files/BF4FDGrat0121.zip/content
size=461018269
for seconds in 600 300 300; do
    if curl --fail --location --silent --show-error --connect-timeout 20 \
            --speed-limit 16384 --speed-time 60 --max-time "$seconds" \
            --max-filesize "$size" --continue-at - --output "$archive" "$url"; then
        if [[ $(wc -c < "$archive") -eq $size ]]; then
            mv -f "$archive" "$destination"
            exit 0
        fi
    else
        status=$?
        # A mirror without HTTP Range support needs a fresh transfer.
        if [[ $status -eq 33 ]]; then
            : > "$archive"
        fi
    fi
done
echo 'PMOD archive transfer incomplete' >&2
exit 1

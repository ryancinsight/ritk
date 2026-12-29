#!/usr/bin/env bash
# A disposable desktop is required. X11 and Wayland share no clients.
set -euo pipefail
[[ ${RUNNER_ENVIRONMENT:-} == github-hosted && $# == 2 && -x $1 ]] || exit 2
unset DISPLAY WAYLAND_DISPLAY WAYLAND_SOCKET SWAYSOCK WINIT_UNIX_BACKEND
runtime=$(mktemp -d)
export XDG_RUNTIME_DIR=$runtime
export GSETTINGS_BACKEND=memory
cleanup() {
    local status=$?
    if [[ -n ${compositor:-} ]]; then
        kill "$compositor" || true
        wait "$compositor" || true
    fi
    if (( status != 0 )); then tail -25 "$runtime/sway.log" >&2 || true; fi
    rm -rf "$runtime"
}
trap cleanup EXIT

timeout 120 dbus-run-session -- xvfb-run -a -s '-screen 0 1600x1200x24' bash -eu -c '
    openbox >"$XDG_RUNTIME_DIR/manager.log" 2>&1 &
    manager=$!
    trap "kill $manager" EXIT
    until wmctrl -m >/dev/null 2>&1; do kill -0 "$manager"; sleep .1; done
    python scripts/asterslice_desktop/verify.py x11 "$1" "$2"
    /usr/bin/python3 scripts/native_picker_smoke.py --desktop x11
' bash "$1" "$2"
cat > "$runtime/sway.conf" <<'CONF'
xwayland disable
default_border none
seat seat0 fallback true
output * mode 1280x800
CONF
WLR_BACKENDS=headless WLR_RENDERER=pixman WLR_LIBINPUT_NO_DEVICES=1 \
    sway -c "$runtime/sway.conf" >"$runtime/sway.log" 2>&1 &
compositor=$!
deadline=$((SECONDS + 10))
until WAYLAND_DISPLAY=$(find "$runtime" -type s -name 'wayland-*' -print -quit) &&
      SWAYSOCK=$(find "$runtime" -type s -name 'sway-ipc*' -print -quit) &&
      [[ -S $WAYLAND_DISPLAY && -S $SWAYSOCK ]]; do
    kill -0 "$compositor" && (( SECONDS < deadline )) || exit 1
    sleep .1
done
export WAYLAND_DISPLAY SWAYSOCK
timeout 120 dbus-run-session -- python scripts/asterslice_desktop/verify.py wayland "$1" "$2"
timeout 120 dbus-run-session -- /usr/bin/python3 scripts/native_picker_smoke.py --desktop wayland

"""Exercise real AsterSlice picker actions in an isolated desktop session.

Run after cargo test --locked -p ritk-snap --lib --no-run. Each mode launches
one bounded test process. Only its own dialog may receive a cancellation.
Linux requires a fresh D-Bus session and AT-SPI. macOS requires existing
Accessibility permission and never asks to change it.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
TEST = "presentation::native_session::dialog::tests::pending_import_cancellation_preserves_both_sources"


def test_binary():
    result = subprocess.run(["cargo", "test", "--locked", "-p", "ritk-snap", "--lib",
                             "--no-run", "--message-format=json"], cwd=ROOT,
                            capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise RuntimeError(result.stderr)
    binaries = []
    for line in result.stdout.splitlines():
        message = json.loads(line)
        if (message["reason"] == "compiler-artifact" and message.get("executable")
                and message["target"]["name"] == "ritk_snap" and message["profile"]["test"]):
            binaries.append(Path(message["executable"]).resolve(strict=True))
    if len(binaries) != 1:
        raise RuntimeError(f"expected one built ritk_snap test binary, got {binaries}")
    return binaries[0]


def cancel_windows(test):
    """Post WM_CLOSE only to the test's single Win32 common dialog."""
    import ctypes as c
    from ctypes import wintypes as w

    ui = c.WinDLL("user32", use_last_error=True)
    callback = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    ui.EnumWindows.argtypes = [callback, w.LPARAM]
    ui.EnumWindows.restype = w.BOOL
    ui.GetWindowThreadProcessId.argtypes = [w.HWND, c.POINTER(w.DWORD)]
    ui.GetWindowThreadProcessId.restype = w.DWORD
    ui.IsWindowVisible.argtypes = [w.HWND]
    ui.IsWindowVisible.restype = w.BOOL
    ui.GetClassNameW.argtypes = [w.HWND, w.LPWSTR, c.c_int]
    ui.GetClassNameW.restype = c.c_int
    ui.PostMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    ui.PostMessageW.restype = w.BOOL

    def owned(hwnd):
        pid = w.DWORD()
        ui.GetWindowThreadProcessId(hwnd, c.byref(pid))
        if pid.value != test.pid or not ui.IsWindowVisible(hwnd):
            return False
        name = c.create_unicode_buffer(64)
        return ui.GetClassNameW(hwnd, name, len(name)) and name.value == "#32770"

    @callback
    def visit(hwnd, _):
        if owned(hwnd):
            dialogs.append(hwnd)
        return True

    deadline = time.monotonic() + 20
    while test.poll() is None and time.monotonic() < deadline:
        dialogs = []
        if not ui.EnumWindows(visit, 0):
            raise c.WinError(c.get_last_error())
        if len(dialogs) == 1 and test.poll() is None and owned(dialogs[0]):
            if not ui.PostMessageW(dialogs[0], 0x0010, 0, 0):
                raise c.WinError(c.get_last_error())
            print(f"Sent WM_CLOSE to test {test.pid} common dialog", flush=True)
            return
        time.sleep(0.08)
    raise RuntimeError("no single visible Win32 common dialog owned by the test")


def zenity_child(test, mode):
    """Inspect only the spawned test's children, including libtest worker threads."""
    children = set()
    for path in Path(f"/proc/{test.pid}/task").glob("*/children"):
        try:
            children.update(int(pid) for pid in path.read_text().split())
        except FileNotFoundError:
            continue
    if len(children) != 1:
        return None
    pid = children.pop()
    root = Path(f"/proc/{pid}")
    try:
        if (root / "exe").resolve(strict=True) != Path(shutil.which("zenity")).resolve(strict=True):
            return None
        args = (root / "cmdline").read_bytes().split(b"\x00")
    except FileNotFoundError:
        return None
    if b"--file-selection" not in args or (b"--directory" in args) != (mode == "folder"):
        raise RuntimeError("unexpected Zenity selection mode")
    return pid


def cancel_zenity(test, mode):
    """Invoke the owned GTK Cancel action without global input or focus changes."""
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi, GLib

    Atspi.init()
    Atspi.set_timeout(1000, 2000)
    desktop = Atspi.get_desktop(0)
    context = GLib.MainContext.default()

    def children(node):
        for index in range(node.get_child_count()):
            child = node.get_child_at_index(index)
            if child is not None:
                yield child

    def buttons(pid):
        result = []
        pending = []
        for app in children(desktop):
            try:
                if app.get_process_id() == pid:
                    pending.append(app)
            except GLib.Error:
                continue  # The previous chooser may have just exited.
        while pending:
            if time.monotonic() >= deadline:
                raise TimeoutError("AT-SPI dialog lookup timed out")
            node = pending.pop()
            if node.get_process_id() != pid:
                continue
            role = node.get_role()
            if role == Atspi.Role.PUSH_BUTTON and node.get_name() == "Cancel":
                if node.get_state_set().contains(Atspi.StateType.SENSITIVE):
                    result.append(node)
            elif role not in (Atspi.Role.TABLE, Atspi.Role.TREE, Atspi.Role.TREE_TABLE, Atspi.Role.LIST):
                pending.extend(children(node))
        return result

    deadline = time.monotonic() + 20
    while test.poll() is None and time.monotonic() < deadline:
        # Flush GTK registrations and removals between the two processes.
        for _ in range(32):
            if not context.iteration(False):
                break
        pid = zenity_child(test, mode)
        try:
            candidates = buttons(pid) if pid else []
        except GLib.Error:
            candidates = []  # Registration may precede the accessible tree.
        if len(candidates) == 1 and pid == zenity_child(test, mode):
            target = candidates[0]
            action = target.get_action_iface()
            if (action is not None and action.get_n_actions() == 1
                    and target.get_process_id() == pid and test.poll() is None):
                if not action.do_action(0):
                    raise RuntimeError("owned Zenity Cancel action failed")
                print(f"Invoked AT-SPI Cancel on Zenity {pid} for test {test.pid}", flush=True)
                return
        time.sleep(0.08)
    raise RuntimeError(f"no single enabled Cancel control for the test's {mode} chooser")


def exercise(binary, mode, directory, helper=None):
    environment = dict(os.environ, RITK_PICKER_SMOKE=mode)
    if sys.platform == "linux":
        environment.update(HOME=str(directory), XDG_CONFIG_HOME=str(directory / "config"),
                           XDG_CACHE_HOME=str(directory / "cache"), XDG_DATA_HOME=str(directory / "data"),
                           GTK_A11Y="atspi", GTK_USE_PORTAL="0", LC_ALL="C.UTF-8")
        if mode == "missing":
            environment["PATH"] = str(directory / "absent")
        if mode == "display":
            environment.update(GDK_BACKEND="x11", DISPLAY="")
            environment.pop("WAYLAND_DISPLAY", None)
    args = [binary, "--exact", TEST, "--test-threads=1", "--color", "never"]
    with tempfile.TemporaryFile(mode="w+b") as log:
        test = subprocess.Popen(args, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=os.name != "nt")
        try:
            if mode in ("file", "folder"):
                if sys.platform == "darwin":
                    subprocess.run([helper, str(test.pid)], check=True, timeout=25)
                elif sys.platform == "linux":
                    cancel_zenity(test, mode)
                elif sys.platform == "win32":
                    cancel_windows(test)
                else:
                    raise RuntimeError("unsupported desktop")
            status = test.wait(timeout=15)
            log.seek(0)
            output = log.read().decode("utf-8", errors="replace")
            if status or f"test {TEST} ... ok" not in output or "1 passed" not in output:
                raise RuntimeError(output)
            print(f"{sys.platform} {mode} passed (process {test.pid})", flush=True)
        except BaseException:
            if test.poll() is None:
                if os.name == "nt":
                    test.kill()
                else:
                    os.killpg(test.pid, signal.SIGKILL)
                test.wait(timeout=5)
            log.seek(0)
            sys.stderr.write(log.read().decode("utf-8", errors="replace"))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop", required=True, choices=["macos", "windows", "x11", "wayland"])
    args = parser.parse_args()
    helper = None
    with tempfile.TemporaryDirectory(prefix="asterslice-picker-") as tmp:
        directory = Path(tmp)
        if args.desktop == "macos" and sys.platform == "darwin":
            helper = directory / "cancel"
            subprocess.run(["swiftc", "-warnings-as-errors", Path(__file__).with_name("native_picker_cancel.swift"),
                            "-o", helper], check=True, timeout=90)
            subprocess.run([helper, "--check"], check=True, timeout=5)
        elif args.desktop in ("x11", "wayland") and sys.platform == "linux":
            if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
                raise RuntimeError("use a private dbus-run-session with AT-SPI")
            if not os.environ.get("DISPLAY" if args.desktop == "x11" else "WAYLAND_DISPLAY"):
                raise RuntimeError(f"missing {args.desktop} display")
            os.environ["GDK_BACKEND"] = args.desktop
        elif args.desktop != "windows" or sys.platform != "win32":
            raise RuntimeError("host and requested desktop disagree")
        binary = test_binary()
        print(f"Testing {binary} on {args.desktop}", flush=True)
        for mode in ("file", "folder"):
            exercise(binary, mode, directory, helper)
        if sys.platform == "linux":
            for mode in ("missing", "display"):
                exercise(binary, mode, directory)


if __name__ == "__main__":
    main()

"""Private X11 and native Wayland host probes on disposable Linux runners."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import subprocess
import time

from PIL import Image


def run(*args):
    return subprocess.check_output(args, timeout=8)


def wait(app, find):
    deadline = time.monotonic()+20
    while time.monotonic() < deadline and app.poll() is None:
        window = find()
        if window:
            return window
        time.sleep(.1)
    raise RuntimeError(f"no visible AsterSlice window, exit={app.poll()}")


class X11:
    def __init__(self, app):
        if "xvfb-run." not in os.environ.get("XAUTHORITY", "") or os.getenv("WAYLAND_DISPLAY"):
            raise RuntimeError("require a private Xvfb display")
        self.app = app
        self.window = wait(app, self.find)
        run("xdotool", "windowfocus", "--sync", self.window)

    def find(self):
        result = subprocess.run(["xdotool", "search", "--all",
                                 "--onlyvisible", "--pid", str(self.app.pid), "--name", "^AsterSlice$"],
                                capture_output=True, text=True, timeout=5)
        if result.returncode == 1:
            return None
        result.check_returncode()
        handle, = result.stdout.splitlines()
        return handle

    def owned(self):
        if self.app.poll() is not None or self.find() != self.window:
            raise RuntimeError("X11 window ownership changed")
        return self.window

    def resize(self, width, height):
        run("xdotool", "windowsize", self.owned(), str(width), str(height))

    def capture(self):
        return Image.open(io.BytesIO(run("import", "-silent", "-window", self.owned(), "png:-")))

    def key(self, key):
        if run("xdotool", "getwindowfocus", "-f").decode().strip() != self.owned():
            raise RuntimeError("private X11 window lost focus")
        run("xdotool", "key", key)

    def close(self):
        run("wmctrl", "-i", "-c", hex(int(self.owned())))


def sway(*args):
    return json.loads(run("swaymsg", "-r", *args))


def nodes(node):
    yield node
    for sub in node["nodes"] + node["floating_nodes"]:
        yield from nodes(sub)


class Wayland:
    @staticmethod
    @contextmanager
    def keyboard():
        # Both sockets must belong to the same private headless compositor.
        runtime = Path(os.environ["XDG_RUNTIME_DIR"])
        sockets = [Path(os.environ[name]) for name in ("WAYLAND_DISPLAY", "SWAYSOCK")]
        if (os.getenv("DISPLAY") or os.getenv("WAYLAND_SOCKET") or
                any(path.parent != runtime or not path.is_socket() for path in sockets)):
            raise RuntimeError("require a private Wayland-only session")

        # Headless Sway starts without a keyboard. Hold an empty stdin pipe
        # open so wtype keeps one attached without emitting any keys. winit
        # binds wl_keyboard at startup and retains it across individual keys.
        with subprocess.Popen(["wtype", "-"], stdin=subprocess.PIPE) as device:
            try:
                deadline = time.monotonic() + 10
                while device.poll() is None and time.monotonic() < deadline:
                    seat, = sway("-t", "get_seats")
                    if seat["name"] == "seat0" and seat["capabilities"] & 2:  # wl_seat.keyboard
                        break
                    time.sleep(.1)
                else:
                    raise RuntimeError("private Wayland keyboard did not attach")
                yield
                if device.poll() is not None:
                    raise RuntimeError("private Wayland keyboard disconnected")
            finally:
                device.stdin.close()
                try:
                    device.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    device.kill()
                    raise

    def __init__(self, app):
        self.app = app
        self.window = wait(app, self.find)

    def find(self):
        views = [node for node in nodes(sway("-t", "get_tree")) if node.get("pid")]
        if not views:
            return None
        view, = views
        if view["pid"] != self.app.pid or view["shell"] != "xdg_shell":
            raise RuntimeError("unexpected Wayland surface")
        if view["name"] == "AsterSlice" and view["focused"]:
            return view["id"]
        return None

    def owned(self):
        if self.app.poll() is not None or self.find() != self.window:
            raise RuntimeError("Wayland surface ownership or focus changed")

    def resize(self, width, height):
        self.owned()
        if not all(r["success"] for r in sway(f"output * mode {width}x{height}")):
            raise RuntimeError("private output resize failed")

    def capture(self):
        self.owned()
        return Image.open(io.BytesIO(run("grim", "-t", "png", "-")))

    def key(self, key):
        self.owned()
        run("wtype", "-k", key)

    def close(self):
        self.owned()
        if not all(r["success"] for r in sway(f"[con_id={self.window}] kill")):
            raise RuntimeError("xdg_toplevel.close request failed")

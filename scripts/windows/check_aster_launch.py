"""Exercise Windows Explorer-style launch and redirected CLI output."""
import ctypes
from ctypes import wintypes
from pathlib import Path
import struct
import subprocess
import sys
import time


def viewer_window(pid, dialog=False):
    user = ctypes.WinDLL("user32", use_last_error=True)
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user.IsWindowVisible.argtypes = [wintypes.HWND]
    user.EnumWindows.argtypes = [callback, wintypes.LPARAM]
    found = False

    @callback
    def visit(hwnd, _):
        nonlocal found
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(128)
            user.GetWindowTextW(hwnd, title, len(title))
            class_name = ctypes.create_unicode_buffer(128)
            user.GetClassNameW(hwnd, class_name, len(class_name))
            if title.value == "AsterSlice" and (class_name.value == "#32770") == dialog:
                found = hwnd
        return not found

    user.EnumWindows(visit, 0)
    return found


def wait_for_window(child, dialog=False):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and child.poll() is None:
        hwnd = viewer_window(child.pid, dialog)
        if hwnd:
            return hwnd
        time.sleep(0.1)
    raise RuntimeError(f"expected AsterSlice window (dialog={dialog}, exit={child.poll()})")


def check_windows(exe):
    # This probe has no parent console, matching an Explorer launch. Let
    # Windows choose the child's console policy from the executable itself.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if kernel.GetConsoleCP():
        raise RuntimeError("test probe must start detached")
    for args in ([], ["--console"]):
        with subprocess.Popen([exe, *args]) as child:
            try:
                wait_for_window(child)
                attached = bool(kernel.AttachConsole(child.pid))
                if attached:
                    if not kernel.FreeConsole():
                        raise ctypes.WinError(ctypes.get_last_error())
                elif ctypes.get_last_error() != 6:  # ERROR_INVALID_HANDLE: child has no console
                    raise ctypes.WinError(ctypes.get_last_error())
                if attached != bool(args):
                    raise RuntimeError(f"unexpected console attachment with {args}")
            finally:
                child.terminate()


    # A parent console must not draw an ordinary GUI launch into its session.
    if not kernel.AllocConsole():
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        for args in ([], ["--console"]):
            with subprocess.Popen([exe, *args]) as child:
                try:
                    wait_for_window(child)
                    pids = (wintypes.DWORD * 16)()
                    count = kernel.GetConsoleProcessList(pids, len(pids))
                    if not 0 < count <= len(pids) or (child.pid in pids[:count]) != bool(args):
                        raise RuntimeError(f"wrong parent console membership for {args}")
                finally:
                    child.terminate()
    finally:
        if not kernel.FreeConsole():
            raise ctypes.WinError(ctypes.get_last_error())

    # Force an Explorer-style error with no inherited stderr. Check the
    # dialog belongs to this exact child, dismiss it and verify clap's status.
    startup = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESTDHANDLES,
                                     hStdInput=0, hStdOutput=0, hStdError=0)
    with subprocess.Popen([exe, "--unknown-option"], startupinfo=startup) as child:
        try:
            hwnd = wait_for_window(child, dialog=True)
            user = ctypes.WinDLL("user32", use_last_error=True)
            user.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            if not user.PostMessageW(hwnd, 0x0010, 0, 0):  # WM_CLOSE
                raise ctypes.WinError(ctypes.get_last_error())
            if child.wait(timeout=10) != 2:
                raise RuntimeError("dialog did not retain the CLI error status")
        finally:
            if child.poll() is None:
                child.terminate()


def verify_version(exe, expected):
    # PowerShell need not wait for GUI-subsystem applications. Own the pipe
    # and wait for the exit status before comparing the complete output.
    result = subprocess.run([exe, "--version"], stdout=subprocess.PIPE, text=True,
                            check=True, timeout=20)
    if result.stdout.splitlines() != [f"asterslice {expected}"]:
        raise ValueError(f"Expected asterslice {expected}, received {result.stdout!r}")
    print(result.stdout, end="")


def main():
    exe = Path(sys.argv[1]).resolve(strict=True)
    if len(sys.argv) == 4 and sys.argv[2] == "--expect-version":
        verify_version(exe, sys.argv[3])
        return
    if len(sys.argv) == 3 and sys.argv[2] == "--detached":
        check_windows(exe)
        return
    with exe.open("rb") as image:
        image.seek(0x3c)
        header = struct.unpack("<I", image.read(4))[0]
        image.seek(header)
        if image.read(4) != b"PE\0\0":
            raise ValueError("missing Windows PE header")
        image.seek(header + 24 + 68)
        if struct.unpack("<H", image.read(2))[0] != 2:
            raise ValueError("expected Windows GUI subsystem")
    for flag, code, stream, expected in [
        ("--help", 0, "stdout", "--console"),
        ("--version", 0, "stdout", "asterslice "),
        ("--unknown-option", 2, "stderr", "--unknown-option"),
    ]:
        result = subprocess.run([exe, flag], capture_output=True, text=True, timeout=20)
        if result.returncode != code or expected not in getattr(result, stream):
            raise RuntimeError(f"CLI result for {flag}: {result}")
    probe = subprocess.run([sys.executable, __file__, exe, "--detached"], timeout=180,
                           capture_output=True, text=True, creationflags=subprocess.DETACHED_PROCESS)
    if probe.returncode:
        raise RuntimeError(f"Detached launch probe failed: {probe.stderr}")


if __name__ == "__main__":
    main()

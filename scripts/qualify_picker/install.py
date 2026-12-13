"""Verify the reviewed MSI on a disposable windows-latest worker."""
from pathlib import Path
import subprocess
import os
import sys
import ctypes as ct
import json
import hashlib
import winreg

PACKAGE = Path("package").resolve()
EXE = "8948cea5167bae99337cddc76e86b8d4e06c39faf8258898921dd9461d71bfff"
MSI = "8efc0bc4fcf283a4e2d947341e22bc4d03fa4e44d36c3ce05518c73ab04336bf"
PRODUCT = "{A3461F2D-9078-4923-B19B-13072EFB0262}"


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected contents for {path.name}")


def absent(target):
    with_key = r"Software\Metis\Applications\org.ritk.snap"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, with_key):
            raise ValueError("Application registration already present")
    except FileNotFoundError:
        pass
    if target.exists():
        raise ValueError("Installation target already exists")


def main():
    if os.getenv('RUNNER_ENVIRONMENT') != 'github-hosted' or os.getenv('RUNNER_OS') != 'Windows':
        raise RuntimeError("Requires a disposable GitHub-hosted Windows runner")
    package = PACKAGE / "org.ritk.snap.msi"
    verify(package, MSI)
    inventory = json.loads((PACKAGE / "inventory.json").read_bytes())
    if inventory['installer']['product_code'] != PRODUCT or inventory['application']['resources']:
        raise ValueError("Unexpected identity or resources")
    installed = Path(os.environ['RUNNER_TEMP']).resolve() / 'picker-1480'
    msiexec = Path(os.environ['SystemRoot']) / 'System32' / 'msiexec.exe'
    state = ct.WinDLL("msi").MsiQueryProductStateW
    state.restype, state.argtypes = ct.c_int, [ct.c_wchar_p]
    if state(PRODUCT) != -1:
        raise ValueError("Unexpected initial product registration")
    absent(installed)
    try:
        subprocess.run([msiexec, '/i', package, '/qn', '/norestart',
                        f'INSTALLDIR={installed}'], check=True, timeout=60)
        if state(PRODUCT) != 5:
            raise ValueError("Windows Installer registration missing")
        viewer = installed / 'asterslice.exe'
        verify(viewer, EXE)
        subprocess.run([sys.executable, Path(__file__).with_name('check_picker.py'),
                        viewer, 'cases', 'evidence'], check=True, timeout=150)
    finally:
        if state(PRODUCT) != -1:
            subprocess.run([msiexec, '/x', PRODUCT, '/qn', '/norestart'], check=True, timeout=60)
        if state(PRODUCT) != -1 or (installed / 'asterslice.exe').exists():
            raise ValueError("Windows Installer did not remove the application")


if __name__ == '__main__':
    main()

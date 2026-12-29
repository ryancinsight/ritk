"""Installed desktop acceptance in isolated hosted display sessions."""
import argparse
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metis_synthetic import fusion_cells


def comparison_cells(quarters):
    """Expected P3 from the acquired samples and a secondary weight in quarters."""
    primary, secondary, midpoint = fusion_cells()
    fused = list(primary)
    # The overlapping field is the left two columns. Display rows run
    # superior first. P2 starts two columns earlier, and its first plane
    # uses center 107, so LINEAR after rescale gives 2*stored + 1.
    for row in range(2):
        for col in range(2):
            index = row * 4 + col
            sample = (1 - row) * 4 + col + 2
            aligned = 2 * ((53 + 17 * sample) % 113 + 2) + 1
            # Nonnegative bytes, integer numerator, ties round up.
            fused[index] = ((4 - quarters) * primary[index] + quarters * aligned + 2) // 4
    if quarters == 2 and fused != midpoint:
        raise ValueError("live and captured midpoint references disagree")
    return primary, secondary, fused


def check(image, comparison, changed, selected, quarters=2):
    """Check the retained content inside native application chrome."""
    if not comparison:
        inactive = image.getpixel((338 if changed else 402, 40))
        active = image.getpixel((402 if changed else 338, 40))
        # y=30..35 is clear toolbar space. At 960px the rightmost eight
        # pixels of the button row belong to the active Series control.
        idle = image.getpixel((image.width-6, 32))
        if not (inactive == idle and active[0] < idle[0] and active[1] > idle[1] and active[2] > idle[2]):
            raise ValueError(f"unexpected Pan selection {changed}: {active}, {inactive}, {idle}")
        return None

    # Exclude sidebar, menu, toolbar, status, panel header and two gutters.
    # Each 4x2 acquisition spans 2x3 mm. Probe all 24 cell interiors.
    available = image.width - 276 - 2*4
    content = image.height - 78 - 26 - 28
    origin = 276
    borders = []
    mismatch = None
    for pane, values in enumerate(comparison_cells(quarters)):
        cell = available // 3 + int(pane < available % 3)
        borders.append(image.getpixel((origin + cell//2, 78)))
        width = min(cell, content*2/3)
        height = width*3/2
        left = origin + (cell-width)/2
        top = 78 + 28 + (content-height)/2
        for index, original in enumerate(values):
            value = 255-original if changed and pane == 0 else original
            row, col = divmod(index, 4)
            # A slice rail occupies up to 2*(12+1+2) px, the colorbar
            # 14 and its outline 1. Keep all five columns left of them.
            # Even at 205px per pane the final cell has 205/4-45 > 6px.
            rail_start = origin + cell - (30 + 14 + 1)
            x = min(int(left + (col+.5)*width/4), rail_start - 3)
            y = int(top + (row+.5)*height/2)
            tile = image.crop((x-2, y-2, x+3, y+3))
            if mismatch is None and tile.tobytes() != bytes([value])*75:
                mismatch = f"P{pane+1} cell {row},{col} at {x},{y} expected {value}, got {tile.getextrema()}"
        origin += cell + 4
    for index, active in enumerate(borders):
        idle = borders[(index+1) % 3]
        if (idle == borders[(index+2) % 3] and active[0] < idle[0]
                and active[1] > idle[1] and active[2] > idle[2]):
            if selected is not None and selected != index:
                raise ValueError(f"expected active panel {selected}, observed {index}")
            if mismatch:
                raise ValueError(f"active pane {index+1}, {mismatch}")
            return index
    raise ValueError(f"no unique active pane: {borders}")


def present(surface, size, comparison, changed=False, selected=None, quarters=2):
    deadline = time.monotonic()+15
    failure = "no frame"
    while time.monotonic() < deadline:
        image = surface.capture()
        if image.size == size:
            try:
                panel = check(image.convert("RGB"), comparison, changed, selected, quarters)
            except ValueError as error:
                failure = str(error)
            else:
                return panel
        else:
            failure = f"observed {image.size}"
        time.sleep(.12)
    raise TimeoutError(f"expected {size}, comparison={comparison}, changed={changed}, "
                       f"secondary={25*quarters}%, {failure}")


def exercise(host, executable, study):
    args = [executable]
    if study:
        args += [study, "--series-instance-uid", "2.25.181501",
                 "--compare-series-instance-uid", "2.25.181502", "--fusion"]
    with tempfile.TemporaryDirectory() as work, subprocess.Popen(
            args, cwd=work, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE) as app:
        try:
            surface = host(app)
            for size in [(960, 680), (900, 640)]:
                surface.resize(*size)
                panel = present(surface, size, bool(study))
            if study:
                # Visit both sources and the derived pane, then select P1.
                for _ in range(3 + (-panel) % 3):
                    surface.key("Tab")
                    panel = (panel + 1) % 3
                    present(surface, size, True, selected=panel)
                    print(f"Verified Tab selected P{panel+1}", flush=True)
            surface.key("i" if study else "m")
            present(surface, size, bool(study), changed=True, selected=0)
            if study:
                surface.key("i")
                present(surface, size, True, selected=0)
                for panel in (1, 2):
                    surface.key("Tab")
                    present(surface, size, True, selected=panel)
                # Require each intermediate frame before advancing. Every
                # step checks all 16 source cells and all eight P3 cells.
                for quarters in (3, 4, 0, 1, 2):
                    surface.key("f")
                    present(surface, size, True, selected=2, quarters=quarters)
                    print(f"Verified P3 secondary {25*quarters}% and both sources", flush=True)
                surface.key("Tab")
                present(surface, size, True, selected=0)
            surface.close()
            if app.wait(timeout=15):
                raise RuntimeError(f"abnormal close {app.returncode}")
            print(f"Verified {host.__name__} PID {app.pid}, fusion={bool(study)}, resize, input, pixels and close")
        finally:
            if app.poll() is None:
                app.kill()
            _, log = app.communicate(timeout=5)
            sys.stderr.buffer.write(log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desktop", choices=["windows", "x11", "wayland"])
    parser.add_argument("binary", type=Path)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    if os.getenv("RUNNER_ENVIRONMENT") != "github-hosted":
        raise RuntimeError("requires a disposable GitHub-hosted desktop")
    binary = args.binary.resolve(strict=True)
    print(f"Installed {binary.name} sha256={hashlib.sha256(binary.read_bytes()).hexdigest()}")
    if args.desktop == "windows":
        from win32 import Windows as host
    else:
        from linux import Wayland, X11
        host = X11 if args.desktop == "x11" else Wayland
    with host.keyboard() if args.desktop == "wayland" else nullcontext():
        for study in [None, args.comparison.resolve(strict=True)]:
            exercise(host, binary, study)


if __name__ == "__main__":
    main()

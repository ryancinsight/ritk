"""Verify the actual portable EXE with closed-form synthetic DICOM inputs.

Run with Python 3.13, pydicom, pywin32 and Pillow on a fresh Windows x64
desktop. Arguments are the packaged executable and a new evidence directory.
"""

import hashlib
import json
import multiprocessing
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from fixtures import DEPTH, LEVELS, STEP, TAIL, generate
from viewer import Viewer, require

# Inside the axial plateau at 1004 x 704, avoiding text and the cursor.
# The left rectangle is inside P1 both before and after entering the grid.
REGIONS = ((362, 310, 394, 342), (766, 310, 798, 342))
INACTIVE = (38, 45, 54)
STATUS = (12, 678, 410, 704)
MID = DEPTH // 2


def level(frame, panel, series, z):
    value = LEVELS[series] + STEP * z
    return frame.crop(REGIONS[panel]).getextrema() == ((value, value),) * 3


def pair(frame, left, right):
    return level(frame, 0, 0, left) and level(frame, 1, 1, right)


def unassigned(frame, index):
    # Unpainted area of a preview card, between the thumbnail and text.
    return frame.getpixel((84, 220 + 112 * index)) == INACTIVE


class Study(Viewer):
    def expect(self, phase, accept, *, scanning=False):
        self.record(phase)
        frame = self.frame(phase, accept)
        self.frames[phase] = frame
        if scanning:
            require(not unassigned(frame, 2), "third series completed before " + phase)
        self.report["checks"].append(
            {
                "phase": phase,
                "axial": [frame.crop(box).getextrema() for box in REGIONS],
                "status_sha256": hashlib.sha256(
                    frame.crop(STATUS).tobytes()
                ).hexdigest(),
            }
        )
        return frame

    def run(self, cases):
        import win32con as key

        self.pick(None, "cancel-open")
        self.pick(cases / "Open A", "open-first")
        self.expect("first-image", lambda f: level(f, 0, 0, MID))
        self.pick(None, "cancel-add", add=True)
        self.expect("unchanged", lambda f: level(f, 0, 0, MID))
        self.pick(cases / "Add B and C", "add-two", add=True)
        initial = self.expect(
            "second-ready",
            lambda f: unassigned(f, 1) and level(f, 0, 0, MID),
            scanning=True,
        )
        self.click(110, 300)
        self.expect("switch-to-second", lambda f: level(f, 0, 1, MID), scanning=True)
        self.key(key.VK_DOWN)
        self.expect("scroll-second", lambda f: level(f, 0, 1, MID + 1), scanning=True)
        self.key(key.VK_F4)
        # Wait for the modal to take focus before sending list input.
        self.expect(
            "choose-two",
            lambda f: (
                f.getpixel((131, 84)) == (249, 250, 251)
                and f.getpixel((180, 185)) == (220, 235, 247)
            ),
        )
        for code in (key.VK_SPACE, key.VK_DOWN, key.VK_SPACE, key.VK_RETURN):
            self.key(code)
        self.expect("retain-second", lambda f: pair(f, MID + 1, MID + 1), scanning=True)
        self.key(key.VK_UP)
        moved = self.expect("linked-up", lambda f: pair(f, MID, MID), scanning=True)
        require(
            initial.crop(STATUS).tobytes() != moved.crop(STATUS).tobytes(),
            "no progress between early selection and linked scroll",
        )
        # The scan must continue through idle ticks after the interaction.
        self.expect(
            "idle-progress",
            lambda f: (
                pair(f, MID, MID)
                and f.crop(STATUS).tobytes() != moved.crop(STATUS).tobytes()
            ),
            scanning=True,
        )
        self.expect("third-arrived", lambda f: unassigned(f, 2) and pair(f, MID, MID))
        self.key(key.VK_TAB)
        self.expect(
            "first-pane-active", lambda f: f.getpixel((84, 220)) == (38, 87, 112)
        )
        self.key(key.VK_DOWN)
        self.expect("reverse-link", lambda f: pair(f, MID + 1, MID + 1))
        self.key(key.VK_F5)
        self.expect("unlinked", lambda f: f.getpixel((254, 53)) == (43, 49, 57))
        self.key(key.VK_UP)
        self.expect("independent", lambda f: pair(f, MID, MID + 1))
        self.click(440, 53)  # Align here. Anchor P2 one millimeter above P1.
        self.expect(
            "anchored",
            lambda f: f.getpixel((440, 53)) == (32, 105, 145) and pair(f, MID, MID + 1),
        )
        self.key(key.VK_UP)
        self.expect("manual-offset", lambda f: pair(f, MID - 1, MID))
        self.pick(None, "cancel-replace")
        self.expect("retained-pair", lambda f: pair(f, MID - 1, MID))
        # Start over via Open Study. Escape after the first publication
        # must keep B usable and retire the previous comparison.
        self.pick(cases / "Add B and C", "replace")
        prefix = (12, 678, 52, 704)
        scanning = moved.crop(prefix).tobytes()
        self.expect(
            "replacement",
            lambda f: level(f, 0, 1, MID) and f.crop(prefix).tobytes() == scanning,
        )
        self.key(key.VK_ESCAPE)
        self.expect(
            "cancelled",
            lambda f: (
                level(f, 0, 1, MID)
                and not unassigned(f, 1)
                and f.crop(prefix).tobytes() != scanning
            ),
        )
        self.key(key.VK_DOWN)
        self.expect(
            "scroll-after-escape",
            lambda f: level(f, 0, 1, MID + 1) and not unassigned(f, 1),
        )
        require(
            len(self.report["dialog_events"]) == 6
            and all(e["closed"] for e in self.report["dialog_events"]),
            "missing common dialog evidence",
        )
        self.record("verified")


def exercise(pid, cases, evidence):
    viewer = Study(pid, evidence)
    viewer.frames = {}
    try:
        viewer.run(cases)
        viewer.close()
    finally:
        if viewer.last is not None:
            viewer.frames["last-client"] = viewer.last
        for phase, frame in viewer.frames.items():
            frame.save(evidence / (phase + ".png"))


def verify(exe, evidence):
    manifest = Path(__file__).resolve().parents[2] / "metis.json"
    version = json.loads(manifest.read_text(encoding="utf-8"))["version"]
    require(
        subprocess.check_output([exe, "--version"], text=True, timeout=10).strip()
        == f"asterslice {version}",
        "wrong version",
    )
    evidence.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        cases = Path(tmp) / "DICOM étude"
        generate(cases)
        with subprocess.Popen(
            [exe], cwd=exe.parent, creationflags=subprocess.CREATE_NO_WINDOW
        ) as process:
            try:
                worker = multiprocessing.get_context("spawn").Process(
                    target=exercise, args=(process.pid, cases, evidence)
                )
                worker.start()
                worker.join(60)
                if worker.is_alive():
                    worker.kill()
                    worker.join(5)
                    raise TimeoutError("Windows study check exceeded 60 seconds")
                require(worker.exitcode == 0, "Windows study check failed")
                require(
                    process.wait(timeout=5) == 0, "viewer did not exit successfully"
                )
            finally:
                if process.poll() is None:
                    process.kill()
    report = {
        "os": platform.platform(),
        "executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "input_depths": [DEPTH, DEPTH, TAIL],
    }
    (evidence / "verified.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())

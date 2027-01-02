import csv
import hashlib
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(os.environ.get("BIN", "target/release"))
os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})


def make(path, w, h, o, gray=False, progressive=False):
    x = np.arange(w, dtype=np.uint16)[None, :]
    y = np.arange(h, dtype=np.uint16)[:, None]
    a = np.stack(
        (
            (x + 2 * y) % 256,
            (x // 3 + y // 2) % 256,
            ((x // 32 + y // 32) % 2) * 180 + 32,
        ),
        axis=-1,
    ).astype("uint8")
    ex = Image.Exif()
    ex[274] = o
    ex[272] = "AtlasCamera"
    ex[34665] = {37386: 4.0, 41989: 27}
    from PIL.TiffImagePlugin import IFDRational

    ex[34665][37386] = IFDRational(4, 1)
    Image.fromarray(a[:, :, 0] if gray else a).save(
        path, quality=93, subsampling=0, exif=ex, progressive=progressive
    )


def run(k, p, width, mode):
    s = subprocess.check_output(
        [root / ("camera-" + k), p, str(width), mode, "out.bin"], text=True
    )
    vals = s.rstrip().split(maxsplit=4)
    return list(map(int, vals[:4])), vals[4], Path("out.bin").read_bytes()


def orient(a, o):
    return [
        a,
        a[:, ::-1],
        a[::-1, ::-1],
        a[::-1],
        a.transpose(1, 0, 2),
        np.rot90(a, -1),
        a.transpose(1, 0, 2)[::-1, ::-1],
        np.rot90(a, 1),
    ][o - 1]


if "check" in sys.argv:
    with open("accuracy.csv", "w") as f:
        c = csv.writer(f)
        c.writerow(
            [
                "fixture",
                "orientation",
                "mode",
                "metadata",
                "max_abs_vs_pillow",
                "mae_vs_pillow",
                "vs_main",
                "rgb_sha256",
            ]
        )
        for g, progress in [(0, False), (1, False), (0, True)]:
            for o in range(1, 9):
                make("test.jpg", 192, 128, o, g, progress)
                ref = orient(np.asarray(Image.open("test.jpg").convert("RGB")), o)
                for mode in ["read", "clamp"]:
                    v, m, b = run("new", "test.jpg", 256, mode)
                    _, bm, bb = run("base", "test.jpg", 256, mode)
                    delta = np.abs(
                        np.frombuffer(b, np.uint8).reshape(ref.shape).astype(int) - ref
                    )
                    c.writerow(
                        [
                            ("progressive" if progress else "gray" if g else "rgb"),
                            o,
                            mode,
                            m,
                            delta.max(),
                            delta.mean(),
                            b == bb and m == bm,
                            hashlib.sha256(b).hexdigest(),
                        ]
                    )
                    assert m.startswith(str((ref.shape[1], ref.shape[0]))), m
                    if mode == "read":
                        assert 'Some("AtlasCamera") Some(4.0) Some(27.0) 144.0' in m, m
                    assert delta.mean() < 2.0 and delta.max() <= 10, (
                        o,
                        delta.mean(),
                        delta.max(),
                    )
if "bench" in sys.argv:
    with open("bench.csv", "w") as f:
        c = csv.writer(f)
        c.writerow(
            [
                "fixture",
                "round",
                "build",
                "ns",
                "peak_bytes",
                "allocated_bytes",
                "calls",
                "metadata",
                "sha256",
            ]
        )
        for title, w, h, o, target, mode in [
            ("normal", 1600, 1200, 1, 1600, "read"),
            ("rotate", 1600, 1200, 6, 1200, "read"),
            ("scaled", 1600, 1200, 1, 800, "clamp"),
            ("small", 320, 240, 1, 320, "read"),
        ]:
            make("test.jpg", w, h, o)
            meas = {"base": [], "new": []}
            for i in range(int(os.environ.get("ROUNDS", "16"))):
                for k in ["base", "new"] if i % 2 == 0 else ["new", "base"]:
                    v, m, b = run(k, "test.jpg", target, mode)
                    c.writerow([title, i, k, *v, m, hashlib.sha256(b).hexdigest()])
                    if k == ("base" if i % 2 == 0 else "new"):
                        last = m, b
                    else:
                        assert last == (m, b)
                    meas[k].append(v)
                f.flush()
            print(
                title,
                {k: list(map(st.median, zip(*v))) for k, v in meas.items()},
                flush=True,
            )

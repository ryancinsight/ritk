"""Run from the candidate checkout with the pinned base under target/edt-base."""
import base64
import ctypes as ct
import math
from pathlib import Path
import statistics
import subprocess
from time import perf_counter

import numpy as np
from playwright.sync_api import sync_playwright
from scipy import ndimage

ROOT = Path.cwd()
BASE = ROOT / "target/edt-base"
OUT = ROOT / "target/edt-compare"
WASM = "wasm32-unknown-unknown"
CASES = [
    (9, 11, 13, 2, 40),
    (1, 209, 210, 1, 4),
    (30, 62, 62, 1, 3),
    (96, 128, 128, 3, 1),
]


def build(arch, name):
    target = OUT / name
    src = BASE if name == "base" else ROOT
    opts = ["--target", WASM] if arch == "web" else []
    lib = target / WASM / "release" if opts else target / "release"
    flags = ["--no-default-features"] if name == "lean" else []
    t = perf_counter()
    subprocess.run(["cargo", "build", "--locked", "--release", "--target-dir", target,
                    "-p", "ritk-morphology", *opts, *flags], cwd=src, check=True)
    print("build_s", arch, name, perf_counter()-t)
    suffix = ".wasm" if opts else ".so"
    for account in [False, True]:
        if account and arch == "web":
            continue
        binary = OUT / (name + ("-heap" if account else "") + suffix)
        args = ["rustc", "-O", "--edition=2024", "--crate-type=cdylib", *opts,
                "scripts/qualify_morphology/probe.rs", "-C", "strip=symbols",
                "-L", f"dependency={lib}/deps", "-L", f"dependency={target}/release/deps",
                "--extern", f"ritk_morphology={lib}/libritk_morphology.rlib", "-o", binary]
        if account:
            args.extend(["--cfg", "account"])
        subprocess.run(args, check=True)
        if not account:
            print("stripped_bytes", arch, name, binary.stat().st_size)
            if arch == "web" and name == "candidate":
                dep, = (lib / "deps").glob("libmoirai_parallel-*.rlib")
                subprocess.run([*args[:-2], "--extern", f"moirai_parallel={dep}",
                                "--cfg", "force_parallel", "-o", OUT / "force.wasm"], check=True)


def reference(dims, r, opened):
    x = np.arange(math.prod(dims)).reshape(dims)
    padded = np.pad((x * 13 % 97) < 7, r)
    squared = (np.mgrid[-r:r+1, -r:r+1, -r:r+1] ** 2).sum(axis=0)
    expanded = ndimage.binary_dilation(padded, structure=squared <= r*r)
    closed = ndimage.binary_erosion(expanded, structure=squared <= r*r-int(opened))
    return closed[r:-r, r:-r, r:-r].astype(np.uint8).tobytes()


def native(name):
    lib = ct.CDLL(str(OUT / (name + ".so")))
    lib.prepare.argtypes = [ct.c_size_t]
    lib.prepare.restype = lib.clear_result.restype = None
    lib.run.argtypes = [ct.c_size_t]*4 + [ct.c_uint32, ct.c_size_t]
    lib.run.restype = ct.c_void_p
    if name.endswith("-heap"):
        lib.reset_counts.restype = None
        lib.peak_delta.restype = lib.calls.restype = ct.c_size_t
    return lib


def native_case(libs, shape, expected, reps):
    samples = {k: [] for k in libs}
    for name, lib in libs.items():
        lib.prepare(len(expected))
        start = perf_counter()
        ptr = lib.run(*shape, 1)
        print("first_ms", name, (perf_counter()-start)*1000)
        assert ct.string_at(ptr, len(expected)) == expected
        lib.run(*shape, 2)
    for i in range(11):
        for name in list(libs)[::1 if i % 2 else -1]:
            lib = libs[name]
            start = perf_counter()
            ptr = lib.run(*shape, reps)
            samples[name].append((perf_counter()-start)*1000/reps)
            assert ct.string_at(ptr, len(expected)) == expected
    return samples


def heap_case(libs, shape, expected):
    for name, lib in libs.items():
        lib.prepare(len(expected))
        lib.run(*shape, 3)
        lib.clear_result()
        lib.reset_counts()
        ptr = lib.run(*shape, 1)
        count, peak = lib.calls(), lib.peak_delta()
        assert ct.string_at(ptr, len(expected)) == expected
        print("warm_alloc_calls_peak_delta", name, count, peak)
        if name == "lean":
            # One padded mask, 3 Y buffers per pass and at most one shrink.
            assert count <= 8, count
        if name == "base":
            base_count, base_peak = count, peak
        elif name == "candidate":
            assert count < base_count, (count, base_count)
            assert peak <= base_peak, (peak, base_peak)


LOAD = """async entries => {
    window.mods = {};
    for (const [key, [data, glue]] of Object.entries(entries)) {
        const buf = Uint8Array.from(atob(data), c => c.charCodeAt(0));
        if (glue) {
            const url = URL.createObjectURL(new Blob([glue], {type: 'text/javascript'}));
            try {
                const {default: init} = await import(url);
                mods[key] = await init({module_or_path: buf});
            } finally {
                URL.revokeObjectURL(url);
            }
        } else {
            const {instance} = await WebAssembly.instantiate(buf, {});
            mods[key] = instance.exports;
        }
    }
}"""

MEASURE = """([shape, ref, reps]) => {
    const expected = Uint8Array.from(atob(ref), c => c.charCodeAt(0));
    const samples = {}, memory = {}, first = {};
    function verify(m,p) {
        const actual = new Uint8Array(m.memory.buffer, p, expected.length);
        if (actual.some((x,i) => x !== expected[i])) throw Error('browser output');
    }
    const names = Object.keys(mods);
    for (const k of names) {
        const m = mods[k];
        m.prepare(expected.length);
        const start = performance.now();
        const p = m.run(...shape,1);
        first[k] = performance.now()-start;
        verify(m,p);
        m.run(...shape,2);
        memory[k] = [m.memory.buffer.byteLength];
        samples[k] = [];
    }
    for (let i=0;i<11;i++) for (const k of names.reverse()) {
        const m = mods[k], start = performance.now();
        const p = m.run(...shape,reps);
        samples[k].push((performance.now()-start)/reps);
        verify(m,p);
    }
    for (const k of names) {
        memory[k].push(mods[k].memory.buffer.byteLength);
        if (memory[k][0] !== memory[k][1]) throw Error('memory grew after warmup');
    }
    return {samples,memory,first};
}"""


def encode(data):
    return base64.b64encode(data).decode("ascii")


def browser_module(name):
    wasm = OUT / (name + ".wasm")
    if name in ("base", "lean"):
        return [encode(wasm.read_bytes()), None]
    # Moirai's transitive web bindings require the same CLI as the locked crate.
    package = OUT / "bindings" / name
    subprocess.run(["wasm-bindgen", wasm, "--target", "web", "--no-typescript",
                    "--out-name", "probe", "--out-dir", package], check=True)
    module = (package / "probe_bg.wasm").read_bytes()
    glue = (package / "probe.js").read_bytes()
    print("packaged_wasm_js_bytes", name, len(module), len(glue))
    return [encode(module), glue.decode()]


def report(arch, samples):
    med = {k: statistics.median(v) for k, v in samples.items()}
    print(arch, "ms", samples, "median", med)
    ratio = med["candidate"] / med["base"]
    print(arch, "candidate/base", ratio)
    if ratio > 1.05:
        print("::warning::Repeat and investigate median regression", arch, ratio)


def main():
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
    assert rev == "c2961cc0f39f0f713289efaa5e78f120739e924d"
    names = ["base", "lean", "candidate"]
    for arch in ["native", "web"]:
        for name in names:
            build(arch, name)
    libs = {name: native(name) for name in names}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        print("chromium", browser.version)
        page = browser.new_page()
        page.evaluate(LOAD, {k: browser_module(k) for k in names+["force"]})
        cases = []
        for x, y, z, r, reps in CASES:
            for opened in [0, 1]:
                shape = [x, y, z, r, opened]
                expected = reference((x, y, z), r, opened)
                print("shape_radius_open", shape)
                report("native", native_case(libs, shape, expected, reps))
                web = page.evaluate(MEASURE, [shape, encode(expected), reps])
                print("web_first_ms", web["first"], "linear_bytes", web["memory"])
                report("web", web["samples"])
                cases.append((shape, expected))
        browser.close()
    meters = {name: native(name+"-heap") for name in names}
    for shape, expected in cases:
        print("shape_radius_open", shape)
        heap_case(meters, shape, expected)


if __name__ == "__main__":
    main()

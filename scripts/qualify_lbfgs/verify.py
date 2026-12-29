"""Check independent landmarks, work budgets, native allocations and warm Wasm growth."""
import ast
import base64
import json
import statistics
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright

oracle = json.loads(Path("reference.json").read_text())
points = np.array([[0.,0.,0.], [8.,-6.,3.], [-6.,7.,7.], [3.,5.,-7.], [-8.,-7.,-5.]])

def apply(p):
    matrix = np.eye(3) if len(p) == 3 else np.array(p[:9]).reshape(3,3)
    return points @ matrix.T + p[-3:]

rows = Path("paired.log").read_text().splitlines()
metrics = {}
for a, kind in enumerate(["TranslationTransform", "AffineTransform"]):
    assert oracle[kind]["version"] == "0.25.4"
    for legacy in (0, 1):
        for n in ([32] if legacy else [32, 48]):
            prefix = f"{n} {str(bool(a)).lower()} {str(bool(legacy)).lower()} "
            series = [r for r in rows if r.startswith(prefix) and r.split()[3] != "0"]
            assert len(series) == (12 if n == 32 else 2)
            wall, calls, peak, cpu, steps, mi = [
                statistics.median(float(r.split()[i]) for r in series) for i in range(4,10)]
            print("native", n, kind, "existing" if legacy else "LBFGS",
                  dict(wall_ms=wall, cpu_ms=cpu, calls=calls, peak=peak, steps=steps, mi=mi))
            if n == 32:
                metrics[a, legacy] = mi
                if not legacy:
                    small_peak = peak
                    if a:
                        np.testing.assert_allclose(np.array(oracle[kind]["center"], dtype=float), [15.5]*3)
                    for record in series:
                        fitted = apply(ast.literal_eval("[" + record.rsplit("[", 1)[1]))
                        for key in ("truth", "parameters"):
                            delta = fitted - apply(oracle[kind][key])
                            if record == series[0]:
                                print(key, "max axis error", abs(delta).max(),
                                      "max landmark error", np.linalg.norm(delta, axis=1).max())
                            assert abs(delta).max() < (0.20 if a else 0.05)
            else:
                assert peak <= small_peak + 1024, "volume-dependent scratch growth"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()
    print("Chromium", browser.version)
    data = page.evaluate("""async b => {
        const module = await WebAssembly.compile(Uint8Array.from(atob(b), c => c.charCodeAt(0)));
        const env = {};
        for (const {module:m,name,kind} of WebAssembly.Module.imports(module)) {
            if(kind !== 'function') throw Error(name);
            env[m] ??= {};
            env[m][name] = () => {throw Error('unexpected import ' + name)};
        }
        const {exports:e} = await WebAssembly.instantiate(module,env);
        const rows = [];
        for(let rep=0; rep<=6; rep++) for(let a=0; a<2; a++)
            for(const legacy of [rep%2, 1-rep%2]) {
                const start = performance.now();
                const mi = e.run(a,legacy);
                rows.push({rep,a,legacy,mi,ms:performance.now()-start,peak:e.peak(),calls:e.calls(),bytes:e.memory.buffer.byteLength});
            }
        return rows;
    }""", base64.b64encode(Path("target/test.wasm").read_bytes()).decode())
    browser.close()
Path("browser.json").write_text(json.dumps(data, indent=2))
assert len({r["bytes"] for r in data if r["rep"]}) == 1
for key, native in metrics.items():
    records = [r for r in data if (r["a"], r["legacy"]) == key]
    print("browser (affine, existing)", key, "cold ms", records[0]["ms"], "warm median ms",
          statistics.median(r["ms"] for r in records[1:]), "linear bytes", records[-1]["bytes"],
          "peak", max(r["peak"] for r in records), "calls", max(r["calls"] for r in records))
    if not key[1]:
        assert all(r["peak"] < 16384 and r["calls"] <= 105 for r in records)
        assert all(abs(r["mi"] - native) < 1e-8 for r in records)

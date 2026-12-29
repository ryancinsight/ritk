"""Run the same compiled Rust fixture natively and in Chromium against SimpleITK."""
import base64
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import SimpleITK as itk
from playwright.sync_api import sync_playwright

target = Path(os.getenv("CARGO_TARGET_DIR", "target")).resolve()
rng = random.Random(1856)


def coefficients(d, n):
    return [((37*i + 17*c) % 251 - 125)/1024
            for c in range(d) for i in range(n)]


def reference(mode):
    if mode == 3:
        t = itk.BSplineTransform(2, 3)
        t.SetFixedParameters([8, 7, 0, 0, 1, 1, 1, 0, 0, 1])
        t.SetParameters(coefficients(2, 56))
        return t
    t = itk.BSplineTransform(3, 3)
    t.SetFixedParameters([8, 7, 6, 10, -4, 3, .5, 1, 2,
                          0, -1, 0, 1, 0, 0, 0, 0, 1])
    t.SetParameters(coefficients(3, 336))
    if mode == 0:
        return t
    field = itk.Image([8, 7, 6], itk.sitkVectorFloat64, 3)
    field.SetOrigin([0, -6, 0])
    field.SetSpacing([2, 2, 3])
    values = coefficients(3, 336)
    for i in range(336):
        field[i % 8, i//8 % 7, i//56] = values[i::336]
    disp = itk.DisplacementFieldTransform(field)
    affine = itk.AffineTransform(3)
    affine.SetMatrix([1, .015625, 0, 0, 1, 0, 0, 0, 1])
    affine.SetTranslation([.0625, -.03125, .125])
    return itk.CompositeTransform([t, disp, affine])


def points(mode):
    if mode == 3:
        for _ in range(2048):
            yield (rng.uniform(.5, 6.5), rng.uniform(.5, 5.5))
        for x in [math.nextafter(1., 0.), 1., 6.] + [
                math.nextafter(6., 7., steps=k) for k in range(1, 7)]:
            yield (x, 2.)
    else:
        for _ in range(4096):
            yield (rng.uniform(4.5, 9.5), rng.uniform(-3.75, -.75), rng.uniform(4., 12.))
        for x in [0., 1., 6., 7.]:
            for y in [1., 5.]:
                for z in [1., 4.]:
                    yield (10-y, -4+.5*x, 3+2*z)


rows, expected = [], []
for mode in (0, 1, 3):
    oracle = reference(mode)
    for point in points(mode):
        rows.append((mode, *point, *([0.] if mode == 3 else [])))
        expected.append(oracle.TransformPoint(point))
print(itk.Version(), flush=True)


def compare(name, actual):
    assert len(actual) == len(rows)
    for mode in (0, 1, 3):
        errors = [math.dist(a[:len(e)], e) for r, a, e in zip(rows, actual, expected)
                  if r[0] == mode]
        print(name, mode, len(errors), 'max_mm', max(errors),
              'rms_mm', math.sqrt(statistics.fmean(x*x for x in errors)), flush=True)
        assert all(x < 1e-11 for x in errors)


with tempfile.NamedTemporaryFile(mode="w") as f:
    for row in rows:
        print(*row, file=f)
    f.flush()
    raw = subprocess.check_output([target/"probe", f.name], text=True)
    native = [list(map(float, line.split())) for line in raw.splitlines()]
    compare("native", native)
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"), headless=True)
    print("Chromium", browser.version, flush=True)
    page = browser.new_page()
    result = page.evaluate("""async ([payload,rows])=>{
      const mod=await WebAssembly.compile(Uint8Array.from(atob(payload),c=>c.charCodeAt(0)));
      const imports=WebAssembly.Module.imports(mod);
      const env={};
      for (const {module,name,kind} of imports) {
        if(kind!=='function') throw Error(name);
        (env[module]??={})[name]=()=>{throw Error('unexpected host call '+name)};
      }
      const e=(await WebAssembly.instantiate(mod,env)).exports;
      let last=-1;
      const actual=rows.map(([m,x,y,z])=>{
        if(m===3)return [e.xy(0,x,y),e.xy(1,x,y),0];
        if(m!==last){e.setup(m);last=m;}
        return [0,1,2].map(i=>e.coord(i,x,y,z));
      });
      const times=[];
      for(let mode=0;mode<3;mode++){
        e.setup(mode);
        const n=200000, sum=e.run(n,mode), start=e.memory.buffer.byteLength;
        const ns=[];
        for(let i=0;i<11;i++){
          const t=performance.now(), got=e.run(n,mode);
          ns.push((performance.now()-t)*1e6/n);
          if(sum!==got) throw Error('checksum changed');
        }
        if(e.memory.buffer.byteLength!==start)throw Error('memory grew');
        times.push({mode,n,sum,bytes:start,ns});
      }
      return {actual,times,imports:imports.length};
    }""", [base64.b64encode((target/"probe.wasm").read_bytes()).decode(), rows])
    browser.close()
compare("browser", result.pop("actual"))
print(json.dumps(result))

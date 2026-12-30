"""Build stock and explicitly single-rounded test readers. No compiler reassociation."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

SHA = "6c4a29b00211eb0430fa0e5e890f1ce5c80f409f"
DWT = "2aaea513c0c84922e7488f3556525e6f6538f5ca9e6cf77d8db525768559aef8"
TIER1 = "69781f19af1c905fa0c0ae245803145c0047fcb1432e370a52d0e0b0e5b2d7b0"
# Capture doubled midpoint indices before the irreversible dequantization
# discards low bits. The scalar product remains unchanged in both builds.
PRODUCT = "                OPJ_FLOAT32 tmp = (OPJ_FLOAT32) * datap * stepsize;"
OBSERVE = """
                extern void observe_tier1(OPJ_UINT32, OPJ_UINT32, OPJ_UINT32,
                                          OPJ_INT32, OPJ_FLOAT32);
                observe_tier1(tile_w, x+i, y+j, *datap, tmp);
"""
LANES = """
static __m128 probe_fma(__m128 a, __m128 b, __m128 c)
{
    float x[4], y[4], z[4];
    int j;
    _mm_storeu_ps(x, a);
    _mm_storeu_ps(y, b);
    _mm_storeu_ps(z, c);
    for (j=0; j<4; ++j) z[j] = fmaf(x[j], y[j], z[j]);
    return _mm_loadu_ps(z);
}

"""
PROJECT = """
add_executable(probe read.c)
target_link_libraries(probe PRIVATE openjp2)
target_include_directories(probe PRIVATE src/lib/openjp2 "${CMAKE_CURRENT_BINARY_DIR}/src/lib/openjp2")
if(MSVC)
    # /fp:strict rejects the file-scope opj_invK division in C (C2099).
    # VS 2022 and later disable contraction by default under /fp:precise.
    if(MSVC_VERSION LESS 1930)
        message(FATAL_ERROR "The rounding probes require Visual Studio 2022 or later")
    endif()
    target_compile_options(openjp2 PRIVATE /fp:precise)
    target_compile_options(probe PRIVATE /fp:precise)
else()
    target_compile_options(openjp2 PRIVATE -fno-fast-math -ffp-contract=off)
    target_compile_options(probe PRIVATE -fno-fast-math -ffp-contract=off)
    target_link_libraries(probe PRIVATE m)
endif()
"""


def replace(s, a, b):
    if s.count(a) != 1:
        raise ValueError(f"Unexpected OpenJPEG source at {a}")
    return s.replace(a, b)


def fused(code):
    entry = "static void opj_v8dwt_decode_step2_sse("
    code = replace(code, entry, LANES + entry)
    for j in (0, 1):
        out = f"vw[{j - 2}]"
        for neighbor in (f"vl[{j}]", f"vw[{j - 4}]"):
            pair = f"_mm_add_ps({neighbor}, vw[{j}])"
            code = replace(
                code,
                f"_mm_add_ps({out}, _mm_mul_ps({pair}, c))",
                f"probe_fma({pair}, c, {out})",
            )
        code = replace(
            code,
            f"_mm_add_ps({out}, _mm_mul_ps(c, vw[{j - 4}]))",
            f"probe_fma(c, vw[{j - 4}], {out})",
        )
    for j in range(8):
        out = f"fw[{j - 8}]"
        pair = f"(fl[{j}] + fw[{j}])"
        code = replace(code, f"{out} + ({pair} * c);", f"fmaf({pair}, c, {out});")
        code = replace(code, f"{out} + fl[{j}] * c;", f"fmaf(fl[{j}], c, {out});")
    return code


def execute(*args):
    subprocess.run(list(args), check=True, timeout=240)


def build(folder):
    folder.mkdir(exist_ok=True)
    src = folder / "oj"
    execute(
        "git",
        "-c",
        "core.autocrlf=false",
        "clone",
        "--depth",
        "1",
        "--branch",
        "v2.5.4",
        "https://github.com/uclouvain/openjpeg.git",
        src,
    )
    commit = subprocess.check_output(
        ["git", "-C", src, "rev-parse", "HEAD"], text=True, timeout=20
    ).strip()
    dwt = src / "src/lib/openjp2/dwt.c"
    if commit != SHA or hashlib.sha256(dwt.read_bytes()).hexdigest() != DWT:
        raise ValueError("wrong OpenJPEG source")
    tier = dwt.with_name("t1.c")
    if hashlib.sha256(tier.read_bytes()).hexdigest() != TIER1:
        raise ValueError("unexpected Tier 1 source")
    tier.write_text(replace(tier.read_text(), PRODUCT, PRODUCT + OBSERVE))
    with (src / "CMakeLists.txt").open("a") as file:
        file.write(PROJECT)
    shutil.copyfile(Path(__file__).with_name("read.c"), src / "read.c")
    for kind in ("split", "fused"):
        if kind == "fused":
            dwt.write_text(fused(dwt.read_text()))
        target = folder / ("build-" + kind)
        execute(
            "cmake",
            "-S",
            src,
            "-B",
            target,
            "-DBUILD_SHARED_LIBS=OFF",
            "-DBUILD_CODEC=OFF",
            "-DBUILD_TESTING=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
        )
        execute(
            "cmake",
            "--build",
            target,
            "--config",
            "Release",
            "--target",
            "probe",
            "--parallel",
            "4",
        )
        ext = ".exe" if sys.platform == "win32" else ""
        (binary,) = target.rglob("probe" + ext)
        shutil.copy2(binary, folder / ("openjpeg-" + kind + ext))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())

"""Provision the reviewed Atlas process runner without an Atlas checkout.

Only three immutable, SHA-256-verified upstream files are admitted. The
publication-grade capture path still requires its explicit Atlas checkout.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
import tempfile
import sys
from urllib.request import urlopen

from scripts import capture_source


REVISION = "4bf59a6727b2dabb5152884c1e3164f9585f7f2b"
SHA256 = {
    "darwin_process.py": "f0dd6b2036fa856e8734f82f0e2008f712fef9985196b788d25a227706811cd7",
    "windows_process.py": "1ef2482060413fa703c97b4c528ca6ce1241a8e0faccaae8627e092f147b8d07",
    "process_tree.py": "33e9ca32c2fc664885baf93833efd6e30aeace9b5be002f137ebd7d2a13fde2c",
}
MAX_MODULE_BYTES = 128 * 1024
FETCH_TIMEOUT_SECONDS = 15


def verified_module(name: str, payload: bytes) -> bytes:
    if (
        name not in SHA256
        or len(payload) > MAX_MODULE_BYTES
        or hashlib.sha256(payload).hexdigest() != SHA256[name]
    ):
        raise capture_source.CaptureSourceError(
            f"Atlas runner module failed pinned integrity check: {name}"
        )
    return payload


def read_module(name: str, offline_root: Path | None) -> bytes:
    if offline_root is not None:
        with (offline_root / name).open("rb") as source:
            return verified_module(name, source.read(MAX_MODULE_BYTES + 1))
    url = (
        "https://raw.githubusercontent.com/ryancinsight/atlas/"
        f"{REVISION}/scripts/{name}"
    )
    with urlopen(url, timeout=FETCH_TIMEOUT_SECONDS) as response:
        return verified_module(name, response.read(MAX_MODULE_BYTES + 1))


@contextmanager
def process_runner(offline_root: Path | None):
    """Load verified copies in an isolated temporary directory.

    All files must verify before any of them execute, including offline inputs.
    The upstream provider retains its own process-tree and output limits.
    """
    with tempfile.TemporaryDirectory(prefix="ritk-capture-runtime-") as directory:
        scripts = Path(directory)
        for name in SHA256:
            (scripts / name).write_bytes(read_module(name, offline_root))
        names = tuple(Path(name).stem for name in SHA256)
        previous = {name: sys.modules.get(name) for name in names}
        try:
            yield capture_source.load_process_tree(scripts)
        finally:
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

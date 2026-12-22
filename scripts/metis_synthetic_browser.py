"""Drive Open Study on a served workstation, including a #1416 CLI build."""
import base64
import math
import os
import time

from metis_pixels import check_frame
from playwright.sync_api import sync_playwright


def capture(url, root, decode):
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=os.getenv("CHROME_BIN"))
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.goto(url)
        wait(page, "window.asterSlice?.state().width === 1440")
        if page.evaluate("asterSlice.state().loaded"):
            raise ValueError("expected a fresh workstation")
        page.locator("#file-input").set_input_files(sorted((root / "study").glob("*.dcm")))
        wait(page, "asterSlice.state().loaded")
        state, png = page.evaluate("""() => {
            const canvas = document.querySelector("#workstation");
            if (canvas.width !== 1440 || canvas.height !== 900) throw Error("wrong canvas size");
            return [asterSlice.state(), canvas.toDataURL("image/png").split(",")[1]];
        }""")
        browser.close()
    path = root / "browser.png"
    path.write_bytes(base64.b64decode(png, validate=True))
    print("browser", state)
    image = decode(path)
    if (image.size != (1440, 900) or state["counts"] != [3, 2, 4]
            or state["indices"] != [1, 1, 2] or state["window"] != [60, 400]):
        raise ValueError("unexpected loaded study or viewport")
    if state["planes"] != ["Sagittal", "Axial", "Coronal"] or state["series"] != 1:
        raise ValueError("wrong plane order or series count")
    # 276 px study rail, two 4 px gaps, 78 px chrome and 26 px footer.
    expected = [(276, 186.5, 386, 579), (666, 476-385/6, 385, 385/3),
                (1055, 379.75, 385, 192.5)]
    for rect, reported in zip(expected, state["images"], strict=True):
        if not all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(rect, reported, strict=True)):
            raise ValueError(f"unexpected displayed bounds: {reported}")
    check_frame(image, expected)


def wait(page, expression):
    deadline = time.monotonic() + 30
    while not page.evaluate(expression):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"workstation did not reach {expression}: {page.locator('#notice').text_content()}")
        time.sleep(.05)

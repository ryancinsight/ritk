// Capture the manual's DICOM workflow figures from the packaged browser host.
//
// The browser host runs on any computer, so these figures do not need the
// Windows-only native capture. Build and serve the host first:
//
//   cargo build --locked -p ritk-snap --lib --target wasm32-unknown-unknown --release
//   wasm-bindgen target/wasm32-unknown-unknown/release/ritk_snap.wasm \
//     --target web --no-typescript --out-dir target/wasm-bindgen/ritk-snap
//   python3 scripts/package_browser.py --metis-root <metis checkout> \
//     target/wasm-bindgen/ritk-snap target/asterslice-web
//   python3 -m http.server --bind 127.0.0.1 --directory target/asterslice-web 8123
//
// Then, with Node 20+ and Puppeteer installed in a scratch directory
// (`npm install puppeteer`), run:
//
//   node scripts/capture_browser_manual_images.mjs [url] [dicom-dir] [slice-count] [out-dir]
//
// Defaults: http://127.0.0.1:8123/, test_data/3_head_ct_mridir/DICOM, 48,
// docs/manual/images. The script opens the study, measures a length,
// calibrates it to 100 mm, draws a polygon, and saves the six figures the
// workflow chapter uses, named as in docs/manual/images. Provenance for a
// capture belongs in docs/manual/images/dicom-browser-ct-capture.json.
import puppeteer from 'puppeteer';
import fs from 'node:fs';
import path from 'node:path';

const url = process.argv[2] ?? 'http://127.0.0.1:8123/';
const dir = process.argv[3] ?? 'test_data/3_head_ct_mridir/DICOM';
const count = Number(process.argv[4] ?? 48);
const out = process.argv[5] ?? 'docs/manual/images';
fs.mkdirSync(out, { recursive: true });
const files = fs.readdirSync(dir).filter(f => f.endsWith('.dcm')).sort()
  .slice(0, count).map(f => path.resolve(dir, f));
const wait = ms => new Promise(r => setTimeout(r, ms));

const browser = await puppeteer.launch({
  headless: 'new',
  args: ['--no-sandbox', '--disable-dev-shm-usage', '--window-size=1600,1000'],
});
const page = await browser.newPage();
await page.setViewport({ width: 1600, height: 1000 });
await page.goto(url, { waitUntil: 'networkidle2', timeout: 60000 });
await wait(6000);
await (await page.$('#file-input')).uploadFile(...files);
await wait(15000);
await page.screenshot({ path: `${out}/dicom-browser-ct-mpr.png` });
// Tools menu (reference figure)
await page.mouse.click(146, 13); await wait(900);
await page.screenshot({ path: `${out}/dicom-browser-ct-tools-menu.png` });
// Length via the Tools menu, dragged across the axial pane
await page.mouse.click(152, 128); await wait(800);
await page.mouse.move(375, 470); await page.mouse.down();
await page.mouse.move(565, 470, { steps: 16 }); await page.mouse.up();
await wait(1200);
await page.screenshot({ path: `${out}/dicom-browser-ct-length.png` });
// Calibrate last distance to 100 mm
await page.mouse.click(146, 13); await wait(900);
await page.mouse.click(198, 550); await wait(1200);
await page.keyboard.type('100'); await wait(800);
await page.screenshot({ path: `${out}/dicom-browser-ct-calibration.png` });
await page.keyboard.press('Enter'); await wait(1000);
// Closed polygon on the same slice
await page.mouse.click(146, 13); await wait(900);
await page.mouse.click(173, 395); await wait(800);
for (const [x, y] of [[400, 420], [520, 400], [580, 500], [500, 580], [410, 540], [400, 420]]) {
  await page.mouse.click(x, y); await wait(350);
}
await page.keyboard.press('Enter'); await wait(1000);
await page.screenshot({ path: `${out}/dicom-browser-ct-annotations.png` });
// Anonymize menu
await page.mouse.click(313, 13); await wait(1000);
await page.screenshot({ path: `${out}/dicom-browser-ct-anonymize-menu.png` });
await browser.close();
console.log('captured 6 figures into', out);

// End-to-end check of the in-chat viewer against the real MCP server.
//   node tests/viewer_e2e.mjs [outdir]
// Starts `python -m agent_cad.viewer.server --http`, loads a minimal MCP Apps host
// (agent_cad/viewer/ui/test/host.js) in headless Chromium, then:
//   1. cad_show_part stem  -> click a face          -> "Claudeに送る" -> context has the face
//   2. cad_run_stress stem -> box-select a region   -> "Claudeに送る" -> context has the stress region
// Needs: node, Playwright with Chromium, CalculiX (ccx), `npm run build` in agent_cad/viewer/ui.
import { spawn } from "node:child_process";
import { readFileSync, mkdirSync, existsSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const out = path.resolve(process.argv[2] ?? path.join(root, "out/viewer-e2e"));
mkdirSync(out, { recursive: true });
const port = 18000 + Math.floor(Math.random() * 1000);
const url = `http://127.0.0.1:${port}/mcp`;
const hostJs = path.join(root, "agent_cad/viewer/ui/dist/test-host.js");
if (!existsSync(hostJs)) throw new Error("run `npm ci && npm run build` in agent_cad/viewer/ui first");

const srv = spawn(process.env.PYTHON ?? "python", ["-m", "agent_cad.viewer.server", "--http", String(port)],
  { cwd: root, env: { ...process.env, AGENT_CAD_VIEWER_DIR: out, PYTHONPATH: root }, stdio: ["ignore", "inherit", "inherit"] });
const fail = (m) => { console.error("FAIL:", m); srv.kill(); process.exit(1); };
for (let i = 0; ; i++) {
  try { await fetch(url, { method: "GET" }); break; } catch { if (i > 120) fail("server did not start"); await new Promise((r) => setTimeout(r, 500)); }
}

const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 940, height: 640 } });
page.on("console", (m) => m.type() === "error" && console.log("[page]", m.text()));
await page.route(`http://127.0.0.1:${port}/__host`, (r) => r.fulfill({ contentType: "text/html",
  body: `<!doctype html><body style="margin:0"><script>${readFileSync(hostJs, "utf8")}</script></body>` }));
await page.goto(`http://127.0.0.1:${port}/__host`);

async function viewerFrame() {
  for (let i = 0; i < 100; i++) {
    const f = page.frames().find((fr) => fr !== page.mainFrame());
    if (f && await f.evaluate(() => !!window.agentCadViewer?.state.view).catch(() => false)) return f;
    await page.waitForTimeout(200);
  }
  fail("viewer did not load a view");
}
const iframeBox = async () => page.locator("iframe").last().boundingBox();

// ---- 1. B-rep face pick
let r = await page.evaluate(([u]) => window.runTool(u, "cad_show_part", { part: "stem" }), [url]);
console.log("tools:", JSON.stringify(r.tools));
if (!r.tools.some(([n, v]) => n === "cad_fetch_view" && v?.includes("app"))) fail("app-only visibility missing");
let f = await viewerFrame();
// screen position of the bar-clamp bore face of the faceplate, projected by the viewer's camera
const target = await f.evaluate(() => {
  const V = window.agentCadViewer, b = V.state.bodies.find((B) => B.data.name === "body");
  const face = b.data.faces.find((x) => x.type === "cylinder" && x.diameter_mm > 34);   // steerer clamp outer
  const p = { x: face.center_mm[0], y: face.center_mm[1], z: face.center_mm[2] };
  const cv = document.querySelector("canvas").getBoundingClientRect();
  const THREEv = V.camera.position.clone().set(p.x, p.y, p.z).project(V.camera);
  return { id: face.id, x: cv.left + (THREEv.x + 1) / 2 * cv.width, y: cv.top + (1 - THREEv.y) / 2 * cv.height };
});
let box = await iframeBox();
await page.mouse.click(box.x + target.x, box.y + target.y);
const picked = await f.evaluate(() => [...window.agentCadViewer.state.faces]);
console.log("clicked", target.id, "-> picked", picked);
if (picked.length !== 1) fail("click did not pick a face");
await f.locator("#note").fill("ここを固定面に");
await page.screenshot({ path: path.join(out, "1_face_pick.png") });
await f.locator("#send").click();
await page.waitForFunction(() => window.hostLog.modelContext.length === 1, null, { timeout: 30000 });
let ctx = await page.evaluate(() => window.hostLog.modelContext[0].content[0].text);
console.log("model context 1:\n" + ctx.split("\nfull JSON")[0]);
if (!ctx.includes(`face ${picked[0]}`)) fail("context lacks the picked face");

// ---- 2. stress run with BCs on face ids, then a box selection
await page.evaluate(() => { document.querySelectorAll("iframe").forEach((e) => e.remove()); });
r = await page.evaluate(([u]) => window.runTool(u, "cad_run_stress", {
  part: "stem", fixed_faces: ["body/F43", "body/F44"], load_faces: ["body/F75"], force_N: [0, 0, -1000], mesh_size_mm: 3 }), [url]);
console.log("stress tool:", r.text.split("\n").slice(0, 2).join(" | "));
f = await viewerFrame();
// drag a box around the projected location of the stress maximum
const hot = await f.evaluate(() => {
  const V = window.agentCadViewer, b = V.state.bodies[0].data;
  let k = 0; b.values.forEach((v, i) => { if (v > b.values[k]) k = i; });
  const p = V.camera.position.clone().set(b.positions[3 * k], b.positions[3 * k + 1], b.positions[3 * k + 2]).project(V.camera);
  const cv = document.querySelector("canvas").getBoundingClientRect();
  return { x: cv.left + (p.x + 1) / 2 * cv.width, y: cv.top + (1 - p.y) / 2 * cv.height, vmax: b.values[k] };
});
await f.locator("#box").click();
box = await iframeBox();
await page.mouse.move(box.x + hot.x - 40, box.y + hot.y - 40);
await page.mouse.down();
await page.mouse.move(box.x + hot.x + 40, box.y + hot.y + 40, { steps: 5 });
await page.screenshot({ path: path.join(out, "2_box_drag.png") });
await page.mouse.up();
const n = await f.evaluate(() => window.agentCadViewer.state.region?.nodes.length ?? 0);
console.log("box-selected nodes:", n);
if (!n) fail("box selection is empty");
await page.screenshot({ path: path.join(out, "3_box_selected.png") });
await f.locator("#note").fill("この応力集中を下げたい");
await f.locator("#ask").click();
await page.waitForFunction(() => window.hostLog.modelContext.length === 2 && window.hostLog.messages.length === 1, null, { timeout: 30000 });
ctx = await page.evaluate(() => window.hostLog.modelContext[1].content[0].text);
console.log("model context 2:\n" + ctx.split("\nfull JSON")[0]);
if (!ctx.includes("stress region")) fail("context lacks the stress region");
const sel = JSON.parse(readFileSync(path.join(out, "selection.json"), "utf8"));
if (!sel.stress_region || sel.note !== "この応力集中を下げたい") fail("selection.json not written");
console.log("OK: selection.json", sel.stress_region.vm_max_MPa, "MPa");
await browser.close();
srv.kill();

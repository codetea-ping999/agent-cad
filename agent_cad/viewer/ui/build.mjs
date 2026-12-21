// Bundle src/main.js (three.js + ext-apps) into one self-contained dist/viewer.html.
// MCP Apps run in a sandboxed iframe with a strict CSP, so nothing is loaded from a CDN.
// Also bundles test/host.js (a minimal AppBridge host used by tests/test_viewer_ui.py).
import { build } from "esbuild";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";

const opts = { bundle: true, minify: true, format: "esm", write: false, target: "es2020", legalComments: "eof" };
const r = await build({ ...opts, entryPoints: ["src/main.js"] });
const js = r.outputFiles[0].text.replace(/<\/script/gi, "<\\/script");
const html = readFileSync("src/index.html", "utf8").replace("/*BUNDLE*/", () => js);
mkdirSync("dist", { recursive: true });
writeFileSync("dist/viewer.html", html);
console.log(`dist/viewer.html ${(html.length / 1024).toFixed(0)} KiB`);
const h = await build({ ...opts, entryPoints: ["test/host.js"], format: "iife" });
writeFileSync("dist/test-host.js", h.outputFiles[0].text);

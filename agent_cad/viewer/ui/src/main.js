// agent-cad in-chat 3D viewer (MCP App).
// Click = pick a B-rep face (Shift adds), Box mode = drag a rectangle over the stress plot.
// "Claudeに送る" records the selection on the server (cad_submit_selection) and puts the
// resolved text into the model's context (ui/update-model-context).
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { App } from "@modelcontextprotocol/ext-apps";

const $ = (id) => document.getElementById(id);
const state = { view: null, bodies: [], faces: new Set(), region: null, mode: "pick" };

// ---------- three.js scene
const host = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf4f5f7);
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 1e5);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = false;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
scene.add(sun);
const root = new THREE.Group();
scene.add(root);

function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  render();
}
function render() {
  sun.position.copy(camera.position);
  renderer.render(scene, camera);
}
controls.addEventListener("change", render);
new ResizeObserver(resize).observe(host);

// turbo-like colormap, t in [0, 1]
function cmap(t) {
  t = Math.min(1, Math.max(0, t));
  const stops = [[0.19, 0.07, 0.23], [0.16, 0.47, 0.93], [0.1, 0.8, 0.75], [0.6, 0.95, 0.25], [0.98, 0.73, 0.15], [0.85, 0.2, 0.05], [0.48, 0.02, 0.01]];
  const x = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)), f = x - i;
  return stops[i].map((a, k) => a + (stops[i + 1][k] - a) * f);
}

function loadView(view) {
  state.view = view; state.faces.clear(); state.region = null;
  root.clear(); state.bodies = [];
  const isFea = view.kind === "fea";
  const vmax = isFea ? view.range[1] : 1, vmin = isFea ? view.range[0] : 0;
  const box = new THREE.Box3();
  view.bodies.forEach((b, bi) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(b.positions, 3));
    g.setIndex(b.triangles);
    g.computeVertexNormals();
    let mat;
    if (isFea) {
      const col = new Float32Array(b.values.length * 3);
      b.values.forEach((v, i) => col.set(cmap((v - vmin) / (vmax - vmin || 1)), 3 * i));
      g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
      mat = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide });
    } else {
      mat = new THREE.MeshStandardMaterial({ color: [0xb8c2cc, 0x9fb7d0, 0xc9b79c][bi % 3], metalness: 0.25, roughness: 0.55, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
    }
    const mesh = new THREE.Mesh(g, mat);
    mesh.userData.body = bi;
    root.add(mesh);
    if (!isFea) {
      const e = new THREE.LineSegments(new THREE.EdgesGeometry(g, 28), new THREE.LineBasicMaterial({ color: 0x334455 }));
      root.add(e);
    }
    const hl = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: 0xff7a00, transparent: true, opacity: 0.75, side: THREE.DoubleSide, depthTest: true, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
    hl.geometry.setAttribute("position", g.getAttribute("position"));
    root.add(hl);
    const pts = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: 0xff00aa, size: 5, sizeAttenuation: false, depthTest: false }));
    pts.renderOrder = 10;
    root.add(pts);
    state.bodies.push({ data: b, mesh, hl, pts, geo: g });
    box.expandByObject(mesh);
  });
  const c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2 || 1;
  controls.target.copy(c);
  camera.position.copy(c).add(new THREE.Vector3(1, -1.6, 0.9).normalize().multiplyScalar(r * 3.2));
  camera.up.set(0, 0, 1);
  camera.near = r / 100; camera.far = r * 100; camera.updateProjectionMatrix();
  controls.update();
  $("legend").hidden = !isFea;
  if (isFea) {
    $("lmin").textContent = vmin.toFixed(0); $("lmax").textContent = `${vmax.toFixed(0)} MPa (99.9%)`;
    const grad = [...Array(7).keys()].map((i) => `rgb(${cmap(i / 6).map((v) => Math.round(v * 255)).join(",")})`).join(",");
    $("lbar").style.background = `linear-gradient(90deg, ${grad})`;
  }
  $("box").disabled = !isFea;
  setMode("pick");
  $("title").textContent = `${view.part ?? ""} · ${isFea ? "von Mises" : "B-rep"} · ${view.view_id ?? ""}`;
  refresh();
  resize();
}

// ---------- picking
const ray = new THREE.Raycaster();
function ndc(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  return new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
}
function pickFace(ev) {
  ray.setFromCamera(ndc(ev), camera);
  const hit = ray.intersectObjects(state.bodies.map((b) => b.mesh), false)[0];
  if (!hit) return null;
  const b = state.bodies[hit.object.userData.body].data;
  return b.faces[b.tri_face[hit.faceIndex]].id;
}

let down = null;
const rectEl = $("rect");
renderer.domElement.addEventListener("pointerdown", (ev) => {
  down = { x: ev.clientX, y: ev.clientY };
  if (state.mode === "box") { controls.enabled = false; renderer.domElement.setPointerCapture(ev.pointerId); }
});
renderer.domElement.addEventListener("pointermove", (ev) => {
  if (!down) return;
  if (state.mode === "box") {
    const r = host.getBoundingClientRect();
    Object.assign(rectEl.style, { display: "block", left: `${Math.min(down.x, ev.clientX) - r.left}px`, top: `${Math.min(down.y, ev.clientY) - r.top}px`, width: `${Math.abs(ev.clientX - down.x)}px`, height: `${Math.abs(ev.clientY - down.y)}px` });
  } else {
    const t = $("tip"), id = pickFace(ev);
    t.textContent = id ?? "";
  }
});
renderer.domElement.addEventListener("pointerup", (ev) => {
  const d = down; down = null;
  if (!d) return;
  if (state.mode === "box") {
    rectEl.style.display = "none"; controls.enabled = true;
    boxSelect(d, { x: ev.clientX, y: ev.clientY }, ev.shiftKey);
    return;
  }
  if (Math.hypot(ev.clientX - d.x, ev.clientY - d.y) > 4) return;   // that was an orbit drag
  const id = pickFace(ev);
  if (!ev.shiftKey && !ev.ctrlKey && !ev.metaKey) state.faces.clear();
  if (id) state.faces.has(id) && (ev.shiftKey || ev.ctrlKey || ev.metaKey) ? state.faces.delete(id) : state.faces.add(id);
  refresh();
});

// nodes whose screen position falls in the rectangle, whose surface faces the camera
// and that are not hidden behind other geometry
function boxSelect(a, b, add) {
  const r = renderer.domElement.getBoundingClientRect();
  const x0 = Math.min(a.x, b.x) - r.left, x1 = Math.max(a.x, b.x) - r.left, y0 = Math.min(a.y, b.y) - r.top, y1 = Math.max(a.y, b.y) - r.top;
  if (x1 - x0 < 3 || y1 - y0 < 3) return;
  const v = new THREE.Vector3(), n = new THREE.Vector3(), eye = new THREE.Vector3();
  const prev = add && state.region ? new Set(state.region.nodes) : new Set();
  let bodyIdx = state.region?.bodyIdx ?? 0, bestCount = -1, picked = null;
  state.bodies.forEach((B, bi) => {
    const P = B.geo.getAttribute("position"), N = B.geo.getAttribute("normal");
    const sel = bi === bodyIdx ? new Set(prev) : new Set(), cand = [];
    for (let i = 0; i < P.count; i++) {
      v.fromBufferAttribute(P, i); n.fromBufferAttribute(N, i);
      eye.copy(camera.position).sub(v);
      if (n.dot(eye) <= 0) continue;
      v.project(camera);
      if (v.z > 1) continue;
      const sx = (v.x + 1) / 2 * r.width, sy = (1 - v.y) / 2 * r.height;
      if (sx >= x0 && sx <= x1 && sy >= y0 && sy <= y1) cand.push(i);
    }
    // drop nodes hidden behind other surfaces (e.g. the inside of a bore): the first
    // surface hit on the ray from the eye must be at the node itself
    const meshes = state.bodies.map((X) => X.mesh), tol = camera.position.distanceTo(controls.target) * 2e-3;
    const step = Math.max(1, Math.ceil(cand.length / 6000));
    for (let k = 0; k < cand.length; k++) {
      const i = cand[k];
      v.fromBufferAttribute(P, i);
      if (step > 1 && k % step) { sel.add(i); continue; }   // very large boxes: test a subsample
      const d = camera.position.distanceTo(v);
      ray.set(camera.position, eye.copy(v).sub(camera.position).normalize());
      ray.far = d + tol;
      const hit = ray.intersectObjects(meshes, false)[0];
      if (!hit || hit.distance >= d - tol) sel.add(i);
    }
    ray.far = Infinity;
    if (sel.size > bestCount) { bestCount = sel.size; picked = { bodyIdx: bi, nodes: [...sel] }; }
  });
  if (!picked || picked.nodes.length === 0) return;
  picked.rect = [Math.round(x0), Math.round(y0), Math.round(x1), Math.round(y1)];
  state.region = picked;
  refresh();
}

function refresh() {
  state.bodies.forEach((B, bi) => {
    const tri = B.data.triangles, tf = B.data.tri_face, idx = [];
    const want = new Set(B.data.faces.map((f, i) => (state.faces.has(f.id) ? i : -1)).filter((i) => i >= 0));
    for (let t = 0; t < tf.length; t++) if (want.has(tf[t])) idx.push(tri[3 * t], tri[3 * t + 1], tri[3 * t + 2]);
    B.hl.geometry.setIndex(idx);
    const reg = state.region && state.region.bodyIdx === bi ? state.region.nodes : [];
    const P = B.geo.getAttribute("position"), pos = new Float32Array(reg.length * 3);
    reg.forEach((i, k) => pos.set([P.getX(i), P.getY(i), P.getZ(i)], 3 * k));
    B.pts.geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  });
  const lines = [...state.faces].map((id) => {
    const f = state.bodies.flatMap((B) => B.data.faces).find((x) => x.id === id);
    return `<li><b>${id}</b> ${f.type}${f.diameter_mm ? ` ⌀${f.diameter_mm}` : ""} · ${f.area_mm2} mm²</li>`;
  });
  if (state.region) {
    const B = state.bodies[state.region.bodyIdx].data;
    const vals = B.values ? state.region.nodes.map((i) => B.values[i]) : [];
    lines.push(`<li><b>範囲</b> ${state.region.nodes.length} 節点${vals.length ? ` · 最大 ${Math.max(...vals).toFixed(1)} MPa` : ""}</li>`);
  }
  $("sel").innerHTML = lines.join("") || `<li class="muted">${state.view?.kind === "fea" ? "クリックで面、範囲選択でドラッグ" : "面をクリック（Shiftで追加）"}</li>`;
  $("send").disabled = $("ask").disabled = !(state.faces.size || state.region);
  render();
}

function setMode(m) {
  state.mode = m;
  $("pick").classList.toggle("on", m === "pick");
  $("box").classList.toggle("on", m === "box");
  renderer.domElement.style.cursor = m === "box" ? "crosshair" : "default";
}
$("pick").onclick = () => setMode("pick");
$("box").onclick = () => setMode("box");
$("clear").onclick = () => { state.faces.clear(); state.region = null; refresh(); };

// ---------- host connection
let app = null;
function selectionArgs() {
  const args = { view_id: state.view.view_id, faces: [...state.faces], note: $("note").value.trim() };
  if (state.region) args.region = { body: state.bodies[state.region.bodyIdx].data.name, nodes: state.region.nodes, rect: state.region.rect };
  return args;
}
async function submit(ask) {
  const args = selectionArgs();
  window.__AGENT_CAD_LAST_SUBMIT__ = args;
  if (!app) { status("ホスト未接続（開発モード）: 選択は window.__AGENT_CAD_LAST_SUBMIT__ に保存"); return; }
  status("送信中…");
  try {
    const res = await app.callServerTool({ name: "cad_submit_selection", arguments: args });
    if (res.isError) throw new Error(res.content?.[0]?.text ?? "error");
    const text = res.content?.find((c) => c.type === "text")?.text ?? JSON.stringify(res.structuredContent);
    await app.updateModelContext({ content: [{ type: "text", text }], structuredContent: res.structuredContent });
    if (ask) {
      await app.sendMessage({ role: "user", content: [{ type: "text", text: (args.note || "この選択について見てください。") + "\n\n" + text }] });
    }
    status(ask ? "送信して質問しました" : "Claude のコンテキストに追加しました（次の発言で参照されます）");
  } catch (e) {
    status("送信失敗: " + (e?.message ?? e));
  }
}
$("send").onclick = () => submit(false);
$("ask").onclick = () => submit(true);
function status(t) { $("status").textContent = t; }

async function fetchView(vid) {
  status("メッシュ取得中…");
  const res = await app.callServerTool({ name: "cad_fetch_view", arguments: { view_id: vid } });
  if (res.isError) { status(res.content?.[0]?.text ?? "取得失敗"); return; }
  loadView(res.structuredContent);
  status("");
}

async function connect() {
  app = new App({ name: "agent-cad-viewer", version: "0.1.0" }, {}, { autoResize: false });
  app.ontoolresult = (r) => {
    const vid = r.structuredContent?.view_id;
    if (vid) fetchView(vid).catch((e) => status("取得失敗: " + e.message));
    else status(r.content?.[0]?.text ?? "");
  };
  await app.connect();
}

window.agentCadViewer = { loadView, state, boxSelect, render, camera };
if (window.__AGENT_CAD_VIEW__) {
  loadView(window.__AGENT_CAD_VIEW__);            // dev / test page with a preloaded view
} else if (window.parent !== window) {
  status("ホスト接続中…");
  connect().then(() => status("ツール結果待ち…")).catch((e) => { app = null; status("ホスト接続失敗: " + e.message); });
} else {
  status("MCP ホスト外です。window.__AGENT_CAD_VIEW__ にビューを入れて開いてください。");
}
resize();

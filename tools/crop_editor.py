"""Drag the crops on the blank and save them into the form.

The picture is the form's own reference image. Each box is where a crop is
read on that image, after the blank fit. Saving writes the geometry that
lands back on the box you left behind.

    python3 rewrite/tools/crop_editor.py

No extra packages. Open the printed address.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FORM = ROOT / "forms" / "dd1380.json"
SEAT_PATH = ROOT / "src" / "dd1380" / "form" / "seat.py"

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Crop editor</title>
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; font: 14px/1.4 ui-sans-serif, system-ui, sans-serif; color: #1c1c1c; }
  body { display: grid; grid-template-columns: 280px 1fr; height: 100vh; }
  aside { display: flex; flex-direction: column; border-right: 1px solid #d5d5d5; background: #f6f6f4; min-height: 0; }
  header, .tools, .geom { padding: 10px 12px; border-bottom: 1px solid #e2e2e2; }
  h1 { font-size: 15px; margin: 0 0 4px; }
  p.note { margin: 0; color: #555; font-size: 12px; }
  .sides { display: flex; gap: 6px; margin-top: 8px; }
  button, input, select { font: inherit; }
  button { background: #fff; border: 1px solid #b9b9b9; border-radius: 6px; padding: 4px 8px; cursor: pointer; }
  button.on, button.primary { background: #1d4e89; color: #fff; border-color: #1d4e89; }
  button:disabled { opacity: 0.45; cursor: default; }
  .tools { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .tools label { font-size: 12px; color: #444; }
  input[type="search"], input[type="number"] { width: 100%; border: 1px solid #c8c8c8; border-radius: 6px; padding: 4px 6px; }
  ul { list-style: none; margin: 0; padding: 0; overflow: auto; flex: 1; }
  li { padding: 5px 12px; cursor: pointer; display: flex; gap: 8px; align-items: baseline; }
  li small { color: #777; }
  li.on { background: #e7f0fa; }
  .swatch { width: 8px; height: 8px; border-radius: 2px; flex: 0 0 auto; align-self: center; }
  .geom { display: grid; grid-template-columns: 18px 1fr; gap: 4px 8px; align-items: center; font-size: 12px; }
  .status { padding: 8px 12px; font-size: 12px; color: #333; min-height: 34px; }
  main { position: relative; min-width: 0; min-height: 0; background: #deded8; }
  .pane { position: absolute; inset: 0; overflow: auto; }
  .stage { position: relative; margin: 16px; box-shadow: 0 1px 6px rgba(0,0,0,.25); background: #fff; }
  .stage img { display: block; width: 100%; height: 100%; user-select: none; -webkit-user-drag: none; }
  .box { position: absolute; border: 2px solid; cursor: move; }
  .box text, .box span.name { position: absolute; left: 0; top: -16px; font-size: 11px; background: #fff; padding: 0 3px; white-space: nowrap; pointer-events: none; display: none; }
  .box:hover span.name, .box.on span.name { display: block; }
  .box.on { outline: 1px solid #111; z-index: 2; }
  .handle { position: absolute; width: 9px; height: 9px; background: #fff; border: 1px solid #111; }
  .handle.nw { left: -5px; top: -5px; cursor: nwse-resize; }
  .handle.ne { right: -5px; top: -5px; cursor: nesw-resize; }
  .handle.sw { left: -5px; bottom: -5px; cursor: nesw-resize; }
  .handle.se { right: -5px; bottom: -5px; cursor: nwse-resize; }
  .box .handle { display: none; }
  .box.on .handle { display: block; }
</style>
</head>
<body>
<aside>
  <header>
    <h1>Crops on the blank</h1>
    <p class="note" id="note">Loading the form.</p>
    <div class="sides" id="sides"></div>
  </header>
  <div class="tools">
    <button id="zoom-out" type="button">−</button>
    <button id="zoom-in" type="button">+</button>
    <button id="zoom-fit" type="button">Fit</button>
    <button id="save" class="primary" type="button" disabled>Save</button>
    <button id="undo" type="button" disabled>Undo</button>
  </div>
  <div class="tools">
    <input id="find" type="search" placeholder="Find a crop">
  </div>
  <ul id="list"></ul>
  <div class="geom" id="geom"></div>
  <div class="status" id="status"></div>
</aside>
<main>
  <div class="pane" id="pane">
    <div class="stage" id="stage">
      <img id="sheet" alt="Blank form">
    </div>
  </div>
</main>
<script type="module">
const kindColor = { text: "#1d4e89", checkbox: "#b42318", diagram: "#067647" };
let state = null;
let sideName = null;
let selected = null;
let zoom = 1;
let dirty = false;
let baseline = "";
const undo = [];

const note = document.getElementById("note");
const sidesEl = document.getElementById("sides");
const listEl = document.getElementById("list");
const stage = document.getElementById("stage");
const sheet = document.getElementById("sheet");
const pane = document.getElementById("pane");
const statusEl = document.getElementById("status");
const saveBtn = document.getElementById("save");
const undoBtn = document.getElementById("undo");

function side() { return state.sides[sideName]; }

function snapshot() {
  return JSON.stringify(Object.values(state.sides).map(item => item.regions.map(region => region.geometry)));
}

function mark() {
  dirty = snapshot() !== baseline;
  saveBtn.disabled = !dirty;
  saveBtn.textContent = dirty ? "Save" : "Saved";
}

function pushUndo() {
  undo.push(JSON.stringify(side().regions.map(r => r.geometry)));
  if (undo.length > 40) undo.shift();
  undoBtn.disabled = false;
}

function applyZoom() {
  const s = side();
  stage.style.width = (s.width * zoom) + "px";
  stage.style.height = (s.height * zoom) + "px";
}

function fit() {
  const s = side();
  const pad = 32;
  zoom = Math.min((pane.clientWidth - pad) / s.width, (pane.clientHeight - pad) / s.height);
  zoom = Math.max(zoom, 0.15);
  applyZoom();
}

function color(kind) { return kindColor[kind] || "#555"; }

function renderSides() {
  sidesEl.replaceChildren();
  for (const name of Object.keys(state.sides)) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.className = name === sideName ? "on" : "";
    button.addEventListener("click", () => { sideName = name; selected = null; undo.length = 0; undoBtn.disabled = true; render(); fit(); });
    sidesEl.appendChild(button);
  }
}

function renderNote() {
  const s = side();
  const shift = s.shift;
  const fitText = shift
    ? `The blank fit moves boxes (scale ${shift.scale.toFixed(3)}, offset ${shift.offset.toFixed(1)} px). The boxes here are the crops that get read.`
    : "These boxes are the crops that get read. This blank did not need a fit.";
  note.textContent = `${state.form_id} ${sideName}. ${s.regions.length} crops. ${fitText}`;
}

function renderList() {
  const query = document.getElementById("find").value.trim().toLowerCase();
  listEl.replaceChildren();
  const rows = side().regions
    .map((region, index) => ({ region, index }))
    .filter(({ region }) => !query || region.id.includes(query) || region.kind.includes(query))
    .sort((a, b) => a.region.geometry.y - b.region.geometry.y || a.region.geometry.x - b.region.geometry.x);
  for (const { region, index } of rows) {
    const item = document.createElement("li");
    item.className = index === selected ? "on" : "";
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = color(region.kind);
    const name = document.createElement("span");
    name.textContent = region.id;
    const kind = document.createElement("small");
    kind.textContent = region.kind;
    item.append(swatch, name, kind);
    item.addEventListener("click", () => { selected = index; renderBoxes(); renderList(); renderGeom(); reveal(); });
    listEl.appendChild(item);
  }
}

function placeBox(box, region, index) {
  const g = region.geometry;
  box.className = "box" + (index === selected ? " on" : "");
  box.style.left = (g.x * 100) + "%";
  box.style.top = (g.y * 100) + "%";
  box.style.width = (g.width * 100) + "%";
  box.style.height = (g.height * 100) + "%";
  box.style.borderColor = color(region.kind);
  box.style.background = color(region.kind) + "22";
}

function renderBoxes() {
  const existing = stage.querySelectorAll(".box");
  if (existing.length !== side().regions.length) {
    for (const old of existing) old.remove();
    side().regions.forEach((region, index) => {
      const box = document.createElement("div");
      box.dataset.index = String(index);
      const label = document.createElement("span");
      label.className = "name";
      label.style.color = color(region.kind);
      label.textContent = region.id;
      box.appendChild(label);
      for (const corner of ["nw", "ne", "sw", "se"]) {
        const handle = document.createElement("div");
        handle.className = "handle " + corner;
        handle.dataset.corner = corner;
        box.appendChild(handle);
      }
      box.addEventListener("pointerdown", (event) => onBoxPointer(event, index));
      placeBox(box, region, index);
      stage.appendChild(box);
    });
    return;
  }
  side().regions.forEach((region, index) => placeBox(existing[index], region, index));
}

function renderGeom() {
  const root = document.getElementById("geom");
  root.replaceChildren();
  if (selected == null) return;
  const region = side().regions[selected];
  const s = side();
  const g = region.geometry;
  const fields = [
    ["x", g.x, s.width],
    ["y", g.y, s.height],
    ["w", g.width, s.width],
    ["h", g.height, s.height],
  ];
  for (const [name, unit, pixels] of fields) {
    const label = document.createElement("label");
    label.textContent = name;
    const input = document.createElement("input");
    input.type = "number";
    input.step = "1";
    input.value = String(Math.round(unit * pixels));
    input.addEventListener("change", () => {
      pushUndo();
      const next = Number(input.value) / pixels;
      const key = { x: "x", y: "y", w: "width", h: "height" }[name];
      region.geometry[key] = next;
      clamp(region.geometry);
      mark();
      renderBoxes();
      renderGeom();
    });
    root.append(label, input);
  }
}

function render() {
  const s = side();
  sheet.src = "/image/" + encodeURIComponent(sideName) + "?v=" + state.revision;
  renderSides();
  renderNote();
  renderList();
  renderBoxes();
  renderGeom();
  applyZoom();
  statusEl.textContent = "";
}

function reveal() {
  if (selected == null) return;
  const g = side().regions[selected].geometry;
  const x = (g.x + g.width / 2) * stage.clientWidth + 16;
  const y = (g.y + g.height / 2) * stage.clientHeight + 16;
  pane.scrollLeft = x - pane.clientWidth / 2;
  pane.scrollTop = y - pane.clientHeight / 2;
}

function clamp(g) {
  g.x = Math.min(Math.max(g.x, 0), 1);
  g.y = Math.min(Math.max(g.y, 0), 1);
  g.width = Math.min(Math.max(g.width, 0.002), 1 - g.x);
  g.height = Math.min(Math.max(g.height, 0.002), 1 - g.y);
}

function point(event) {
  const rect = stage.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) / rect.width,
    y: (event.clientY - rect.top) / rect.height,
  };
}

function onBoxPointer(event, index) {
  event.preventDefault();
  event.stopPropagation();
  selected = index;
  const region = side().regions[index];
  const start = point(event);
  const original = { ...region.geometry };
  const corner = event.target.dataset.corner || "";
  pushUndo();
  event.target.setPointerCapture(event.pointerId);
  function move(ev) {
    const now = point(ev);
    const dx = now.x - start.x;
    const dy = now.y - start.y;
    const g = region.geometry;
    if (!corner) {
      g.x = original.x + dx;
      g.y = original.y + dy;
      g.width = original.width;
      g.height = original.height;
    } else {
      let x = original.x;
      let y = original.y;
      let right = original.x + original.width;
      let bottom = original.y + original.height;
      if (corner.includes("w")) x = original.x + dx;
      if (corner.includes("e")) right = original.x + original.width + dx;
      if (corner.includes("n")) y = original.y + dy;
      if (corner.includes("s")) bottom = original.y + original.height + dy;
      g.x = Math.min(x, right);
      g.y = Math.min(y, bottom);
      g.width = Math.abs(right - x);
      g.height = Math.abs(bottom - y);
    }
    clamp(g);
    mark();
    renderBoxes();
  }
  function up() {
    event.target.removeEventListener("pointermove", move);
    event.target.removeEventListener("pointerup", up);
    renderList();
    renderGeom();
  }
  event.target.addEventListener("pointermove", move);
  event.target.addEventListener("pointerup", up);
  renderList();
  renderGeom();
}

let panning = null;
pane.addEventListener("pointerdown", (event) => {
  if (event.target !== pane && event.target !== sheet && event.target !== stage) return;
  panning = { x: event.clientX, y: event.clientY, left: pane.scrollLeft, top: pane.scrollTop };
  pane.setPointerCapture(event.pointerId);
});
pane.addEventListener("pointermove", (event) => {
  if (!panning) return;
  pane.scrollLeft = panning.left - (event.clientX - panning.x);
  pane.scrollTop = panning.top - (event.clientY - panning.y);
});
pane.addEventListener("pointerup", () => { panning = null; });

pane.addEventListener("wheel", (event) => {
  event.preventDefault();
  const before = point(event);
  const next = zoom * (event.deltaY < 0 ? 1.1 : 1 / 1.1);
  zoom = Math.min(Math.max(next, 0.15), 6);
  applyZoom();
  const after = stage.getBoundingClientRect();
  pane.scrollLeft += (after.left + before.x * after.width) - event.clientX;
  pane.scrollTop += (after.top + before.y * after.height) - event.clientY;
}, { passive: false });

document.getElementById("zoom-in").addEventListener("click", () => { zoom = Math.min(zoom * 1.2, 6); applyZoom(); });
document.getElementById("zoom-out").addEventListener("click", () => { zoom = Math.max(zoom / 1.2, 0.15); applyZoom(); });
document.getElementById("zoom-fit").addEventListener("click", fit);
document.getElementById("find").addEventListener("input", renderList);

document.addEventListener("keydown", (event) => {
  if (event.target.matches("input") || selected == null) return;
  const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  const step = arrows[event.key];
  if (!step) return;
  event.preventDefault();
  pushUndo();
  const s = side();
  const pixels = event.shiftKey ? 10 : 1;
  const g = s.regions[selected].geometry;
  g.x += step[0] * pixels / s.width;
  g.y += step[1] * pixels / s.height;
  clamp(g);
  mark();
  renderBoxes();
  renderGeom();
});

undoBtn.addEventListener("click", () => {
  const previous = undo.pop();
  undoBtn.disabled = undo.length === 0;
  if (!previous) return;
  const geometries = JSON.parse(previous);
  side().regions.forEach((region, index) => { region.geometry = geometries[index]; });
  mark();
  renderBoxes();
  renderList();
  renderGeom();
});

saveBtn.addEventListener("click", async () => {
  saveBtn.disabled = true;
  statusEl.textContent = "Saving.";
  const body = { sides: {} };
  for (const [name, item] of Object.entries(state.sides)) {
    body.sides[name] = item.regions.map(region => ({ id: region.id, geometry: region.geometry }));
  }
  const response = await fetch("/api/save", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const payload = await response.json();
  if (!response.ok) {
    statusEl.textContent = payload.error || "Save failed.";
    saveBtn.disabled = false;
    return;
  }
  state.revision = payload.revision;
  baseline = snapshot();
  mark();
  statusEl.textContent = payload.written ? "Saved into the form." : "Nothing to save.";
});

window.addEventListener("beforeunload", (event) => {
  if (!dirty) return;
  event.preventDefault();
  event.returnValue = "";
});

const loaded = await fetch("/api/state").then(r => r.json());
state = loaded;
sideName = Object.keys(state.sides)[0];
baseline = snapshot();
mark();
render();
requestAnimationFrame(fit);
</script>
</body>
</html>
"""


def _seat_module():
    spec = importlib.util.spec_from_file_location("dd1380_form_seat", SEAT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SEAT = _seat_module()


def _image_bytes(reference: dict) -> bytes:
    image = reference["image"]
    if isinstance(image, str):
        return base64.b64decode(image)
    return bytes(image)


def _gray(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("L"))


def apply_shift(geometry: dict, shift, height: int) -> dict:
    """The crop on the blank. Matches the page seat, including its clamp."""

    placed = dict(geometry)
    if shift is None:
        return placed
    top = shift.scale * geometry["y"] * height + shift.offset
    box_height = shift.scale * geometry["height"] * height
    y = min(max(top / height, 0.0), 1.0)
    placed["y"] = y
    placed["height"] = min(max(box_height / height, 1e-4), 1.0 - y)
    return placed


def remove_shift(geometry: dict, shift, height: int) -> dict:
    """Stored geometry whose seated crop is the box on the blank."""

    stored = dict(geometry)
    if shift is None:
        return stored
    top = (geometry["y"] * height - shift.offset) / shift.scale
    box_height = geometry["height"] * height / shift.scale
    y = min(max(top / height, 0.0), 1.0)
    stored["y"] = y
    stored["height"] = min(max(box_height / height, 1e-4), 1.0 - y)
    return stored


class Editor:
    def __init__(self, form_path: Path):
        self.form_path = form_path
        self.revision = 0
        self.form = json.loads(form_path.read_text())
        self._cache: dict[str, tuple[bytes, np.ndarray, object]] = {}

    def _prepared(self, name: str):
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        side = self.form["sides"][name]
        data = _image_bytes(side["reference"])
        gray = _gray(data)
        centers = [
            (
                (region["geometry"]["x"] + region["geometry"]["width"] / 2) * gray.shape[1],
                (region["geometry"]["y"] + region["geometry"]["height"] / 2) * gray.shape[0],
            )
            for region in side["regions"]
            if region.get("kind") == "checkbox"
        ]
        shift = SEAT.seat_shift(gray, centers)
        cached = (data, gray, shift)
        self._cache[name] = cached
        return cached

    def state(self) -> dict:
        sides = {}
        for name, side in self.form["sides"].items():
            _data, gray, shift = self._prepared(name)
            height = int(gray.shape[0])
            sides[name] = {
                "width": int(gray.shape[1]),
                "height": height,
                "shift": None if shift is None else {"scale": shift.scale, "offset": shift.offset},
                "regions": [
                    {
                        "id": region["id"],
                        "kind": region.get("kind", ""),
                        "label": region.get("label", region["id"]),
                        "geometry": apply_shift(region["geometry"], shift, height),
                    }
                    for region in side["regions"]
                ],
            }
        return {
            "form_id": self.form.get("form_id", ""),
            "revision": self.revision,
            "path": str(self.form_path),
            "sides": sides,
        }

    def image(self, name: str) -> bytes:
        data, _gray_image, _shift = self._prepared(name)
        return data

    def save(self, payload: dict) -> bool:
        incoming = payload.get("sides") or {}
        changed = False
        for name, regions in incoming.items():
            if name not in self.form["sides"]:
                raise ValueError(f"Unknown side {name}.")
            _data, gray, shift = self._prepared(name)
            height = int(gray.shape[0])
            by_id = {region["id"]: region for region in self.form["sides"][name]["regions"]}
            seen = []
            for item in regions:
                region = by_id.get(item.get("id"))
                geometry = item.get("geometry") or {}
                if region is None or not all(key in geometry for key in ("x", "y", "width", "height")):
                    raise ValueError(f"{name} crop {item.get('id')!r} does not match the form.")
                stored = remove_shift(
                    {
                        "x": float(geometry["x"]),
                        "y": float(geometry["y"]),
                        "width": float(geometry["width"]),
                        "height": float(geometry["height"]),
                    },
                    shift,
                    height,
                )
                current = region["geometry"]
                if any(abs(float(current[key]) - stored[key]) > 1e-6 for key in ("x", "y", "width", "height")):
                    current.update(stored)
                    changed = True
                seen.append(region["id"])
            if len(seen) != len(by_id) or len(set(seen)) != len(by_id):
                raise ValueError(f"{name} did not include every crop.")
        if not changed:
            return False
        self.form_path.write_text(json.dumps(self.form, indent=2) + "\n")
        self.revision += 1
        return True


class Handler(BaseHTTPRequestHandler):
    editor: Editor

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            return
        if path == "/api/state":
            self._send(200, json.dumps(self.editor.state()).encode(), "application/json")
            return
        if path.startswith("/image/"):
            name = path.removeprefix("/image/")
            if name not in self.editor.form["sides"]:
                self._send(404, b"unknown side", "text/plain")
                return
            self._send(200, self.editor.image(name), "image/png")
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/api/save":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            written = self.editor.save(payload)
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            body = json.dumps({"error": str(exc)}).encode()
            self._send(400, body, "application/json")
            return
        body = json.dumps({"ok": True, "written": written, "revision": self.editor.revision}).encode()
        self._send(200, body, "application/json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Drag crops on the form's blank image.")
    parser.add_argument("--form", type=Path, default=FORM)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    editor = Editor(args.form)
    Handler.editor = editor
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Crop editor at http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

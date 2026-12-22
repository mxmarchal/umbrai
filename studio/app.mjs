import { controls22, direction22, unpack22, opening22 } from "./settings.mjs";
import { viewport22 } from "./viewport.mjs";

const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const show = (id, on) => { $(id).hidden = !on; };
const mark = (el, on) => el.setAttribute("aria-pressed", String(on));
const val = id => Number($(id).value);

const labels = { primary: "Precision 2.2", compact: "Compact 2.2", before: "Product only" };
const names = {
  combined: "composite",
  shadow: "shadow",
  product: "product",
  mask: "mask",
  skin: "inner",
  direct: "direct",
  near: "diffuse-contact",
  tight: "tight-contact",
  ambient: "ambient",
};
const SAMPLE_ORDER = [
  "mango", "spindle", "pear", "sconce", "B071PDYKYB", "glaze",
  "shelves", "petal", "whisk", "teapot", "bun", "squash",
  "loop", "mug", "B078JGHZT3", "B08G1YWN8L", "B07B7DPKRJ",
  "B075X1T4ZS", "B07B7BRXCK", "B07QD6V1VT", "B075ZBW1RR",
];

const fmt = n => n.toLocaleString("en-US");
const counts = controls22();
let ui = { networks: {}, entries: {}, order: [] };
let timer;

function message(text, important = false) {
  clearTimeout(timer);
  $("message").querySelector("span").textContent = text;
  show("message", true);
  if (!important) timer = setTimeout(() => show("message", false), 3700);
}
function fail(err) {
  if ($("modal").open) $("modal").close();
  message(err?.message || String(err), true);
}
$("message").querySelector("button").onclick = () => show("message", false);

function download(file, filename) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

const requests = new Map();
const examples = new Map();
const engine = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
let seq = 0, serial = 0, revision = 0;
let initialized = false, opening = false, drawing = false, saving = false, waiting = false, last = null;
let current = null, mode = "combined", compare = false, style = "studio";
let changed = false;
const view = viewport22($, () => { if (current) request(); });

function ask(type, body, transfer = []) {
  const ticket = ++seq;
  return new Promise((resolve, reject) => {
    requests.set(ticket, { resolve, reject });
    try { engine.postMessage({ ticket, type, ...body }, transfer); }
    catch (error) { requests.delete(ticket); reject(error); }
  });
}
engine.onmessage = ({ data }) => {
  const request = requests.get(data.ticket);
  if (!request) return;
  requests.delete(data.ticket);
  if (data.error) request.reject(Error(data.error));
  else request.resolve({ ...data.result, ms: data.ms });
};
engine.onerror = () => {
  const err = Error("Inference engine failed to initialize. Open Studio in a modern Chrome, Firefox, Edge, or Safari browser.");
  initialized = false;
  for (const item of requests.values()) item.reject(err);
  requests.clear();
  fail(err);
  updateState();
};

function updateState() {
  const busy = opening || drawing || saving;
  const disabled = !initialized || opening || saving || !current;
  $("import").disabled = !initialized || opening || saving;
  $("export").disabled = disabled || !last || last.serial !== current?.serial;
  $("mask-button").disabled = $("save-settings").disabled = disabled;
  $("load-settings").disabled = disabled;
  for (const b of all("#pictures button")) b.disabled = !initialized || opening || saving;
  document.body.classList.toggle("busy", busy);
  $("stage").setAttribute("aria-busy", busy);
  if (saving) $("speed").textContent = "Exporting…";
  else if (opening) $("speed").textContent = "Matting…";
  else if (last) $("speed").textContent = fmt(Math.round(last.ms)) + " ms";
  else $("speed").textContent = "";
}

function setNumber(id, value) {
  $(id).value = value;
  const [, , lo, hi, , unit] = counts.find(a => a[0] === id);
  const n = val(id);
  $(id).style.setProperty("--pct", (100 * (n - lo) / (hi - lo)) + "%");
  const text = unit === "×" ? (n / 100).toFixed(2) + "×" : n + unit;
  $(id + "-value").textContent = text;
  $(id).setAttribute("aria-valuetext", text);
}
function setMany(values) {
  for (const [k, v] of Object.entries(values)) setNumber(k, v);
}
function makeSliders() {
  for (const [id, label, lo, hi, value, , holder] of counts) {
    const wrap = document.createElement("div"), title = document.createElement("label");
    const out = document.createElement("output"), input = document.createElement("input");
    wrap.className = "slider";
    input.type = "range"; input.step = 1; input.min = lo; input.max = hi; input.id = id;
    title.htmlFor = id; title.textContent = label;
    out.id = id + "-value"; out.htmlFor.add(id); title.append(out);
    wrap.append(title, input); $(holder).append(wrap);
    setNumber(id, value);
    input.oninput = () => {
      setNumber(id, input.value);
      if (["azimuth", "elevation", "key", "near", "tight", "softness", "power", "inverseHeight"].includes(id)) changed = true;
      request();
    };
    input.ondblclick = () => { input.value = value; input.oninput(); };
  }
  for (let i = 0; i < 72; i++) {
    if (i % 18 === 0) continue;
    const tick = document.createElementNS("http://www.w3.org/2000/svg", "path");
    tick.setAttribute("d", i % 3 === 0 ? "M120 24v6" : "M120 24v3");
    tick.setAttribute("transform", "rotate(" + 5 * i + " 120 120)");
    $("ticks").append(tick);
  }
}

function aim(e) {
  const point = new DOMPoint(e.clientX, e.clientY).matrixTransform($("dial").getScreenCTM().inverse());
  setMany(direction22((point.x - 120) / 96, (point.y - 120) / 96, val("azimuth")));
  changed = true;
  request();
}
$("dial").onpointerdown = e => {
  if (e.button !== 0 || !e.isPrimary) return;
  $("dial").setPointerCapture(e.pointerId);
  aim(e);
};
$("dial").onpointermove = e => { if ($("dial").hasPointerCapture(e.pointerId)) aim(e); };

function showLight() {
  const x = 96 * (90 - val("elevation")) / 85;
  $("pointer").setAttribute("transform", "rotate(" + (-val("azimuth")) + " 120 120)");
  $("bearing").setAttribute("x2", 120 + x);
  $("dot").setAttribute("cx", 120 + x);
  $("sunring").setAttribute("cx", 120 + x);
  $("sunring").setAttribute("r", 15 + val("softness") * .15);
  $("ellipse").setAttribute("rx", 11 + x * .39);
  $("ellipse").setAttribute("cx", 120 - x * .4);
  for (const button of all("[data-style]")) mark(button, !changed && style === button.dataset.style);
  for (const k of ["key", "near", "tight"]) $(k).disabled = style === "linear";
  $("weights-note").textContent = style === "linear"
    ? "Natural mode combines direct and ambient occlusion in linear light. Switch to Studio to tune each layer."
    : "The full shadow layer extends beneath the product for clean recomposition.";
  $("inner-note").textContent = val("inner")
    ? "Inner grounding darkens the base of the product while preserving its alpha channel."
    : "At 0%, inner grounding leaves product colors completely untouched.";
  show("manual-camera", !$("auto-camera").checked);
  show("manual-height", !$("auto-height").checked);
  $("preserve").disabled = !$("relay").checked;
}

const looks = {
  studio: [136, 61, 21, 90, 46, 72, 65, 12],
  close: [124, 78, 7, 100, 6, 86, 72, 0],
  side: [164, 27, 14, 95, 70, 44, 60, 12],
  linear: [39, 52, 38, 100, 46, 72, 65, 12],
};
function selectStyle(name) {
  const [azimuth, elevation, softness, power, key, near, tight, inverseHeight] = looks[name];
  setMany({ azimuth, elevation, softness, power, key, near, tight, inverseHeight });
  style = name; changed = false; request();
}
for (const btn of all("[data-style]")) btn.onclick = () => selectStyle(btn.dataset.style);

function settings() {
  const out = {
    style, padding: val("padding"), relay: $("relay").checked,
    preserve: $("preserve").checked, framing: $("framing").value
  };
  for (const [id, , , , , unit] of counts) out[id] = val(id) / (unit === "°" ? 1 : 100);
  if ($("auto-camera").checked) out.camera = null;
  if ($("auto-height").checked) out.height = null;
  return out;
}

function compatible() {
  const id = $("network").value;
  for (const option of $("against").options) option.disabled = option.value === id;
  if ($("against").value === id) $("against").value = "before";
  const meta = ui.networks[id];
  if (meta) {
    $("network-note").textContent =
      `${fmt(meta.parameters)} parameters · ${meta.side}×${meta.side} internal grid · ${(meta.bytes / 1048576).toFixed(2)} MB ONNX.`;
  }
}

function applyRecipe(r) {
  $("network").value = r.network;
  compatible();
  style = r.style;
  changed = true;
  $("padding").value = String(r.padding);
  $("framing").value = r.framing;
  $("relay").checked = r.relay;
  $("preserve").checked = r.preserve;
  $("auto-camera").checked = r.autoCamera;
  $("auto-height").checked = r.autoHeight;
  setMany(r.values);
  view.home();
}

for (const key of ["relay", "preserve", "auto-camera", "auto-height", "framing", "padding", "network"]) {
  $(key).onchange = () => {
    if (key === "padding") view.home();
    if (key === "network") compatible();
    if (last && key === "auto-camera" && !$("auto-camera").checked) {
      setNumber("camera", Math.round(last.estimate.camera));
      setNumber("lens", Math.round(100 * last.estimate.lens));
    }
    if (last && key === "auto-height" && !$("auto-height").checked) {
      setNumber("height", Math.round(100 * last.estimate.height));
    }
    request();
  };
}

function chooseLayer(id) {
  mode = id;
  const regular = all("[data-layer]");
  for (const button of regular) mark(button, id === button.dataset.layer);
  const diagnostic = !regular.some(btn => btn.dataset.layer === id);
  $("inspect").value = diagnostic ? id : "";
  $("inspect-name").textContent = diagnostic ? $("inspect").selectedOptions[0].textContent : "Maps";
  $("inspect").parentNode.classList.toggle("active", diagnostic);
  request();
}
for (const btn of all("[data-layer]")) btn.onclick = () => chooseLayer(btn.dataset.layer);
$("inspect").onchange = () => chooseLayer($("inspect").value);
for (const btn of all("[data-tab]")) btn.onclick = () => {
  for (const el of all("[data-tab]")) {
    mark(el, btn === el);
    show(el.dataset.tab, btn === el);
  }
  $("panels").scrollTop = 0;
};

function setCompare(on) {
  compare = on; mark($("compare"), on); request();
}
$("compare").onclick = () => setCompare(!compare);
$("against").onchange = () => setCompare(true);
$("reset-button").onclick = () => {
  for (const [k, , , , n] of counts) setNumber(k, n);
  for (const k of ["auto-camera", "auto-height", "preserve", "relay"]) $(k).checked = true;
  $("framing").value = "mix"; $("padding").value = "0";
  view.reset(); selectStyle("studio");
};

function request() {
  showLight();
  revision++;
  if (!current || !initialized) return;
  waiting = true;
  if (!drawing && !opening && !saving) queueMicrotask(pump);
}

function command(key, save) {
  return {
    model: $("network").value, settings: settings(), mode: key, serial: current.serial,
    compare: !save && compare ? $("against").value : null,
    save, limit: Math.min(1850, Math.round(1050 * view.scale())), credit: current.credit
  };
}

function feedback(out) {
  const { estimate: { camera, height, relay, views } } = out;
  $("camera-note").textContent =
    `Estimated from photo · ${Math.round(camera)}° camera angle, ${Math.round(100 * height)}% relative height.`;
  const notes = {
    off: "Shadow is bounded to the initial multi-crop windows.",
    inside: "Initial crops already cover the full canvas.",
    protected: "Original photo frame preserved. Uncheck to extend a small off-center object's shadow.",
    empty: "Shadow is faint near the crop border; no extra pass needed.",
    active: "Out-of-frame continuation active opposite the light source.",
  };
  $("continuation").textContent = `${notes[relay.state]} (${views} crops evaluated)`;
  $("size").textContent = `${fmt(out.frame.w)} × ${fmt(out.frame.h)} px`;
  show("larger", out.touches && val("padding") < 1);
  $("larger").classList.toggle("split", !!out.compare);
  $("speed").title = `Local browser preview · ${out.encoded} photo encode(s), ${out.calls} lamp projection(s)`;
}

$("larger").onclick = () => {
  const select = $("padding");
  select.selectedIndex = Math.min(select.options.length - 1, select.selectedIndex + 1);
  select.onchange();
  message(`Added ${Math.round(val("padding") * 100)}% canvas padding. Adjust anytime under Finish.`);
};

async function pump() {
  if (drawing || opening || saving || !current || !waiting || !initialized) return;
  const index = revision;
  const req = command(mode, false);
  waiting = false; drawing = true; updateState();
  try {
    const out = await ask("draw", req);
    if (current?.serial !== out.serial || opening) return;
    if (req.mode !== mode || out.model !== $("network").value ||
      out.compare !== (compare ? $("against").value : null)) return;
    last = out;
    view.mount(out, labels[out.compare] || "", labels[out.model]);
    feedback(out);
    show("initial", false);
  } catch (e) {
    if (index === revision) {
      if (req.settings.padding && e.message.includes("padding")) {
        $("padding").value = "0";
        message("Canvas too large; padding reset to 0%.", true);
        request();
      } else {
        last = null; fail(e);
        show("initial", false);
      }
    }
  } finally {
    drawing = false; updateState();
    if (waiting && !opening && !saving) queueMicrotask(pump);
  }
}

function selectPhoto() {
  $("name").textContent = current.name;
  $("name").title = current.name;
  $("matte").textContent = current.mode;
  $("clean").checked = current.clean;
  $("selection-info").textContent = `${current.mode} · ${fmt(current.w)} × ${fmt(current.h)} px`;
  show("clean-box", current.canClean);
  show("clear-mask", !!current.mask);
  for (const el of all("#pictures button")) mark(el, current.code === el.dataset.code);
  $("license-note").textContent = current.credit?.collection === "Amazon Berkeley Objects"
    ? `Photo © Amazon.com · CC BY 4.0 · ${current.code}. Retain attribution when sharing derived images.`
    : "";
}

async function openPhoto({ file, mask = null, credit = null, name, code = null, clean = false }, keepView = false, recipe = null) {
  if (!initialized || opening || saving) return;
  opening = true; revision++; waiting = false; updateState(); show("message", false);
  try {
    const loaded = await ask("open", { file, mask, serial: ++serial, clean });
    current = { ...loaded, file, mask, credit, name, code };
    last = null;
    selectPhoto();
    if (!keepView) view.reset();
    if (recipe) applyRecipe(recipe);
    return true;
  } catch (e) {
    if (current) selectPhoto();
    fail(e);
  } finally {
    opening = false;
    updateState();
    if (current) request();
  }
}

async function openExample(code) {
  const credit = ui.entries[code];
  let blob = examples.get(code);
  if (!blob) {
    const res = await fetch(new URL("./samples/" + credit.file, import.meta.url));
    if (!res.ok) throw Error(`Failed to fetch sample '${code}'.`);
    blob = await res.blob();
    examples.set(code, blob);
  }
  return openPhoto({ file: blob, name: credit.label, credit, code });
}

function filmState() {
  const row = $("pictures"), end = row.scrollWidth - row.clientWidth;
  $("film-back").disabled = row.scrollLeft < 1;
  $("film-next").disabled = row.scrollLeft > end - 2;
}

function pictureList() {
  const list = $("pictures");
  for (const code of ui.order) {
    const item = ui.entries[code];
    const b = document.createElement("button"), img = new Image();
    b.dataset.code = code;
    b.title = `${item.label} · ${item.collection}`;
    b.setAttribute("aria-label", item.label);
    mark(b, false);
    img.alt = "";
    img.loading = "lazy";
    img.src = new URL("./samples/" + item.file, import.meta.url).href;
    img.draggable = false;
    b.append(img);
    b.onclick = () => {
      b.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "smooth" });
      openExample(code).catch(fail);
    };
    list.append(b);
  }
  const scroll = dir => list.scrollBy({ left: dir * Math.round(list.clientWidth * .8), behavior: "smooth" });
  $("film-back").onclick = () => scroll(-1);
  $("film-next").onclick = () => scroll(1);
  list.onscroll = filmState;
  new ResizeObserver(filmState).observe(list);
  filmState();
}

const ownPhoto = file => openPhoto({ file, name: file.name || "Uploaded photo" });
function picker(id, fn) {
  const slot = $(id);
  slot.onchange = async () => {
    const file = slot.files[0];
    slot.value = "";
    if (file) {
      try { await fn(file); }
      catch (e) { fail(e); }
    }
  };
  return () => slot.click();
}
$("import").onclick = picker("pick-photo", ownPhoto);
$("load-mask").onclick = picker("pick-mask", file => {
  $("modal").close();
  return openPhoto({ ...current, mask: file, clean: false }, true);
});
$("clear-mask").onclick = () => {
  $("modal").close(); openPhoto({ ...current, mask: null }, true);
};
$("clean").onchange = () => {
  $("modal").close(); openPhoto({ ...current, clean: $("clean").checked }, true);
};
$("load-settings").onclick = picker("pick-settings", async f => {
  if (f.size > 65536) throw Error("Recipe file exceeds 64 KiB limit.");
  let raw;
  try { raw = JSON.parse(await f.text()); }
  catch { throw Error("Unreadable JSON file."); }
  const recipe = unpack22(raw, ui.networks);
  if (!current || opening || saving) return;
  if (current.canClean && current.clean !== recipe.clean) {
    if (!await openPhoto({ ...current, clean: recipe.clean }, true, recipe)) return;
  } else {
    applyRecipe(recipe);
    request();
  }
  message(recipe.clean && !current.canClean
    ? "Recipe applied. Explicit alpha/mask takes precedence over shadow removal."
    : "Recipe applied to current photo.");
});

let dragDepth = 0;
const dragFile = e => e.dataTransfer?.types?.includes("Files");
window.addEventListener("dragenter", e => {
  if (!dragFile(e)) return;
  e.preventDefault();
  if (++dragDepth === 1) show("drop", true);
});
window.addEventListener("dragleave", e => {
  if (dragFile(e) && --dragDepth <= 0) { dragDepth = 0; show("drop", false); }
});
window.addEventListener("dragover", e => {
  if (dragFile(e)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; }
});
window.addEventListener("drop", e => {
  if (!dragFile(e)) return;
  e.preventDefault(); dragDepth = 0; show("drop", false);
  const file = e.dataTransfer.files[0];
  if (!file) return;
  if ($("modal").open) $("modal").close();
  ownPhoto(file);
});
window.addEventListener("paste", e => {
  const file = e.clipboardData?.files?.[0];
  if (file?.type.startsWith("image/") && !$("modal").open) { e.preventDefault(); ownPhoto(file); }
});

function dialog(id, title) {
  $("title").textContent = title;
  for (const panel of all("#modal > section")) panel.hidden = panel.id !== id;
  $("modal").showModal();
  $("modal").scrollTop = 0;
}
$("guide").onclick = () => dialog("help-panel", "Using UmbrAI Studio");
$("mask-button").onclick = () => dialog("cutout-panel", "Foreground Cutout");
$("cancel").onclick = () => $("modal").close();
$("modal").onclick = e => {
  if (e.target !== $("modal")) return;
  const r = e.target.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) $("modal").close();
};
$("notices").onclick = async () => {
  try {
    const res = await fetch(new URL("./THIRD_PARTY_NOTICES.txt", import.meta.url));
    if (!res.ok) throw Error("Could not load third-party notices.");
    download(await res.blob(), "UmbrAI-2.2-ThirdPartyNotices.txt");
  } catch (e) { fail(e); }
};
$("export").onclick = () => {
  const pad = Math.round(Math.max(current.w, current.h) * val("padding"));
  $("export-size").textContent = `${current.name} · ${fmt(current.w + 2 * pad)} × ${fmt(current.h + 2 * pad)} px`;
  const optional = !["combined", "shadow", "product"].includes(mode);
  show("save-layer", optional);
  if (optional) {
    $("save-layer").dataset.save = mode;
    $("layer-title").textContent = `PNG Map · ${$("inspect-name").textContent}`;
  }
  dialog("exports", "Export Layers");
};

async function save(key) {
  if (opening || saving || !current || !initialized) return;
  if ($("modal").open) $("modal").close();
  saving = true; updateState(); show("message", false);
  try {
    const req = command(key, true);
    const { blob, ms } = await ask("draw", req);
    const base = current.name.replace(/\.[a-zA-Z0-9]{2,5}$/, "").replace(/[^\p{Letter}\d_-]+/gu, "-").slice(0, 70) || "product";
    const layer = key === "bundle" ? "layers.zip" : key === "settings" ? "recipe.json" : names[key] + ".png";
    download(blob, `${base}-UmbrAI-${layer}`);
    message(`Export ready · ${fmt(Math.round(ms))} ms`);
  } catch (e) { fail(e); }
  finally { saving = false; updateState(); if (waiting) queueMicrotask(pump); }
}
for (const b of all("[data-save]")) b.onclick = () => save(b.dataset.save);
$("save-mask").onclick = () => save("mask");
$("save-settings").onclick = () => save("settings");

document.addEventListener("keydown", e => {
  if (e.ctrlKey || e.altKey || e.metaKey || $("modal").open || e.target.matches("input,select,textarea")) return;
  if (e.key.toLowerCase() === "c") setCompare(!compare);
  else if (e.key === "+" || e.key === "=") view.plus();
  else if (e.key === "-") view.minus();
  else if (e.key === "0") view.home();
  else if (e.key === "Escape") { show("message", false); if (compare) setCompare(false); }
  else return;
  e.preventDefault();
});

async function resolveWeights() {
  for (const rel of ["./weights/", "../weights/"]) {
    const base = new URL(rel, import.meta.url);
    try {
      const res = await fetch(new URL("weights.json", base));
      if (res.ok) return { base: base.href, manifest: await res.json() };
    } catch { /* try next path */ }
  }
  throw Error("Could not locate weights/weights.json. Serve the repository root or deployed GitHub Pages site.");
}

async function launch() {
  makeSliders();
  showLight();
  updateState();

  const [{ base: weightsBase, manifest }, creditsRes] = await Promise.all([
    resolveWeights(),
    fetch(new URL("./samples/credits.json", import.meta.url)),
  ]);
  if (!creditsRes.ok) throw Error("Could not load studio/samples/credits.json.");
  const credits = await creditsRes.json();

  const entries = {};
  for (const [file, meta] of Object.entries(credits)) {
    const code = meta.code || file.replace(/\.[^.]+$/, "");
    entries[code] = { ...meta, code, file };
  }
  const order = [...new Set([...SAMPLE_ORDER.filter(c => c in entries), ...Object.keys(entries)])];
  const networks = {};
  for (const role of ["primary", "compact"]) {
    if (!manifest[role]) continue;
    networks[role] = {
      ...manifest[role].info,
      filename: manifest[role].filename,
      relight: manifest[role].relight || null,
    };
  }
  ui = { networks, entries, order };
  compatible();
  pictureList();

  await ask("init", { weightsBase, networks, manifest });
  initialized = true;
  const start = opening22(location.hash, ui.order);
  $("padding").value = String(start.padding);
  selectStyle(start.style);
  await openExample(start.code);
}

launch().catch(e => {
  fail(e);
  $("initial").querySelector("p").textContent = "Failed to initialize local ONNX engine.";
  $("initial").querySelector(".spinner").hidden = true;
});

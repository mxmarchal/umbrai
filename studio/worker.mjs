// Client-side ONNX Runtime Web worker for UmbrAI Studio 2.2.
// Models are fetched lazily from weightsBase and cached in memory.
import { controlVector } from "./lib/math.mjs";
import { cutout } from "./lib/matte.mjs";
import { dimensions, modelInput } from "./lib/pixels.mjs";
import { colourGrid } from "./lib/tint.mjs";
import { encodePNG, layerArchive } from "./lib/png.mjs";
import { layout22, shift22, decide22, render22 } from "./optics.mjs";

const ORT_VERSION = "1.25.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

let ort, weightsBase, networks, manifest, photo, previewPhoto;
const sessions = new Map(), features = new Map(), cache = new Map();
const encodings22 = new Map();
const visibleModels = ["primary", "compact"];
const modes22 = ["combined", "shadow", "product", "direct", "ambient", "tight", "near", "skin", "mask"];

function modelUrl(id) {
  if (id === "key") return weightsBase + manifest.keyer.filename;
  if (id === "clean") return weightsBase + manifest.cleaner.filename;
  if (id.endsWith("-photo") || id.endsWith("-lamp")) {
    return weightsBase + "series/" + id + ".onnx";
  }
  if (networks[id]) return weightsBase + networks[id].filename;
  throw Error(`Unknown model identifier '${id}'.`);
}

async function engine22(id) {
  if (!sessions.has(id)) {
    const res = await fetch(modelUrl(id));
    if (!res.ok) throw Error(`Failed to fetch model '${id}' (${res.status}).`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    const instance = await ort.InferenceSession.create(bytes, options);
    sessions.set(id, instance);
  }
  return sessions.get(id);
}

async function run22(id, feeds) {
  let outputs;
  try {
    outputs = await (await engine22(id)).run(feeds);
    const data = {};
    for (const [name, plane] of Object.entries(outputs)) {
      const values = plane.data;
      for (let i = 0; i < values.length; i++)
        if (!Number.isFinite(values[i])) throw Error("Non-finite value in model prediction.");
      data[name] = values.slice();
    }
    return data;
  } finally {
    for (const a of Object.values(outputs || {})) a.dispose();
    for (const a of Object.values(feeds)) a.dispose();
  }
}

async function decode22(blob) {
  if (blob.type && !/^image\/(png|webp|jpeg)$/.test(blob.type)) {
    throw Error("Supported formats: PNG, JPEG, and WebP.");
  }
  const bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
  try {
    const { width: w, height: h } = bitmap;
    if (w * h > 12582912 || Math.max(w, h) > 6144) {
      throw Error("Please resize the photo to at most 12 megapixels and 6,144 px per side.");
    }
    const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    return { w, h, pixels: ctx.getImageData(0, 0, w, h).data };
  } finally { bitmap.close(); }
}

async function open22({ file, serial, clean, mask }) {
  const { w, h, pixels } = await decode22(file);
  let manual = null;
  if (mask) {
    const m = await decode22(mask);
    if (m.w !== w || m.h !== h) {
      throw Error("Imported mask must match the oriented photo dimensions.");
    }
    const src = m.pixels;
    manual = new Uint8ClampedArray(w * h);
    for (let j = 0, i = 0; j < manual.length; j++, i += 4)
      manual[j] = (.299 * src[i] + .587 * src[i + 1] + .114 * src[i + 2]) * src[i + 3] / 255;
  }
  const evaluate = async (tensor, width, height) => {
    const observed = new ort.Tensor("float32", tensor, [1, 4, height, width]);
    return (await run22(clean ? "clean" : "key", { observed })).mask;
  };
  const product = await cutout(pixels, w, h, file.type === "image/jpeg", evaluate, manual, clean);
  photo = { ...product, serial };
  features.clear();
  encodings22.clear();
  cache.clear();
  previewPhoto = null;
  return { serial, w, h, mode: photo.mode, box: photo.box, clean: photo.clean, canClean: photo.canClean };
}

async function view22(id, d, controls, rect) {
  const k = [d, rect.left, rect.top, rect.side].join("/");
  let input = features.get(k);
  if (input) features.delete(k);
  else input = modelInput(photo, rect, d);
  features.set(k, input);
  if (features.size > 10) features.delete(features.keys().next().value);
  const split = networks[id].relight;
  const image = () => new ort.Tensor("float32", input, [1, 4, d, d]);
  const light = () => new ort.Tensor("float32", controls, [1, 8]);
  let maps, encoded = true;
  if (!split) {
    maps = await run22(id, { rgba: image(), controls: light() });
  } else {
    const key = id + "/" + k;
    let record = encodings22.get(key);
    if (record) {
      encoded = false;
      encodings22.delete(key);
    } else record = await run22(id + "-photo", { rgba: image() });
    encodings22.set(key, record);
    if (encodings22.size > 8) encodings22.delete(encodings22.keys().next().value);
    const feed = { controls: light() };
    for (const [name, shape] of Object.entries(split.boundary)) {
      feed[name] = new ort.Tensor("float32", record[name], shape);
    }
    maps = await run22(id + "-lamp", feed);
    for (const name of ["ambient", "near", "tight", "skin", "estimate", "spread", "posterior"])
      maps[name] = record[name];
  }
  return { d, maps, alpha: input.subarray(3 * d * d), rect, encoded };
}

async function predict22(id, settings, frame) {
  if (!visibleModels.includes(id) || !networks[id]) throw Error("Requested model is unavailable.");
  const d = networks[id].side, vector = controlVector(settings);
  const stamp = [settings.framing, ...vector].join();
  let record = cache.get(id), calls = 0, encoded = 0;
  if (record?.stamp !== stamp) {
    const raw = [];
    for (const rect of layout22(photo.box, settings.framing)) {
      raw.push(await view22(id, d, vector, rect));
      calls++;
      encoded += Number(raw.at(-1).encoded);
    }
    record = { raw, stamp };
    cache.set(id, record);
  }
  const relay = decide22(record.raw[0], frame, photo, settings);
  const active = relay.state === "active";
  if (active && !record.tail) {
    record.tail = await view22(id, d, vector, shift22(photo.box, vector, settings.framing));
    calls++;
    encoded += Number(record.tail.encoded);
  }
  const { estimate, spread } = record.raw.at(-1).maps;
  const camera = Math.atan2(estimate[0], estimate[1]) * 180 / Math.PI;
  const info = {
    camera, lens: estimate[2], height: estimate[3], spread: Array.from(spread),
    controls: Array.from(vector), windows: record.raw.map(r => r.rect), relay,
    views: record.raw.length + Number(active)
  };
  if (active) info.relay = { ...relay, window: record.tail.rect };
  return { raw: record.raw, tail: active ? record.tail : null, relay, info, calls, encoded };
}

function framePhoto22(frame, limit) {
  const scale = limit ? Math.min(1, limit / Math.max(frame.w, frame.h)) : 1;
  const w = Math.max(1, Math.round(frame.w * scale)), h = Math.max(1, Math.round(frame.h * scale));
  const key = [w, h, frame.offset].join();
  if (previewPhoto?.key === key) return previewPhoto;
  let pixels;
  if (scale === 1) {
    if (!frame.offset) pixels = photo.pixels;
    else {
      pixels = new Uint8ClampedArray(w * h * 4);
      const stride = 4 * photo.w;
      for (let y = 0; y < photo.h; y++) {
        pixels.set(photo.pixels.subarray(y * stride, (y + 1) * stride), 4 * ((y + frame.offset) * w + frame.offset));
      }
    }
  } else {
    const original = new OffscreenCanvas(photo.w, photo.h);
    original.getContext("2d").putImageData(new ImageData(photo.pixels, photo.w, photo.h), 0, 0);
    const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(original, frame.offset * w / frame.w, frame.offset * h / frame.h,
      photo.w * w / frame.w, photo.h * h / frame.h);
    pixels = ctx.getImageData(0, 0, w, h).data;
  }
  const result = { key, w, h, pixels };
  if (limit) previewPhoto = result;
  return result;
}

function before22(src, mode) {
  if (mode === "combined" || mode === "product") return src.slice();
  if (mode === "mask") {
    const mask = new Uint8ClampedArray(src.length);
    for (let i = 0; i < src.length; i += 4) {
      mask[i] = mask[i + 1] = mask[i + 2] = src[i + 3];
      mask[i + 3] = 255;
    }
    return mask;
  }
  return new Uint8ClampedArray(src.length);
}

function cropNotice22(rgba, source, w, h, mode) {
  if (!["combined", "shadow", "direct", "ambient", "near", "tight"].includes(mode)) return false;
  function test(begin, step, n) {
    let count = 0;
    for (let j = 0, i = 4 * begin + 3; j < n; j++, i += 4 * step) {
      if (source[i] < 5 && rgba[i] >= 14) { if (++count >= 3) return true; }
      else count = 0;
    }
    return false;
  }
  return test(0, 1, w) || test(w * (h - 1), 1, w) || test(0, w, h) || test(w - 1, w, h);
}

async function draw22({ serial, model, settings, compare, mode, save, limit, credit }) {
  if (!photo || serial !== photo.serial) throw Error("Photo changed; re-running.");
  if (!["primary", "compact"].includes(model)) throw Error("Select an UmbrAI 2.2 model.");
  if (!modes22.includes(mode) && !(save && ["bundle", "settings"].includes(mode))) throw Error("Unknown output layer.");
  const frame = dimensions(photo, settings.padding);
  const pred = await predict22(model, settings, frame);
  if (settings.tint && !photo.colours) photo.colours = colourGrid(photo);
  const metadata = () => new Blob([JSON.stringify({
    version: "2.2", model: networks[model], settings, frame, source: [photo.w, photo.h],
    matte: photo.mode, removeShadow: photo.clean, estimate: pred.info, credit
  }, null, 2)], { type: "application/json" });
  if (save && mode === "settings") return { blob: metadata() };
  const { w, h, pixels } = framePhoto22(frame, save ? null : limit);
  const render = (prediction, s, key) => render22(pixels, prediction, frame, w, h, s, key, photo.colours);
  if (save) {
    const png = key => encodePNG(w, h, render(pred, settings, key));
    if (mode !== "bundle") return { blob: await png(mode) };
    const items = [];
    for (const [key, file] of [["shadow", "shadow"], ["product", "product"], ["combined", "composite"]])
      items.push([file + ".png", await png(key)]);
    items.push(["recipe.json", metadata()]);
    return { blob: await layerArchive(items) };
  }
  const main = render(pred, settings, mode);
  let other = null, extra = null;
  if (compare === "before") other = before22(pixels, mode);
  else if (compare) {
    if (compare === model) throw Error("Select a different comparison model.");
    const alternate = await predict22(compare, settings, frame);
    other = render(alternate, settings, mode);
    extra = alternate.info;
  }
  const touches = cropNotice22(main, pixels, w, h, mode) || (!!other && cropNotice22(other, pixels, w, h, mode));
  return { w, h, frame, serial, model, compare, main, other, touches, estimate: pred.info, calls: pred.calls, encoded: pred.encoded, extra };
}

async function receive22(req) {
  if (req.type === "init") {
    weightsBase = req.weightsBase;
    networks = req.networks;
    manifest = req.manifest;
    ort = await import(ORT_BASE + "ort.wasm.bundle.min.mjs");
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    const wasmRes = await fetch(ORT_BASE + "ort-wasm-simd-threaded.wasm");
    if (!wasmRes.ok) throw Error(`Failed to fetch ONNX Runtime WASM (${wasmRes.status}).`);
    ort.env.wasm.wasmBinary = await wasmRes.arrayBuffer();
    if (networks.primary.relight) {
      await Promise.all([engine22("primary-photo"), engine22("primary-lamp")]);
    } else {
      await engine22("primary");
    }
    return { ready: true };
  }
  if (req.type === "open") return open22(req);
  if (req.type === "draw") return draw22(req);
  throw Error("Unknown worker command.");
}

let chain22 = Promise.resolve();
self.onmessage = ({ data }) => {
  chain22 = chain22.then(async () => {
    const start = performance.now();
    try {
      const result = await receive22(data);
      const transfer = [result.main, result.other].filter(Boolean).map(a => a.buffer);
      self.postMessage({ ticket: data.ticket, result, ms: performance.now() - start }, transfer);
    } catch (err) {
      self.postMessage({ ticket: data.ticket, error: err?.message || String(err) });
    }
  });
};

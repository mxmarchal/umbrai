// Shared math primitives for UmbrAI Studio.
export function clamp(x, lo = 0, hi = 1) {
  return Math.min(hi, Math.max(lo, x));
}

export function controlVector(settings) {
  const radians = Math.PI / 180;
  const a = radians * settings.azimuth;
  const cot = 1 / Math.tan(radians * settings.elevation);
  const pose = radians * settings.camera;
  return new Float32Array([
    -Math.cos(a) * cot, -Math.sin(a) * cot, settings.softness, settings.inverseHeight,
    settings.camera == null ? -1 : Math.sin(pose),
    settings.camera == null ? -1 : Math.cos(pose),
    settings.camera == null ? -1 : settings.lens,
    settings.height ?? -1,
  ]);
}

export function increaseContrast(direct, alpha, size, contrast) {
  if (contrast === 1 || size >= 0.6) return direct;
  const slope = 1 + (contrast - 1) * (1 - size / 0.6);
  const logits = new Float64Array(direct.length);
  for (let i = 0; i < direct.length; i++) {
    const x = clamp(direct[i], 1e-7, 1 - 1e-7);
    logits[i] = Math.log(x / (1 - x)) * slope;
  }
  let bias = 0;
  for (let j = 0; j < 5; j++) {
    let diff = 0, grad = 0;
    for (let i = 0; i < direct.length; i++) {
      const p = 1 / (1 + Math.exp(bias - logits[i]));
      diff += (p - direct[i]) * (1 - alpha[i]);
      grad += p * (1 - p) * (1 - alpha[i]);
    }
    bias += clamp(diff / Math.max(grad, direct.length * 1e-6), -1, 1);
  }
  return Float32Array.from(logits, x => 1 / (1 + Math.exp(bias - x)));
}

function loss(y) {
  return clamp(1 - (y <= 0.0031308 ? 12.92 * y : 1.055 * y ** (1 / 2.4) - 0.055));
}

export function opacity(direct, ambient, key, sky) {
  return loss(clamp(1 - key * direct - sky * ambient));
}

export function bounds(mask, w, h) {
  let l = w, t = h, r = 0, b = 0;
  let l0 = w, t0 = h, r0 = 0, b0 = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = x + y * w;
      if (!mask[i]) continue;
      l0 = Math.min(x, l0); r0 = Math.max(x + 1, r0);
      t0 = Math.min(y, t0); b0 = Math.max(y + 1, b0);
      if (x >= l && x < r && y >= t && y < b) continue;
      let hits = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const row = w * clamp(y + dy, 0, h - 1);
        for (let dx = -1; dx <= 1; dx++) {
          if (mask[row + clamp(x + dx, 0, w - 1)] >= 96) hits++;
        }
      }
      if (hits >= 5) {
        l = Math.min(x, l); r = Math.max(x + 1, r);
        t = Math.min(y, t); b = Math.max(y + 1, b);
      }
    }
  }
  if (l < r) return [l, t, r, b];
  if (l0 < r0) return [l0, t0, r0, b0];
  throw new Error("No product detected. Upload a transparent PNG cutout or provide a mask.");
}

function percentile(sorted, q) {
  const x = q * (sorted.length - 1);
  const i = Math.floor(x), u = x - i;
  return sorted[i] * (1 - u) + sorted[Math.ceil(x)] * u;
}

export function relativeMask(pixels, width, height, fallback, tensor = null) {
  const edge = Math.max(1, Math.floor(Math.min(width, height) / 16));
  const count = edge * edge;
  const anchors = [], errors = new Float32Array(4 * count);
  for (const top of [0, height - edge]) {
    for (const left of [0, width - edge]) {
      const r = new Uint8Array(count), g = new Uint8Array(count), b = new Uint8Array(count);
      for (let i = 0; i < count; i++) {
        const j = 4 * ((top + Math.floor(i / edge)) * width + left + i % edge);
        r[i] = pixels[j]; g[i] = pixels[j + 1]; b[i] = pixels[j + 2];
      }
      const median = [r, g, b].map(c => percentile(c.slice().sort(), 0.5));
      if (Math.min(...median) < 226) return fallback;
      for (let i = 0; i < count; i++) {
        errors[count * anchors.length + i] = Math.max(
          Math.abs(r[i] - median[0]), Math.abs(g[i] - median[1]), Math.abs(b[i] - median[2]));
      }
      anchors.push(median);
    }
  }
  errors.sort();
  if (percentile(errors, 0.9) > 7) return fallback;
  if (tensor?.background) {
    Object.assign(tensor.background, { anchors, edge, noise: percentile(errors, 0.99) });
  }
  const stepX = Math.max(1, Math.floor(width / 320)), stepY = Math.max(1, Math.floor(height / 320));
  const n = width * height;
  const diff = new Float32Array(n);
  const sample = new Float32Array(Math.ceil(width / stepX) * Math.ceil(height / stepY));
  const upper = new Float32Array(width * 3), lower = new Float32Array(width * 3);
  for (let i = 0; i < width; ++i) {
    const x = (i + 0.5 - 0.5 * edge) / Math.max(1, width - edge);
    for (let c = 0; c < 3; ++c) {
      upper[3 * i + c] = anchors[0][c] + x * (anchors[1][c] - anchors[0][c]);
      lower[3 * i + c] = anchors[2][c] + x * (anchors[3][c] - anchors[2][c]);
    }
  }
  let index = 0;
  for (let j = 0; j < height; ++j) {
    const y = (j + 0.5 - 0.5 * edge) / Math.max(1, height - edge);
    for (let i = 0; i < width; ++i) {
      const pos = j * width + i;
      let peak = 0;
      for (let c = 0; c < 3; ++c) {
        const k = 3 * i + c;
        const bg = clamp(upper[k] + y * (lower[k] - upper[k]), 0, 255);
        const delta = Math.abs(bg - pixels[4 * pos + c]);
        if (tensor) tensor.input[(c * tensor.h + j) * tensor.w + i] = delta / 255;
        peak = Math.max(peak, delta);
      }
      diff[pos] = peak;
      if (i % stepX === 0 && j % stepY === 0) sample[index++] = peak;
    }
  }
  const level = percentile(sample.sort(), 0.985);
  const low = Math.max(1 + percentile(errors, 0.99), Math.min(5, 0.10 * level));
  const high = Math.max(low + 2, Math.min(20, 0.65 * level));
  const mask = new Uint8ClampedArray(n);
  for (let i = 0; i < n; i++) {
    const a = clamp((diff[i] - low) / (high - low));
    mask[i] = a * 255;
    if (tensor) tensor.input[(3 * tensor.h + Math.floor(i / width)) * tensor.w + i % width] = a;
  }
  return mask;
}

export function keyInput(pixels, width, height, background = null) {
  const w = 4 * Math.ceil(width / 4), h = 4 * Math.ceil(height / 4);
  const input = new Float32Array(4 * w * h);
  if (!relativeMask(pixels, width, height, null, { input, w, h, background })) {
    for (let y = 0; y < height; ++y) for (let x = 0; x < width; ++x) {
      let peak = 0;
      for (let c = 0; c < 3; ++c) {
        const diff = 255 - pixels[4 * (y * width + x) + c];
        peak = Math.max(diff, peak);
        input[(c * h + y) * w + x] = diff / 255;
      }
      input[(3 * h + y) * w + x] = clamp((peak - 4) / 16);
    }
  }
  return { w, h, input };
}

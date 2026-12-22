// Native-resolution tiled white-background matting and foreground unmatting.
import { clamp, bounds, keyInput } from "./math.mjs";

function solid(input, stride, m, w, h) {
  const rows = new Uint8Array(w * h), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0, i = m + y * stride; x < w; x++, i++) {
      if (input[i] >= .95 && input[i - (x > 0)] >= .95 && input[i + (x < w - 1)] >= .95) rows[y * w + x] = 1;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0, i = y * w; x < w; x++, i++) {
      out[i] = rows[i] & rows[i - (y > 0) * w] & rows[i + (y < h - 1) * w];
    }
  }
  return out;
}

export async function tileMask(tensor, w, h, evaluate, size = 256, keep = true) {
  if (size % 4 || size < 4) throw Error("Invalid tile size.");
  const { input, w: stride, h: rows } = tensor;
  const n = rows * stride, fixed = keep ? solid(input, stride, 3 * n, w, h) : new Uint8Array(w * h);
  const alpha = new Float32Array(fixed);
  if (!input.subarray(3 * n).some(v => v > 0)) return alpha;
  for (let top = 0; top < h; top += size) for (let left = 0; left < w; left += size) {
    const bottom = Math.min(top + size, h), right = Math.min(left + size, w);
    const x0 = Math.max(0, left - 32), y0 = Math.max(0, top - 32);
    const x1 = Math.min(stride, left + size + 32), y1 = Math.min(rows, top + size + 32);
    let skip = true;
    for (let y = top; y < bottom && skip; y++) {
      for (let x = left; x < right; x++) if (!fixed[y * w + x]) { skip = false; break; }
    }
    if (skip) continue;
    skip = true;
    for (let y = y0; y < y1 && skip; y++) {
      for (let x = x0, i = y * stride + x; x < x1; x++, i++) {
        if (input[i] || input[i + n] || input[i + 2 * n]) { skip = false; break; }
      }
    }
    if (skip) continue;
    const tw = x1 - x0, th = y1 - y0;
    const patch = new Float32Array(4 * tw * th);
    for (let c = 0; c < 4; c++) for (let y = y0; y < y1; y++) {
      const i = c * n + y * stride + x0;
      patch.set(input.subarray(i, i + tw), (c * th + y - y0) * tw);
    }
    const result = await evaluate(patch, tw, th);
    if (result.length !== tw * th) throw Error("Invalid mask prediction.");
    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        if (!fixed[y * w + x]) alpha[y * w + x] = result[(y - y0) * tw + x - x0];
      }
    }
  }
  return alpha;
}

function correct(tensor, mask, w, h, noise, jpeg) {
  const out = new Uint8ClampedArray(w * h), n = tensor.w * tensor.h, input = tensor.input;
  function distance(i) {
    return 255 * Math.max(input[i], input[i + n], input[i + 2 * n]);
  }
  for (let y = 0, k = 0; y < h; y++) for (let x = 0; x < w; x++, k++) {
    const a = mask[k];
    out[k] = 255 * a;
    if (a <= .005) continue;
    let edge = false;
    for (let r = Math.max(0, y - 1); r <= Math.min(h - 1, y + 1) && !edge; r++) {
      for (let s = Math.max(0, x - 1); s <= Math.min(w - 1, x + 1); s++) {
        if (mask[r * w + s] < .065) { edge = true; break; }
      }
    }
    if (!edge) continue;
    let peak = 0;
    for (let r = Math.max(0, y - 1); r <= Math.min(h - 1, y + 1); r++) {
      for (let s = Math.max(0, x - 1); s <= Math.min(w - 1, x + 1); s++) {
        peak = Math.max(peak, distance(r * tensor.w + s));
      }
    }
    const ratio = distance(y * tensor.w + x) / Math.max(peak, 1);
    const confidence = clamp((peak - Math.max(20, 5 * noise)) / 50) *
      (jpeg ? clamp(.4 + Math.abs(ratio - a) * .6) : 1);
    out[k] = 255 * (a + confidence * (ratio - a));
  }
  return out;
}

function background(b, x, y, w, h, c) {
  if (!b.anchors) return 255;
  const [a, d, l, r] = b.anchors;
  const u = (x + .5 - .5 * b.edge) / Math.max(1, w - b.edge);
  const v = (y + .5 - .5 * b.edge) / Math.max(1, h - b.edge);
  const top = a[c] + u * (d[c] - a[c]), lower = l[c] + u * (r[c] - l[c]);
  return clamp(top + v * (lower - top), 0, 255);
}

export function unmatte(src, alpha, w, h, b, transparent) {
  const pixels = new Uint8ClampedArray(src);
  if (alpha.length !== w * h || src.length !== 4 * w * h) throw Error("Incompatible mask dimensions.");
  for (let i = 0; i < alpha.length; i++) {
    const a = alpha[i], j = 4 * i;
    pixels[j + 3] = a;
    if (transparent || a === 255) continue;
    if (!a) { pixels[j] = pixels[j + 1] = pixels[j + 2] = 0; continue; }
    for (let c = 0; c < 3; c++) {
      const bg = background(b, i % w, (i / w) | 0, w, h, c);
      pixels[j + c] = bg + (src[j + c] - bg) * 255 / a;
    }
  }
  return pixels;
}

export function halfPhoto(src, w, h) {
  const width = Math.ceil(w / 2), height = Math.ceil(h / 2);
  const pixels = new Uint8ClampedArray(4 * width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const a = 4 * (2 * y * w + 2 * x), b = a + 4 * Number(2 * x + 1 < w);
    const v = 4 * w * Number(2 * y + 1 < h), out = 4 * (y * width + x);
    for (let k = 0; k < 3; k++) pixels[out + k] = (src[a + k] + src[b + k] + src[a + v + k] + src[b + v + k] + 2) >> 2;
    pixels[out + 3] = 255;
  }
  return { pixels, w: width, h: height };
}

function protectColour(tensor, alpha, w, h) {
  const { input, w: stride, h: rows } = tensor, n = rows * stride;
  const coloured = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * stride + x, a = input[i], b = input[i + n], c = input[i + 2 * n];
    const peak = Math.max(a, b, c), span = peak - Math.min(a, b, c);
    if (input[i + 3 * n] >= .95 && (peak > .46 || span > 3 / 255 + .13 * peak)) coloured[y * w + x] = 1;
  }
  const keep = solid(coloured, w, 0, w, h);
  for (let i = 0; i < keep.length; i++) if (keep[i]) alpha[i] = 1;
}

export function constrainMatte(alpha, w, h, guide, gw, gh, factor) {
  const lo = new Float32Array(gw * gh), hi = new Float32Array(gw * gh);
  for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
    let low = 1, high = 0;
    for (let y = Math.max(0, j - 1); y <= Math.min(j + 1, gh - 1); y++) {
      for (let x = Math.max(0, i - 1); x <= Math.min(i + 1, gw - 1); x++) {
        const value = guide[y * gw + x];
        low = Math.min(low, value); high = Math.max(high, value);
      }
    }
    lo[j * gw + i] = low; hi[j * gw + i] = high;
  }
  for (let y = 0; y < h; y++) {
    const py = clamp((y + .5) / factor - .5, 0, gh - 1);
    const j = Math.floor(py), t = j * gw, b = Math.min(j + 1, gh - 1) * gw, dy = py - j;
    for (let x = 0; x < w; x++) {
      const px = clamp((x + .5) / factor - .5, 0, gw - 1);
      const l = Math.floor(px), r = Math.min(l + 1, gw - 1), dx = px - l;
      const lower = (1 - dy) * ((1 - dx) * lo[t + l] + dx * lo[t + r]) + dy * ((1 - dx) * lo[b + l] + dx * lo[b + r]);
      const upper = (1 - dy) * ((1 - dx) * hi[t + l] + dx * hi[t + r]) + dy * ((1 - dx) * hi[b + l] + dx * hi[b + r]);
      const pos = y * w + x;
      alpha[pos] = clamp(alpha[pos], lower, upper);
    }
  }
}

async function clearFloor(src, tensor, w, h, evaluate) {
  let small = { pixels: src, w, h }, factor = 1;
  while (Math.max(small.w, small.h) > 480) {
    small = halfPhoto(small.pixels, small.w, small.h);
    factor *= 2;
  }
  const mask = await tileMask(tensor, w, h, evaluate, 256, false);
  if (factor > 1) {
    const t = keyInput(small.pixels, small.w, small.h);
    const guide = await tileMask(t, small.w, small.h, evaluate, 256, false);
    constrainMatte(mask, w, h, guide, small.w, small.h, factor);
  }
  protectColour(tensor, mask, w, h);
  return mask;
}

export async function cutout(src, w, h, jpeg, evaluate, manual = null, clean = false) {
  const bg = {};
  let transparent = false, alpha, mode;
  for (let j = 3; j < src.length; j += 4) {
    if (src[j] < 255) { transparent = true; break; }
  }
  if (manual) {
    if (!transparent) keyInput(src, w, h, bg);
    alpha = manual;
    mode = "Imported mask";
  } else if (transparent) {
    alpha = new Uint8ClampedArray(w * h);
    for (let i = 0; i < w * h; i++) alpha[i] = src[4 * i + 3];
    mode = "Source alpha";
  } else {
    const tensor = keyInput(src, w, h, bg);
    const mask = clean ? await clearFloor(src, tensor, w, h, evaluate) : await tileMask(tensor, w, h, evaluate);
    alpha = correct(tensor, mask, w, h, bg.noise || 0, jpeg);
    mode = clean ? "Shadow removal" : "Auto cutout";
  }
  const box = bounds(alpha, w, h);
  const pixels = unmatte(src, alpha, w, h, bg, transparent);
  return { pixels, w, h, box, mode, canClean: !transparent && !manual, clean: !!clean && !transparent && !manual };
}

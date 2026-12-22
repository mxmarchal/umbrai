// Spatial transforms, Lanczos resampling, and bicubic restoration shared by preview and export.
import { clamp, increaseContrast } from "./math.mjs";

export function roundEven(x) {
  const lo = Math.floor(x);
  return x - lo === .5 ? lo + (lo & 1) : Math.round(x);
}

export function crops([l, t, r, b], mirror = false) {
  const edge = Math.max(r - l, b - t);
  return [[.24, .43], [.52, .5]].map(([fill, y]) => {
    const target = edge / Math.fround(fill), parity = (r - l) & 1;
    const side = mirror ? 2 * roundEven((target - parity) * .5) + parity : roundEven(target);
    return { left: roundEven((l + r - side) * .5), top: roundEven((t + b) * .5 - Math.fround(y) * side), side };
  });
}

function taps(offset, side, n, dim) {
  const step = side / dim, stretch = Math.max(1, step);
  const margin = Math.ceil(3 * Math.max(1, 1 / step)) + 1;
  const lo = Math.max(0, Math.floor(-offset / step) - margin);
  const hi = Math.min(dim, Math.ceil((n - offset) / step) + margin);
  const begin = Math.floor(offset + lo * step), stop = Math.ceil(offset + hi * step);
  function sinc(x) {
    if (Math.abs(x) < 1e-7) return 1;
    const a = x * Math.PI;
    return Math.sin(a) / a;
  }
  return Array.from({ length: dim }, (_, j) => {
    const v = offset + (j + .5) * step;
    const start = Math.max(begin, Math.floor(v - 3 * stretch + .5));
    const end = Math.min(stop, Math.floor(v + 3 * stretch + .5));
    const left = Math.max(0, start), count = Math.max(0, Math.min(n, end) - left);
    const weights = new Float64Array(count);
    let total = 0, white = 255;
    if (count) {
      for (let x = start; x < end; x++) {
        const u = (x + .5 - v) * (1 / stretch), a = sinc(u) * sinc(u / 3);
        if (x >= left && x < left + count) weights[x - left] = a;
        total += a;
      }
      let sum = 0;
      for (let x = start; x < end; x++) {
        const u = (x + .5 - v) * (1 / stretch);
        const coeff = x >= left && x < left + count ? weights[x - left] : sinc(u) * sinc(u / 3);
        const q = Math.sign(coeff) * Math.round(Math.abs(coeff) / total * 4194304);
        if (x >= left && x < left + count) weights[x - left] = q / 4194304;
        sum += q;
      }
      white = 255 * sum / 4194304;
    }
    return { left, weights, white };
  });
}

export function modelInput(product, rect, d) {
  const { w, h, pixels } = product;
  const tx = taps(rect.left, rect.side, w, d), ty = taps(rect.top, rect.side, h, d);
  const temp = new Uint8ClampedArray(4 * h * d);
  for (let x = 0; x < d; x++) {
    const { left, weights, white } = tx[x];
    if (!weights.length) continue;
    for (let y = 0; y < h; y++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let j = 0, i = (y * w + left) * 4; j < weights.length; j++, i += 4) {
        const v = weights[j], m = pixels[i + 3];
        if (m === 0) continue;
        r += Math.round((255 - pixels[i]) * m / 255) * v;
        g += Math.round((255 - pixels[i + 1]) * m / 255) * v;
        b += Math.round((255 - pixels[i + 2]) * m / 255) * v;
        a += m * v;
      }
      const i = (y * d + x) * 4;
      temp[i] = 255 - Math.round(white - r);
      temp[i + 1] = 255 - Math.round(white - g);
      temp[i + 2] = 255 - Math.round(white - b);
      temp[i + 3] = Math.round(a);
    }
  }
  const n = d * d, data = new Float32Array(4 * n);
  for (let y = 0; y < d; y++) {
    const { left, weights, white } = ty[y];
    for (let x = 0; x < d; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let j = 0, i = (x + left * d) * 4; j < weights.length; j++, i += 4 * d) {
        const v = weights[j];
        r += temp[i] * v;
        g += temp[i + 1] * v;
        b += temp[i + 2] * v;
        a += temp[i + 3] * v;
      }
      const i = y * d + x, alpha = clamp(Math.round(a), 0, 255);
      data[i] = clamp(Math.round(white - r), 255 - alpha, 255) / 255;
      data[i + n] = clamp(Math.round(white - g), 255 - alpha, 255) / 255;
      data[i + 2 * n] = clamp(Math.round(white - b), 255 - alpha, 255) / 255;
      data[i + 3 * n] = alpha / 255;
    }
  }
  return data;
}

export function enhance(direct, alpha, softness, contrast) {
  return increaseContrast(direct, alpha, 0, 1 + (contrast - 1) / (1 + (softness / .12) ** 2));
}

export function dimensions(photo, padding) {
  const offset = roundEven(Math.max(photo.w, photo.h) * padding);
  const w = photo.w + 2 * offset, h = photo.h + 2 * offset;
  if (w * h > 24000000 || Math.max(w, h) > 8192) {
    throw Error("Padding exceeds the 24-megapixel canvas limit. Reduce padding or resize your image.");
  }
  return { w, h, offset };
}

function axis(n, origin, length, dim) {
  const sample = new Int32Array(4 * n), weights = new Float32Array(4 * n);
  const fade = new Float32Array(n);
  const left = clamp(Math.ceil(origin - .5), 0, n);
  const right = clamp(Math.ceil(origin + length - .5), 0, n);
  for (let i = left; i < right; i++) {
    const f = (i + .5 - origin) / length, x = f * dim - .5;
    const j = Math.floor(x), t = x - j, s = 1 - t;
    for (let k = 0; k < 4; k++) sample[4 * i + k] = clamp(j + k - 1, 0, dim - 1);
    weights[4 * i] = -t * s * s;
    weights[4 * i + 1] = 1 - t * t * (2 - t);
    weights[4 * i + 2] = 1 - s * s * (2 - s);
    weights[4 * i + 3] = -s * t * t;
    const a = clamp((Math.min(f, 1 - f) - .015) / .15);
    fade[i] = a * a * (3 - 2 * a);
  }
  return { left, right, sample, weights, fade };
}

function horizontal(x, data, dim) {
  const width = x.fade.length;
  const dst = new Float32Array(dim * width);
  const i = x.sample, z = x.weights;
  for (let row = 0; row < dim; row++) {
    const k = row * dim;
    for (let u = x.left, j = u * 4; u < x.right; u++, j += 4) {
      dst[row * width + u] = z[j] * data[k + i[j]] + z[j + 1] * data[k + i[j + 1]] +
        z[j + 2] * data[k + i[j + 2]] + z[j + 3] * data[k + i[j + 3]];
    }
  }
  return dst;
}

export function prepareFields(raw, frame, w, h, names, settings) {
  const sx = w / frame.w, sy = h / frame.h;
  return raw.map((view, index) => {
    const { rect, d } = view;
    const x = axis(w, (rect.left + frame.offset) * sx, rect.side * sx, d);
    const y = axis(h, (rect.top + frame.offset) * sy, rect.side * sy, d);
    const fields = {};
    for (const name of names) {
      const values = name === "direct" ? enhance(view.maps.direct, view.alpha, settings.softness, settings.contrast) : view.maps[name];
      fields[name] = horizontal(x, values, d);
    }
    return { x, y, fields, index };
  });
}

export function restoreRow(grid, name, v, out) {
  out.fill(0);
  const w = out.length;
  for (const { x, y, fields, index } of grid) {
    if (v < y.left || v >= y.right) continue;
    const p = fields[name], i = 4 * v;
    const a = y.sample[i] * w, b = y.sample[i + 1] * w, c = y.sample[i + 2] * w, d = y.sample[i + 3] * w;
    const q = y.weights[i], r = y.weights[i + 1], s = y.weights[i + 2], t = y.weights[i + 3];
    const fy = y.fade[v];
    for (let u = x.left; u < x.right; u++) {
      const value = clamp(q * p[a + u] + r * p[b + u] + s * p[c + u] + t * p[d + u]);
      if (!index) out[u] = value;
      else out[u] += Math.min(fy, x.fade[u]) * (value - out[u]);
    }
  }
  return out;
}

export function fieldNames(style, inner, mode, tint = 0) {
  if (mode === "mask") return [];
  if (["direct", "near", "tight", "ambient", "skin"].includes(mode)) return [mode];
  const names = mode === "product" ? [] : tint ? ["direct", "ambient", "near", "tight"] :
    style === "linear" ? ["direct", "ambient"] : ["direct", "near", "tight"];
  if (inner && mode !== "shadow") names.push("skin");
  return names;
}

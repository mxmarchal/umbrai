// Optional reflected product color on a white studio floor.
import { clamp } from "./math.mjs";

function boxSpan(i, n) {
  if (n < 32) {
    const a = Math.min(n - 1, Math.floor((i + .5) * n / 32));
    return [a, a + 1];
  }
  return [Math.round(i * n / 32), Math.round((i + 1) * n / 32)];
}

export function colourGrid({ w, h, pixels }) {
  if (!w || !h || pixels.length !== 4 * w * h) throw Error("Invalid RGBA image.");
  const thumb = new Float64Array(32 * 32 * 4);
  const mean = [0, 0, 0];
  let mass = 0;
  const spans = Array.from({ length: 32 }, (_, i) => boxSpan(i, w));
  for (let y = 0; y < 32; y++) {
    const [top, bottom] = boxSpan(y, h);
    for (let x = 0; x < 32; x++) {
      const [left, right] = spans[x];
      const p = 4 * (32 * y + x);
      for (let v = top; v < bottom; v++) {
        let r = 0, g = 0, b = 0, a = 0;
        for (let i = (v * w + left) * 4, end = (v * w + right) * 4; i < end; i += 4) {
          const alpha = pixels[i + 3];
          r += Math.round(pixels[i] * alpha / 255);
          g += Math.round(pixels[i + 1] * alpha / 255);
          b += Math.round(pixels[i + 2] * alpha / 255);
          a += alpha;
        }
        thumb[p] += Math.round(r / (right - left));
        thumb[p + 1] += Math.round(g / (right - left));
        thumb[p + 2] += Math.round(b / (right - left));
        thumb[p + 3] += Math.round(a / (right - left));
      }
      for (let k = 0; k < 4; k++) thumb[p + k] = Math.round(thumb[p + k] / (bottom - top)) / 255;
      const gray = (thumb[p] + thumb[p + 1] + thumb[p + 2]) / 3;
      for (let k = 0; k < 3; k++) mean[k] += (thumb[p + k] -= gray);
      mass += thumb[p + 3];
    }
  }
  const grid = new Float32Array(32 * 32 * 3);
  for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
    const j = 3 * (32 * y + x);
    let size = 0;
    for (let v = Math.max(0, y - 2); v <= Math.min(31, y + 2); v++) {
      for (let u = Math.max(0, x - 2); u <= Math.min(31, x + 2); u++) {
        const i = (v * 32 + u) * 4;
        for (let k = 0; k < 3; k++) grid[j + k] += thumb[i + k];
        size += thumb[i + 3];
      }
    }
    for (let k = 0; k < 3; k++) grid[j + k] = (grid[j + k] + 1.25 * mean[k] / Math.max(mass, 1e-6)) / (size + 1.25);
    const gray = (grid[j] + grid[j + 1] + grid[j + 2]) / 3;
    for (let k = 0; k < 3; k++) grid[j + k] -= gray;
  }
  return grid;
}

function tintAxis(total, margin, pixels) {
  const coord = new Float32Array(pixels);
  for (let i = 0; i < pixels; i++) {
    const raw = ((i + .5) * total / pixels - margin) * 32 / (total - 2 * margin) - .5;
    coord[i] = clamp(raw, 0, 31);
  }
  return coord;
}

export function tintFrame(grid, frame, w, h) {
  if (grid?.length !== 32 * 32 * 3) throw Error("Missing product color grid.");
  return {
    grid, u: tintAxis(frame.w, frame.offset, w), v: tintAxis(frame.h, frame.offset, h),
    strip: new Float32Array(w * 3)
  };
}

export function tintRow({ grid, u, v, strip }, row, y, strength) {
  const y0 = Math.floor(v[y]), y1 = Math.min(31, y0 + 1), fy = v[y] - y0;
  const [a, b, c, e, f] = [0.18734601952006083, 0.047118568588817515, -0.09698996529858145,
    0.18367007309887162, -0.05739156548738669];
  for (let x = 0; x < u.length; x++) {
    const x0 = Math.floor(u[x]), x1 = Math.min(x0 + 1, 31), fx = u[x] - x0, d = row.direct[x];
    const level = strength * ((a + e * d) * row.ambient[x] + (b + f * d) * row.near[x] + c * row.tight[x]);
    for (let k = 0; k < 3; k++) {
      const p = k + 96 * y0, q = k + 96 * y1;
      const lo = (1 - fx) * grid[p + 3 * x0] + fx * grid[p + 3 * x1];
      const hi = (1 - fx) * grid[q + 3 * x0] + fx * grid[q + 3 * x1];
      strip[x * 3 + k] = level * ((1 - fy) * lo + fy * hi);
    }
  }
  return strip;
}

export function tintPixel(out, i, rgb, x, f, power) {
  const r = rgb[3 * x], g = rgb[3 * x + 1], b = rgb[3 * x + 2];
  const t = Math.min(1, f / Math.max(r, g, b, 1e-8), (1 - f) / Math.max(-r, -g, -b, 1e-8));
  const red = Math.round(255 * power * (f - t * r)), green = Math.round(255 * power * (f - t * g));
  const blue = Math.round(255 * power * (f - t * b)), a = Math.max(red, green, blue);
  const k = 255 / Math.max(1, a);
  out[i] = Math.round((a - red) * k);
  out[i + 1] = Math.round((a - green) * k);
  out[i + 2] = Math.round((a - blue) * k);
  out[i + 3] = a;
}

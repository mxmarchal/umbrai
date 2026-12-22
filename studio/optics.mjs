// Windows, falloff, and out-of-frame continuation matching umbrai/core/studio22.py.
import { clamp, opacity } from "./lib/math.mjs";
import { crops, roundEven, enhance, prepareFields, restoreRow, fieldNames } from "./lib/pixels.mjs";
import { tintFrame, tintRow, tintPixel } from "./lib/tint.mjs";

function smoothUnit(x) {
  const a = clamp(x);
  return a * a * (3 - 2 * a);
}

export function layout22(bounds, framing) {
  if (framing === "standard") return crops(bounds).map(r => ({ ...r, gain: 1 }));
  if (framing === "anchored") {
    const [l, t, r, b] = bounds;
    return layout22([0, 0, r - l, b - t], "mix").map(rect =>
      ({ ...rect, left: l + rect.left, top: t + rect.top }));
  }
  const levels = {
    mix: [[.24, .43, 1], [.44, .50, 1], [.64, .50, .55]],
    cascade: [[.24, .43, 1], [.44, .50, 1], [.64, .50, 1]],
    wide31: [[.31, .43, 1], [.52, .50, 1]],
  }[framing];
  if (!levels) throw Error("Unknown framing strategy.");
  const [l, t, r, b] = bounds;
  return levels.map(([fill, y, gain]) => {
    const side = roundEven(Math.max(r - l, b - t) / fill);
    return { left: roundEven((l + r - side) / 2), top: roundEven((t + b) / 2 - y * side), side, gain };
  });
}

export function shift22(bounds, controls, framing) {
  const [l, t, r, b] = bounds, [u, v] = controls;
  if (framing === "anchored") {
    const rect = shift22([0, 0, r - l, b - t], controls);
    return { ...rect, left: l + rect.left, top: t + rect.top };
  }
  const scale = .209 / Math.sqrt(1 + u * u + .36 * v * v);
  const side = Math.max(1, roundEven(Math.fround(Math.max(r - l, b - t) / Math.fround(.24))));
  return {
    left: roundEven((l + r) / 2 - (.5 - u * scale) * side),
    top: roundEven((t + b) / 2 - (.46 + .6 * v * scale) * side), side
  };
}

export function decide22(first, frame, photo, settings) {
  if (!settings.relay) return { state: "off", softened: false };
  const { maps, alpha, d, rect: { left, top, side } } = first;
  const { w, h, offset } = frame;
  const margin = .047 * side + 1.e-4;
  const clearance = (extra, width, height) =>
    Math.min(-left - extra, -top - extra, left + side + extra - width, top + side + extra - height) + .5;
  const touches = clearance(0, photo.w, photo.h) <= margin;
  const inside = clearance(offset, w, h) > margin;
  const protectedArea = touches && settings.preserve;
  const softened = !inside && !protectedArea;
  const raw = enhance(maps.direct, alpha, settings.softness, settings.contrast);
  const k = Math.max(1, roundEven(d / 64));
  let peak = 0;
  for (let u = 0; u < d; u++) {
    for (let v = 0; v < k; v++) {
      peak = Math.max(peak, raw[u + v * d], raw[u + (d - 1 - v) * d], raw[u * d + v], raw[u * d + d - 1 - v]);
    }
  }
  const activation = smoothUnit((peak - .09) / .27);
  const state = !activation ? "empty" : inside ? "inside" : protectedArea ? "protected" : "active";
  return { peak, activation, state, touches, softened };
}

function edge22(rect, frame, w, h, blank, span) {
  const axis22 = (n, size, origin) => Float32Array.from({ length: n }, (_, i) => {
    const u = ((i + .5) * size / n - origin - frame.offset) / rect.side;
    return smoothUnit((Math.min(u, 1 - u) - blank) / span);
  });
  return [axis22(w, frame.w, rect.left), axis22(h, frame.h, rect.top)];
}

export function resampler22(pred, frame, w, h, names, settings) {
  const { raw, tail, relay } = pred;
  const grid = prepareFields(raw, frame, w, h, names, settings);
  for (let i = 1; i < grid.length; i++) {
    const gain = raw[i].rect.gain;
    if (gain === 1) continue;
    if (!(gain > 0 && gain < 1)) throw Error("Invalid crop gain.");
    for (const axis of [grid[i].x, grid[i].y]) {
      for (let j = 0; j < axis.fade.length; j++) axis.fade[j] *= gain;
    }
  }
  const direct = names.includes("direct"), outer = raw[0].rect;
  const rim = r => edge22(r, frame, w, h, 0, .035);
  const old = direct && relay.softened && rim(outer);
  const active = direct && relay.state === "active";
  if (active && !tail) throw Error("Missing shifted continuation crop.");
  const far = active && prepareFields([tail], frame, w, h, ["direct"], settings);
  const boundary = active && relay.softened && rim(tail.rect);
  const cross = active && edge22(outer, frame, w, h, .015, .032);
  const strip = active && new Float32Array(w);
  const row = Object.fromEntries(names.map(k => [k, new Float32Array(w)]));
  return y => {
    for (const k of names) restoreRow(grid, k, y, row[k]);
    if (!old && !active) return row;
    const dst = row.direct;
    if (old) {
      const f = old[1][y];
      for (let x = 0; x < w; x++) dst[x] *= Math.min(f, old[0][x]);
    }
    if (active) {
      restoreRow(far, "direct", y, strip);
      const f = cross[1][y];
      for (let x = 0; x < w; x++) {
        const weight = relay.activation * (1 - Math.min(f, cross[0][x]));
        const value = boundary ? strip[x] * Math.min(boundary[0][x], boundary[1][y]) : strip[x];
        dst[x] += weight * (value - dst[x]);
      }
    }
    return row;
  };
}

export function render22(source, pred, frame, w, h, settings, mode, colours) {
  if (source.length !== 4 * w * h) throw Error("Photo dimensions changed unexpectedly.");
  const { style, inner, power, key, near, tight } = settings;
  const colour = settings.tint && ["combined", "shadow"].includes(mode);
  const tint = colour && tintFrame(colours, frame, w, h);
  const names = fieldNames(style, inner, mode, tint);
  const fields = names.length && resampler22(pred, frame, w, h, names, settings);
  const dst = new Uint8ClampedArray(source.length);
  if (mode === "product" && !inner) return source.slice();
  for (let y = 0; y < h; y++) {
    const row = fields && fields(y);
    const rgb = tint && tintRow(tint, row, y, settings.tint);
    for (let x = 0, i = 4 * w * y; x < w; x++, i += 4) {
      const a = source[i + 3];
      if (mode === "mask") {
        dst[i] = dst[i + 1] = dst[i + 2] = a;
        dst[i + 3] = 255;
        continue;
      }
      if (row[mode]) {
        dst[i + 3] = Math.round((mode === "skin" ? a : 255) * clamp(row[mode][x]));
        continue;
      }
      if (mode !== "product") {
        const f = style === "linear" ? opacity(row.direct[x], row.ambient[x], .64, .31) :
          1 - (1 - key * row.direct[x]) * (1 - near * row.near[x]) * (1 - tight * row.tight[x]);
        if (rgb) tintPixel(dst, i, rgb, x, clamp(f), power);
        else dst[i + 3] = Math.round(255 * clamp(power * f));
        if (mode === "shadow") continue;
      }
      const attenuation = inner ? 1 - Math.round(255 * inner * row.skin[x]) / 255 : 1;
      const total = 255 * a + (255 - a) * dst[i + 3];
      const share = mode === "product" ? 1 : total ? 255 * a / total : 0;
      for (let c = 0; c < 3; c++) {
        const channel = Math.round(source[i + c] * attenuation);
        dst[i + c] = Math.round(channel * share + dst[i + c] * (1 - share));
      }
      dst[i + 3] = Math.round(total / 255);
    }
  }
  return dst;
}

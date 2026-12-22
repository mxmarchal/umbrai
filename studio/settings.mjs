// Controls, dial geometry, and validated recipe parser for UmbrAI Studio 2.2.
export function opening22(hash, included) {
  const normal = { code: "mango", style: "studio", padding: 0 };
  if (!hash.startsWith("#") || hash.length > 128) return normal;
  const params = new URLSearchParams(hash.slice(1));
  const code = params.get("photo"), style = params.get("light"), margin = params.get("margin");
  if ([...params].length !== 3 || !included.includes(code) ||
    !["studio", "close", "side", "linear"].includes(style) || !["0", "50"].includes(margin))
    return normal;
  return { code, style, padding: Number(margin) / 100 };
}

export function controls22() {
  return [
    ["azimuth", "Direction", 0, 359, 136, "°", "angles"],
    ["elevation", "Elevation", 5, 90, 61, "°", "angles"],
    ["softness", "Softness", 0, 100, 21, "%", "diffusion"],
    ["power", "Intensity", 0, 100, 90, "%", "diffusion"],
    ["key", "Cast shadow", 0, 100, 46, "%", "strengths"],
    ["near", "Diffuse contact", 0, 100, 72, "%", "strengths"],
    ["tight", "Tight contact", 0, 100, 65, "%", "strengths"],
    ["inner", "Inner grounding", 0, 65, 0, "%", "surface-ranges"],
    ["tint", "Color bounce", 0, 100, 0, "%", "surface-ranges"],
    ["contrast", "Edge contrast", 50, 350, 270, "×", "surface-ranges"],
    ["inverseHeight", "Light proximity", 0, 75, 12, "%", "advanced"],
    ["camera", "Camera angle", 1, 90, 28, "°", "manual-camera"],
    ["lens", "Perspective", 0, 70, 24, "%", "manual-camera"],
    ["height", "Relative height", 1, 100, 60, "%", "manual-height"],
  ];
}

export function direction22(x, y, current) {
  const deg = Math.round(Math.atan2(-y, x) * 180 / Math.PI);
  const r = Math.hypot(x, y);
  return {
    azimuth: r < .025 ? current : (360 + deg) % 360,
    elevation: Math.round(90 - 85 * Math.min(1, r))
  };
}

export function unpack22(file, models) {
  const bad = () => { throw Error("Select a recipe JSON exported by UmbrAI 2.2."); };
  const s = file?.settings;
  if (!s || typeof s !== "object" || Array.isArray(s) || file.version !== "2.2") bad();
  if (file.removeShadow !== undefined && typeof file.removeShadow !== "boolean") bad();
  const hash = file.model?.sha256;
  const network = ["primary", "compact"].find(k => models[k] && typeof hash === "string" && models[k].sha256 === hash);
  if (!network) throw Error("This recipe targets a model not present in this Studio build.");
  const { style, padding, framing, relay, preserve } = s;
  if (!["studio", "close", "side", "linear", "cast", "contact"].includes(style) ||
    ![0, .15, .3, .5, .75, 1].includes(padding) ||
    !["mix", "anchored", "wide31", "standard", "cascade"].includes(framing) ||
    typeof relay !== "boolean" || typeof preserve !== "boolean") bad();
  const values = {};
  for (const [k, , lo, hi, , unit] of controls22()) {
    if ((k === "camera" || k === "height") && s[k] === null) continue;
    if (!Number.isFinite(s[k])) bad();
    const raw = s[k] * (unit === "°" ? 1 : 100);
    if (Math.abs(raw - Math.round(raw)) > 1.e-7 || Math.round(raw) < lo || Math.round(raw) > hi) bad();
    values[k] = Math.round(raw);
  }
  return {
    network, style, padding, framing, relay, preserve, values, clean: file.removeShadow === true,
    autoCamera: s.camera === null, autoHeight: s.height === null
  };
}

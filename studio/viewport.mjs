// Zoom, pan, background swatches, and split-screen comparison viewport.
export function viewport22(get, onScale) {
  const stage = get("stage"), handle = get("handle"), surface = get("surface");
  let scale = 1, x = 0, y = 0, position = .5, gesture = null, split = false;
  const bound = (v, a, b) => Math.max(a, Math.min(v, b));
  function update() {
    const w = stage.clientWidth, h = stage.clientHeight;
    const canvas = get("primary");
    const fit = Math.min(w / (canvas.width || 1), h / (canvas.height || 1));
    get("photo-frame").style.width = fit * canvas.width + "px";
    get("photo-frame").style.height = fit * canvas.height + "px";
    x = bound(x, -w * (scale - 1) / 2, w * (scale - 1) / 2);
    y = bound(y, -h * (scale - 1) / 2, h * (scale - 1) / 2);
    stage.classList.toggle("zoomed", scale > 1);
    surface.style.transform = "translate(" + x + "px," + y + "px) scale(" + scale + ")";
    get("zoom-out").disabled = scale <= 1;
    get("zoom-in").disabled = scale >= 6;
    get("zoom-value").textContent = Math.round(scale * 100) + "%";
    const local = bound(.5 + ((position - .5) * w - x) / (scale * w), 0, 1);
    get("primary").style.clipPath = split ? "inset(0 0 0 " + local * 100 + "%)" : "none";
    get("alternate").style.clipPath = "inset(0 " + (1 - local) * 100 + "% 0 0)";
    handle.style.left = position * 100 + "%";
    handle.setAttribute("aria-valuenow", Math.round(position * 100));
  }
  function zoom(n, atX = 0, atY = 0) {
    const old = scale;
    scale = bound(n, 1, 6);
    x = atX - (atX - x) * scale / old;
    y = atY - (atY - y) * scale / old;
    update();
    if (scale !== old) onScale(scale);
  }
  const home = () => zoom(1);
  const plus = () => zoom(scale * 1.3);
  const minus = () => zoom(scale / 1.3);
  get("zoom-in").onclick = plus;
  get("zoom-out").onclick = minus;
  get("fit").onclick = get("zoom-value").onclick = home;
  stage.addEventListener("dblclick", e => {
    if (!e.target.closest("button,.floating")) home();
  });
  stage.addEventListener("wheel", e => {
    if ((!e.ctrlKey && !e.metaKey && scale <= 1) || e.target.closest(".floating")) return;
    const bounds = stage.getBoundingClientRect();
    e.preventDefault();
    zoom(scale * Math.exp(-bound(e.deltaY, -170, 170) * .002),
      e.clientX - bounds.left - bounds.width / 2, e.clientY - bounds.top - bounds.height / 2);
  }, { passive: false });
  function slide(n) {
    position = bound(n, .015, .985);
    update();
  }
  handle.addEventListener("keydown", e => {
    const values = { Home: 0, End: 1, ArrowLeft: position - .025, ArrowRight: position + .025 };
    if (Object.hasOwn(values, e.key)) {
      e.preventDefault();
      slide(values[e.key]);
    }
  });
  function move(e) {
    if (gesture?.id !== e.pointerId) return;
    if (gesture.split) {
      const rect = stage.getBoundingClientRect();
      slide((e.clientX - rect.left) / rect.width);
    } else {
      x = gesture.x + e.clientX - gesture.a;
      y = gesture.y + e.clientY - gesture.b;
      update();
    }
  }
  stage.addEventListener("pointerdown", e => {
    if (e.button !== 0 || gesture || e.target.closest(".floating")) return;
    const divide = split && (e.target.closest("#handle") || scale === 1);
    if (!divide && scale === 1) return;
    stage.setPointerCapture(e.pointerId);
    stage.classList.toggle("dragging", !divide);
    gesture = { id: e.pointerId, split: !!divide, x, y, a: e.clientX, b: e.clientY };
    move(e);
  });
  stage.addEventListener("pointermove", move);
  stage.addEventListener("lostpointercapture", e => {
    if (gesture?.id === e.pointerId) {
      gesture = null;
      stage.classList.remove("dragging");
    }
  });
  const observer = new ResizeObserver(update);
  observer.observe(stage);
  function mount({ main, other, w, h, touches }, left, right) {
    get("photo-frame").hidden = !touches;
    split = !!other;
    for (const [id, data] of [["primary", main], ["alternate", other]]) {
      const canvas = get(id);
      canvas.hidden = !data;
      if (!data) continue;
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      canvas.getContext("2d").putImageData(new ImageData(data, w, h), 0, 0);
    }
    get("tag-old").textContent = left;
    get("tag-new").textContent = right;
    for (const id of ["tag-old", "tag-new", "handle"]) get(id).hidden = !split;
    update();
  }
  function background(value) {
    for (const el of stage.querySelectorAll("[data-bg]")) {
      const chosen = el.dataset.bg === value;
      stage.classList.toggle(el.dataset.bg, chosen);
      el.setAttribute("aria-pressed", chosen);
    }
    const custom = value === "custom";
    get("color").parentNode.classList.toggle("active", custom);
    stage.style.backgroundColor = custom ? get("color").value : "";
  }
  for (const el of stage.querySelectorAll("[data-bg]")) el.onclick = () => background(el.dataset.bg);
  get("color").oninput = () => background("custom");
  update();
  return { mount, home, plus, minus, scale: () => scale, reset() { position = .5; home(); } };
}

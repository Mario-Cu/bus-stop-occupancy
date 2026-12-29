(async function () {
  const $ = (id) => document.getElementById(id);
  const viewer = $("viewer"), stage = $("stage"), clip = $("clip"), canvas = $("overlay");
  const seek = $("seek"), plot = $("plot"), chart = $("chart");
  const ink = canvas.getContext("2d");
  const COLOURS = { counted: "#ffd21f", other: "#ffffff", bus: "#12c463", ink: "#17323a" };

  let data;
  try {
    data = await (await fetch("data.json")).json();
  } catch {
    $("status").textContent = "The data did not load. Serve this folder over HTTP instead of opening the file.";
    return;
  }

  const last = data.frames.length - 1;
  const duration = (last + 1) / data.fps;
  const clock = (t) => `${Math.round(t)} s`;
  const original = data.zone.map((p) => [...p]);
  const official = data.frames.map((f) => f.n);
  let zone = data.zone.map((p) => [...p]);
  let edited = false;
  let counted = data.frames.map((f) => new Set(f.p.filter((p) => p[2]).map((p) => p[1])));
  let counts = official;
  let shown = -1;
  const layers = { people: true, trails: false, bus: true };

  /* Drawing ------------------------------------------------------------- */
  const SHARP = 2; // twice the clip's resolution, so outlines stay crisp
  canvas.width = data.size[0] * SHARP;
  canvas.height = data.size[1] * SHARP;

  function shape(points) {
    ink.beginPath();
    for (let i = 0; i < points.length; i += 2) ink.lineTo(points[i], points[i + 1]);
    ink.closePath();
  }

  function trail(index, id, colour) {
    ink.beginPath();
    for (let k = Math.max(0, index - 30); k <= index; k++) {
      const p = data.frames[k].p.find((q) => q[1] === id);
      if (p) ink.lineTo(p[4][0], p[4][1]);
    }
    ink.strokeStyle = colour;
    ink.lineWidth = 2;
    ink.stroke();
  }

  function draw(index) {
    const frame = data.frames[index];
    ink.setTransform(SHARP, 0, 0, SHARP, 0, 0);
    ink.clearRect(0, 0, data.size[0], data.size[1]);
    ink.lineJoin = "round";
    if (layers.bus && frame.b) {
      shape(frame.b);
      ink.fillStyle = "rgba(18,196,99,.22)";
      ink.fill();
      ink.strokeStyle = COLOURS.bus;
      ink.lineWidth = 2.5;
      ink.stroke();
    }
    shape(zone.flat());
    ink.fillStyle = "rgba(255,210,31,.12)";
    ink.fill();
    ink.strokeStyle = COLOURS.counted;
    ink.lineWidth = 2.5;
    ink.stroke();

    const active = counted[index];
    const tags = [];
    for (const [number, id, , box, , outline] of frame.p) {
      const waiting = active.has(id);
      if (layers.trails) trail(index, id, waiting ? COLOURS.counted : COLOURS.other);
      if (!layers.people) continue;
      if (outline.length) {
        shape(outline);
        ink.fillStyle = waiting ? "rgba(255,210,31,.5)" : "rgba(255,255,255,.18)";
        ink.fill();
        ink.strokeStyle = waiting ? COLOURS.counted : "rgba(255,255,255,.85)";
        ink.lineWidth = waiting ? 2 : 1.25;
        ink.stroke();
      }
      if (waiting) tags.push([number || "+", (box[0] + box[2]) / 2, box[1] - 4]);
    }
    for (const t of tags) tag(...t); // on top of every outline
  }

  function tag(text, x, y) {
    ink.font = "800 15px Overpass, sans-serif";
    const w = Math.max(20, ink.measureText(text).width + 10);
    ink.fillStyle = COLOURS.ink;
    ink.fillRect(x - w / 2, y - 18, w, 18);
    ink.fillStyle = "#fff";
    ink.textAlign = "center";
    ink.fillText(text, x, y - 4);
  }

  /* Sign ---------------------------------------------------------------- */
  function describe(t) {
    const bus = data.buses[0];
    const back = data.recognised.filter(([at]) => t >= at && t < at + 5 && at > (bus?.clears ?? 1e9) - 1);
    if (back.length) return `Recognised again after the bus: ${list(back.map((r) => r[1]))}`;
    if (!bus || t < bus.arrives) return "No bus at the stop";
    if (bus.stops !== null && t < bus.stops) return "A bus is pulling in";
    if (bus.departs === null || t < bus.departs) return "Bus at the stop. It hides part of the pavement";
    if (bus.clears === null || t < bus.clears) return "The bus is leaving. It still hides part of the pavement";
    return "The bus has gone";
  }
  const list = (n) => {
    const s = [...new Set(n)].sort((a, b) => a - b).map(String);
    return s.length > 1 ? `${s.slice(0, -1).join(", ")} and ${s.at(-1)}` : s[0];
  };

  function show(index, force) {
    if (index === shown && !force) return;
    shown = index;
    const t = data.start + index / data.fps;
    draw(index);
    $("count").textContent = counts[index];
    $("unit").textContent = counts[index] === 1 ? "person waiting" : "people waiting";
    const text = describe(t);
    if ($("status").textContent !== text) $("status").textContent = text;
    if (document.activeElement !== seek || !clip.paused) seek.value = index / data.fps;
    seek.setAttribute("aria-valuetext", `Second ${Math.round(t)}, ${counts[index]} waiting`);
    now?.setAttribute("transform", `translate(${scaleX(t)} 0)`);
  }

  /* Timetable ------------------------------------------------------------ */
  const PAD = { top: 10, bottom: 46, left: 22, right: 8 };
  let now = null;
  let scaleX = () => 0;
  const make = (name, attrs, text) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text !== undefined) el.textContent = text;
    plot.append(el);
    return el;
  };

  function chartIt() {
    const w = chart.clientWidth, h = chart.clientHeight;
    if (!w) return;
    const top = Math.max(9, ...counts) + 0.5;
    const base = h - PAD.bottom;
    const x = (t) => PAD.left + ((t - data.start) / duration) * (w - PAD.left - PAD.right);
    const y = (n) => base - (n / top) * (base - PAD.top);
    scaleX = x;
    plot.replaceChildren();
    plot.setAttribute("viewBox", `0 0 ${w} ${h}`);
    for (const n of [0, 5]) {
      make("line", { class: "grid", x1: x(data.start), x2: w - PAD.right, y1: y(n), y2: y(n) });
      make("text", { x: 0, y: y(n) + 4 }, n);
    }
    let path = "";
    counts.forEach((n, i) => {
      if (i === 0 || n !== counts[i - 1] || i === last) {
        const px = x(data.start + i / data.fps).toFixed(1);
        path += i === 0 ? `M${px} ${y(n)}` : `H${px}V${y(n)}`;
      }
    });
    make("path", { class: "area", d: `${path}V${y(0)}H${x(data.start)}Z` });
    make("path", { class: "line", d: path });

    const track = base + 14;
    for (const bus of data.buses) {
      make("line", { class: "bus", x1: x(bus.arrives), x2: x(bus.clears), y1: track, y2: track });
      const stops = [["stops", bus.stops], ["leaves", bus.departs], ["gone", bus.clears]].filter((s) => s[1] !== null);
      for (const [name, t] of stops) {
        make("circle", { class: "stop", cx: x(t), cy: track, r: 5.5 });
        if (w < 560 && name === "leaves") continue; // no room for three labels
        make("text", { class: "bus-text", x: x(t), y: track + 24, "text-anchor": t > 80 ? "end" : "middle" }, `${name} ${clock(t)}`);
      }
    }
    if (!edited) {
      for (const [t, n, blocked] of data.labels) {
        make("circle", { class: blocked ? "hand blocked" : "hand", cx: x(t), cy: y(n), r: 4.5 });
      }
    }
    now = make("line", { class: "now", x1: 0, x2: 0, y1: 0, y2: track + 8 });
    show(Math.max(0, shown), true);
  }

  /* Playback ------------------------------------------------------------- */
  const frameAt = (seconds) => Math.min(last, Math.max(0, Math.floor(seconds * data.fps + 0.02)));
  function follow(_, meta) {
    show(frameAt(meta ? meta.mediaTime : clip.currentTime));
    next();
  }
  const next = () => ("requestVideoFrameCallback" in clip ? clip.requestVideoFrameCallback(follow) : requestAnimationFrame(follow));
  const go = (seconds) => { clip.currentTime = Math.min(seconds, duration - 0.05); show(frameAt(seconds)); };

  function toggle() { clip.paused ? clip.play() : clip.pause(); }
  $("play").addEventListener("click", toggle);
  for (const event of ["play", "pause"]) {
    clip.addEventListener(event, () => {
      viewer.classList.toggle("playing", !clip.paused);
      $("play").setAttribute("aria-label", clip.paused ? "Play" : "Pause");
    });
  }
  clip.addEventListener("seeked", () => show(frameAt(clip.currentTime)));
  // Servers without byte ranges, such as `make serve`, give a clip that cannot jump. Load it whole.
  async function seekable() {
    if (clip.seekable.length && clip.seekable.end(0) > 0) return;
    const whole = await fetch(clip.currentSrc).then((r) => r.blob());
    const at = clip.currentTime, playing = !clip.paused;
    clip.addEventListener("loadedmetadata", () => { clip.currentTime = at; if (playing) clip.play(); }, { once: true });
    clip.src = URL.createObjectURL(whole);
  }
  if (clip.readyState >= 1) seekable();
  else clip.addEventListener("loadedmetadata", seekable, { once: true });
  stage.addEventListener("click", (e) => { if (!e.target.closest(".handle") && !dragged) toggle(); });
  seek.max = duration - 1 / data.fps;
  seek.addEventListener("input", () => go(Number(seek.value)));

  /* Editing the zone ------------------------------------------------------ */
  let dragged = false;
  function moved() {
    edited = zone.some((p, i) => p[0] !== original[i][0] || p[1] !== original[i][1]);
    if (edited) {
      counted = Counter.recount(data, zone);
      counts = counted.map((s) => s.size);
    } else {
      counted = data.frames.map((f) => new Set(f.p.filter((p) => p[2]).map((p) => p[1])));
      counts = official;
    }
    $("edited").hidden = !edited;
    document.querySelectorAll(".k-label, .k-blocked").forEach((el) => { el.hidden = edited; });
    chartIt();
  }
  let queued = false;
  const later = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; moved(); });
  };

  const handles = zone.map((_, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "handle";
    b.setAttribute("aria-label", `Corner ${i + 1} of the waiting zone. Move it with the arrow keys`);
    const place = (x, y) => {
      zone[i] = [Math.min(data.size[0] - 4, Math.max(4, x)), Math.min(data.size[1] - 4, Math.max(4, y))];
      seat();
      later();
    };
    b.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      b.focus({ focusVisible: false });
      b.setPointerCapture(e.pointerId);
      b.classList.add("held");
      dragged = true;
    });
    b.addEventListener("pointermove", (e) => {
      if (!b.hasPointerCapture(e.pointerId)) return;
      const r = stage.getBoundingClientRect();
      place(((e.clientX - r.left) / r.width) * data.size[0], ((e.clientY - r.top) / r.height) * data.size[1]);
    });
    const drop = () => { b.classList.remove("held"); setTimeout(() => { dragged = false; }, 0); };
    b.addEventListener("pointerup", drop);
    b.addEventListener("pointercancel", drop);
    b.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!d) return;
      e.preventDefault();
      const step = e.shiftKey ? 20 : 5;
      place(zone[i][0] + d[0] * step, zone[i][1] + d[1] * step);
    });
    $("handles").append(b);
    return b;
  });
  function seat() {
    handles.forEach((b, i) => {
      b.style.left = `${(zone[i][0] / data.size[0]) * 100}%`;
      b.style.top = `${(zone[i][1] / data.size[1]) * 100}%`;
    });
  }
  $("reset").addEventListener("click", () => { zone = original.map((p) => [...p]); seat(); moved(); $("play").focus(); });

  document.querySelectorAll("[data-layer]").forEach((box) => {
    layers[box.dataset.layer] = box.checked;
    box.addEventListener("change", () => { layers[box.dataset.layer] = box.checked; draw(Math.max(0, shown)); });
  });

  /* Moments --------------------------------------------------------------- */
  for (const m of data.moments ?? []) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    for (const [cls, text] of [["time", clock(m.t)], ["title", m.title], ["text", m.text]]) {
      const s = document.createElement("span");
      s.className = cls;
      s.textContent = text;
      b.append(s);
    }
    b.addEventListener("click", () => {
      clip.pause();
      go(m.t - data.start);
      viewer.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    });
    li.append(b);
    $("moments").append(li);
  }

  seat();
  new ResizeObserver(chartIt).observe(chart);
  document.fonts?.ready.then(() => show(Math.max(0, shown), true));
  show(0);
  next();
  viewer.dataset.ready = "true";
})();

// Records demo/ with headless Chrome: a real page, a visible cursor, a fixed script.
//   node scripts/record_demo.mjs            (or: make gif)
// Needs Chrome, ffmpeg and gifsicle. The page is stepped frame by frame, so the
// result does not depend on how fast this machine is.
import { spawnSync } from "node:child_process";
import { createReadStream, existsSync, mkdirSync, rmSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const { chromium } = createRequire(path.join(here, "package.json"))("playwright-core");

const DEMO = path.join(here, "..", "demo");
const SHOTS = path.join(here, "..", "out", "gif");
const TARGET = path.join(DEMO, "demo.gif");
const CHROME = process.env.CHROME_PATH ?? "/usr/bin/google-chrome";
const FPS = 10;
const VIEW = { width: 960, height: 812 };
const WIDTH = Number(process.env.GIF_WIDTH ?? 720);

const TYPES = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".json": "application/json",
  ".svg": "image/svg+xml", ".mp4": "video/mp4", ".webp": "image/webp", ".woff2": "font/woff2" };

function serve() {
  const server = createServer((req, res) => {
    const file = path.join(DEMO, path.normalize(new URL(req.url, "http://x").pathname).replace(/\/$/, "/index.html"));
    if (!file.startsWith(DEMO) || !existsSync(file)) return res.writeHead(404).end();
    const size = statSync(file).size;
    const head = { "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream", "Accept-Ranges": "bytes" };
    const range = /bytes=(\d+)-(\d*)/.exec(req.headers.range ?? "");
    if (!range) {
      res.writeHead(200, { ...head, "Content-Length": size });
      return createReadStream(file).pipe(res);
    }
    const from = Number(range[1]);
    const to = range[2] ? Number(range[2]) : size - 1;
    res.writeHead(206, { ...head, "Content-Length": to - from + 1, "Content-Range": `bytes ${from}-${to}/${size}` });
    createReadStream(file, { start: from, end: to }).pipe(res);
  });
  return new Promise((ok) => server.listen(0, "127.0.0.1", () => ok(server)));
}

const ease = (x) => (x < 0.5 ? 4 * x ** 3 : 1 - (-2 * x + 2) ** 3 / 2);

async function main() {
  rmSync(SHOTS, { recursive: true, force: true });
  mkdirSync(SHOTS, { recursive: true });
  const server = await serve();
  const browser = await chromium.launch({ executablePath: CHROME, args: ["--no-sandbox", "--hide-scrollbars"] });
  const page = await browser.newPage({ viewport: VIEW, reducedMotion: "reduce" });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForSelector('#viewer[data-ready="true"]');
  await page.addStyleTag({
    content: `body{padding:0!important;background:#fff}.top,.moments,.notes{display:none}main{max-width:none}
      #edited{display:none!important}:focus-visible,.chart:focus-within{outline:none!important}
      #cursor{position:fixed;left:0;top:0;width:26px;height:26px;z-index:99;pointer-events:none;filter:drop-shadow(0 1px 1px rgba(0,0,0,.35))}`,
  });
  await page.evaluate(() => {
    const c = document.createElement("div");
    c.id = "cursor";
    c.innerHTML = '<svg viewBox="0 0 26 26"><path d="M4 2v18l4.6-4.3 3 7 3.4-1.5-3-6.8H18z" fill="#17323a" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
    document.body.append(c);
  });

  const start = await page.evaluate(async () => (await (await fetch("data.json")).json()).start);
  const seek = (t) =>
    page.evaluate(async (s) => {
      const v = document.getElementById("clip");
      if (Math.abs(v.currentTime - s) < 1e-3) return;
      await new Promise((ok) => { v.addEventListener("seeked", ok, { once: true }); v.currentTime = s; });
      await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    }, t - start);

  let shot = 0;
  let cursor = { x: 0, y: 0 };
  const point = async (x, y) => {
    cursor = { x, y };
    await page.mouse.move(x, y);
    await page.evaluate(([a, b]) => { document.getElementById("cursor").style.transform = `translate(${a - 4}px,${b - 2}px)`; }, [x, y]);
  };
  const snap = () => page.screenshot({ path: path.join(SHOTS, `${String(shot++).padStart(4, "0")}.png`) });
  // Play the clip from `from` to `to` in `seconds`, optionally moving the cursor meanwhile.
  const play = async (from, to, seconds, target) => {
    const n = Math.round(seconds * FPS);
    const origin = { ...cursor };
    for (let i = 0; i < n; i++) {
      await seek(from + ((to - from) * i) / n);
      if (target) {
        const k = ease(Math.min(1, (i + 1) / (n * 0.8)));
        await point(origin.x + (target.x - origin.x) * k, origin.y + (target.y - origin.y) * k);
      }
      await snap();
    }
  };
  const centre = async (selector) => {
    const b = await page.locator(selector).boundingBox();
    return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
  };
  const move = async (to, seconds) => {
    const n = Math.round(seconds * FPS);
    const o = { ...cursor };
    for (let i = 1; i <= n; i++) {
      const k = ease(i / n);
      await point(o.x + (to.x - o.x) * k, o.y + (to.y - o.y) * k);
      await page.waitForTimeout(30);
      await snap();
    }
  };
  const hold = async (seconds) => { for (let i = 0; i < Math.round(seconds * FPS); i++) await snap(); };

  const plot = await page.locator("#chart").boundingBox();
  const at = { left: 22, right: 8 }; // PAD in demo/app.js
  const onTimeline = (t) => ({ x: plot.x + at.left + ((t - start) / 84) * (plot.width - at.left - at.right), y: plot.y + 62 });

  // The story. It ends where it began, so the loop does not jump.
  const playing = (on) => page.evaluate((v) => document.getElementById("viewer").classList.toggle("playing", v), on);
  const home = onTimeline(27);
  await seek(27);
  await point(home.x, home.y);
  await playing(true);
  await play(27, 34, 3.2, { x: VIEW.width * 0.72, y: 470 });     // people wait, the bus comes in
  await play(34, 84, 2.4);                                        // fifty seconds hidden, at speed
  await play(84, 88.4, 2.2, await centre(".handle:nth-of-type(6)")); // the same three people
  const corner = await centre(".handle:nth-of-type(6)");
  await playing(false);
  await page.mouse.down();
  await move({ x: corner.x - 205, y: corner.y + 6 }, 1.0);        // shrink the zone: it counts again
  await hold(0.8);
  await page.mouse.up();
  await page.evaluate(() => document.getElementById("reset").click());
  await move(home, 0.7);
  await seek(27);
  await snap();
  await browser.close();
  server.close();

  const palette = path.join(SHOTS, "palette.png");
  const raw = path.join(SHOTS, "raw.gif");
  const input = ["-v", "error", "-y", "-framerate", String(FPS), "-i", path.join(SHOTS, "%04d.png")];
  run("ffmpeg", [...input, "-vf", `scale=${WIDTH}:-1:flags=lanczos,palettegen=max_colors=256:stats_mode=full`, palette]);
  run("ffmpeg", [...input, "-i", palette, "-lavfi", `scale=${WIDTH}:-1:flags=lanczos[v];[v][1:v]paletteuse=dither=none:diff_mode=rectangle`, "-loop", "0", raw]);
  run("gifsicle", ["-O3", "--lossy=150", raw, "-o", TARGET]);
  // The same recording as WebP, about a third of the size, for pages that can use it.
  run("ffmpeg", [...input, "-vf", `scale=${WIDTH}:-1:flags=lanczos`, "-c:v", "libwebp_anim", "-q:v", "62", "-compression_level", "5", "-loop", "0", TARGET.replace(".gif", ".webp")]);
  console.log(`${path.relative(process.cwd(), TARGET)}: ${shot} frames, ${(shot / FPS).toFixed(1)} s, ${(statSync(TARGET).size / 1e6).toFixed(1)} MB`);
}

function run(command, args) {
  const r = spawnSync(command, args, { stdio: ["ignore", "inherit", "inherit"] });
  if (r.status !== 0) throw new Error(`${command} failed`);
}

await main();

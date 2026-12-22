// Homepage behaviour: the 3D run on both back ends, its bar and arrow, the full-page step, the camera clip, old links.
// Usage: node scripts/site/check_home.mjs [part of a name]     (from the repository root, after npm ci in scripts/site)
import assert from "node:assert/strict";
import { launch, serve } from "./browser.mjs";

const { base, close } = await serve();
const browser = await launch(["--enable-unsafe-webgpu"]);
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
const WIDE = { width: 1440, height: 900 };
const at = (tab) => tab.evaluate(() => [Math.round(scrollY), document.querySelector(".cover").offsetHeight]);

async function open(query = "", viewport = WIDE, media = []) {
  const context = await browser.createBrowserContext();
  const tab = await context.newPage();
  tab.problems = [];
  tab.on("pageerror", (e) => tab.problems.push(e.message));
  tab.on("console", (m) => { if (["error", "warn"].includes(m.type()) && !(m.location().url || "").endsWith("favicon.ico")) tab.problems.push(m.text()); });
  await tab.setViewport(viewport);
  await tab.emulateMediaFeatures(media);
  await tab.goto(`${base}index.html${query}`, { waitUntil: "load" });
  return tab;
}
const ready = (tab) => tab.waitForFunction(() => document.querySelector(".cover").dataset.backend, { timeout: 20000 });
const picture = async (tab) => (await tab.$(".cover-scene canvas")).screenshot({ encoding: "base64" });

async function scene(query, backend) {
  const tab = await open(query);
  await ready(tab);
  assert.equal(await tab.$eval(".cover", (e) => e.dataset.backend), backend);
  await wait(600);
  assert.ok(await tab.$eval(".cover-bar", (b) => b.value > 0), "the run starts by itself");
  await tab.click(".cover-play");
  await wait(200);
  const still = await picture(tab);
  await tab.mouse.move(800, 450);
  await tab.mouse.down();
  await tab.mouse.move(1000, 450, { steps: 8 });
  await tab.mouse.up();
  await wait(700);
  const turned = await picture(tab);
  assert.notEqual(turned, still, "dragging turns the scene");
  await tab.focus(".cover-scene canvas");
  await tab.keyboard.press("ArrowLeft");
  await wait(300);
  assert.notEqual(await picture(tab), turned, "the arrow keys turn the scene");
  assert.deepEqual(await at(tab), [0, 900], "the arrow keys do not leave the page");
  assert.equal(await tab.$eval(".cover-scene canvas", (e) => e.style.touchAction), "pan-y", "a vertical swipe scrolls");
  assert.deepEqual(tab.problems, []);
}

async function film() {
  const tab = await open("?no3d");
  await ready(tab);
  await tab.waitForFunction(() => document.querySelector(".cover-film video").currentTime > 0.3, { timeout: 15000 });
  assert.deepEqual(tab.problems, []);
}

async function arrow() {
  const tab = await open();
  await ready(tab);
  const shown = () => tab.$eval(".cover-next", (e) => e.classList.contains("is-on"));
  const seek = (u) => tab.$eval(".cover-bar", (b, v) => { b.value = v; b.dispatchEvent(new Event("input")); }, u);
  await wait(300);
  assert.equal(await shown(), false, "no arrow while the run has just begun");
  await seek(0.7);
  await wait(200);
  assert.equal(await shown(), false);
  await seek(0.985);
  await wait(900);
  assert.equal(await shown(), true, "the arrow appears near the end");
  assert.equal(await tab.$eval(".cover-play", (e) => e.dataset.state), "ended");
  await tab.click(".cover-next");
  await wait(1300);
  assert.deepEqual(await at(tab), [900, 900], "the arrow leads to the second screen");
}

// Nobody can stay between the first and the second screen.
async function step(viewport) {
  const tab = await open("", viewport);
  await ready(tab);
  await tab.mouse.move(viewport.width / 2, viewport.height / 2);
  const h = viewport.height;
  const go = async (what, act, where, ms = 1300) => { await act(); await wait(ms); assert.deepEqual(await at(tab), [where, h], what); };
  await go("one notch of the wheel moves a full page", () => tab.mouse.wheel({ deltaY: 100 }), h);
  const below = await tab.$eval("#intro", (e) => Math.round(e.getBoundingClientRect().bottom - innerHeight));
  assert.ok(below <= 0, `the second screen fits the window, ${below} px too tall`);
  await go("and back", () => tab.mouse.wheel({ deltaY: -100 }), 0);
  await go("a trackpad flick moves one page, not more", async () => { for (let i = 0; i < 40; i++) { await tab.mouse.wheel({ deltaY: 60 - i }); await wait(30); } }, h, 600);
  await go("PageUp", () => tab.keyboard.press("PageUp"), 0);
  await go("Space", () => tab.keyboard.press("Space"), h);
  await go("ArrowUp", () => tab.keyboard.press("ArrowUp"), 0);
  for (const part of [0.2, 0.45, 0.6, 0.85]) {
    await tab.evaluate((y) => scrollTo({ top: y, behavior: "instant" }), h * part);
    await wait(1500);
    const [y] = await at(tab);
    assert.ok(y === 0 || y >= h, `the scroll bar cannot rest at ${part}: ${y}`);
  }
  await tab.evaluate((y) => scrollTo({ top: y, behavior: "instant" }), h);
  await wait(300);
  await tab.mouse.wheel({ deltaY: 260 });
  await wait(700);
  const [free] = await at(tab);
  assert.ok(free > h + 150 && free < h + 400, `from the second screen on the page scrolls freely: ${free - h}`);
  await tab.keyboard.press("End");
  await wait(1500);
  assert.ok(await tab.evaluate(() => innerHeight + scrollY >= document.documentElement.scrollHeight - 2), "the footer can be reached");
}

async function swipe(viewport) {
  const tab = await open("", { ...viewport, hasTouch: true, isMobile: true });
  await ready(tab);
  await tab.bringToFront();
  const cdp = await tab.createCDPSession(), h = viewport.height, x = viewport.width / 2;
  const drag = async (y, dy, steps) => {
    await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y }] });
    for (let i = 1; i <= steps; i++) {
      await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x, y: y + (dy * i) / steps }] });
      await wait(12);
    }
    await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    await wait(2200);
  };
  for (const [dy, steps] of [[-240, 8], [-120, 10], [-60, 4]]) {
    await drag(300, dy, steps);
    assert.deepEqual(await at(tab), [h, h], `a swipe of ${dy} px turns the whole page`);
    await drag(100, 240, 8);
    assert.deepEqual(await at(tab), [0, h], "and back");
  }
}

async function clip() {
  const tab = await open("#intro");
  await tab.waitForSelector(".views:not([hidden])");
  await tab.click(".dock .play");
  await tab.waitForFunction(() => document.getElementById("hero-video").currentTime > 0.3, { timeout: 15000 });
  await tab.$eval(".dock input", (i) => { i.value = 20; i.dispatchEvent(new Event("input")); });
  await wait(600);
  assert.ok(await tab.$eval("#hero-video", (v) => v.currentTime >= 20), "the slider seeks");
  assert.equal((await tab.$$('.views [data-view="3d"]')).length, 0, "no 3D on the second screen");
  await tab.focus('.views [data-view="top"]');
  await tab.keyboard.press("Space");
  assert.equal(await tab.$eval("#hero", (e) => e.dataset.view), "top");
  await tab.focus('.rail [popovertarget="lang-menu"]');
  await tab.keyboard.press("Enter");
  assert.ok(await tab.$eval("#lang-menu", (m) => m.matches(":popover-open")), "Enter opens the language menu");
  await tab.focus('#lang-menu [data-lang="zh"]');
  await tab.keyboard.press("Enter");
  await wait(200);
  assert.equal(await tab.$eval("#decision h2", (h) => h.textContent), "从上面看不到黑叉，就能分拣了吗？");
  assert.deepEqual(tab.problems, []);
}

async function calm() {
  const tab = await open("", WIDE, [{ name: "prefers-reduced-motion", value: "reduce" }]);
  await ready(tab);
  await wait(500);
  assert.equal(await tab.$eval(".cover-play", (e) => e.dataset.state), "paused", "nothing starts by itself with reduced motion");
  assert.ok(await tab.$eval(".cover-next", (e) => e.classList.contains("is-on")), "the arrow is there at once");
  assert.equal(await tab.evaluate(() => [...document.querySelectorAll("*")].filter((e) => { const s = getComputedStyle(e); return parseFloat(s.transitionDuration) > 0.01 || (s.animationName !== "none" && parseFloat(s.animationDuration) > 0.01); }).length), 0, "no transitions with reduced motion");
  await tab.keyboard.press("PageDown");
  await wait(200);
  assert.deepEqual(await at(tab), [900, 900], "the step is immediate");
}

async function links() {
  const moved = { "physics-sim": "sim.html#engines", "stage1-teacher": "sim.html#teacher", "stage2-agent": "agent.html#decide", "wrist-orbit": "agent.html#views", "harness": "agent.html#rounds", "defect-detect": "agent.html#detector", "stage3-vla": "policy.html#input", "inference-opt": "inference.html#inf-overview", "timeline": "overview.html#timeline", "architecture": "overview.html#architecture", "conclusion": "overview.html#evaluation", "falsified": "overview.html#falsified" };
  const tab = await open();
  for (const [hash, target] of Object.entries(moved)) {
    await tab.goto("about:blank");
    await tab.goto(`${base}index.html#${hash}`, { waitUntil: "load" });
    await tab.waitForFunction((u) => location.href.startsWith(u), { timeout: 5000 }, base + target);
  }
  for (const id of ["decision", "results", "collaborate"]) {
    await tab.goto("about:blank");
    await tab.goto(`${base}index.html#${id}`, { waitUntil: "load" });
    await wait(1300);
    const top = await tab.$eval(`#${id}`, (e) => e.getBoundingClientRect().top);
    assert.ok(top > -5 && top < 500, `#${id} is in view: ${top}`);
  }
}

const parts = { webgpu: () => scene("", "WebGPU"), webgl: () => scene("?webgl", "WebGL2"), film, arrow, step: () => step(WIDE), "step 1208x647": () => step({ width: 1208, height: 647 }), clip, calm, links };
// Touch only reaches the tab in front, so these run one by one after the rest.
const touch = { "swipe 390x780": () => swipe({ width: 390, height: 780 }), "swipe 412x915": () => swipe({ width: 412, height: 915 }) };
const only = process.argv[2] || "";
const pick = (set) => Object.entries(set).filter(([name]) => name.includes(only));
const names = [...pick(parts), ...pick(touch)].map(([name]) => name);
const results = await Promise.allSettled(pick(parts).map(([, run]) => run()));
for (const [, run] of pick(touch)) results.push(...await Promise.allSettled([run()]));
results.forEach((r, i) => { if (r.status === "rejected") console.log(`${names[i]}: ${r.reason.message.split("\n").slice(0, 8).join(" ")}`); });
const bad = results.filter((r) => r.status === "rejected").length;
console.log(bad ? `${bad} of ${results.length} parts failed` : "ok: homepage");
await browser.close();
close();
process.exit(bad ? 1 : 0);

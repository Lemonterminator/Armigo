// Homepage behaviour: the clip's controls, the 3D scene on both back ends, touch, and the old section links.
// Usage: node scripts/site/check_home.mjs     (from the repository root, after npm ci in scripts/site)
import assert from "node:assert/strict";
import { launch, serve } from "./browser.mjs";

const { base, close } = await serve();
const browser = await launch(["--enable-unsafe-webgpu", "--use-angle=default"]);
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
try {
  for (const [query, backend] of [["", "WebGPU"], ["?webgl", "WebGL2"]]) {
    const tab = await browser.newPage();
    const errors = [];
    tab.on("pageerror", (e) => errors.push(e.message));
    tab.on("console", (m) => { if (["error", "warn"].includes(m.type()) && !(m.location().url || "").endsWith("favicon.ico")) errors.push(m.text()); });
    await tab.setViewport({ width: 1440, height: 900 });
    await tab.goto(`${base}index.html${query}`, { waitUntil: "load" });
    await tab.click('.dock [data-view="3d"]');
    await tab.waitForFunction(() => document.getElementById("hero").dataset.backend, { timeout: 20000 });
    await wait(500);
    assert.equal(await tab.$eval("#hero", (e) => e.dataset.backend), backend);
    const canvas = await tab.$(".scene canvas");
    const still = await canvas.screenshot({ encoding: "base64" });
    const box = await canvas.boundingBox();
    await tab.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await tab.mouse.down();
    await tab.mouse.move(box.x + box.width / 2 + 160, box.y + box.height / 2, { steps: 8 });
    await tab.mouse.up();
    await wait(600);
    assert.notEqual(await canvas.screenshot({ encoding: "base64" }), still, "dragging turns the scene");
    const turned = await canvas.screenshot({ encoding: "base64" });
    await tab.focus(".scene canvas");
    await tab.keyboard.press("ArrowLeft");
    await wait(300);
    assert.notEqual(await canvas.screenshot({ encoding: "base64" }), turned, "the arrow keys turn the scene");
    await tab.mouse.wheel({ deltaY: 300 });
    await wait(400);
    assert.ok(await tab.evaluate(() => scrollY > 100), "the wheel scrolls the page");
    assert.equal(await tab.$eval(".scene canvas", (e) => e.style.touchAction), "pan-y", "a vertical swipe scrolls the page");
    assert.deepEqual(errors, []);
    await tab.close();
  }

  const tab = await browser.newPage();
  await tab.setViewport({ width: 1440, height: 900 });
  await tab.goto(`${base}index.html`, { waitUntil: "load" });
  await tab.click(".play");
  await wait(1200);
  const t = await tab.$eval("#hero-video", (v) => v.currentTime);
  assert.ok(t > 0.3, `the clip plays (${t})`);
  await tab.$eval(".dock input", (i) => { i.value = 20; i.dispatchEvent(new Event("input")); });
  await wait(600);
  assert.ok(await tab.$eval("#hero-video", (v) => v.currentTime >= 20), "the slider seeks");
  await tab.focus('.rail [popovertarget="lang-menu"]');
  await tab.keyboard.press("Enter");
  assert.ok(await tab.$eval("#lang-menu", (m) => m.matches(":popover-open")), "Enter opens the language menu");
  await tab.focus('#lang-menu [data-lang="zh"]');
  await tab.keyboard.press("Enter");
  await wait(200);
  assert.equal(await tab.$eval("h2", (h) => h.textContent), "从上面看不到黑叉，就能分拣了吗？");
  await tab.focus('.dock [data-view="top"]');
  await tab.keyboard.press("Space");
  assert.equal(await tab.$eval("#hero", (e) => e.dataset.view), "top");
  await tab.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
  assert.equal(await tab.evaluate(() => [...document.querySelectorAll("*")].filter((e) => parseFloat(getComputedStyle(e).transitionDuration) > 0.01 || (getComputedStyle(e).animationName !== "none" && parseFloat(getComputedStyle(e).animationDuration) > 0.01)).length), 0, "no transitions with reduced motion");
  const moved = { "physics-sim": "sim.html#engines", "stage1-teacher": "sim.html#teacher", "stage2-agent": "agent.html#decide", "wrist-orbit": "agent.html#views", "harness": "agent.html#rounds", "defect-detect": "agent.html#detector", "stage3-vla": "policy.html#input", "inference-opt": "inference.html#inf-overview", "timeline": "overview.html#timeline", "architecture": "overview.html#architecture", "conclusion": "overview.html#evaluation", "falsified": "overview.html#falsified" };
  for (const [hash, target] of Object.entries(moved)) {
    await tab.goto("about:blank");
    await tab.goto(`${base}index.html#${hash}`, { waitUntil: "load" });
    await tab.waitForFunction((u) => location.href.startsWith(u), { timeout: 5000 }, base + target);
  }
  console.log("ok: homepage");
} finally {
  await browser.close();
  close();
}

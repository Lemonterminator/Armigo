// Interactive diagrams: a click on a tab brings the figure and its description into view, and the description stays there.
// Usage: node scripts/site/check_diagrams.mjs [--shots DIR]     (from the repository root, after npm ci in scripts/site)
import fs from "node:fs";
import { launch, serve } from "./browser.mjs";

const shots = process.argv[2] === "--shots" ? process.argv[3] : null;
if (shots) fs.mkdirSync(shots, { recursive: true });
const { base, close } = await serve();
const browser = await launch();
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
const CLICKS = [
  ["agent.html", '[data-tab="inner"]', "agent-inner"],
  ["agent.html", '[data-tab="outer"]', "agent-outer"],
  ["agent.html", '[data-tab="omni"]', "mcp-omniscient"],
  ["agent.html", '[data-tab="real"]', "mcp-realistic"],
  ["sim.html", "details:has([data-diagram]) > summary", "teacher-dag"]
];

// Runs in the page. What a fixed bar covers does not count as visible.
function place(id) {
  const host = document.querySelector(`[data-diagram="${id}"]`);
  const box = (s) => host.querySelector(s).getBoundingClientRect();
  const stage = box(".dg-stage, .dg-grid-stage"), text = box(".dg-inspector");
  const tabs = document.querySelector(".tabs").getBoundingClientRect(), rail = document.querySelector(".rail").getBoundingClientRect();
  const bottom = rail.width > rail.height ? rail.top : innerHeight;
  return { top: Math.round(stage.top - tabs.bottom), stage: Math.round(stage.height), textTop: Math.round(text.top), text: Math.round(text.height), under: Math.round(text.bottom - bottom), room: Math.round(bottom - tabs.bottom), y: Math.round(scrollY) };
}

async function size(width, height, theme) {
  const context = await browser.createBrowserContext();
  const bad = [];
  let tab, page;
  for (const [file, button, id] of CLICKS) {
    if (page !== file) {
      page = file;
      tab = await context.newPage();
      tab.on("pageerror", (e) => bad.push(`${file}: ${e.message}`));
      await tab.setViewport({ width, height });
      await tab.goto(base + file, { waitUntil: "load" });
      await tab.evaluate((t) => { document.documentElement.dataset.theme = t; if (location.pathname.endsWith("agent.html")) document.querySelectorAll("details:has([data-diagram])").forEach((d) => { d.open = true; }); }, theme);
      await wait(400);
    }
    await tab.$eval(button, (b) => { b.scrollIntoView({ block: "center", behavior: "instant" }); b.click(); });
    await wait(1300);
    const p = await tab.evaluate(place, id);
    const where = `${width}x${height} ${id} ${JSON.stringify(p)}`;
    if (shots) await tab.screenshot({ path: `${shots}/${id}_${width}x${height}.png` });
    if (p.top < 0) bad.push(`the figure starts under the bar: ${where}`);
    if (p.under > 0 || p.textTop < 0) bad.push(`the description is out of view: ${where}`);
    if (p.stage + p.text < p.room - 40 && p.textTop < p.top) bad.push(`the description covers the figure: ${where}`);
    // The last box of the figure can be read together with the description.
    const last = await tab.evaluate(async (name) => {
      const host = document.querySelector(`[data-diagram="${name}"]`);
      const boxes = host.querySelectorAll("[data-id]"), text = host.querySelector(".dg-inspector");
      const b = boxes[boxes.length - 1];
      scrollBy({ top: Math.max(0, b.getBoundingClientRect().bottom - text.getBoundingClientRect().top + 8), behavior: "instant" });
      b.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      await new Promise((ok) => setTimeout(ok, 100));
      const r = b.getBoundingClientRect(), t = text.getBoundingClientRect();
      b.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      return { gap: Math.round(t.top - r.bottom), end: Math.round(t.bottom - innerHeight), top: Math.round(r.top) };
    }, id);
    if (last.gap < 0 || last.end > 0 || last.top < 0) bad.push(`last box and description not together: ${where} ${JSON.stringify(last)}`);
    console.log(where, JSON.stringify(last));
  }
  return bad;
}

const results = await Promise.all([size(1208, 647, "dark"), size(1440, 900, "light"), size(768, 1024, "dark"), size(390, 780, "dark")]);
await browser.close();
close();
const bad = results.flat();
bad.forEach((b) => console.log("PROBLEM", b));
console.log(bad.length ? `${bad.length} problems` : "ok: diagrams");
process.exit(bad.length ? 1 : 0);

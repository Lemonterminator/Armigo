// Open the pages in Chrome and report layout problems.
// Usage: node scripts/site/check.mjs [--shots DIR] [page ...]     (from the repository root, after npm ci in scripts/site)
// Exit code 1 when something is wrong.
import fs from "node:fs";
import path from "node:path";
import { launch, serve } from "./browser.mjs";

const args = process.argv.slice(2);
const at = args.indexOf("--shots");
const shots = at >= 0 ? args.splice(at, 2)[1] : null;
const pages = args.length ? args : ["index", "overview", "sim", "agent", "policy", "inference", "learn"];
const WIDTHS = [375, 600, 840, 1200, 1440];
const { base, close } = await serve();
const browser = await launch();
if (shots) fs.mkdirSync(shots, { recursive: true });

// Runs in the page: sideways scrolling, text outside its box, low contrast, leftover Chinese.
function inspect(lang) {
  const out = [];
  const doc = document.documentElement;
  if (doc.scrollWidth > doc.clientWidth) {
    const wide = [...document.querySelectorAll("main *")].find((e) => {
      if (e.getBoundingClientRect().right <= doc.clientWidth + 1) return false;
      for (let p = e.parentElement; p && p !== document.body; p = p.parentElement) if (/auto|scroll|hidden|clip/.test(getComputedStyle(p).overflowX)) return false;
      return true;
    });
    out.push(`scrolls sideways by ${doc.scrollWidth - doc.clientWidth} px, first: ${wide ? wide.tagName + "." + wide.getAttribute("class") : "?"}`);
  }
  for (const e of document.querySelectorAll("main *, .rail *")) {
    const s = getComputedStyle(e);
    if (e.closest("svg, .scene") || s.display === "inline" || !/visible|hidden|clip/.test(s.overflowX) || s.textOverflow === "ellipsis" || e.scrollWidth <= e.clientWidth + 2 || e.clientWidth < 2 || !e.checkVisibility()) continue;
    if ([...e.childNodes].some((n) => n.nodeType === 3 && n.nodeValue.trim())) out.push(`text wider than its box: ${e.tagName}.${e.getAttribute("class")} in .${e.parentElement.getAttribute("class")}`);
  }
  const cv = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const rgba = (c) => { cv.clearRect(0, 0, 1, 1); cv.fillStyle = c; cv.fillRect(0, 0, 1, 1); return [...cv.getImageData(0, 0, 1, 1).data]; };
  const lum = (c) => { const [r, g, b] = c.map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const seen = new Set();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const text = walker.currentNode.nodeValue.trim();
    const el = walker.currentNode.parentElement;
    if (!text || el.closest("script, style, svg, video, noscript, [lang='zh-CN']:not(html)") || !el.checkVisibility({ visibilityProperty: true, opacityProperty: true })) continue;
    if (lang === "en" && /[\u4e00-\u9fff]/.test(text)) out.push(`Chinese left: ${text.slice(0, 40)}`);
    const style = getComputedStyle(el);
    let back = null;
    for (let p = el; p; p = p.parentElement) {
      const s = getComputedStyle(p);
      if (s.backgroundImage !== "none" || (s.position === "absolute" && p.closest("figure, .stage, .dt-wipe-stage"))) { back = null; break; }
      const c = rgba(s.backgroundColor);
      if (c[3] === 255) { back = c.slice(0, 3); break; }
      if (c[3] > 0) { back = null; break; }
    }
    if (!back) continue;
    const [hi, lo] = [lum(rgba(style.color).slice(0, 3)), lum(back)].sort((a, b) => b - a);
    const size = parseFloat(style.fontSize);
    const need = size >= 24 || (size >= 18.66 && style.fontWeight >= 700) ? 3 : 4.5;
    const ratio = (hi + 0.05) / (lo + 0.05);
    const key = style.color + back;
    if (ratio < need && !seen.has(key)) { seen.add(key); out.push(`contrast ${ratio.toFixed(1)} < ${need}: ${el.tagName}.${el.getAttribute("class")} "${text.slice(0, 30)}"`); }
  }
  return out;
}

const problems = new Map();
const note = (page, what, where) => { const k = `${page}: ${what}`; problems.set(k, [...(problems.get(k) || []), where]); };
await Promise.all(pages.map(async (page) => {
  const context = await browser.createBrowserContext();
  const tab = await context.newPage();
  let where = "";
  tab.on("pageerror", (e) => note(page, `script error: ${e.message}`, where));
  tab.on("console", (m) => { if ((m.type() === "error" && !m.text().startsWith("Failed to load resource")) || /untranslated/.test(m.text())) m.args().length > 1 ? m.args()[1].jsonValue().then((v) => note(page, `console: ${m.text().slice(0, 40)} ${JSON.stringify(v).slice(0, 200)}`, where)).catch(() => {}) : note(page, `console: ${m.text().slice(0, 160)}`, where); });
  tab.on("response", (r) => { if (r.status() >= 400 && !r.url().endsWith("favicon.ico")) note(page, `missing file: ${r.url().replace(base, "")}`, where); });
  for (const lang of ["en", "zh"]) for (const theme of ["dark", "light"]) for (const width of WIDTHS) {
    where = `${width} ${lang} ${theme}`;
    await tab.setViewport({ width, height: 900 });
    await tab.goto(`${base}${page}.html`, { waitUntil: "domcontentloaded" });
    await tab.evaluate((l, t) => { localStorage.setItem("armigo.lang", l); localStorage.setItem("armigo.theme", t); }, lang, theme);
    await tab.goto(`${base}${page}.html`, { waitUntil: "load" });
    await tab.evaluate(() => new Promise((ok) => setTimeout(ok, 150)));
    for (const p of await tab.evaluate(inspect, lang)) note(page, p, where);
    if (shots && [375, 1440].includes(width)) {
      await tab.evaluate(() => Promise.all([...document.images].map((i) => { i.loading = "eager"; return i.decode().catch(() => {}); })));
      await tab.screenshot({ path: path.join(shots, `${page}-${width}-${lang}-${theme}.jpg`), type: "jpeg", quality: 70, fullPage: true });
    }
  }
  await context.close();
}));
// The topic count is written by hand on two pages: it must match the topics on the Learn page.
const topics = fs.readFileSync("learn.html", "utf8").match(/class="learn-topic" id=/g).length;
for (const f of ["index.html", "learn.html", "showcase/en-home.js", "showcase/en-learn.js"]) for (const m of fs.readFileSync(f, "utf8").matchAll(/(\d+) (?:个词条|topics\b)/g)) if (+m[1] !== topics) note(f, `says "${m[0]}", the Learn page has ${topics}`, "text");
await browser.close();
close();
for (const [k, w] of problems) console.log(`${k}   [${w.length > 4 ? w.slice(0, 3).join(", ") + `, +${w.length - 3}` : w.join(", ")}]`);
console.log(problems.size ? `${problems.size} problems` : `ok: ${pages.join(", ")}`);
process.exit(problems.size ? 1 : 0);

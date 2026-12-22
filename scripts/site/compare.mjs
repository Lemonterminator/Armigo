// List what a page lost or gained inside <main> since a commit: ids, pictures, videos, links, text.
// Usage: node scripts/site/compare.mjs BASE_COMMIT [page ...]     (from the repository root)
// Exit code 1 when something was lost.
import { execFileSync } from "node:child_process";
import fs from "node:fs";

const [base, ...wanted] = process.argv.slice(2);
const pages = wanted.length ? wanted : ["index", "overview", "sim", "agent", "policy", "inference", "learn"];

function items(html) {
  const main = html.slice(html.indexOf("<main"), html.indexOf("</main>")).replace(/<nav class="tabs"[^]*?<\/nav>/, "");
  const list = [];
  for (const m of main.matchAll(/\s(id|src|href|poster|data-zoom)="([^"]+)"/g)) list.push(`${m[1]}=${m[2].replace(/\?v=[^#]*/, "")}`);
  for (const tag of ["video", "table", "details", "svg", "img", "input", "button"]) for (const _ of main.matchAll(new RegExp(`<${tag}[\\s>]`, "g"))) list.push(`<${tag}>`);
  for (const text of main.replace(/<(script|style)[^]*?<\/\1>/g, "").split(/<[^>]+>/)) {
    const t = text.replace(/\s+/g, " ").trim();
    if (t) list.push(`text: ${t}`);
  }
  const count = new Map();
  for (const i of list) count.set(i, (count.get(i) || 0) + 1);
  return count;
}

let lost = 0;
for (const page of pages) {
  const before = items(execFileSync("git", ["show", `${base}:${page}.html`], { encoding: "utf8", maxBuffer: 1 << 26 }));
  const after = items(fs.readFileSync(`${page}.html`, "utf8"));
  for (const [what, a, b] of [["lost", before, after], ["new", after, before]]) for (const [k, n] of a) {
    const d = n - (b.get(k) || 0);
    if (d > 0) { console.log(`${page} ${what}${d > 1 ? ` x${d}` : ""}: ${k.slice(0, 160)}`); if (what === "lost") lost += d; }
  }
}
console.log(lost ? `${lost} items lost` : "nothing lost");
process.exit(lost ? 1 : 0);

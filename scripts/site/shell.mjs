// Write the shared navigation, the page tabs and the footer into the seven pages.
// The pages stay plain HTML files that are edited by hand; this only keeps the shared parts identical.
// Usage: node scripts/site/shell.mjs [page ...]      (from the repository root)
import fs from "node:fs";

const PAGES = [
  ["index", "首页", "", '<path d="M4 11l8-7 8 7v9h-5v-6H9v6H4z"/>'],
  ["overview", "总览", "工程总览", '<rect x="4" y="4" width="7" height="7" rx="1.5"/><rect x="13" y="4" width="7" height="7" rx="1.5"/><rect x="4" y="13" width="7" height="7" rx="1.5"/><rect x="13" y="13" width="7" height="7" rx="1.5"/>'],
  ["sim", "仿真", "仿真与教师", '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9"/>'],
  ["agent", "感知", "感知与智能体", '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="3"/>'],
  ["policy", "策略", "策略学习", '<circle cx="6" cy="18" r="2.5"/><circle cx="8" cy="7" r="2.5"/><path d="M6.5 15.5l1-6M10.5 7.5L17 10M17 10l3-2M17 10l1 4"/>'],
  ["inference", "推理", "推理优化", '<path d="M4 17a8.5 8.5 0 1 1 16 0M12 15l4-5"/>'],
  ["learn", "入门", "技术入门", '<path d="M12 6.5C10 5 7 4.5 3.5 5v13c3.5-.5 6.5 0 8.5 1.5 2-1.5 5-2 8.5-1.5V5C17 4.5 14 5 12 6.5zM12 6.5V19"/>'],
];
const GLOBE = '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.6 2.6 3.9 5.6 3.9 9s-1.3 6.4-3.9 9c-2.6-2.6-3.9-5.6-3.9-9S9.4 5.6 12 3z"/>';
const HALF = '<path class="fill" d="M11.2 7.2a4.8 4.8 0 0 0 0 9.6zM13.2 4a8 8 0 0 1 0 16c2.3-2.1 3.5-4.9 3.5-8s-1.2-5.9-3.5-8z"/><path d="M10.3 2.9v1.5M10.3 19.6v1.5M1.9 12h1.7M4.2 5.7l1.2 1.2M4.2 18.3l1.2-1.2"/>';
const TICK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';
const svg = (d, cls = "") => `<svg${cls && ` class="${cls}"`} viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`;

function shell(page) {
  const here = (name) => (name === page ? ' aria-current="page"' : "");
  const inDetails = !["index", "learn"].includes(page);
  const links = PAGES.map(([name, label, , icon]) => {
    const wide = ["index", "learn"].includes(name) ? "" : " wide";
    const link = `    <a class="dest${wide}" href="${name}.html"${here(name)}><i>${svg(icon)}</i>${label}</a>`;
    if (name !== "index") return link;
    return `${link}\n    <button type="button" class="dest narrow" popovertarget="detail-menu"${inDetails ? ' aria-current="true"' : ""}><i>${svg(PAGES[1][3])}</i>工程</button>`;
  }).join("\n");
  const sheet = PAGES.slice(1, 6).map(([name, , full]) => `    <a href="${name}.html"${here(name)}>${full}</a>`).join("\n");
  return `<!-- shell: written by scripts/site/shell.mjs -->
  <nav class="rail" aria-label="主导航">
    <a class="brand" href="index.html">ARMIGO</a>
${links}
    <div class="rail-end">
      <button type="button" class="round" popovertarget="lang-menu" aria-label="语言">${svg(GLOBE)}</button>
      <button type="button" class="round" data-theme-toggle aria-label="切换深色或浅色">${svg(HALF, "half")}</button>
    </div>
  </nav>
  <div class="menu" id="lang-menu" popover aria-label="语言" role="group" data-control="lang">
    <button type="button" data-lang="en" lang="en" aria-pressed="true">${TICK}<span>EN</span></button>
    <button type="button" data-lang="zh" lang="zh-CN" aria-pressed="false">${TICK}<span>中文</span></button>
  </div>
  <nav class="menu sheet" id="detail-menu" popover aria-label="工程详情页面">
${sheet}
  </nav>
  <!-- /shell -->`;
}

const FOOTER = `<footer class="site-footer">
    <p><strong>ARMIGO</strong> · <span>开源 SO-101 数字孪生分拣工位</span></p>
    <nav aria-label="完整技术详情入口">
${PAGES.map(([name, label, full]) => `      <a href="${name}.html">${full || label}</a>`).join("\n")}
      <a href="#main-content">返回顶部 ↑</a>
    </nav>
  </footer>`;

function once(html, pattern, text, what, page) {
  const hits = html.match(new RegExp(pattern.source, pattern.flags + "g")) || [];
  if (hits.length !== 1) throw new Error(`${page}.html: expected one ${what}, found ${hits.length}`);
  return html.replace(pattern, () => text);
}

const wanted = process.argv.slice(2);
for (const page of wanted.length ? wanted : PAGES.map((p) => p[0])) {
  const file = `${page}.html`;
  let html = fs.readFileSync(file, "utf8");
  // First run on an old page: its section links become the page tabs.
  const old = html.match(/<nav class="home-nav"[^]*?<\/nav>/);
  const tabs = old && ["overview", "sim", "agent", "policy", "inference"].includes(page)
    ? `\n    <nav class="tabs" aria-label="本页章节">\n${[...old[0].matchAll(/href="(#[^"]+)"[^>]*>([^<]+)</g)].map((m) => `      <a href="${m[1]}">${m[2]}</a>`).join("\n")}\n    </nav>`
    : "";
  html = once(html, /<header class="bar"[^]*?<\/header>|<!-- shell: [^]*?<!-- \/shell -->/, shell(page), "header or shell", page);
  if (tabs) html = html.replace(/(<main id="main-content">[^]*?<\/section>)/, (m) => m + tabs);
  if (/<footer/.test(html)) html = once(html, /<footer[^]*?<\/footer>/, FOOTER, "footer", page);
  else html = html.replace("</main>", `</main>\n\n  ${FOOTER}`);
  fs.writeFileSync(file, html);
  console.log(file);
}

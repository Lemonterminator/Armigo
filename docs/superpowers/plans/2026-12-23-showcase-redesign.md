# 展示站改版 Implementation Plan

> **Status 2026-12-23:** all nine tasks are done on branch `showcase-redesign`; not pushed or merged. The homepage differs from Task 3 here: the first screen is a full-page 3D opening and the second screen has no 3D. The spec describes the final design.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 换掉展示站 7 个页面的骨架和视觉，加入新的首屏视频和可拖动的 3D 场景，正文内容一项不丢。

**Architecture:** 正文 HTML 不动，只换外壳（侧栏、本页标签、页脚）和样式表。旧变量名在 `site.css` 里指向新颜色，所以图表、时间线和交互演示的脚本继续可用。公共部分先定稿并冻结，再由 5 个子代理并行收尾各自的页面，最后统一检查、一次合并。

**Tech Stack:** 静态 HTML、CSS、JavaScript，无前端框架；three.js 0.188.0（WebGPU，备用 WebGL2）；检查脚本用 Node 24、puppeteer-core 26.3.0 和本机 Chrome；测试用 pytest。

**Spec:** [2026-12-23-showcase-redesign-design.md](../specs/2026-12-23-showcase-redesign-design.md)

## 试做结果

写计划前已在临时副本里把 7 页全部切换到新外壳并跑过检查。试过的文件在本地 `.superpowers/redesign/`（不入库，约 13 MB，目录结构与仓库一致），下文称**试做文件**。任务里写"复制试做文件"时，指从那里原样复制，不要重写。

| 检查 | 结果 |
|---|---|
| 内容比对（5 个详情页和入门页，对照 `0e48e36`） | 一项不丢 |
| 首页行为：播放、拖进度、3D 两种后端、滚轮、键盘、12 个旧锚点 | 通过 |
| 站点测试 27 项 | 26 项通过；1 项失败，是线上感知页原有的一处漏翻 |
| 布局检查：7 页 × 5 种宽度 × 中英 × 深浅 | 剩 7 条，全在感知页和仿真页，已写入任务 5 和 7 |

脚本查不出好不好看。总览页、感知页内层图表和入门页的细节还没调，这是并行阶段的主要工作。

## Global Constraints

- 不改实验数据和结论。首页文案按样稿精简，其余页面的正文文字、视频、图片、表格、折叠内容、交互演示不得减少。
- 不引入前端框架，不增加网站的构建步骤，不使用外部字体或 CDN。
- 页面直接手改，**不运行仓库外的旧生成器**，它会丢掉 12 月下旬的更正。
- 主色 `#FFDC1D` 只用于当前位置、主按钮、关键数字和"我们的方法"。
- 首次打开为英文、深色。每段中文必须有英文。
- 旧地址全部有效，包括页内锚点和 5 个跳转页。不改 `id`。
- 导航在宽度 600 px 及以上是左侧竖栏，更窄时是底栏。
- 视频画面贴齐容器顶部，不露黑边，不裁掉主体。
- 不删除旧媒体文件。仓库里不写本机路径，文档里不写邮箱地址。
- 新代码注释用简短英文；Python 用 tab 缩进，HTML、CSS、JS 用两个空格。
- 在分支 `showcase-redesign` 上做。只暂存任务列出的文件，不用 `git add -A`：工作区里有用户自己的未跟踪文件（`docs/superpowers/plans/2026-12-09-layout-restructure.md`、`results/isaac-bridge/`、`results/linkedin/`、`results/media_isaac_localise/`）。
- 不推送、不合并到 `main`，除非用户明确要求。
- 互不依赖的检查同时跑，不要排队等。
- 提交信息末尾加一行 `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`。

## 文件分工

| 文件 | 作用 | 谁能改 |
|---|---|---|
| `showcase/site.css`、`shell.js`、`en-shell.js` | 颜色、字号、导航、页脚、按钮；菜单、主题、标签；公共英文 | 任务 1、3，之后冻结 |
| `showcase/detail.css`，`learn.css` 里的 `.mid-*`、`.learn-mid`、`.learn-svg` | 详情页组件和"深度探究"，多页共用 | 任务 3，之后冻结 |
| `scripts/site/shell.mjs` | 把同一份导航和页脚写进 7 页 | 任务 1、9 |
| `scripts/site/check.mjs`、`check_home.mjs`、`compare.mjs`、`browser.mjs` | 布局检查、首页行为检查、内容比对、共用的浏览器启动 | 任务 1 |
| `tests/repo/test_showcase.py` | 导航一致、链接、锚点、翻译，CI 会跑 | 任务 1 |
| `index.html`、`front.css`、`front.js`、`hero.js`、`hero3d/`、`en-home.js` | 首页 | 任务 2 |
| `scripts/media/hero3d/` | 3D 源码、构建脚本、锁定的依赖 | 任务 2 |
| `policy.html`、`en-policy.js` | 样板详情页 | 任务 3 |
| 各页的 `.html`、`en-*.js` 和专用样式、脚本 | 见任务 4 至 8 | 只有该页的子代理 |

`site.js` 这个名字已被感知页占用，不能用于公共脚本。

## 执行顺序

```
任务 1 公共部分 → 任务 2 首页 → 任务 3 策略页 → 【请用户看】
    → 任务 4 总览 ┐
      任务 5 仿真 │
      任务 6 推理 ├ 5 个 Sonnet 5.6 子代理并行 → 任务 9 收尾 → 【请用户看，决定是否合并】
      任务 7 感知 │
      任务 8 入门 ┘
```

任务 1 至 3 和 9 由主会话做：它们改的是公共文件，拆开会互相覆盖。

---

### Task 1: 公共部分和检查工具

**Files:**
- Create: `showcase/site.css`、`showcase/shell.js`、`showcase/en-shell.js`、`showcase/agent.css`、`showcase/ik-lab.css`、`showcase/overview-base.css`
- Create: `scripts/site/shell.mjs`、`check.mjs`、`check_home.mjs`、`compare.mjs`、`browser.mjs`、`package.json`、`package-lock.json`
- Create: `tests/repo/test_showcase.py`
- Modify: `overview.html`、`sim.html`、`agent.html`、`policy.html`、`inference.html`、`learn.html`、`showcase/detail.css`、`showcase/learn.css`、`showcase/learn.js`、`showcase/en-learn.js`、`showcase/overview.js`、`.gitignore`

**Interfaces:**
- Produces: `node scripts/site/check.mjs [--shots DIR] [page ...]`，有问题时退出码为 1。
- Produces: `node scripts/site/compare.mjs BASE_COMMIT [page ...]`，内容有丢失时退出码为 1。
- Produces: 颜色变量 `--bg --s1 --s2 --s3 --ink --grey --line --arm --on-arm --tone --on-tone --key --mute`；间距和圆角 `--gap --pad --r-l --r-m`；字号 `--headline --title --lead --body --label --small`。
- Produces: `.tabs` 是每个详情页的本页标签，由 `shell.js` 高亮当前节。

- [ ] **Step 1: 建分支，确认基线没变**

```bash
git switch -c showcase-redesign
git diff --stat 0e48e36 -- '*.html' showcase
```

Expected: 第二条没有输出。如有输出，说明正式页在试做之后改过，先把差异并进试做文件再继续。

- [ ] **Step 2: 先放测试，看它失败**

```bash
P=.superpowers/redesign
cp $P/tests/repo/test_showcase.py tests/repo/
.venv/Scripts/python.exe -m pytest tests/repo/test_showcase.py -q
```

Expected: 2 项失败，`test_navigation_is_the_same_on_every_page`（还没有新导航）和 `test_every_chinese_string_has_english[agent]`（漏翻"。种子和重跑方法见"）。

- [ ] **Step 3: 复制试做文件**

```bash
P=.superpowers/redesign
mkdir -p scripts/site
cp $P/scripts/site/* scripts/site/
cp $P/{overview,sim,agent,policy,inference,learn}.html .
for f in site.css shell.js en-shell.js agent.css ik-lab.css overview-base.css detail.css learn.css learn.js en-learn.js overview.js; do cp $P/showcase/$f showcase/; done
printf '\n# Site checks and the 3D build\nnode_modules/\n' >> .gitignore
(cd scripts/site && npm install)
```

`npm install` 生成 `package-lock.json`。puppeteer-core 不下载浏览器，用本机 Chrome；没有 Chrome 时设 `CHROME_PATH`。

- [ ] **Step 4: 补上漏翻**

在 `showcase/en-agent.js` 的字典末尾加一条，先用 `grep -n '种子和重跑方法见' agent.html` 确认前后文，译文要能接上前一句的句号和后面的链接：

```js
  "。种子和重跑方法见": ". Seeds and rerun steps are in"
```

- [ ] **Step 5: 检查**

```bash
node scripts/site/compare.mjs 0e48e36 overview sim agent policy inference learn
node scripts/site/check.mjs overview sim agent policy inference learn
.venv/Scripts/python.exe -m pytest tests/repo -q
```

Expected: 第一条输出 `nothing lost`。第二条只剩任务 5 和 7 列出的问题。第三条只剩导航测试失败，因为首页还没换。

- [ ] **Step 6: 提交**

```bash
git add .gitignore scripts/site tests/repo/test_showcase.py overview.html sim.html agent.html policy.html inference.html learn.html showcase/{site.css,shell.js,en-shell.js,agent.css,ik-lab.css,overview-base.css,detail.css,learn.css,learn.js,en-learn.js,overview.js,en-agent.js}
git commit -m "Website: shared navigation and styles for the redesign, with layout and content checks"
```

---

### Task 2: 首页、新视频和 3D 场景

**Files:**
- Modify: `index.html`、`showcase/en-home.js`、`NOTICE`、`showcase/media/ASSET_GENERATION_NOTES.md`
- Create: `showcase/front.css`、`showcase/front.js`、`showcase/hero.js`、`showcase/hero3d/hero3d.js`、`showcase/hero3d/hero3d.bin`
- Create: `showcase/media/hero_isaac.mp4`、`hero_isaac_small.mp4`、`hero_isaac.jpg`
- Create: `scripts/media/hero3d/viewer.js`、`build.mjs`、`package.json`、`package-lock.json`
- Commit as is: `scripts/isaac/bridge_server.py`、`scripts/media/render_isaac_hero.py`、`scripts/media/export_hero_3d.py`

**Interfaces:**
- Consumes: 任务 1 的 `site.css`、`shell.js`、`en-shell.js` 和检查脚本。
- Produces: `hero3d.js` 导出 `mount(host, { data, view, forceWebGL })`，返回 `{ backend, canvas, follow(fn), setView(name), active(on), dispose() }`。`index.html?webgl` 强制使用 WebGL2，供检查用。

- [ ] **Step 1: 复制试做文件**

```bash
P=.superpowers/redesign
mkdir -p showcase/hero3d scripts/media/hero3d
cp $P/index.html .
for f in front.css front.js hero.js en-home.js; do cp $P/showcase/$f showcase/; done
cp $P/showcase/hero3d/* showcase/hero3d/
cp $P/showcase/media/hero_isaac* showcase/media/
cp $P/scripts/media/hero3d/* scripts/media/hero3d/
(cd scripts/media/hero3d && npm install)
```

- [ ] **Step 2: 确认 3D 能从入库的源码重建**

`build.mjs` 接收网格目录和输出目录。网格约 7 MB，由 `export_hero_3d.py` 导出，不入库。`RAW_DIR` 填导出目录，`TMP_OUT` 填一个临时文件夹：

```bash
(cd scripts/media/hero3d && node build.mjs "$RAW_DIR" "$TMP_OUT")
cmp "$TMP_OUT/hero3d.bin" showcase/hero3d/hero3d.bin && cmp "$TMP_OUT/hero3d.js" showcase/hero3d/hero3d.js
```

Expected: 两个 `cmp` 都没有输出（试做时已逐字节相同）。

- [ ] **Step 3: 检查**

```bash
node scripts/site/check_home.mjs
node scripts/site/check.mjs index
node scripts/site/compare.mjs 0e48e36 index
.venv/Scripts/python.exe -m pytest tests/repo -q
```

Expected: 前两条输出 `ok`，测试全部通过。`compare` 会列出首页改掉的文字，逐条核对：只允许介绍、小标题、按钮文字、编号标签的精简，以及 `hero_4view_clean` 换成 `hero_isaac`。

- [ ] **Step 4: 在内置浏览器里看一遍**

打开预览服务 `armigo-showcase` 的首页，确认：视频顶部贴齐、无黑边；3D 标签默认为 WebGPU，进度条能带动 3D；切到 3D 后滚出屏幕，`renderer` 停止绘制；中文和浅色正常。

- [ ] **Step 5: 补来源说明**

`NOTICE` 末尾加：

```
The 3D scene on the website (showcase/hero3d) contains three.js (https://threejs.org, MIT) and geometry of the robot
description above, simplified with meshoptimizer (https://github.com/zeux/meshoptimizer, MIT).
```

`ASSET_GENERATION_NOTES.md` 的首屏表格加两行：`hero_isaac*` 由 `scripts/media/render_isaac_hero.py` 用 Isaac RTX 渲染，动作由脚本控制，2 倍速；`hero3d.bin` 由 `export_hero_3d.py` 和 `scripts/media/hero3d/build.mjs` 从同一次运行生成。注明 `hero_4view*` 仍用于仿真页和入门页。

- [ ] **Step 6: 提交**

```bash
git add index.html NOTICE showcase/{front.css,front.js,hero.js,en-home.js,hero3d} showcase/media/{hero_isaac.mp4,hero_isaac_small.mp4,hero_isaac.jpg,ASSET_GENERATION_NOTES.md} scripts/media/hero3d scripts/media/render_isaac_hero.py scripts/media/export_hero_3d.py scripts/isaac/bridge_server.py
git status --short
git commit -m "Website: new homepage with an Isaac RTX clip and a 3D scene you can turn"
```

提交前看 `git status`，确认没有 `node_modules`、`raw` 或用户的文件。

---

### Task 3: 策略页定稿，冻结公共样式

**Files:**
- Modify: `policy.html`、`showcase/detail.css`、`showcase/learn.css`（只改 `.mid-*`、`.learn-mid`、`.learn-svg`）、`showcase/site.css`

**Interfaces:**
- Produces: 冻结的 `site.css`、`shell.js`、`en-shell.js`、`detail.css` 和 `.mid-*` 规则。任务 4 至 8 只读。

- [ ] **Step 1: 存一组参照截图**

```bash
node scripts/site/check.mjs --shots .superpowers/shots/before policy sim agent inference
```

- [ ] **Step 2: 把 `detail.css` 末尾的覆盖规则并回原规则**

手机上宽表格的右侧渐隐（`@property --edge`）已经做好，保持原样。试做时新样式写在 `/* OVERRIDE PROTOTYPE */` 之后，同一个选择器出现两次。逐条并回第一次出现的位置，删掉被盖住的旧声明和这行注释。`.conclusion-*` 三组规则保留。改完重新截图到 `.superpowers/shots/after`，两组图应当相同：

```bash
node scripts/site/check.mjs --shots .superpowers/shots/after policy sim agent inference
for f in .superpowers/shots/before/*.jpg; do cmp -s "$f" ".superpowers/shots/after/$(basename "$f")" || echo "differs: $(basename "$f")"; done
```

Expected: 没有 `differs`。视频首帧加载时机可能让个别图不同，打开对比确认。

- [ ] **Step 3: 按样稿收细节**

对照 `.superpowers/mockups/m3/policy.html` 检查并在公共样式里修正：

- 末尾的"三渲染器逐项数据""抽样偏差""数据出处"三个折叠块，用与"深度探究"相同的 `--s2` 圆角底，间距 `--gap`。
- `.dt-head` 与下一块的间距统一为 32 px；同一节里相邻面板的间距统一为 `--gap`。
- 焦点框在黄色底上也看得清：`:is(.btn.main, .play, .num.star):focus-visible { outline-color: var(--ink); }`，写进 `site.css`。

- [ ] **Step 4: 检查并提交**

```bash
node scripts/site/check.mjs policy
node scripts/site/compare.mjs 0e48e36 policy
git add policy.html showcase/detail.css showcase/learn.css showcase/site.css
git commit -m "Website: policy page in the new layout; shared detail styles settled"
```

Expected: `ok: policy`、`nothing lost`。

- [ ] **Step 5: 请用户看首页和策略页**

给出预览链接。用户的意见先改公共样式，再开始任务 4 至 8。**没有得到用户同意，不启动子代理。**

---

## 并行阶段：任务 4 至 8

用一次工具调用启动 5 个 Agent，`subagent_type: "general-purpose"`、`model: "sonnet"`。每个子代理的提示由三部分组成：本计划的 Global Constraints、下面的共同规则、该页的任务全文。

**共同规则（原样放进每个提示）：**

> 你负责一个页面。主会话和另外 4 个子代理正在同一个文件夹里工作。
>
> 1. 只改任务 Files 里列出的文件。`site.css`、`shell.js`、`en-shell.js`、`detail.css`，以及 `learn.css` 里的 `.mid-*`、`.learn-mid`、`.learn-svg` 是只读的。公共样式有问题时不要绕开，在报告里写明选择器、现象和建议。
> 2. 不运行 `git add`、`git commit`、`git stash`、`git checkout`、`git switch`，也不运行 `scripts/site/shell.mjs`。提交由主会话做。
> 3. 不改正文文字、数字、`id`、媒体文件。需要新的界面文字时，中文写进 HTML，英文写进本页的 `en-*.js`。
> 4. 不用内置浏览器，它的语言和主题设置是共用的。用 `node scripts/site/check.mjs --shots .superpowers/shots/<page> <page>` 检查和截图，并用 Read 打开截图亲自看。脚本通过不等于好看。
> 5. 颜色只用 `site.css` 里的变量。一节是一个 `--s1` 圆角面板，里面的卡片用 `--s2`，不加边框。删掉不再使用的规则。
> 6. 完成的标准：`check.mjs <page>` 输出 `ok`；`compare.mjs 0e48e36 <page>` 输出 `nothing lost`；1440 px 和 375 px、深色和浅色的截图你都看过；页面自己的交互逐个试过，写一个一次性的 puppeteer 脚本放在 `.superpowers/tmp/<page>/`。
> 7. 报告：改了什么、三条检查命令的原始输出、交互逐项结果、对公共样式的建议、没有做到的事。

### Task 4: 总览页

**Files:**
- Modify: `overview.html`、`showcase/en-overview.js`、`showcase/overview.css`、`showcase/overview.js`、`showcase/home-timeline.css`、`showcase/home-timeline.js`
- Merge: `showcase/overview-base.css` 并入 `overview.css` 后删除

**Interfaces:**
- Consumes: `.tabs`（吸顶，高度由 `overview.js` 的 `measure()` 写入 `--bar-height`，已含 12 px 顶部间距）。
- 保留 `overview.js` 里 961 px 和 570 px 两个断点及六步的吸附逻辑。

- [ ] **Step 1: 确认起点**

```bash
node scripts/site/check.mjs --shots .superpowers/shots/overview overview
node scripts/site/compare.mjs 0e48e36 overview
```

- [ ] **Step 2: 合并 `overview-base.css`**

把规则移到 `overview.css` 开头，去掉与 `site.css` 重复的部分，从 `overview.html` 删掉它的 `<link>`，再删文件。

- [ ] **Step 3: 统一成面板**

目前页首、六步、时间线和测试几节直接落在背景上，分隔用细线。改为每节一个 `--s1` 圆角面板，细线去掉。六步的左侧文字和右侧吸顶画面放在同一个面板里；右侧画面的流程图（输入、决策、动作）用 `--s2` 卡片。大数字用正文字体，不用等宽体。

- [ ] **Step 4: 检查吸顶**

宽 1440、高 900 时：`.tabs` 贴在顶部 12 px 处，`.step-index` 紧接其下，两者不重叠，也不盖住标题。点六步索引和 `overview.html#step-3`，标题要停在两条吸顶栏下方。宽 840 和高 540 时改为普通排列。

- [ ] **Step 5: 检查交互**

六步滚动时右侧画面跟着换；每步的"回放"按钮；下载链接；时间线展开和切换；`#architecture`、`#timeline`、`#evaluation`、`#falsified` 直达；切换中英文后时间线文字也换。

- [ ] **Step 6: 满足共同规则第 6 条，写报告**

### Task 5: 仿真页

**Files:**
- Modify: `sim.html`、`showcase/en-sim.js`
- Create if needed: `showcase/sim.css`（页面专用样式，加在 `detail.css` 之后）

`diagram.css` 与感知页共用，本任务只读；要改的写进报告。

- [ ] **Step 1: 确认起点**

```bash
node scripts/site/check.mjs --shots .superpowers/shots/sim sim
```

Expected: 一条问题，宽 600 px 时 `text wider than its box: DD`。

- [ ] **Step 2: 修数字卡片溢出**

找出宽 600 px 时超出卡片的数字。优先在 `sim.css` 里只对这一处允许在"→"或"/"处换行。不缩小到 20 px 以下，不改数字。

- [ ] **Step 3: 逐节看截图**

重点看双引擎对比、夹爪卡滞流程图和压力测试表。流程图里原有的蓝色只在与黄色表示不同含义时保留。

- [ ] **Step 4: 检查交互**

流程图的节点点击和键盘操作；视频切换；对比拖条；图片放大和关闭；"深度探究"展开；`sim.html#engines`、`#teacher`、`#gripper`、`#stress` 直达。

- [ ] **Step 5: 满足共同规则第 6 条，写报告**

### Task 6: 推理页

**Files:**
- Modify: `inference.html`、`showcase/en-inference.js`
- Create if needed: `showcase/inference.css`

- [ ] **Step 1: 确认起点**

```bash
node scripts/site/check.mjs --shots .superpowers/shots/inference inference
```

Expected: `ok: inference`。

- [ ] **Step 2: 逐节看截图**

这页有 10 张表、没有视频，容易显得单调。每节最重要的一张图表放主区；表里"我们采用的配置"一行用 `is-ours` 样式；宽 1200 px 及以上时，短表与说明并排。不新增数字或结论。

- [ ] **Step 3: 检查交互**

表格在 375 px 下能横向滚动；"深度探究"展开；`#inf-overview`、`#inf-cuda-graph`、`#inf-transport`、`#inf-fusion`、`#inf-quant` 直达。

- [ ] **Step 4: 满足共同规则第 6 条，写报告**

### Task 7: 感知页

**Files:**
- Modify: `agent.html`、`showcase/en-agent.js`、`showcase/agent.css`、`showcase/site.js`、`showcase/detector.js`、`showcase/diagram.css`

`diagram.css` 与仿真页共用，本任务可改，但只改颜色和间距，不改类名。

- [ ] **Step 1: 确认起点**

```bash
node scripts/site/check.mjs --shots .superpowers/shots/agent agent
```

Expected: 4 条问题。浅色主题 `.branch-step.is-choice-qwen` 对比度 4.3（中英文各一条）；375 px 英文 `.is-bad`、`.is-ok` 里的 `B` 超出边框。

- [ ] **Step 2: 修这 4 条**

对比度：文字改用 `var(--on-tone)`，底色用 `var(--tone)`。溢出：允许换行，或在 599.98 px 以下改为上下排列。

- [ ] **Step 3: 内层图表统一**

`agent.css` 是从旧样式抽取的 204 个类，里面还有旧的边框、等宽字和青色、橙色。改为 `--s2`、`--s3` 底和正文字体。图中表示相机、夹爪、积木的三种颜色要保留区别，并与图例一致。

- [ ] **Step 4: 删掉没用的规则**

逐个确认 `agent.css` 里的类在 `agent.html`、`site.js`、`detector.js`、`inventory-data.js` 或 `diagrams/` 中出现，没出现的删掉。

- [ ] **Step 5: 检查交互**

绕行演示的 2×2 与 2×4 切换、角度滑块、播放；检测器的分数图和阈值；决策分支图；三轮迭代的失败清单筛选；流程图；`agent.html#decide`、`#views`、`#rounds`、`#detector`、`#defect-detect` 直达。

- [ ] **Step 6: 满足共同规则第 6 条，写报告**

### Task 8: 入门页

**Files:**
- Modify: `learn.html`、`showcase/en-learn.js`、`showcase/learn.js`、`showcase/learn-demos.js`、`showcase/ik-lab.js`、`showcase/ik-lab.css`
- Modify: `showcase/learn.css`，`.mid-*`、`.learn-mid`、`.learn-svg` 除外

**Interfaces:**
- `learn.js` 的 `list()` 把页面里已有的 24 个主题变成"列表加详情"：选中的主题显示，其余加 `hidden`；`main` 上的 `is-list` 表示脚本已接管，`data-open` 表示手机上正在看详情。关掉脚本时没有 `is-list`，按顺序显示全部主题。

- [ ] **Step 1: 确认起点**

```bash
node scripts/site/check.mjs --shots .superpowers/shots/learn learn
```

Expected: `ok: learn`。

- [ ] **Step 2: 把 `learn.css` 末尾的新规则并回原规则**

规则在 `/* Topic list beside one topic */` 之后。不带 `is-list` 的规则服务于关掉脚本的情况，必须保留。

- [ ] **Step 3: 收细节**

对照 `.superpowers/mockups/m3/learn.html`。列表较长，当前主题要始终在可见范围内；列表底部有渐隐，提示还能滚动。详情里主题标题下的间距、"在 ARMIGO 里"卡片和图片按样稿对齐。4 个交互演示的面板用 `--s2`，按钮用 `.btn`。

- [ ] **Step 4: 检查交互**

- 24 个主题逐个点开；上一个和下一个；浏览器后退；刷新后停在原主题。
- `learn.html#handeye`、`#agent`（整组）和带 `-mid` 的地址直达，后者要展开对应的"深度探究"。
- "全部展开"开关及刷新后的记忆。
- 4 个演示：`demo-ik`、`demo-drift`、`demo-rl`、`demo-latency`。它们在隐藏状态下初始化，首次显示时画布尺寸要正确。
- 375 px：先看列表，点开后只看详情，"全部主题"能返回。
- 关掉 JavaScript：24 个主题全部按顺序可读。

- [ ] **Step 5: 满足共同规则第 6 条，写报告**

---

### Task 9: 汇总、清理和整站检查

**Files:**
- Modify: `scripts/site/shell.mjs`、7 个页面、`README.md`（只在提到旧文件时）
- Delete: `showcase/style.css`、`home.css`、`home-light.css`、`story.css`、`bar.css`、`bar.js`、`home.js`，仅当不再被引用

- [ ] **Step 1: 逐页审阅子代理的改动**

子代理的报告不作为依据。对每页看 `git diff`，确认没有越界文件，重跑 `check.mjs` 和 `compare.mjs`，看截图。处理它们对公共样式的建议；公共样式一改，7 页全部重查。每页一个提交，例如：

```bash
git add overview.html showcase/{en-overview.js,overview.css,overview.js,home-timeline.css,home-timeline.js,overview-base.css}
git commit -m "Website: overview page in the new layout"
```

- [ ] **Step 2: 简化 `shell.mjs`**

删掉"首次转换"的部分（`old`、`tabs` 两个常量和 `<header class="bar"` 匹配），只保留重写导航和页脚。运行两次 `node scripts/site/shell.mjs`，第二次后 `git diff --stat` 与第一次后相同。

- [ ] **Step 3: 删除不再引用的旧文件**

```bash
for f in style.css home.css home-light.css story.css bar.css bar.js home.js; do git grep -l "showcase/$f" -- ':!docs' || echo "unused: $f"; done
```

只删显示 `unused` 的文件（5 个跳转页不引用任何样式）。旧媒体文件一律不删。

- [ ] **Step 4: 整站检查**

```bash
node scripts/site/check.mjs --shots .superpowers/shots/final
node scripts/site/check_home.mjs
node scripts/site/compare.mjs 0e48e36
.venv/Scripts/python.exe -m pytest tests/repo -q
.venv/Scripts/ruff.exe check src tests && .venv/Scripts/ruff.exe format --check src tests
```

Expected: 布局检查和首页检查为 `ok`；`compare` 只列出首页的有意改动；测试和 ruff 全部通过。

- [ ] **Step 5: 在内置浏览器里走一遍**

用户会走的路线：首页 → 3D → 看它如何决策 → 感知页 → 成绩卡片 → 策略页 → 入门。英文深色一遍，中文浅色一遍。只用键盘再走一遍导航、语言菜单和选相机。控制台没有新的报错。

- [ ] **Step 6: 更新设计说明的状态，提交，请用户看**

设计说明状态改为"已实施，等待合并"。请用户在真手机上试 3D：竖向滑动滚动页面、横向滑动旋转、双指缩放。然后由用户决定是否推送和合并。

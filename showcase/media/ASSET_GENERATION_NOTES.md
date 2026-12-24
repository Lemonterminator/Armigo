# Showcase Homepage Media Asset Generation Notes

> Purpose: Reproducible provenance and English-localization guide for all media assets in `showcase/media/` produced for the refactored ARMIGO showcase homepage.

## 1. Environments & Tools

| Role | Executable / Path | Key Packages |
|---|---|---|
| MuJoCo / LeRobot / OpenCV / PIL | `E:\digital_twin_armigo\.venv\Scripts\python.exe` | `mujoco 4.0.1`, `opencv-python`, `pillow`, `pyarrow`, `numpy` |
| CrossNet LoRA inference (CUDA) | `E:\venvs\armigo-anomaly\Scripts\python.exe` | `torch 2.11.0+cu128` (CUDA), `opencv-python` |
| ACT & SmolVLA policy servers | `E:\il\lerobot-cuda\Scripts\python.exe` (auto-spawned by `managed_policy_server` / `managed_sort_policy_server`) | `torch 2.11.0+cu130` (CUDA), `lerobot` |
| Video encoding | `ffmpeg` (on PATH) | `libx264`, `-pix_fmt yuv420p`, `-crf 20`, `-movflags +faststart` |

Generator scripts are preserved in the conversation scratch directory:
`<home>\.gemini\antigravity\brain\1eff5167-600b-4881-aa68-dcc8906d8458\scratch\`

---

## 2. Asset Inventory & English Localization Checklist

### A. Language-Neutral Assets (Reusable Directly for English Version)

| Files | Layer | Source / Generation Method |
|---|---|---|
| `hero_4view.mp4`, `hero_4view.png`, `hero_4view_keyframes.png` | Hero | Copied from `E:\digital_twin_armigo\results\stage2\hero_4view.mp4` (and `hero_4view_keyframes.png`). Poster extracted via `ffmpeg -ss 6.2 -i hero_4view.mp4 -frames:v 1 hero_4view.png`. |
| `hero_isaac.mp4`, `hero_isaac_small.mp4`, `hero_isaac.jpg` | Homepage, second screen; also the first screen where 3D does not start | One Isaac run rendered with RTX by `scripts/media/render_isaac_hero.py` (`motion`, then `film`): top, front, wrist and top depth in a 2 x 2 grid, 2x speed. The motion is scripted and reads the simulator state. The older `hero_4view*` files show another run and stay in use on the Simulation and Learn pages. |
| `../hero3d/hero3d.bin`, `../hero3d/hero3d.js`, `cover.jpg`, `cover_tall.jpg` | Homepage, first screen | One recorded run of the agent as a 3D scene, 2x speed by default. `scripts/media/record_agent_hero.py run` runs the LangGraph agent in MuJoCo with realistic sensing, the v7bot LoRA detector and Qwen3.8-27B on a local vLLM server; `export` writes the track, the node timeline and the meshes; `scripts/media/hero3d/build.mjs` simplifies and packs them. Shown: seed 2 (`--localise top`), one of 9 recorded runs, all successful. The scene (bowls, brick colour, cross underneath) was set by hand and not told to the agent. Qwen made the first choice of view; the other two followed from the graph's rules. The arm motions inside a node are scripted skills. The time the models take to answer is not in the run. The two pictures are the first frame at 1920 x 1080 and 900 x 1600; `cover_light.jpg` and `cover_tall_light.jpg` show the same frame with the white table of the light theme. |
| `opening_overview.jpg`, `opening_overview_tall.jpg` | Overview, title screen | Frame 1340 of the same run in the same 3D scene, rendered at 2480 x 1080 and 900 x 1960 and cropped to 1920 x 1080 (from x = 30) and 900 x 1600 (from the top). |
| `opening_{sim,policy,inference,learn}.jpg` and `..._tall.jpg` | Title screens of those pages | The same run in the same 3D scene, one frame and camera per page (`scripts/media/hero3d/openings.json`). `node scripts/media/hero3d/openings.mjs <folder>`, then `python scripts/media/hero3d/openings.py <folder> showcase/media`. Simulation draws the arm as its mesh. Inference lays six earlier frames under the last one. The run was driven by the agent, not by ACT or SmolVLA. |
| `opening_agent.jpg`, `opening_agent_tall.jpg` | Perception, title screen | Pose 38 of the calibration session of `stage2_handeye_calib.mp4` (seed 7), exported by `scripts/media/hero3d/calibration_poses.py <folder>` and drawn in the 3D scene by `openings.mjs <out> agent <folder>`. The camera stands where the top camera stands, with a wider lens so that the whole arm fits. The card got a short handle and the gripper closes on it; in the session the card floats in front of the open jaws. The bricks and the markers on the table and in the bowls are left out. `openings.py` runs the project's marker detector on the finished picture and outlines what it finds. |
| `stage1_idx32_fail.mp4`, `stage1_idx32_fail.png` | Layer 1 | Copied from `E:\digital_twin_armigo\results\failure-export\idx32_fail.mp4`. Poster extracted at frame 101 (`~3.37 s`, left yellow jaw hitting green bowl rim at 10.4 N). Pairs with pre-existing `stage1_idx32_recovered.mp4` / `.png`. |
| `crossnet_side_clear_{rgb,heat}.png`<br>`crossnet_side_subtle_{rgb,heat}.png`<br>`crossnet_top_clear_{rgb,heat}.png`<br>`crossnet_normal_{rgb,heat}.png` | Layer 4 | Pure 384×384 image crops & inferno heatmaps with **no text overlays**. Generated via `export_crossnet_heatmaps.py` using `E:\venvs\armigo-anomaly\Scripts\python.exe`.<br>- Checkpoint: `E:\digital_twin_armigo\results\anomaly\sup-v7bot\head-lora-v7bot.pt`<br>- Calibration spec: `E:\digital_twin_armigo\results\anomaly\models-sup\sup-v7bot.json`<br>- Dataset: `E:\digital_twin_armigo\results\anomaly\dataset-v6` (`split="test"`, `camera="wrist_cam"`)<br>- Selected unseen test layouts: `0271_02` (side face 1, clear), `0453_00` (side face 3, oblique subtle), `0123_00` (top face 4), `0184_04` (normal control).<br>- For English UI, simply add `label_en` alongside `label_zh` in `crossnet_pairs.json` (no re-rendering required). |

### B. Assets With Chinese Text Baked In (Re-render With English Strings for EN Version)

| Files | Layer | Generator Script & Env | Exact Parameters & Strings to Localize |
|---|---|---|---|
| `teacher_multiseed_strip.png`<br>`teacher_demo_sample.png` | Layer 2 | `render_teacher_assets.py`<br>(`.venv`) | - **Strip**: 5 MuJoCo layouts via `sample_layout(rng, CameraPose(0.20, 0.0), defective=...)` + `ik_reach` + `ExpertParams().ready_q`, seeds `(1001, 1017, 1042, 1088, 1105)`. Replace Chinese tile labels (`接近抓取`, `腕部检查`, `抬起越障`, `校验入碗`, `复查留档`) and footer status (`通过校验`, `失败留档`).<br>- **Demo sample**: Real LeRobot dataset `E:\digital_twin_armigo\results\stage2\lerobot` episode `0` (595 frames @ 30 Hz, frame `135` / `t=4.5s`, cameras `front`, `wrist`, `top_rgb_v2`; `observation.state` vs `action` across 6 DoF). Replace Chinese panel header, camera titles, joint names, and legend strings. |
| `wrist_orbit_side_defect.mp4`<br>`wrist_orbit_side_defect.png` | Layer 3 | `render_wrist_orbit_side.py`<br>(`.venv`) | - MuJoCo `Layout(green=(0.24, 0.25), pink=(0.24, -0.25), brick_xy=(0.215, 0.0), brick_yaw_deg=15.0, defective=True, defect_face=2, defect_kind="cross", defect_seed=11, brick_rgb=(0.86, 0.34, 0.12), table_rgb=(0.82, 0.84, 0.87), light_level=0.84)`.<br>- Vertical-jaw `ik_reach` at `[bpos[0], bpos[1], bpos[2]+0.050]`, `wrist_roll` swept `-2.55 .. +2.55 rad` (reversed so frame 0 has `defect_px == 0` for a spoiler-free poster, and side cross peaks centered around `153°` with 2× slowdown).<br>- Note: Set `cell.model.vis.global_.offwidth = 960; offheight = 640` before creating `mujoco.Renderer`.<br>- Replace Chinese HUD strings (`腕部相机实时画面`, `腕扫技能演示 · 环绕检查侧面`, `当前仍贴桌面：底面未暴露`, `侧面黑叉进入视野`, angle pill).<br>- Keep legacy `motion_orbit_direct.mp4`/`.png` untouched (used by `defect.html`). |
| `policy_act_grasp.mp4`<br>`policy_act_grasp.png` | Layer 5 | `record_act_demo.py`<br>(`.venv` + auto-spawned `lerobot-cuda`) | - Checkpoint: `F:\scratch\grpo\r1\iter-0060` (`fp32`, `public` executor, `CloseBeforeDoneGuard`, `vote` localise + `drift_alarm`).<br>- Sealed test seed: `8100003` (bright red brick, `lifted=True, stable=True`, 149 policy frames + brief hold).<br>- Captures frames by hooking `twin._apply_target` inside `setup_hook(twin)`.<br>- Replace Chinese HUD banner (`ACT 策略 (GRPO r1) · 纯视觉 + 关节状态输入`, `任务段：接近积木 → 闭合抓取 → 稳定抬起`), PIP title (`腕部相机输入 (ACT 观测)`), and bottom phase pills. |
| `policy_smolvla_sort.mp4`<br>`policy_smolvla_sort.png` | Layer 5 | `record_smolvla_demo.py`<br>(`.venv` + auto-spawned `lerobot-cuda`) | - Base VLA checkpoint: `F:\scratch\smolvla-sort-2026-12-02\bc_v3\bc_base_train512_10k\last`<br>- DSRL residual actor: `F:\scratch\smolvla-sort-2026-12-02\dsrl\eval_dev400c\actor_run2_final.npz` (`mode="det"`)<br>- Protocol: `F:\scratch\smolvla-sort-2026-12-02\protocol_v3.json`<br>- Unseen layout: `F:\scratch\smolvla-sort-2026-12-02\starts\confirm400\case-0000` running both opposite instructions (`green`, `pink`) sequentially on the exact same start state.<br>- Replace Chinese HUD banner (`SmolVLA + DSRL · 同一布局双指令 (1/2)`, `指令：将手中积木移至绿盘/粉盘上方并放下`), PIP title (`腕部相机输入 (SmolVLA 观测)`), and bottom phase pills. |

---

## 3. Practical Implementation Pitfalls Already Solved

1. **MuJoCo initialization**: Call `mujoco.mj_forward(cell.model, cell.data)` immediately after `Cell(...)` so `cell.brick_pos()` returns real coordinates instead of `[0, 0, 0]`, and pass `Kinematics(cell)` (not `cell.model`).
2. **Offscreen framebuffer size**: Raise `cell.model.vis.global_.offwidth` / `offheight` before instantiating `mujoco.Renderer` when rendering above `640×480`.
3. **Policy rollout frame capture**: Hook `twin._apply_target(obs, target, phase)` (not `cell.step`) to record every closed-loop control frame, and pass `ignore_cleanup_errors=True` to `tempfile.TemporaryDirectory` on Windows.
4. **Font glyphs on Windows**: Use `msyh.ttc` / `msyhbd.ttc` for Chinese (avoid Unicode symbols like `✓` missing in `msyh`); switch to `segoeui.ttf` / `segoeuib.ttf` or `arial.ttf` for the English version.

---

## 4. English Versions (done 2026-12-08)

All Section 2B assets now exist in both languages. Chinese keeps the original file name; English adds `_en`:
`teacher_multiseed_strip_en.png`, `teacher_demo_sample_en.png`, `wrist_orbit_side_defect_en.{mp4,png}`,
`policy_act_grasp_en.{mp4,png}`, `policy_smolvla_sort_en.{mp4,png}`.

- The homepage swaps them automatically: `window.ARMIGO_EN_MEDIA` in `showcase/en-home.js` lists the stems, and `showcase/prefs.js` (`swapMedia`) rewrites `src` / `poster` / `href` and reloads the videos when the language changes.
- Bilingual generators live in `F:\scratch\showcase-media\` (run with the `.venv` python from that folder):
  - `hud.py` — shared fonts (msyh for zh, Segoe UI for en), `out_name()` for the `_en` suffix, ffmpeg encode.
  - `render_teacher_assets.py`, `render_wrist_orbit_side.py` — write zh + en in one run.
  - `record_act_demo.py`, `record_smolvla_demo.py` — run the policy once and dump raw main/wrist frames + `meta.json` to `F:\scratch\showcase-media\raw\{act,smolvla}`, then call `compose_policy.compose_all`.
  - `compose_policy.py act|smolvla` — re-composes both languages from the raw frames without re-running the policy (edit HUD strings in its `TXT` dict).
- The re-run picked the same rollouts as before (ACT seed 8100003, 149 frames; SmolVLA confirm400 `case-0000`, green 258 / pink 277 frames). The new zh ACT poster is pixel-identical to the old one.
- The trailing `✓` in the end-of-clip pill rendered as a missing-glyph box in both fonts, so it was dropped from both languages.
- The original zh files are backed up in `F:\scratch\showcase-media\backup_zh\`.

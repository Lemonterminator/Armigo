"""Render Full HD (1920x1080) showcase H.264 MP4 animations + PNG posters (ZH & EN) from Isaac RTX capture data.

Outputs under ``showcase/media/``:
  - step3_top_depth_localise.mp4 / .png        (ZH, 1920x1080, 24 fps, 12.0 s)
  - step3_top_depth_localise_en.mp4 / .png     (EN, 1920x1080, 24 fps, 12.0 s)
  - step3_wrist_ring_localise.mp4 / .png       (ZH, 1920x1080, 24 fps, 14.9 s)
  - step3_wrist_ring_localise_en.mp4 / .png    (EN, 1920x1080, 24 fps, 14.9 s)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "results" / "media_isaac_localise"
OUT_DIR = ROOT / "showcase" / "media"

W, H, FPS = 1920, 1080, 24

# Palette (ARMIGO dark showcase theme)
BG = (14, 16, 19)
CARD = (22, 25, 31)
CARD_ALT = (28, 32, 40)
BORDER = (46, 52, 64)
TEXT = (238, 241, 245)
MUTED = (154, 162, 176)
AMBER = (242, 182, 50)
EMERALD = (43, 217, 153)
CYAN = (56, 189, 248)
CORAL = (255, 90, 95)
GOLD = (255, 215, 102)


def _load_font(lang: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
	if lang == "en":
		candidates = (
			["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/msyhbd.ttc"]
			if bold
			else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/msyh.ttc"]
		)
	else:
		candidates = (
			["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/segoeuib.ttf"]
			if bold
			else ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/segoeui.ttf"]
		)
	for path in candidates:
		if Path(path).is_file():
			return ImageFont.truetype(path, size)
	return ImageFont.load_default()


def _fonts(lang: str) -> dict[str, ImageFont.FreeTypeFont]:
	return {
		"h1": _load_font(lang, 34, True),
		"h2": _load_font(lang, 24, True),
		"big": _load_font(lang, 46, True),
		"body": _load_font(lang, 22, False),
		"body_b": _load_font(lang, 22, True),
		"small": _load_font(lang, 19, False),
		"small_b": _load_font(lang, 19, True),
		"tiny": _load_font(lang, 17, False),
		"tiny_b": _load_font(lang, 17, True),
		"mono_s": _load_font("en", 17, True),
	}


def _copy(lang: str) -> dict:
	if lang == "en":
		return {
			"top_title": "03 · Overhead Depth Localization",
			"top_stages": ["1 Back-proj", "2 Table plane", "3 Height filter", "4 Cluster", "5 Fit rect"],
			"top_pc_title": "Local 3D Point Cloud (robot frame)",
			"top_metrics_title": "Measured Frame Data",
			"top_badge_s0": "RGB → Depth map (distance / m)",
			"top_badge_s1": "Table plane fit · tilt {tilt:.2f}°",
			"top_badge_s2": "6–50 mm raised points ({n} pts)",
			"top_badge_s2_legend": "Red = bowl exclusion   Green = raised points",
			"top_badge_s3": "1 mm grid cluster · top 4 mm band ({n} pts)",
			"top_badge_s4": "Min-area rectangle fit · {w:.0f}×{h:.0f} mm",
			"top_hist_title": "Table height residual (mm): raw vs plane-fitted",
			"top_lbl_est": "Coarse estimate",
			"top_lbl_truth": "Truth (via drifted pose)",
			"top_lbl_err": "World error Δ = {err:.1f} mm",
			"top_rows": [
				("Engine", "Isaac RTX + PhysX"),
				("Table tilt (calib residual)", "{tilt:.2f}°"),
				("Table σ (raw → fit)", "{sr:.1f} → {sf:.1f} mm"),
				("Raised points", "{nr} pts ({nc} blobs)"),
				("Top 4 mm band", "{nt} pts"),
				("Size / yaw", "{sw:.1f}×{sh:.1f} mm · {yaw:.1f}°"),
				("Coarse XY error", "{err:.2f} mm (yaw {ye:.1f}°)"),
			],
			"top_captions": [
				"Back-project every pixel from the Isaac RTX overhead depth map into 3D using calibrated extrinsics.",
				"Camera tilted ~{tilt:.1f}°: least-squares table plane fitting zeroes the tilt so far table edges stay flat.",
				"Exclude the arm reach limits and bowls, keeping only points 6–50 mm above the fitted table plane.",
				"Merge connected blobs on a 1 mm grid ({nc} total), pick the largest, and keep {nt} points in the top 4 mm band.",
				"Fit a min-area rectangle for size and yaw; camera drift shifts the world-frame center by {err:.1f} mm.",
			],
			"ring_title": "03 · Wrist-Camera 8-View Ring Localization",
			"ring_collected": "Captured {done} / {n} views",
			"ring_front_badge": "Isaac RTX front · View {k}/{n}",
			"ring_moving": "Arm moving",
			"ring_heading": "Heading {ang:+.0f}°",
			"ring_wrist_sweep": "Isaac RTX wrist camera",
			"ring_fit_badge": "3D cuboid silhouette fit · contrast {c:.2f}",
			"ring_reject_badge": "Rejected: {reason}",
			"ring_legend_fit": "Red dashed = top prior    Green solid = fitted pose",
			"ring_legend_opt": "Red dashed = top prior    Amber solid = optimizing",
			"ring_plot_title": "Top-Down Convergence (mm · origin at truth)",
			"ring_inset_title": "Center ±4 mm zoom",
			"ring_leg_top": "Top prior ({e:.1f} mm)",
			"ring_leg_single": "Single wrist view",
			"ring_leg_truth": "Ground truth (eval)",
			"ring_leg_fused": "Fused ({e:.2f} mm)",
			"ring_leg_wait": "Fused (pending)",
			"ring_leg_note": "Mount offset orbits\nwith roll → median\ncancels the bias",
			"ring_bar_title": "Per-View Error (mm) & Summary",
			"ring_bar_line": "Green line = fused {e:.2f} mm",
			"ring_stat_top": "Top-view error",
			"ring_stat_fused_med": "Fused (full-ring median)",
			"ring_stat_fused_lsq": "Fused (arc least squares)",
			"ring_method_med": "full-ring median",
			"ring_method_lsq": "arc least squares",
			"ring_pending": "Scanning…",
			"ring_spread": "Single-view spread {s:.2f} mm",
			"ring_cap_sweep": "Gripper hovers 40 mm above the brick and rolls the wrist to view {k}/{n} (Isaac PhysX).",
			"ring_cap_hold": "Pose comes only from joints + designed mount; view {k}/{n} fits the 3D brick silhouette.",
			"ring_cap_sum": "Fusing {nf}/{n} valid views ({m}) cancels the mount offset: {te:.1f} mm → {re:.2f} mm.",
			"solo_sweep_badge": "View {k}/{n} · Wrist camera",
			"solo_fit_badge": "View {k}/{n} · 3D cuboid fit · contrast {c:.2f}",
			"solo_reject_badge": "View {k}/{n} · Rejected: {reason}",
			"solo_fused_badge": "Fused {nf}/{n} · {te:.1f} → {re:.2f} mm",
			"solo_leg_fit": "Red dashed = top prior   Green = fitted",
			"solo_leg_opt": "Red dashed = top prior   Amber = optimizing",
		}
	return {
		"top_title": "03 · 顶视深度图粗定位积木",
		"top_stages": ["1 反投影", "2 拟平面", "3 筛高度", "4 聚类", "5 拟矩形"],
		"top_pc_title": "局部 3D 点云（机器人坐标系）",
		"top_metrics_title": "当前帧实测数据",
		"top_badge_s0": "RGB → 深度图（距离 / m）",
		"top_badge_s1": "桌面平面拟合 · 倾角 {tilt:.2f}°",
		"top_badge_s2": "筛选 6–50 mm 凸起点云（{n} pts）",
		"top_badge_s2_legend": "红 = 碗排除区   绿 = 候选凸起点",
		"top_badge_s3": "1 mm 网格聚类 · 顶面 4 mm 带（{n} pts）",
		"top_badge_s4": "最小外接矩形拟合 · {w:.0f}×{h:.0f} mm",
		"top_hist_title": "桌面高度残差 (mm)：拟平面前 vs 后",
		"top_lbl_est": "粗定位估计",
		"top_lbl_truth": "真值（漂移外参投影）",
		"top_lbl_err": "世界坐标误差 Δ = {err:.1f} mm",
		"top_rows": [
			("渲染引擎", "Isaac RTX + PhysX"),
			("桌面倾角（标定残差）", "{tilt:.2f}°"),
			("桌面残差 σ（前→后）", "{sr:.1f} → {sf:.1f} mm"),
			("筛选后凸起点", "{nr} pts（{nc} 团块）"),
			("顶面 4 mm 点数", "{nt} pts"),
			("识别尺寸 / 朝向", "{sw:.1f}×{sh:.1f} mm · {yaw:.1f}°"),
			("粗定位中心误差", "{err:.2f} mm（yaw {ye:.1f}°）"),
		],
		"top_captions": [
			"从 Isaac RTX 顶视深度图出发，用标定后的外参将每个像素反投影成 3D 点云。",
			"相机倾斜约 {tilt:.1f}°：先用最小二乘拟合桌面平面，把残差归零，避免远端桌面被误判。",
			"按臂展环和碗区掩码剔除干扰，只保留高出桌面 6–50 mm 的凸起点云。",
			"在 1 mm 网格上合并连通域（共 {nc} 个），取最大团块并提取顶面 4 mm 内的 {nt} 个点。",
			"拟最小外接矩形得到尺寸与朝向；因外参漂移，按估计相机反算的中心偏了 {err:.1f} mm。",
		],
		"ring_title": "03 · 腕部相机 8 视角环视精定位",
		"ring_collected": "已采集 {done} / {n} 视角",
		"ring_front_badge": "Isaac RTX 前视 · 视角 {k}/{n}",
		"ring_moving": "机械臂运动中",
		"ring_heading": "方位 {ang:+.0f}°",
		"ring_wrist_sweep": "Isaac RTX 腕部相机",
		"ring_fit_badge": "3D 长方体轮廓拟合 · 对比度 {c:.2f}",
		"ring_reject_badge": "该视角拒收：{reason}",
		"ring_legend_fit": "红虚线 = 顶视初值    绿实线 = 拟合结果",
		"ring_legend_opt": "红虚线 = 顶视初值    黄实线 = 优化搜索中",
		"ring_plot_title": "俯视定位收敛图（mm · 以真值为原点）",
		"ring_inset_title": "中心 ±4 mm 放大",
		"ring_leg_top": "顶视 {e:.1f} mm",
		"ring_leg_single": "单帧腕部拟合",
		"ring_leg_truth": "真值（评测）",
		"ring_leg_fused": "融合 {e:.2f} mm",
		"ring_leg_wait": "融合（待汇总）",
		"ring_leg_note": "偏置随滚转角转圈\n→ 中位数互相抵消",
		"ring_bar_title": "各视角单帧误差 (mm) 与汇总结果",
		"ring_bar_line": "绿线 = 融合后 {e:.2f} mm",
		"ring_stat_top": "顶视粗定位误差",
		"ring_stat_fused_med": "融合误差（整圈逐轴中位数）",
		"ring_stat_fused_lsq": "融合误差（弧段最小二乘）",
		"ring_method_med": "整圈逐轴中位数",
		"ring_method_lsq": "弧段最小二乘圆心拟合",
		"ring_pending": "采集中…",
		"ring_spread": "单帧散布 {s:.2f} mm",
		"ring_cap_sweep": "夹爪竖直悬停在粗定位上方 40 mm，转动腕部滚转角移动到视角 {k}/{n}（物理引擎：Isaac PhysX）。",
		"ring_cap_hold": "仅用关节读数和设计安装参数推算腕部相机位姿，在视角 {k}/{n} 上拟合 3D 积木轮廓并最大化区域对比度。",
		"ring_cap_sum": "汇总 {nf}/{n} 个有效视角（{m}）：腕部安装偏置互相抵消，中心误差从 {te:.1f} mm 降至 {re:.2f} mm。",
		"solo_sweep_badge": "视角 {k}/{n} · 腕部相机",
		"solo_fit_badge": "视角 {k}/{n} · 3D 轮廓拟合 · 对比度 {c:.2f}",
		"solo_reject_badge": "视角 {k}/{n} · 拒收：{reason}",
		"solo_fused_badge": "融合 {nf}/{n} · {te:.1f} → {re:.2f} mm",
		"solo_leg_fit": "红虚线 = 顶视初值   绿实线 = 拟合结果",
		"solo_leg_opt": "红虚线 = 顶视初值   黄实线 = 优化搜索中",
	}


def _ease(t: float) -> float:
	t = max(0.0, min(1.0, t))
	return t * t * (3.0 - 2.0 * t)


def _upscale_sharp(img_rgb: np.ndarray, nw: int, nh: int) -> np.ndarray:
	resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
	# Subtle unsharp mask for crisp Full HD presentation without ringing
	blur = cv2.GaussianBlur(resized, (0, 0), sigmaX=1.0)
	return cv2.addWeighted(resized, 1.18, blur, -0.18, 0)


def _paste_rgb(frame_pil: Image.Image, img_rgb: np.ndarray, x: int, y: int, bw: int, bh: int, radius: int = 12):
	ih, iw = img_rgb.shape[:2]
	scale = min(bw / iw, bh / ih)
	nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
	resized = _upscale_sharp(img_rgb, nw, nh) if scale > 1.0 else cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
	tile = Image.new("RGB", (bw, bh), (10, 12, 15))
	tile.paste(Image.fromarray(resized), ((bw - nw) // 2, (bh - nh) // 2))
	if radius > 0:
		mask = Image.new("L", (bw, bh), 0)
		ImageDraw.Draw(mask).rounded_rectangle([0, 0, bw - 1, bh - 1], radius=radius, fill=255)
		frame_pil.paste(tile, (x, y), mask)
	else:
		frame_pil.paste(tile, (x, y))
	return scale, (bw - nw) // 2, (bh - nh) // 2


def _draw_card(draw: ImageDraw.ImageDraw, xy, fill=CARD, outline=BORDER, radius: int = 16, width: int = 2):
	draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
	bb = draw.textbbox((0, 0), text, font=font)
	return bb[2] - bb[0], bb[3] - bb[1]


def _draw_badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, bg_col, fg_col=BG, font=None, pad_x: int = 14, pad_y: int = 6):
	tw, th = _text_size(draw, text, font)
	draw.rounded_rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y + 3], radius=8, fill=bg_col)
	draw.text((x + pad_x, y + pad_y - 1), text, font=font, fill=fg_col)
	return tw + 2 * pad_x


class _AvWriter:
	"""Browser-compatible Full HD H.264 yuv420p MP4 writer via PyAV (libx264, faststart)."""

	def __init__(self, path: Path, w: int = W, h: int = H, fps: int = FPS, crf: int = 21):
		path.parent.mkdir(parents=True, exist_ok=True)
		self.path = path
		self.container = av.open(str(path), mode="w", options={"movflags": "faststart"})
		self.stream = self.container.add_stream("libx264", rate=fps)
		self.stream.width = w
		self.stream.height = h
		self.stream.pix_fmt = "yuv420p"
		self.stream.options = {"crf": str(crf), "preset": "medium"}

	def write_rgb(self, rgb: np.ndarray):
		frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
		for pkt in self.stream.encode(frame):
			self.container.mux(pkt)

	def close(self):
		for pkt in self.stream.encode():
			self.container.mux(pkt)
		self.container.close()


def _verify_mp4(path: Path, expected: int):
	cap = cv2.VideoCapture(str(path))
	if not cap.isOpened():
		raise RuntimeError(f"Could not reopen {path}")
	n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
	w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
	h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
	fps = float(cap.get(cv2.CAP_PROP_FPS))
	cap.release()
	print(f"[render-hd] verified {path.name}: {w}x{h}, {n} frames (expected {expected}), {fps:.1f} fps, {path.stat().st_size / 1024:.0f} KB", flush=True)


def _depth_colormap_rgb(depth: np.ndarray, lo: float, hi: float) -> np.ndarray:
	norm = np.clip((hi - depth) / max(hi - lo, 1e-6), 0.0, 1.0)
	u8 = (norm * 255.0).astype(np.uint8)
	return cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def _project_world_to_uv(pts_w: np.ndarray, k: np.ndarray, w2c: np.ndarray) -> np.ndarray:
	c2w = np.linalg.inv(w2c)
	c = pts_w @ c2w[:3, :3].T + c2w[:3, 3]
	return (c[:, :2] / np.maximum(c[:, 2:3], 1e-5)) @ k[:2, :2].T + k[:2, 2]


def _draw_3d_pointcloud_panel(
	draw: ImageDraw.ImageDraw,
	box: tuple[int, int, int, int],
	title: str,
	fonts: dict,
	pc_near: np.ndarray,
	pc_h: np.ndarray,
	cx: float,
	cy: float,
	az_deg: float,
	el_deg: float,
	stage: int,
	plane_coef: np.ndarray,
	rect_xy: np.ndarray,
	z_top: float,
	true_xy: np.ndarray,
):
	x0, y0, x1, y1 = box
	_draw_card(draw, box, fill=(14, 17, 22), outline=BORDER, radius=16)
	draw.text((x0 + 22, y0 + 16), title, font=fonts["small_b"], fill=TEXT)

	ox, oy = (x0 + x1) * 0.5, (y0 + y1) * 0.5 + 34
	scale = 3300.0
	az, el = math.radians(az_deg), math.radians(el_deg)
	ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)

	def proj(pts):
		dx = pts[:, 0] - cx
		dy = pts[:, 1] - cy
		dz = pts[:, 2] - 0.012
		rx = ca * dx - sa * dy
		ry = sa * dx + ca * dy
		px = ox + rx * scale
		py = oy - (dz * ce - ry * se) * scale
		depth = ry * ce + dz * se
		return px, py, depth

	grid_col = CYAN if stage == 1 else (42, 50, 64)
	for g in np.linspace(-0.075, 0.075, 7):
		p1 = np.array([[cx + g, cy - 0.075, 0.0], [cx + g, cy + 0.075, 0.0]])
		p2 = np.array([[cx - 0.075, cy + g, 0.0], [cx + 0.075, cy + g, 0.0]])
		for seg in (p1, p2):
			seg[:, 2] = seg[:, :2] @ plane_coef[:2] + plane_coef[2]
			px, py, _ = proj(seg)
			draw.line([(px[0], py[0]), (px[1], py[1])], fill=grid_col, width=1)

	if len(pc_near):
		px, py, dp = proj(pc_near)
		order = np.argsort(-dp)
		for idx in order[::2]:
			u, v = float(px[idx]), float(py[idx])
			if not (x0 + 16 <= u <= x1 - 16 and y0 + 52 <= v <= y1 - 16):
				continue
			h = float(pc_h[idx])
			if stage <= 1:
				col = (95, 118, 148) if h < 0.006 else (196, 214, 238)
				r = 2.6
			elif stage == 2:
				col, r = (EMERALD, 3.2) if (0.006 < h < 0.05) else ((48, 54, 68), 2.0)
			elif stage == 3:
				if z_top - 0.004 < h < 0.05:
					col, r = AMBER, 3.8
				elif 0.006 < h < 0.05:
					col, r = CYAN, 2.8
				else:
					col, r = (42, 46, 56), 1.9
			else:
				if z_top - 0.004 < h < 0.05:
					col, r = AMBER, 3.6
				elif 0.006 < h < 0.05:
					col, r = (56, 150, 196), 2.6
				else:
					col, r = (40, 44, 54), 1.9
			draw.ellipse([u - r, v - r, u + r, v + r], fill=col)

	if stage >= 4:
		rz = rect_xy @ plane_coef[:2] + plane_coef[2] + z_top
		r3 = np.column_stack([rect_xy, rz])
		px, py, _ = proj(r3)
		draw.polygon([(float(px[i]), float(py[i])) for i in range(4)], outline=AMBER, width=3)
		tz = float(true_xy @ plane_coef[:2] + plane_coef[2])
		tp = np.array([[true_xy[0], true_xy[1], tz], [true_xy[0], true_xy[1], tz + z_top + 0.015]])
		tpx, tpy, _ = proj(tp)
		draw.line([(tpx[0], tpy[0]), (tpx[1], tpy[1])], fill=CORAL, width=3)
		draw.ellipse([tpx[1] - 5, tpy[1] - 5, tpx[1] + 5, tpy[1] + 5], fill=CORAL)


def _draw_residual_hist(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, fonts: dict, raw_mm: np.ndarray, fit_mm: np.ndarray, progress: float):
	x0, y0, x1, y1 = box
	_draw_card(draw, box, fill=CARD_ALT, outline=BORDER, radius=14)
	draw.text((x0 + 18, y0 + 12), title, font=fonts["tiny"], fill=MUTED)
	px0, px1 = x0 + 24, x1 - 24
	py0, py1 = y0 + 48, y1 - 36
	bins = np.linspace(-12, 12, 25)
	h_raw, _ = np.histogram(np.clip(raw_mm, -12, 12), bins=bins)
	h_fit, _ = np.histogram(np.clip(fit_mm, -12, 12), bins=bins)
	ymax = max(int(h_raw.max()), int(h_fit.max()), 1)
	bw = (px1 - px0) / len(h_raw)
	for i in range(len(h_raw)):
		bx0 = px0 + i * bw + 1
		bx1 = px0 + (i + 1) * bw - 1
		hr = (h_raw[i] / ymax) * (py1 - py0)
		hf = (h_fit[i] / ymax) * (py1 - py0) * progress
		draw.rectangle([bx0, py1 - hr, bx1, py1], fill=(128, 86, 90))
		if hf > 2:
			draw.rectangle([bx0 + 2, py1 - hf, bx1 - 2, py1], fill=CYAN)
	zero_x = (px0 + px1) * 0.5
	draw.line([(zero_x, py0), (zero_x, py1)], fill=AMBER, width=2)
	draw.text((px0, py1 + 6), "-12", font=fonts["tiny"], fill=MUTED)
	draw.text((zero_x - 5, py1 + 6), "0", font=fonts["tiny"], fill=AMBER)
	draw.text((px1 - 30, py1 + 6), "+12", font=fonts["tiny"], fill=MUTED)


def render_top_depth_anim(data_dir: Path, out_dir: Path, lang: str):
	fonts = _fonts(lang)
	txt = _copy(lang)
	suffix = "_en" if lang == "en" else ""

	manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
	td = np.load(data_dir / "top_data.npz")
	top_rgb = cv2.cvtColor(cv2.imread(str(data_dir / "frames" / "top_rgb.png")), cv2.COLOR_BGR2RGB)
	depth = td["noisy_depth"]
	h_fit = td["h_fit_map"]
	reach_m = td["reach_mask"] > 0
	bowl_m = td["bowl_mask"] > 0
	raised_m = td["raised_mask"] > 0
	best_m = td["best_mask"] > 0
	top_m = td["top_mask"] > 0
	plane = td["plane"]
	rect_xy = td["rect_xy"]
	rect_uv = td["rect_uv"]
	z_top = float(td["z_top"])
	pc_near = td["pc_near"]
	pc_h = td["pc_h_near"]
	tb_raw_mm = td["tb_raw_mm"]
	tb_fit_mm = td["tb_fit_mm"]
	cam_k = td["cam_k"]
	cam_est = td["cam_est"]
	est_pos = np.asarray(manifest["top_est_pos_m"], dtype=np.float64)
	true_pos = np.asarray(manifest["true_pos_m"], dtype=np.float64)
	est_yaw = float(manifest["top_est_yaw_rad"])
	top_err = float(manifest["top_err_mm"])
	est_sz = manifest["est_size_m"]
	yaw_err = float(manifest["top_yaw_err_deg"])
	n_raised = int(td["n_raised_pts"])
	n_top = int(td["n_top_pts"])
	n_comp = int(td["n_components"])
	tilt_deg = math.degrees(math.atan(math.hypot(plane[0], plane[1])))
	sr, sf = float(np.std(tb_raw_mm)), float(np.std(tb_fit_mm))

	valid_d = depth[(depth > 0.1) & (depth < 2.0)]
	d_lo, d_hi = float(np.percentile(valid_d, 2)), float(np.percentile(valid_d, 96))
	depth_col = _depth_colormap_rgb(depth, d_lo, d_hi)

	h_col = _depth_colormap_rgb(np.clip(h_fit, -0.005, 0.055), 0.055, -0.005)
	layer_plane = (top_rgb.astype(np.float32) * 0.35 + h_col.astype(np.float32) * 0.65).astype(np.uint8)
	plane_inlier = reach_m & ~bowl_m & (np.abs(h_fit) < 0.003)
	layer_plane[plane_inlier] = (layer_plane[plane_inlier].astype(np.float32) * 0.55 + np.array([56, 189, 248]) * 0.45).astype(np.uint8)

	layer_filter = (top_rgb.astype(np.float32) * 0.25).astype(np.uint8)
	layer_filter[reach_m & ~bowl_m] = (top_rgb[reach_m & ~bowl_m].astype(np.float32) * 0.55).astype(np.uint8)
	layer_filter[bowl_m] = (layer_filter[bowl_m].astype(np.float32) * 0.6 + np.array([255, 90, 95]) * 0.4).astype(np.uint8)
	layer_filter[raised_m] = np.array([43, 217, 153], dtype=np.uint8)

	layer_cluster = (top_rgb.astype(np.float32) * 0.45).astype(np.uint8)
	layer_cluster[best_m] = (layer_cluster[best_m].astype(np.float32) * 0.25 + np.array([56, 189, 248]) * 0.75).astype(np.uint8)
	layer_cluster[top_m] = np.array([242, 182, 50], dtype=np.uint8)

	est_uv = _project_world_to_uv(np.array([[est_pos[0], est_pos[1], est_pos[2] + est_sz[2] / 2]]), cam_k, cam_est)[0]
	true_uv = _project_world_to_uv(np.array([[true_pos[0], true_pos[1], true_pos[2] + manifest["brick_size_m"][2] / 2]]), cam_k, cam_est)[0]

	ih, iw = top_rgb.shape[:2]
	bc_u, bc_v = float(est_uv[0]), float(est_uv[1])
	crop_hw = 132.0  # slightly wider than 110 for sharper HD zoom

	total_frames = 288
	captions = [c.format(tilt=tilt_deg, nc=n_comp, nt=n_top, err=top_err) for c in txt["top_captions"]]

	mp4_path = out_dir / f"step3_top_depth_localise{suffix}.mp4"
	png_path = out_dir / f"step3_top_depth_localise{suffix}.png"
	writer = _AvWriter(mp4_path, crf=21)
	poster_idx = int(total_frames * 0.90)

	for fi in range(total_frames):
		t = fi / FPS
		stage = min(4, int(t / 2.4))
		st = (t - stage * 2.4) / 2.4

		canvas = Image.new("RGB", (W, H), BG)
		draw = ImageDraw.Draw(canvas)

		# Header (dynamic measurement so ZH & EN never collide)
		draw.text((40, 22), txt["top_title"], font=fonts["h1"], fill=TEXT)
		tw_t, _ = _text_size(draw, txt["top_title"], fonts["h1"])
		_draw_badge(draw, 40 + tw_t + 22, 27, "ISAAC RTX", AMBER, BG, fonts["mono_s"])

		# Right-aligned stage pills
		pill_widths = [_text_size(draw, sn, fonts["tiny"])[0] + 28 for sn in txt["top_stages"]]
		total_pw = sum(pill_widths) + 10 * (len(pill_widths) - 1)
		px = 1880 - total_pw
		for si, (sname, pw_i) in enumerate(zip(txt["top_stages"], pill_widths)):
			active = si == stage
			done = si < stage
			bg_c = AMBER if active else ((36, 54, 48) if done else CARD_ALT)
			fg_c = BG if active else (EMERALD if done else MUTED)
			_draw_badge(draw, px, 27, sname, bg_c, fg_c, fonts["tiny"])
			px += pw_i + 10

		# Left exact-4:3 viewport (1120x840)
		vx, vy, vw, vh = 40, 96, 1120, 840
		_draw_card(draw, (vx, vy, vx + vw, vy + vh), fill=(10, 12, 15), outline=BORDER, radius=16)

		if stage == 0:
			blend = _ease(min(1.0, max(0.0, (st - 0.18) / 0.6)))
			vis = (top_rgb.astype(np.float32) * (1 - blend) + depth_col.astype(np.float32) * blend).astype(np.uint8)
			sc, ox, oy = _paste_rgb(canvas, vis, vx + 4, vy + 4, vw - 8, vh - 8, radius=13)
			sy = vy + 4 + oy + int(_ease(st) * (ih * sc))
			if vy + 4 + oy < sy < vy + vh - 4 - oy:
				draw.line([(vx + 4 + ox, sy), (vx + 4 + ox + iw * sc, sy)], fill=CYAN, width=3)
			_draw_badge(draw, vx + 22, vy + 22, txt["top_badge_s0"], (20, 24, 32), CYAN, fonts["tiny"])

		elif stage == 1:
			blend = _ease(min(1.0, st / 0.45))
			vis = (depth_col.astype(np.float32) * (1 - blend) + layer_plane.astype(np.float32) * blend).astype(np.uint8)
			_paste_rgb(canvas, vis, vx + 4, vy + 4, vw - 8, vh - 8, radius=13)
			_draw_badge(draw, vx + 22, vy + 22, txt["top_badge_s1"].format(tilt=tilt_deg), (20, 24, 32), CYAN, fonts["tiny"])
			_draw_residual_hist(
				draw,
				(vx + vw - 446, vy + vh - 210, vx + vw - 22, vy + vh - 22),
				txt["top_hist_title"],
				fonts,
				tb_raw_mm,
				tb_fit_mm,
				_ease(min(1.0, (st - 0.1) / 0.7)),
			)

		elif stage == 2:
			blend = _ease(min(1.0, st / 0.35))
			vis = (layer_plane.astype(np.float32) * (1 - blend) + layer_filter.astype(np.float32) * blend).astype(np.uint8)
			_paste_rgb(canvas, vis, vx + 4, vy + 4, vw - 8, vh - 8, radius=13)
			_draw_badge(draw, vx + 22, vy + 22, txt["top_badge_s2"].format(n=n_raised), (20, 24, 32), EMERALD, fonts["tiny"])
			_draw_badge(draw, vx + 22, vy + vh - 58, txt["top_badge_s2_legend"], (20, 24, 32), TEXT, fonts["tiny"])

		else:
			z_t = _ease(min(1.0, st / 0.55)) if stage == 3 else 1.0
			cx_im = iw * 0.5 * (1 - z_t) + bc_u * z_t
			cy_im = ih * 0.5 * (1 - z_t) + bc_v * z_t
			half_w = (iw * 0.5) * (1 - z_t) + crop_hw * z_t
			half_h = half_w * (ih / iw)
			x_a, y_a = max(0, int(cx_im - half_w)), max(0, int(cy_im - half_h))
			x_b, y_b = min(iw, int(cx_im + half_w)), min(ih, int(cy_im + half_h))
			if stage == 3:
				b2 = _ease(min(1.0, st / 0.4))
				base = (layer_filter.astype(np.float32) * (1 - b2) + layer_cluster.astype(np.float32) * b2).astype(np.uint8)
			else:
				base = (top_rgb.astype(np.float32) * 0.72 + layer_cluster.astype(np.float32) * 0.28).astype(np.uint8)
			crop = base[y_a:y_b, x_a:x_b]
			sc, ox, oy = _paste_rgb(canvas, crop, vx + 4, vy + 4, vw - 8, vh - 8, radius=13)

			def to_can(u, v):
				return vx + 4 + ox + (u - x_a) * sc, vy + 4 + oy + (v - y_a) * sc

			if stage == 3:
				_draw_badge(draw, vx + 22, vy + 22, txt["top_badge_s3"].format(n=n_top), (20, 24, 32), AMBER, fonts["tiny"])
			else:
				poly = [to_can(rect_uv[i, 0], rect_uv[i, 1]) for i in range(4)]
				draw.polygon(poly, outline=AMBER, width=4)
				eu = to_can(est_uv[0], est_uv[1])
				tu = to_can(true_uv[0], true_uv[1])
				draw.line([eu, tu], fill=CORAL, width=4)
				draw.ellipse([eu[0] - 11, eu[1] - 11, eu[0] + 11, eu[1] + 11], outline=AMBER, width=4)
				draw.ellipse([tu[0] - 12, tu[1] - 12, tu[0] + 12, tu[1] + 12], outline=CORAL, width=3)
				draw.line([(tu[0] - 18, tu[1]), (tu[0] + 18, tu[1])], fill=CORAL, width=3)
				draw.line([(tu[0], tu[1] - 18), (tu[0], tu[1] + 18)], fill=CORAL, width=3)
				# Leader lines + high-contrast dark pills
				mid_x, mid_y = (eu[0] + tu[0]) * 0.5, (eu[1] + tu[1]) * 0.5
				draw.line([(eu[0], eu[1]), (eu[0] - 60, eu[1] + 74)], fill=AMBER, width=2)
				lbl_e_w, _ = _text_size(draw, txt["top_lbl_est"], fonts["small_b"])
				_draw_badge(draw, int(eu[0] - lbl_e_w - 64), int(eu[1] + 64), txt["top_lbl_est"], (20, 24, 32), AMBER, fonts["small_b"])
				draw.line([(tu[0], tu[1]), (tu[0] + 44, tu[1] - 62)], fill=CORAL, width=2)
				_draw_badge(draw, int(tu[0] + 38), int(tu[1] - 96), txt["top_lbl_truth"], (20, 24, 32), CORAL, fonts["small_b"])
				draw.line([(mid_x, mid_y), (mid_x + 76, mid_y + 42)], fill=CORAL, width=2)
				_draw_badge(draw, int(mid_x + 76), int(mid_y + 26), txt["top_lbl_err"].format(err=top_err), CORAL, (255, 255, 255), fonts["small_b"])
				_draw_badge(draw, vx + 22, vy + 22, txt["top_badge_s4"].format(w=est_sz[0] * 1000, h=est_sz[1] * 1000), (20, 24, 32), AMBER, fonts["tiny"])

		# Right panel: 3D point cloud + numeric readout
		_draw_3d_pointcloud_panel(
			draw,
			(1188, 96, 1880, 520),
			txt["top_pc_title"],
			fonts,
			pc_near,
			pc_h,
			float(est_pos[0]),
			float(est_pos[1]),
			az_deg=28.0 + t * 8.0,
			el_deg=32.0,
			stage=stage,
			plane_coef=plane,
			rect_xy=rect_xy,
			z_top=z_top,
			true_xy=true_pos[:2],
		)

		_draw_card(draw, (1188, 544, 1880, 936), fill=CARD, outline=BORDER, radius=16)
		draw.text((1218, 566), txt["top_metrics_title"], font=fonts["h2"], fill=TEXT)
		draw.line([(1218, 608), (1850, 608)], fill=BORDER, width=2)
		fmt_vals = dict(
			tilt=tilt_deg, sr=sr, sf=sf, nr=n_raised, nc=n_comp, nt=n_top,
			sw=est_sz[0] * 1000, sh=est_sz[1] * 1000, yaw=math.degrees(est_yaw),
			err=top_err, ye=yaw_err,
		)
		row_colors = [CYAN, TEXT, EMERALD, TEXT, AMBER, TEXT, CORAL if stage >= 4 else MUTED]
		ry = 626
		for (label, vfmt), col in zip(txt["top_rows"], row_colors):
			val = vfmt.format(**fmt_vals)
			draw.text((1218, ry), label, font=fonts["small"], fill=MUTED)
			vw_t, _ = _text_size(draw, val, fonts["small_b"])
			draw.text((1850 - vw_t, ry), val, font=fonts["small_b"], fill=col)
			ry += 43

		# Footer caption & progress bar
		_draw_card(draw, (40, 960, 1880, 1036), fill=CARD, outline=BORDER, radius=14)
		draw.text((68, 983), captions[stage], font=fonts["body"], fill=TEXT)
		prog = fi / max(1, total_frames - 1)
		draw.rounded_rectangle([40, 1050, 1880, 1059], radius=4, fill=(36, 40, 48))
		draw.rounded_rectangle([40, 1050, max(52, int(40 + 1840 * prog)), 1059], radius=4, fill=AMBER)

		rgb_out = np.array(canvas)
		writer.write_rgb(rgb_out)
		if fi == poster_idx:
			cv2.imwrite(str(png_path), cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR))

	writer.close()
	_verify_mp4(mp4_path, total_frames)


def _draw_cuboid_edges(draw: ImageDraw.ImageDraw, uv_pts, color, width: int = 3, dashed: bool = False):
	edges = [
		(0, 1), (1, 2), (2, 3), (3, 0),
		(4, 5), (5, 6), (6, 7), (7, 4),
		(0, 4), (1, 5), (2, 6), (3, 7),
	]
	for a, b in edges:
		p0, p1 = uv_pts[a], uv_pts[b]
		if not dashed:
			draw.line([(p0[0], p0[1]), (p1[0], p1[1])], fill=color, width=width)
		else:
			dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
			steps = max(2, int(dist / 10))
			for s in range(0, steps, 2):
				t0, t1 = s / steps, min(1.0, (s + 1) / steps)
				draw.line(
					[
						(p0[0] + (p1[0] - p0[0]) * t0, p0[1] + (p1[1] - p0[1]) * t0),
						(p0[0] + (p1[0] - p0[0]) * t1, p0[1] + (p1[1] - p0[1]) * t1),
					],
					fill=color,
					width=width,
				)


def _project_cuboid_simple(xy, yaw, size, top_z, k, w2c, grow=0.0):
	c, s = math.cos(yaw), math.sin(yaw)
	hx, hy = size[0] / 2.0 + grow, size[1] / 2.0 + grow
	pts = []
	for z in (top_z + grow, top_z - size[2]):
		for a, b in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy)):
			pts.append((xy[0] + c * a - s * b, xy[1] + s * a + c * b, z))
	pts = np.asarray(pts, dtype=np.float64)
	c2w = np.linalg.inv(w2c)
	p = pts @ c2w[:3, :3].T + c2w[:3, 3]
	return (p[:, :2] / np.maximum(p[:, 2:3], 1e-5)) @ k[:2, :2].T + k[:2, 2]


def render_wrist_ring_anim(data_dir: Path, out_dir: Path, lang: str):
	fonts = _fonts(lang)
	txt = _copy(lang)
	suffix = "_en" if lang == "en" else ""

	manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
	va = np.load(data_dir / "views.npz")
	views = manifest["views"]
	motion = manifest["motion_frames"]
	n_poses = int(manifest["n_poses"])
	true_xy = np.asarray(manifest["true_pos_m"][:2], dtype=np.float64)
	top_xy = np.asarray(manifest["top_est_pos_m"][:2], dtype=np.float64)
	fused_xy = np.asarray(manifest["fused_xy_m"], dtype=np.float64) if manifest["fused_xy_m"] is not None else None
	size = manifest["est_size_m"]
	top_err = float(manifest["top_err_mm"])
	ring_err = float(manifest["ring_err_mm"]) if manifest["ring_err_mm"] is not None else 0.0
	spread_mm = float(manifest["spread_mm"]) if manifest["spread_mm"] is not None else 0.0
	is_med = manifest["fusion_method"] == "median"
	method_str = txt["ring_method_med"] if is_med else txt["ring_method_lsq"]
	fused_label = txt["ring_stat_fused_med"] if is_med else txt["ring_stat_fused_lsq"]

	frames_dir = data_dir / "frames"
	m_front = [cv2.cvtColor(cv2.imread(str(frames_dir / m["front"])), cv2.COLOR_BGR2RGB) for m in motion]
	m_wrist = [cv2.cvtColor(cv2.imread(str(frames_dir / m["wrist"])), cv2.COLOR_BGR2RGB) for m in motion]
	v_front = [cv2.cvtColor(cv2.imread(str(frames_dir / v["front_file"])), cv2.COLOR_BGR2RGB) for v in views]
	v_wrist = [cv2.cvtColor(cv2.imread(str(frames_dir / v["wrist_file"])), cv2.COLOR_BGR2RGB) for v in views]

	timeline = []
	prev_m = 0
	for k_i, v in enumerate(views):
		end_m = max(prev_m, int(v["motion_end_idx"]) + 1)
		n_sw = 13
		idxs = np.linspace(prev_m, max(prev_m, end_m - 1), n_sw).astype(int) if end_m > prev_m else [0] * n_sw
		for mi in idxs:
			timeline.append(("sweep", k_i, int(mi), 0.0))
		prev_m = end_m
		for hi in range(24):
			timeline.append(("hold", k_i, -1, hi / 23.0))
	for si in range(62):
		timeline.append(("summary", n_poses - 1, -1, si / 61.0))

	total_frames = len(timeline)
	all_dx = [float((top_xy[0] - true_xy[0]) * 1000)]
	all_dy = [float((top_xy[1] - true_xy[1]) * 1000)]
	for v in views:
		if v["accepted"]:
			all_dx.append(float((v["fix_xy"][0] - true_xy[0]) * 1000))
			all_dy.append(float((v["fix_xy"][1] - true_xy[1]) * 1000))
	max_r = max(12.0, max(math.hypot(dx, dy) for dx, dy in zip(all_dx, all_dy)) * 1.25)

	mp4_path = out_dir / f"step3_wrist_ring_localise{suffix}.mp4"
	png_path = out_dir / f"step3_wrist_ring_localise{suffix}.png"
	writer = _AvWriter(mp4_path, crf=21)
	poster_idx = total_frames - 20

	for fi, (phase, k_i, mi, prog_in) in enumerate(timeline):
		canvas = Image.new("RGB", (W, H), BG)
		draw = ImageDraw.Draw(canvas)

		# Header
		draw.text((40, 22), txt["ring_title"], font=fonts["h1"], fill=TEXT)
		tw_t, _ = _text_size(draw, txt["ring_title"], fonts["h1"])
		_draw_badge(draw, 40 + tw_t + 22, 27, "ISAAC RTX + PHYSX", AMBER, BG, fonts["mono_s"])
		completed = (k_i + 1) if (phase == "summary" or (phase == "hold" and prog_in > 0.72)) else k_i
		col_txt = txt["ring_collected"].format(done=completed, n=n_poses)
		cw_b = _text_size(draw, col_txt, fonts["small_b"])[0] + 28
		_draw_badge(draw, 1880 - cw_b, 26, col_txt, CARD_ALT, EMERALD if completed == n_poses else TEXT, fonts["small_b"])

		# Top-left: Isaac RTX front_cam (906x516)
		fx, fy, fw, fh = 40, 94, 906, 518
		_draw_card(draw, (fx, fy, fx + fw, fy + fh), fill=(10, 12, 15), outline=BORDER, radius=16)
		f_img = m_front[mi] if phase == "sweep" else v_front[k_i]
		_paste_rgb(canvas, f_img, fx + 4, fy + 4, fw - 8, fh - 8, radius=13)
		_draw_badge(draw, fx + 20, fy + 18, txt["ring_front_badge"].format(k=k_i + 1, n=n_poses), (16, 18, 24), TEXT, fonts["tiny"])
		if phase == "sweep":
			mt = txt["ring_moving"]
			mw_b = _text_size(draw, mt, fonts["tiny"])[0] + 28
			_draw_badge(draw, fx + fw - mw_b - 20, fy + 18, mt, (16, 18, 24), AMBER, fonts["tiny"])
		else:
			ht = txt["ring_heading"].format(ang=math.degrees(views[k_i]["heading_rad"]))
			hw_b = _text_size(draw, ht, fonts["tiny"])[0] + 28
			_draw_badge(draw, fx + fw - hw_b - 20, fy + 18, ht, (16, 18, 24), CYAN, fonts["tiny"])

		# Top-right: Isaac RTX wrist_cam (906x516)
		wx, wy, ww, wh = 974, 94, 906, 518
		_draw_card(draw, (wx, wy, wx + ww, wy + wh), fill=(10, 12, 15), outline=BORDER, radius=16)
		w_img = (m_wrist[mi] if phase == "sweep" else v_wrist[k_i]).copy()
		if phase in ("hold", "summary"):
			wmask = va[f"win_{k_i:02d}"] > 0
			m_alpha = 0.35 * _ease(min(1.0, prog_in / 0.25)) if phase == "hold" else 0.22
			w_f = w_img.astype(np.float32)
			w_f[wmask] = w_f[wmask] * (1.0 - m_alpha) + np.array([56, 189, 248], dtype=np.float32) * m_alpha
			w_img = w_f.astype(np.uint8)
		sc_w, ox_w, oy_w = _paste_rgb(canvas, w_img, wx + 4, wy + 4, ww - 8, wh - 8, radius=13)

		def to_w(u, v_p):
			return wx + 4 + ox_w + u * sc_w, wy + 4 + oy_w + v_p * sc_w

		if phase == "sweep":
			_draw_badge(draw, wx + 20, wy + 18, txt["ring_wrist_sweep"], (16, 18, 24), TEXT, fonts["tiny"])
		else:
			v = views[k_i]
			k_w = np.asarray(v["k_wrist"], dtype=np.float64)
			w2c = np.asarray(v["w2c_believed"], dtype=np.float64)
			p_uv = np.asarray(v["prior_uv"], dtype=np.float64)
			_draw_cuboid_edges(draw, [to_w(p_uv[i, 0], p_uv[i, 1]) for i in range(8)], CORAL, width=2, dashed=True)
			trace = v["trace"]
			if v["accepted"] and len(trace) > 0:
				t_opt = 1.0 if phase == "summary" else _ease(min(1.0, max(0.0, (prog_in - 0.15) / 0.55)))
				step = trace[min(len(trace) - 1, int(t_opt * (len(trace) - 1)))]
				uv_cur = _project_cuboid_simple(step["xy"], step["yaw"], size, step["top_z"], k_w, w2c)
				is_done = phase == "summary" or prog_in > 0.7
				if is_done:
					uv_band = np.asarray(v["band_uv"], dtype=np.float64)
					_draw_cuboid_edges(draw, [to_w(uv_band[i, 0], uv_band[i, 1]) for i in range(8)], CYAN, width=2, dashed=True)
				col_fit = EMERALD if is_done else AMBER
				_draw_cuboid_edges(draw, [to_w(uv_cur[i, 0], uv_cur[i, 1]) for i in range(8)], col_fit, width=3, dashed=False)
				_draw_badge(draw, wx + 20, wy + 18, txt["ring_fit_badge"].format(c=step["contrast"]), (16, 18, 24), col_fit, fonts["tiny"])
				_draw_badge(draw, wx + 20, wy + wh - 50, txt["ring_legend_fit"] if is_done else txt["ring_legend_opt"], (16, 18, 24), TEXT, fonts["tiny"])
			else:
				_draw_badge(draw, wx + 20, wy + 18, txt["ring_reject_badge"].format(reason=v["reject_reason"]), (16, 18, 24), CORAL, fonts["tiny"])

		# Bottom-left: Convergence plot + ±4 mm inset zoom (906x304)
		px0, py0, pw, ph = 40, 634, 906, 304
		_draw_card(draw, (px0, py0, px0 + pw, py0 + ph), fill=(15, 18, 24), outline=BORDER, radius=16)
		draw.text((px0 + 26, py0 + 16), txt["ring_plot_title"], font=fonts["small_b"], fill=TEXT)

		cx_p, cy_p = px0 + 166, py0 + 172
		pm = 94.0 / max_r
		for r_mm in (10, 20):
			if r_mm > max_r * 1.05:
				continue
			rr = r_mm * pm
			draw.ellipse([cx_p - rr, cy_p - rr, cx_p + rr, cy_p + rr], outline=(48, 56, 70), width=2)
			draw.text((cx_p - 12, cy_p + rr + 2), f"{r_mm}", font=fonts["tiny"], fill=(116, 124, 140))
		draw.line([(cx_p - 104, cy_p), (cx_p + 104, cy_p)], fill=(36, 42, 52), width=1)
		draw.line([(cx_p, cy_p - 100), (cx_p, cy_p + 100)], fill=(36, 42, 52), width=1)

		def to_plot(xy_m):
			return cx_p + (xy_m[0] - true_xy[0]) * 1000 * pm, cy_p - (xy_m[1] - true_xy[1]) * 1000 * pm

		draw.line([(cx_p - 8, cy_p), (cx_p + 8, cy_p)], fill=GOLD, width=3)
		draw.line([(cx_p, cy_p - 8), (cx_p, cy_p + 8)], fill=GOLD, width=3)

		tx_p, ty_p = to_plot(top_xy)
		tx_p = max(px0 + 28, min(px0 + 300, tx_p))
		ty_p = max(py0 + 62, min(py0 + ph - 26, ty_p))
		draw.line([(tx_p - 8, ty_p - 8), (tx_p + 8, ty_p + 8)], fill=CORAL, width=3)
		draw.line([(tx_p - 8, ty_p + 8), (tx_p + 8, ty_p - 8)], fill=CORAL, width=3)

		# Magnified ±4 mm inset
		ix_c, iy_c = px0 + 448, py0 + 172
		ir_px = 96.0
		ipm = ir_px / 4.0
		draw.ellipse([ix_c - ir_px, iy_c - ir_px, ix_c + ir_px, iy_c + ir_px], fill=(18, 22, 30), outline=(70, 82, 104), width=2)
		draw.line([(cx_p + 4 * pm, cy_p - 4 * pm), (ix_c - ir_px * 0.72, iy_c - ir_px * 0.72)], fill=(70, 82, 102), width=1)
		draw.line([(cx_p + 4 * pm, cy_p + 4 * pm), (ix_c - ir_px * 0.72, iy_c + ir_px * 0.72)], fill=(70, 82, 102), width=1)
		for r_mm in (2, 4):
			rr = r_mm * ipm
			draw.ellipse([ix_c - rr, iy_c - rr, ix_c + rr, iy_c + rr], outline=(42, 50, 64), width=1)
		draw.line([(ix_c - ir_px, iy_c), (ix_c + ir_px, iy_c)], fill=(36, 42, 52), width=1)
		draw.line([(ix_c, iy_c - ir_px), (ix_c, iy_c + ir_px)], fill=(36, 42, 52), width=1)
		iw_t, _ = _text_size(draw, txt["ring_inset_title"], fonts["tiny"])
		draw.text((ix_c - iw_t * 0.5, iy_c - ir_px - 26), txt["ring_inset_title"], font=fonts["tiny"], fill=MUTED)
		draw.line([(ix_c - 10, iy_c), (ix_c + 10, iy_c)], fill=GOLD, width=3)
		draw.line([(ix_c, iy_c - 10), (ix_c, iy_c + 10)], fill=GOLD, width=3)

		def to_inset(xy_m):
			return ix_c + (xy_m[0] - true_xy[0]) * 1000 * ipm, iy_c - (xy_m[1] - true_xy[1]) * 1000 * ipm

		fix_pts_in = []
		for j in range(completed):
			vj = views[j]
			if not vj["accepted"]:
				continue
			fx_p, fy_p = to_plot(vj["fix_xy"])
			draw.ellipse([fx_p - 3, fy_p - 3, fx_p + 3, fy_p + 3], fill=CYAN)
			ix_p, iy_p = to_inset(vj["fix_xy"])
			fix_pts_in.append((ix_p, iy_p))
			ang = vj["heading_rad"]
			draw.line([(ix_p - 15 * math.cos(ang), iy_p + 15 * math.sin(ang)), (ix_p, iy_p)], fill=CYAN, width=2)
			r_dot = 8 if (j == completed - 1 and phase != "summary") else 6
			draw.ellipse([ix_p - r_dot, iy_p - r_dot, ix_p + r_dot, iy_p + r_dot], fill=CYAN)

		if len(fix_pts_in) >= 3:
			ring_xy = list(fix_pts_in)
			if len(ring_xy) >= manifest["n_fixes"] and phase == "summary":
				ring_xy.append(ring_xy[0])
			draw.line(ring_xy, fill=(44, 134, 176), width=2)

		if phase == "summary" and fused_xy is not None:
			fx_m, fy_m = to_plot(fused_xy)
			draw.line([(tx_p, ty_p), (fx_m, fy_m)], fill=EMERALD, width=3)
			draw.ellipse([fx_m - 6, fy_m - 6, fx_m + 6, fy_m + 6], fill=EMERALD, outline=BG, width=2)
			imx, imy = to_inset(fused_xy)
			draw.ellipse([imx - 10, imy - 10, imx + 10, imy + 10], fill=EMERALD, outline=BG, width=3)

		lx, ly = px0 + 600, py0 + 64
		legend = [
			(CORAL, txt["ring_leg_top"].format(e=top_err)),
			(CYAN, txt["ring_leg_single"]),
			(GOLD, txt["ring_leg_truth"]),
			(EMERALD, txt["ring_leg_fused"].format(e=ring_err) if phase == "summary" else txt["ring_leg_wait"]),
		]
		for col, lbl in legend:
			draw.ellipse([lx, ly + 6, lx + 14, ly + 20], fill=col)
			draw.text((lx + 24, ly), lbl, font=fonts["tiny"], fill=TEXT)
			ly += 34
		draw.text((lx, ly + 14), txt["ring_leg_note"], font=fonts["tiny"], fill=MUTED)

		# Bottom-right: Per-view error bars + summary numbers (906x304)
		rx0, ry0, rw, rh = 974, 634, 906, 304
		_draw_card(draw, (rx0, ry0, rx0 + rw, ry0 + rh), fill=CARD, outline=BORDER, radius=16)
		draw.text((rx0 + 26, ry0 + 16), txt["ring_bar_title"], font=fonts["small_b"], fill=TEXT)

		bx0, by0, bw_t, bh_t = rx0 + 30, ry0 + 82, 470, 170
		bar_max_mm = max(4.2, max((v.get("fix_err_mm", 0.0) for v in views), default=3.5) * 1.3)
		bar_w = bw_t / max(1, n_poses) - 10
		if phase == "summary":
			ry_line = by0 + bh_t - (ring_err / bar_max_mm) * bh_t
			draw.line([(bx0, ry_line), (bx0 + bw_t, ry_line)], fill=EMERALD, width=3)
			draw.line([(bx0, by0 - 17), (bx0 + 26, by0 - 17)], fill=EMERALD, width=3)
			draw.text((bx0 + 34, by0 - 29), txt["ring_bar_line"].format(e=ring_err), font=fonts["tiny"], fill=EMERALD)
		for j in range(n_poses):
			vj = views[j]
			x_b = bx0 + j * (bar_w + 10)
			if j < completed and vj["accepted"]:
				emm = float(vj["fix_err_mm"])
				bh_px = max(6, (emm / bar_max_mm) * bh_t)
				col_b = CYAN if j != k_i or phase == "summary" else AMBER
				draw.rounded_rectangle([x_b, by0 + bh_t - bh_px, x_b + bar_w, by0 + bh_t], radius=6, fill=col_b)
				et = f"{emm:.1f}"
				et_w, _ = _text_size(draw, et, fonts["tiny"])
				draw.text((x_b + (bar_w - et_w) * 0.5, by0 + bh_t - bh_px - 24), et, font=fonts["tiny"], fill=MUTED)
			elif j < completed:
				draw.rounded_rectangle([x_b, by0 + bh_t - 14, x_b + bar_w, by0 + bh_t], radius=4, fill=CORAL)
				xt_w, _ = _text_size(draw, "×", fonts["small_b"])
				draw.text((x_b + (bar_w - xt_w) * 0.5, by0 + bh_t - 40), "×", font=fonts["small_b"], fill=CORAL)
			else:
				draw.rounded_rectangle([x_b, by0 + bh_t - 6, x_b + bar_w, by0 + bh_t], radius=3, fill=(40, 46, 58))
			jt = str(j + 1)
			jt_w, _ = _text_size(draw, jt, fonts["tiny"])
			draw.text((x_b + (bar_w - jt_w) * 0.5, by0 + bh_t + 8), jt, font=fonts["tiny"], fill=MUTED)

		# Summary stats column
		sx = rx0 + 536
		draw.text((sx, ry0 + 62), txt["ring_stat_top"], font=fonts["tiny"], fill=MUTED)
		draw.text((sx, ry0 + 88), f"{top_err:.1f} mm", font=fonts["big"], fill=CORAL)
		draw.text((sx, ry0 + 162), fused_label, font=fonts["tiny"], fill=MUTED)
		draw.text(
			(sx, ry0 + 188),
			f"{ring_err:.2f} mm" if phase == "summary" else txt["ring_pending"],
			font=fonts["big"] if phase == "summary" else fonts["h2"],
			fill=EMERALD if phase == "summary" else MUTED,
		)
		draw.text((sx, ry0 + 252), txt["ring_spread"].format(s=spread_mm), font=fonts["tiny"], fill=MUTED)

		# Footer caption & progress bar
		_draw_card(draw, (40, 960, 1880, 1036), fill=CARD, outline=BORDER, radius=14)
		if phase == "sweep":
			cap = txt["ring_cap_sweep"].format(k=k_i + 1, n=n_poses)
		elif phase == "hold":
			cap = txt["ring_cap_hold"].format(k=k_i + 1, n=n_poses)
		else:
			cap = txt["ring_cap_sum"].format(nf=manifest["n_fixes"], n=n_poses, m=method_str, te=top_err, re=ring_err)
		draw.text((68, 983), cap, font=fonts["body"], fill=TEXT)
		prog = fi / max(1, total_frames - 1)
		draw.rounded_rectangle([40, 1050, 1880, 1059], radius=4, fill=(36, 40, 48))
		draw.rounded_rectangle([40, 1050, max(52, int(40 + 1840 * prog)), 1059], radius=4, fill=EMERALD if phase == "summary" else AMBER)

		rgb_out = np.array(canvas)
		writer.write_rgb(rgb_out)
		if fi == poster_idx:
			cv2.imwrite(str(png_path), cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR))

	writer.close()
	_verify_mp4(mp4_path, total_frames)


def _draw_alpha_pill(
	canvas: Image.Image,
	x: int,
	y: int,
	text: str,
	bg_rgba: tuple[int, int, int, int],
	fg_rgb: tuple[int, int, int],
	font,
	pad_x: int = 22,
	pad_y: int = 11,
	outline_rgba: tuple[int, int, int, int] | None = None,
	outline_width: int = 2,
) -> int:
	tmp_draw = ImageDraw.Draw(canvas)
	tw, th = _text_size(tmp_draw, text, font)
	bw, bh = tw + 2 * pad_x, th + 2 * pad_y + 6
	overlay = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
	od = ImageDraw.Draw(overlay)
	od.rounded_rectangle(
		[0, 0, bw - 1, bh - 1],
		radius=14,
		fill=bg_rgba,
		outline=outline_rgba,
		width=outline_width if outline_rgba else 0,
	)
	od.text((pad_x, pad_y - 1), text, font=font, fill=(*fg_rgb, 255))
	canvas.paste(overlay, (int(x), int(y)), overlay)
	return bw


def render_wrist_ring_solo_anim(data_dir: Path, out_dir: Path, lang: str):
	"""Standalone 4:3 (1440x1080) wrist-camera 3D cuboid fit video for overview.html."""
	sw, sh = 1440, 1080
	font_pill = _load_font(lang, 34, True)
	txt = _copy(lang)
	suffix = "_en" if lang == "en" else ""

	manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
	va = np.load(data_dir / "views.npz")
	views = manifest["views"]
	motion = manifest["motion_frames"]
	n_poses = int(manifest["n_poses"])
	n_fixes = int(manifest["n_fixes"])
	size = manifest["est_size_m"]
	top_err = float(manifest["top_err_mm"])
	ring_err = float(manifest["ring_err_mm"]) if manifest["ring_err_mm"] is not None else 0.0

	frames_dir = data_dir / "frames"
	m_wrist = [cv2.cvtColor(cv2.imread(str(frames_dir / m["wrist"])), cv2.COLOR_BGR2RGB) for m in motion]
	v_wrist = [cv2.cvtColor(cv2.imread(str(frames_dir / v["wrist_file"])), cv2.COLOR_BGR2RGB) for v in views]

	timeline = []
	prev_m = 0
	for k_i, v in enumerate(views):
		end_m = max(prev_m, int(v["motion_end_idx"]) + 1)
		n_sw = 13
		idxs = np.linspace(prev_m, max(prev_m, end_m - 1), n_sw).astype(int) if end_m > prev_m else [0] * n_sw
		for mi in idxs:
			timeline.append(("sweep", k_i, int(mi), 0.0))
		prev_m = end_m
		for hi in range(24):
			timeline.append(("hold", k_i, -1, hi / 23.0))
	for si in range(62):
		timeline.append(("summary", n_poses - 1, -1, si / 61.0))

	total_frames = len(timeline)
	mp4_path = out_dir / f"step3_wrist_ring_solo{suffix}.mp4"
	png_path = out_dir / f"step3_wrist_ring_solo{suffix}.png"
	writer = _AvWriter(mp4_path, w=sw, h=sh, fps=FPS, crf=21)
	poster_idx = total_frames - 20

	src_h, src_w = v_wrist[0].shape[:2]
	sx, sy = sw / src_w, sh / src_h

	def to_solo(u: float, v_p: float) -> tuple[float, float]:
		return u * sx, v_p * sy

	for fi, (phase, k_i, mi, prog_in) in enumerate(timeline):
		w_img = (m_wrist[mi] if phase == "sweep" else v_wrist[k_i]).copy()
		if phase in ("hold", "summary"):
			wmask = va[f"win_{k_i:02d}"] > 0
			m_alpha = 0.35 * _ease(min(1.0, prog_in / 0.25)) if phase == "hold" else 0.22
			w_f = w_img.astype(np.float32)
			w_f[wmask] = w_f[wmask] * (1.0 - m_alpha) + np.array([56, 189, 248], dtype=np.float32) * m_alpha
			w_img = w_f.astype(np.uint8)

		up = _upscale_sharp(w_img, sw, sh)
		canvas = Image.fromarray(up)
		draw = ImageDraw.Draw(canvas)

		if phase == "sweep":
			_draw_alpha_pill(
				canvas, 28, 24,
				txt["solo_sweep_badge"].format(k=k_i + 1, n=n_poses),
				(14, 18, 24, 212), TEXT, font_pill,
			)
		else:
			v = views[k_i]
			k_w = np.asarray(v["k_wrist"], dtype=np.float64)
			w2c = np.asarray(v["w2c_believed"], dtype=np.float64)
			p_uv = np.asarray(v["prior_uv"], dtype=np.float64)
			_draw_cuboid_edges(draw, [to_solo(p_uv[i, 0], p_uv[i, 1]) for i in range(8)], CORAL, width=4, dashed=True)
			trace = v["trace"]
			if v["accepted"] and len(trace) > 0:
				t_opt = 1.0 if phase == "summary" else _ease(min(1.0, max(0.0, (prog_in - 0.15) / 0.55)))
				step = trace[min(len(trace) - 1, int(t_opt * (len(trace) - 1)))]
				uv_cur = _project_cuboid_simple(step["xy"], step["yaw"], size, step["top_z"], k_w, w2c)
				is_done = phase == "summary" or prog_in > 0.7
				if is_done:
					uv_band = np.asarray(v["band_uv"], dtype=np.float64)
					_draw_cuboid_edges(draw, [to_solo(uv_band[i, 0], uv_band[i, 1]) for i in range(8)], CYAN, width=4, dashed=True)
				col_fit = EMERALD if is_done else AMBER
				_draw_cuboid_edges(draw, [to_solo(uv_cur[i, 0], uv_cur[i, 1]) for i in range(8)], col_fit, width=6, dashed=False)
				_draw_alpha_pill(
					canvas, 28, 24,
					txt["solo_fit_badge"].format(k=k_i + 1, n=n_poses, c=step["contrast"]),
					(14, 18, 24, 212), col_fit, font_pill,
				)
				_draw_alpha_pill(
					canvas, 28, sh - 88,
					txt["solo_leg_fit"] if is_done else txt["solo_leg_opt"],
					(14, 18, 24, 208), TEXT, font_pill,
				)
			else:
				_draw_alpha_pill(
					canvas, 28, 24,
					txt["solo_reject_badge"].format(k=k_i + 1, n=n_poses, reason=v["reject_reason"]),
					(14, 18, 24, 218), CORAL, font_pill,
					outline_rgba=(*CORAL, 160),
				)

			if phase == "summary":
				fused_txt = txt["solo_fused_badge"].format(nf=n_fixes, n=n_poses, te=top_err, re=ring_err)
				tw_f, _ = _text_size(draw, fused_txt, font_pill)
				bw_f = tw_f + 44
				_draw_alpha_pill(
					canvas, sw - 28 - bw_f, 24,
					fused_txt,
					(14, 24, 22, 224), EMERALD, font_pill,
					outline_rgba=(*EMERALD, 185),
				)

		# Subtle 8 px progress bar along bottom edge
		prog = fi / max(1, total_frames - 1)
		draw.rectangle([0, sh - 8, sw, sh], fill=(20, 24, 30))
		draw.rectangle([0, sh - 8, max(8, int(sw * prog)), sh], fill=EMERALD if phase == "summary" else AMBER)

		rgb_out = np.array(canvas)
		writer.write_rgb(rgb_out)
		if fi == poster_idx:
			cv2.imwrite(str(png_path), cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR))

	writer.close()
	_verify_mp4(mp4_path, total_frames)


def main() -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--data", type=Path, default=DATA_DIR)
	ap.add_argument("--out", type=Path, default=OUT_DIR)
	ap.add_argument("--lang", choices=("zh", "en", "both"), default="both")
	ap.add_argument("--only", choices=("all", "top", "ring", "solo"), default="all")
	args = ap.parse_args()
	args.out.mkdir(parents=True, exist_ok=True)
	langs = ("zh", "en") if args.lang == "both" else (args.lang,)
	for lang in langs:
		print(f"[render-hd] rendering ({lang}, only={args.only}) ...", flush=True)
		if args.only in ("all", "top"):
			render_top_depth_anim(args.data, args.out, lang)
		if args.only in ("all", "ring"):
			render_wrist_ring_anim(args.data, args.out, lang)
		if args.only in ("all", "solo"):
			render_wrist_ring_solo_anim(args.data, args.out, lang)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

"""Generate a LinkedIn-ready 1280x720 60fps wipe-comparison MP4 from the 4 showcase images.

Sequence (matching sim.html's left=Appearance / right=Collision shapes layout):
  1. MuJoCo: starts on 3D Appearance, constant-speed slider sweeps right -> left to reveal Collision shapes.
  2. Smooth cross-dissolve to Isaac Sim 3D Appearance.
  3. Isaac Sim: constant-speed slider sweeps right -> left to reveal Collision shapes.
  4. Smooth loop cross-dissolve back to MuJoCo 3D Appearance.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
MEDIA_DIR = ROOT / "showcase" / "media"
DEFAULT_OUT = ROOT / "results" / "linkedin" / "armigo_dual_engine_wipe.mp4"

W, H = 1280, 720
FPS = 60

FONT_SEMIBOLD = Path("C:/Windows/Fonts/seguisb.ttf")
FONT_REGULAR = Path("C:/Windows/Fonts/segoeui.ttf")

# ARMIGO showcase palette (dark glass pill + warm off-white text + yellow accent dot)
BG_DARK = (15, 16, 18)
TEXT_LIGHT = (243, 242, 238)
TEXT_DARK = (15, 16, 18)
ACCENT_YELLOW = (242, 206, 58)
ACCENT_GREEN = (118, 185, 0)  # subtle NVIDIA/Isaac cue

SCALE = 2  # 2x supersampling for crisp anti-aliased pills, divider & chevrons


def _load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
	if path.exists():
		return ImageFont.truetype(str(path), size)
	return ImageFont.load_default()


def _smoothstep(t: float) -> float:
	t = max(0.0, min(1.0, t))
	return t * t * (3.0 - 2.0 * t)


def _load_rgb(name: str) -> np.ndarray:
	img = Image.open(MEDIA_DIR / name).convert("RGB")
	if img.size != (W, H):
		img = img.resize((W, H), Image.Resampling.LANCZOS)
	return np.asarray(img, dtype=np.float32)


def _make_pill_rgba(
	text: str,
	font_size: int = 18,
	dot_rgb: tuple[int, int, int] | None = None,
	bg_alpha: int = 212,
	pad_x: int = 18,
	pad_y: int = 9,
	bold: bool = True,
	text_alpha: int = 255,
) -> Image.Image:
	"""Render a crisp 2x supersampled rounded pill as RGBA PIL image."""
	s = SCALE
	font = _load_font(FONT_SEMIBOLD if bold else FONT_REGULAR, font_size * s)
	tmp = Image.new("RGBA", (1, 1))
	draw = ImageDraw.Draw(tmp)
	bbox = draw.textbbox((0, 0), text, font=font)
	tw = bbox[2] - bbox[0]
	th = bbox[3] - bbox[1]

	dot_d = (8 * s) if dot_rgb is not None else 0
	dot_gap = (9 * s) if dot_rgb is not None else 0
	pw = tw + dot_d + dot_gap + pad_x * 2 * s
	ph = th + pad_y * 2 * s + 2 * s

	img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
	d = ImageDraw.Draw(img)
	# Subtle light inner border like sim.html glass pills
	d.rounded_rectangle(
		(0, 0, pw - 1, ph - 1),
		radius=ph // 2,
		fill=(*BG_DARK, bg_alpha),
		outline=(255, 255, 255, 34),
		width=s,
	)

	cx = pad_x * s
	if dot_rgb is not None:
		dy = (ph - dot_d) // 2
		d.ellipse((cx, dy, cx + dot_d, dy + dot_d), fill=(*dot_rgb, 255))
		cx += dot_d + dot_gap

	tx = cx - bbox[0]
	ty = (ph - th) // 2 - bbox[1]
	d.text((tx, ty), text, font=font, fill=(*TEXT_LIGHT, text_alpha))

	return img.resize((pw // s, ph // s), Image.Resampling.LANCZOS)


def _make_handle_rgba(width: int = 48, height: int = 38) -> Image.Image:
	"""Render the centered rounded wipe handle with < > chevrons (2x supersampled)."""
	s = SCALE
	pad = 12  # room for soft drop shadow
	sw, sh = (width + pad * 2) * s, (height + pad * 2) * s
	img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
	d = ImageDraw.Draw(img)

	x0, y0 = pad * s, pad * s
	x1, y1 = (pad + width) * s, (pad + height) * s
	rad = int(12 * s)

	# Layered soft shadow
	for off, alpha in ((5 * s, 28), (3 * s, 40), (1 * s, 50)):
		d.rounded_rectangle(
			(x0 - off // 3, y0 + off // 2, x1 + off // 3, y1 + off // 2 + off // 3),
			radius=rad + off // 4,
			fill=(0, 0, 0, alpha),
		)

	# Solid warm off-white pill body
	d.rounded_rectangle(
		(x0, y0, x1, y1),
		radius=rad,
		fill=(*TEXT_LIGHT, 252),
		outline=(15, 16, 18, 45),
		width=s,
	)

	# Crisp < and > chevrons
	mid_y = (y0 + y1) / 2.0
	mid_x = (x0 + x1) / 2.0
	cw = 6 * s
	ch = 6.5 * s
	gap = 6.5 * s
	lw = int(2.6 * s)

	left_pts = [
		(mid_x - gap, mid_y - ch),
		(mid_x - gap - cw, mid_y),
		(mid_x - gap, mid_y + ch),
	]
	right_pts = [
		(mid_x + gap, mid_y - ch),
		(mid_x + gap + cw, mid_y),
		(mid_x + gap, mid_y + ch),
	]
	d.line(left_pts, fill=(*TEXT_DARK, 240), width=lw, joint="curve")
	d.line(right_pts, fill=(*TEXT_DARK, 240), width=lw, joint="curve")

	return img.resize((sw // s, sh // s), Image.Resampling.LANCZOS)


def _alpha_composite_np(dst: np.ndarray, overlay_rgba: Image.Image, x: int, y: int, opacity: float = 1.0) -> None:
	"""Alpha-blend an RGBA PIL image onto float32 RGB dst in place."""
	if opacity <= 0.002:
		return
	ov = np.asarray(overlay_rgba, dtype=np.float32)
	oh, ow = ov.shape[:2]

	x0 = max(0, x)
	y0 = max(0, y)
	x1 = min(W, x + ow)
	y1 = min(H, y + oh)
	if x0 >= x1 or y0 >= y1:
		return

	sub_ov = ov[y0 - y : y1 - y, x0 - x : x1 - x]
	alpha = (sub_ov[..., 3:4] / 255.0) * float(opacity)
	dst[y0:y1, x0:x1] = dst[y0:y1, x0:x1] * (1.0 - alpha) + sub_ov[..., :3] * alpha


def _draw_slider(frame: np.ndarray, split_x: float, handle: Image.Image, opacity: float = 1.0) -> None:
	"""Draw crisp anti-aliased vertical divider line with soft shadow and centered handle."""
	if opacity <= 0.002:
		return
	if split_x < -40 or split_x > W + 40:
		return

	xs = np.arange(W, dtype=np.float32)
	dist = np.abs(xs - float(split_x))

	# Soft dark edge shadow flanking the divider line
	shadow_a = np.exp(-((dist / 3.2) ** 2)) * 0.28 * opacity
	frame *= 1.0 - shadow_a[None, :, None]

	# Crisp 2 px warm-white line with anti-aliased edges
	line_a = np.clip(1.35 - dist, 0.0, 1.0) * 0.94 * opacity
	line_col = np.array(TEXT_LIGHT, dtype=np.float32).reshape(1, 1, 3)
	frame[:] = frame * (1.0 - line_a[None, :, None]) + line_col * line_a[None, :, None]

	hw, hh = handle.size
	hx = int(round(split_x - hw / 2.0))
	hy = int(round(H / 2.0 - hh / 2.0))
	_alpha_composite_np(frame, handle, hx, hy, opacity=opacity)


def _compose_wipe_frame(left_img: np.ndarray, right_img: np.ndarray, split_x: float) -> np.ndarray:
	"""Sub-pixel anti-aliased horizontal wipe: left_img on [0, split_x), right_img on [split_x, W)."""
	if split_x <= 0.0:
		return right_img.copy()
	if split_x >= float(W):
		return left_img.copy()
	xs = np.arange(W, dtype=np.float32)
	mask = np.clip(float(split_x) - xs, 0.0, 1.0)[None, :, None]
	return left_img * mask + right_img * (1.0 - mask)


def _find_ffmpeg() -> str:
	exe = shutil.which("ffmpeg")
	if not exe:
		raise RuntimeError("ffmpeg not found on PATH.")
	return exe


def render_video(out_path: Path) -> None:
	mj_vis = _load_rgb("sim_mujoco_visual.png")
	mj_mesh = _load_rgb("sim_mujoco_mesh.png")
	is_vis = _load_rgb("sim_isaac_visual.png")
	is_mesh = _load_rgb("sim_isaac_mesh.png")

	# Pre-render crisp UI overlays
	pill_left = _make_pill_rgba("Appearance", font_size=16, bg_alpha=210, pad_x=16, pad_y=8)
	pill_right = _make_pill_rgba("Collision shapes", font_size=16, bg_alpha=210, pad_x=16, pad_y=8)
	pill_mj = _make_pill_rgba("MuJoCo", font_size=17, dot_rgb=ACCENT_YELLOW, bg_alpha=225, pad_x=18, pad_y=8)
	pill_is = _make_pill_rgba("Isaac Sim · PhysX", font_size=17, dot_rgb=ACCENT_GREEN, bg_alpha=225, pad_x=18, pad_y=8)
	pill_brand = _make_pill_rgba(
		"ARMIGO · SO-101 Digital Twin",
		font_size=13,
		bg_alpha=145,
		pad_x=13,
		pad_y=6,
		bold=False,
		text_alpha=215,
	)
	handle = _make_handle_rgba(width=48, height=36)

	margin = 24
	y_top = 22
	lx = margin
	rx = W - margin - pill_right.width
	bx = margin
	by = H - 20 - pill_brand.height

	# Timeline (seconds)
	hold_start = 0.6
	sweep_dur = 3.6  # exact constant speed across 1280 px (~355 px/s)
	hold_end = 0.8
	dissolve = 0.5

	n_hold_start = round(hold_start * FPS)
	n_sweep = round(sweep_dur * FPS)
	n_hold_end = round(hold_end * FPS)
	n_dissolve = round(dissolve * FPS)

	out_path.parent.mkdir(parents=True, exist_ok=True)
	ffmpeg = _find_ffmpeg()
	cmd = [
		ffmpeg,
		"-y",
		"-f", "rawvideo",
		"-vcodec", "rawvideo",
		"-pix_fmt", "rgb24",
		"-s", f"{W}x{H}",
		"-r", str(FPS),
		"-i", "-",
		"-an",
		"-c:v", "libx264",
		"-preset", "slow",
		"-crf", "16",
		"-pix_fmt", "yuv420p",
		"-profile:v", "high",
		"-movflags", "+faststart",
		str(out_path),
	]

	proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
	assert proc.stdin is not None
	total_frames = 0

	def _write(frame: np.ndarray) -> None:
		nonlocal total_frames
		buf = np.clip(np.round(frame), 0, 255).astype(np.uint8)
		proc.stdin.write(buf.tobytes())
		total_frames += 1

	def _draw_chrome(
		frame: np.ndarray,
		split_x: float,
		engine_pill: Image.Image,
		left_op: float,
		right_op: float,
		slider_op: float,
		brand_op: float = 1.0,
		engine_op: float = 1.0,
	) -> None:
		_draw_slider(frame, split_x, handle, opacity=slider_op)
		_alpha_composite_np(frame, pill_left, lx, y_top, opacity=left_op)
		_alpha_composite_np(frame, pill_right, rx, y_top, opacity=right_op)
		ex = (W - engine_pill.width) // 2
		_alpha_composite_np(frame, engine_pill, ex, y_top, opacity=engine_op)
		_alpha_composite_np(frame, pill_brand, bx, by, opacity=brand_op)

	def _emit_engine_scene(vis_img: np.ndarray, mesh_img: np.ndarray, engine_pill: Image.Image) -> None:
		# 1. Start hold on full 3D Appearance (slider tucked cleanly near x=W and fading in)
		for i in range(n_hold_start):
			frame = vis_img.copy()
			t = i / max(1, n_hold_start - 1)
			sl_op = _smoothstep((t - 0.35) / 0.65)
			_draw_chrome(frame, float(W), engine_pill, left_op=1.0, right_op=0.0, slider_op=sl_op)
			_write(frame)

		# 2. Constant-speed sweep right -> left (revealing Collision shapes on the right)
		for i in range(n_sweep):
			frac = i / max(1, n_sweep - 1)
			split_x = (1.0 - frac) * float(W)
			frame = _compose_wipe_frame(vis_img, mesh_img, split_x)
			# Gently retire "Appearance" as left edge shrinks; reveal "Collision shapes" as right edge widens
			left_op = _smoothstep((split_x - 36.0) / 110.0)
			right_op = _smoothstep((W - split_x - 36.0) / 120.0)
			_draw_chrome(frame, split_x, engine_pill, left_op=left_op, right_op=right_op, slider_op=1.0)
			_write(frame)

		# 3. End hold on full Collision shapes (slider smoothly fades out at left edge)
		for i in range(n_hold_end):
			frame = mesh_img.copy()
			t = i / max(1, n_hold_end - 1)
			sl_op = 1.0 - _smoothstep(t / 0.45)
			_draw_chrome(frame, 0.0, engine_pill, left_op=0.0, right_op=1.0, slider_op=sl_op)
			_write(frame)

	def _emit_dissolve(
		src_img: np.ndarray,
		src_pill: Image.Image,
		dst_img: np.ndarray,
		dst_pill: Image.Image,
	) -> None:
		for i in range(n_dissolve):
			t = i / max(1, n_dissolve - 1)
			u = _smoothstep(t)
			frame = src_img * (1.0 - u) + dst_img * u
			_alpha_composite_np(frame, pill_right, rx, y_top, opacity=1.0 - u)
			_alpha_composite_np(frame, pill_left, lx, y_top, opacity=u)
			# Sequential fade avoids overlapping engine pill labels mid-dissolve
			src_op = 1.0 - _smoothstep(t / 0.45)
			dst_op = _smoothstep((t - 0.55) / 0.45)
			_alpha_composite_np(frame, src_pill, (W - src_pill.width) // 2, y_top, opacity=src_op)
			_alpha_composite_np(frame, dst_pill, (W - dst_pill.width) // 2, y_top, opacity=dst_op)
			_alpha_composite_np(frame, pill_brand, bx, by, opacity=1.0)
			_write(frame)

	# Scene 1: MuJoCo (3D Appearance -> right-to-left wipe -> Collision shapes)
	_emit_engine_scene(mj_vis, mj_mesh, pill_mj)
	# Cross-dissolve MuJoCo Collision shapes -> Isaac 3D Appearance
	_emit_dissolve(mj_mesh, pill_mj, is_vis, pill_is)
	# Scene 2: Isaac Sim (3D Appearance -> right-to-left wipe -> Collision shapes)
	_emit_engine_scene(is_vis, is_mesh, pill_is)
	# Seamless loop cross-dissolve Isaac Collision shapes -> MuJoCo 3D Appearance
	_emit_dissolve(is_mesh, pill_is, mj_vis, pill_mj)

	proc.stdin.close()
	stderr = proc.stderr.read().decode("utf-8", errors="replace")
	ret = proc.wait()
	if ret != 0:
		raise RuntimeError(f"ffmpeg failed (exit {ret}):\n{stderr}")

	size_mb = out_path.stat().st_size / (1024 * 1024)
	print(f"Saved {out_path} ({W}x{H}, {FPS}fps, {total_frames} frames, {total_frames / FPS:.2f}s, {size_mb:.2f} MB)")


def main() -> None:
	ap = argparse.ArgumentParser(description="Render LinkedIn wipe comparison video.")
	ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
	args = ap.parse_args()
	render_video(args.out)


if __name__ == "__main__":
	main()

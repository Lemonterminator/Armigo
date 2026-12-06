"""Post-hoc sensitivity of the M3 sealed results (NOT preregistered; asked for by the user 2026-11-30).

S0 as registered. S1: layouts whose perception prefix failed (BRICK_NOT_FOUND before any grasp, in either arm) leave
the denominator. S2: S1 plus a relaxed hold criterion for trials that end without the handoff-v1 stable hand-off:
the brick is held in the gripper at the end (truth: lifted >= 20 mm above its rest height, within 15 mm of the TCP
height, tilt < 30 deg). handoff-v1 needs >= 48 mm carry height; some held bricks end lower.

	python scripts/vla/final_sensitivity.py F:/scratch/speedacc/final results/act_grasp_speedacc_2026-11-29/final
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_stats import newcombe_paired

REST_Z = 0.0096


def held_relaxed(s: dict | None) -> bool:
	if not s or s.get("brick_xyz") is None or s.get("tcp_xyz") is None:
		return False
	bz, tz = s["brick_xyz"][2], s["tcp_xyz"][2]
	return bz - REST_Z >= 0.020 and abs(bz - tz) <= 0.015 and (s.get("tilt_deg") or 0) < 30


def ok(r: dict, level: int, overall: bool) -> bool:
	f = r.get("first") or {}
	if f.get("stable") or (level >= 2 and held_relaxed(f) and r.get("recovery") == "undetected"):
		return True
	if not overall:
		return False
	rec = r.get("recovery")
	return isinstance(rec, dict) and (rec.get("stable") or (level >= 2 and held_relaxed(rec)))


def main(argv: list[str]) -> int:
	raw, res = Path(argv[0]), Path(argv[1])
	out: dict = {}
	for eng in ("mujoco", "isaac-soft", "isaac-rigid"):
		for cond in ("static", "bias", "shift"):
			try:
				c, s = (
					{
						r["seed"]: r
						for r in map(json.loads, (raw / eng / cond / a / "results.jsonl").open(encoding="utf-8"))
					}
					for a in ("candidate", "script")
				)
			except FileNotFoundError:
				continue
			for level in (0, 1, 2):
				seeds = sorted(set(c) & set(s))
				if level >= 1:
					seeds = [k for k in seeds if not (c[k].get("prefix_error") or s[k].get("prefix_error"))]
				for overall in (False, True):
					a = [ok(c[k], level, overall) for k in seeds]
					b = [ok(s[k], level, overall) for k in seeds]
					n11 = sum(x and y for x, y in zip(a, b, strict=True))
					n10 = sum(x and not y for x, y in zip(a, b, strict=True))
					n01 = sum(y and not x for x, y in zip(a, b, strict=True))
					d, lo, hi = newcombe_paired(n11, n10, n01, len(seeds) - n11 - n10 - n01)
					key = f"{eng}/{cond}/S{level}/{'overall' if overall else 'first'}"
					out[key] = {
						"n": len(seeds),
						"candidate": sum(a),
						"script": sum(b),
						"diff": round(d, 4),
						"ci95": [round(lo, 4), round(hi, 4)],
					}
	(res / "sensitivity_posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
	for k, v in out.items():
		print(k, v)
	return 0


if __name__ == "__main__":
	raise SystemExit(main(sys.argv[1:]))

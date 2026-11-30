"""RL round 2026-11-30 dev comparison: each RL checkpoint vs r1 (and vs the script) on the same layouts.

Reads F:/scratch/rl/dev/<arm>/<condition>/candidate/results.jsonl (scripts/vla/final_m3.py, run_dev_eval.sh) and the
script rows; paired first stable hand-off (Newcombe, 95 %), overall with one scripted retry, median hand-off frames and
the paired time ratio vs r1, failure types (tipped = tilt > 10 deg).

	python scripts/vla/rl_dev_compare.py F:/scratch/rl/dev results/act_grasp_rl_ppo_2026-11-30/dev/compare.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_stats import load, paired, time_ratio


def _ok(r):
	return bool((r.get("first") or {}).get("stable"))


def _frames(r):
	f = r.get("first") or {}
	return f.get("handoff_frames") if f.get("stable") else None


def main(argv: list[str]) -> int:
	raw, out = Path(argv[0]), Path(argv[1])
	arms = [a for a in ("r1", "ppo", "grpo") if (raw / a).exists()]
	rng = np.random.default_rng(20261130)
	res: dict = {}
	for cond in ("static", "bias", "shift"):
		data = {a: load(raw / a, cond, "candidate") for a in arms}
		data["script"] = load(raw / "script", cond, "script")
		data = {a: d for a, d in data.items() if len(d) == len(data["script"])}  # finished arms only
		seeds = sorted(set.intersection(*(set(d) for d in data.values() if d)))
		cs: dict = {"n": len(seeds)}
		for a, d in data.items():
			rows = [d[k] for k in seeds]
			fails = [r for r in rows if not _ok(r)]
			fr = [x for x in (_frames(r) for r in rows) if x is not None]
			cs[a] = {
				"first": sum(_ok(r) for r in rows),
				"overall": sum(bool(r.get("overall")) for r in rows),
				"median_frames": float(np.median(fr)) if fr else None,
				"fail_types": dict(Counter(r.get("prefix_error") or (r.get("first") or {}).get("error") for r in fails)),
				"tipped": sum(((r.get("first") or {}).get("tilt_deg") or 0) > 10 for r in fails),
			}
		for a in [x for x in arms if x != "r1"] + ["script"]:
			if a not in data or "r1" not in data:
				continue
			x, y = data[a], data["r1"]
			cs[f"{a}_vs_r1"] = {
				"first": paired([_ok(x[k]) for k in seeds], [_ok(y[k]) for k in seeds]),
				"time": time_ratio([_frames(x[k]) for k in seeds], [_frames(y[k]) for k in seeds], rng),
			}
		res[cond] = cs
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(res, indent=1), encoding="utf-8")
	for cond, cs in res.items():
		line = " | ".join(
			f"{a} {cs[a]['first']}/{cs['n']} (ovr {cs[a]['overall']}, med {cs[a]['median_frames']})"
			for a in [x for x in arms if x in cs] + ["script"]
		)
		print(f"{cond}: {line}")
		for k in [k for k in cs if k.endswith("_vs_r1")]:
			p, t = cs[k]["first"], cs[k]["time"] or {}
			print(f"   {k}: diff {p['diff']:+.4f} ci95 {p['ci95']} p={p['mcnemar_p']:.3g} time ratio {t.get('median_ratio')}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main(sys.argv[1:]))

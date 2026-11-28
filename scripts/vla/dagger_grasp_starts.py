"""DAgger start states for the grasp-only ACT: arm states the student reached in its own grasp attempts.

Reads student rollouts written by ``scripts/vla/eval_act_grasp.py`` (``<arm>/results.jsonl`` and
``<arm>/case-<seed>/``) and picks, per case, a few measured arm states inside the student's grasp segment from
before its jaws start to close (the brick is still where the layout put it). ``reverse_grasp_demos.py --start
student --start-file`` then records an expert grasp from each of them: the expert's labels on the states the student
actually visits, which the reverse demos (ready / near-hover starts) do not cover.

	python scripts/vla/dagger_grasp_starts.py --rollouts C:/scratch/reverse-act/dagger-r1/rollouts/act-... \
		--out C:/scratch/reverse-act/dagger-r1/starts.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OPEN_DROP = 0.08  # the student starts closing when its gripper command drops this far below the segment's maximum
# Picks, as offsets from the closing frame (frames before it); "mid" is halfway between segment start and closing.
LATE_OFFSETS = {"c": 0, "l": 15, "l2": 30}


def case_starts(case_dir: Path, seed: int, min_frames: int = 10) -> tuple[list[dict], dict]:
	ev = [json.loads(line) for line in (case_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
	segs = [e for e in ev if e.get("kind") == "segment" and e.get("segment_kind") == "grasp"]
	if not segs:
		return [], {"seed": seed, "skip": "no_grasp_segment"}
	f0 = int(segs[0]["frame"])
	end = next(
		(int(e["frame"]) for e in ev if e.get("kind") == "segment_end" and e.get("id") == segs[0].get("id")), None
	)
	a = np.load(case_dir / "branch-0" / "actions.npz")
	q, cmd = a["state_f64"], a["action_f64"][:, 5]
	stop = len(q) if end is None else min(end, len(q))
	g = cmd[f0:stop]
	if len(g) < min_frames:
		return [], {"seed": seed, "skip": "short_segment"}
	closing = np.nonzero(g < np.maximum.accumulate(g) - OPEN_DROP)[0]
	fc = f0 + (int(closing[0]) if len(closing) else len(g) - 1)
	picks = {tag: fc - off for tag, off in LATE_OFFSETS.items()}
	picks["m"] = f0 + (fc - f0) // 2
	out = []
	for tag, f in picks.items():
		if f - f0 < min_frames:  # too close to the segment start: the ready / near starts already cover it
			continue
		out.append({"seed": seed, "tag": tag, "frame": int(f), "segment_frame": int(f - f0), "q": q[f].tolist()})
	return out, {"seed": seed, "grasp_start": f0, "close_frame": fc, "picks": len(out)}


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--rollouts", type=Path, nargs="+", required=True, help="student arm dirs of eval_act_grasp.py")
	ap.add_argument("--out", type=Path, required=True)
	a = ap.parse_args(argv)
	starts, notes = [], []
	for arm in a.rollouts:
		for line in (arm / "results.jsonl").read_text(encoding="utf-8").splitlines():
			r = json.loads(line)
			seed = int(r["case"][0])
			if r["case"][3].get("split") != "train":
				raise SystemExit(f"seed {seed}: not a train-split case ({r['case'][3]}); DAgger only labels train layouts")
			s, note = case_starts(arm / f"case-{seed}", seed)
			starts += s
			notes.append({**note, "lifted": bool(r["lifted"])})
	a.out.parent.mkdir(parents=True, exist_ok=True)
	a.out.write_text(json.dumps(starts, indent=1) + "\n", encoding="utf-8")
	print(f"{len(starts)} starts from {len(notes)} cases ({sum(n.get('picks', 0) > 0 for n in notes)} with any)")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

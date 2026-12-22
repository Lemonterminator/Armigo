"""Draft audit verdicts from the brick time series, for a human to confirm in the 3D replay.

Usage:
	python scripts/experiments/audit_draft.py \\
		--scores <runs>/reports/<batch>/scores.jsonl \\
		--runs-root <runs>/runs \\
		--out <runs>/reports/<batch>/audit-draft \\
		[--audit <runs>/reports/<batch>/audit/reviews.sqlite] [--llm http://127.0.0.1:8038/v1] [--all]

By default only episodes the agent called failed or that failed physically are drafted (``--all`` drafts every one).
Writes ``drafts.jsonl`` (events + rule draft + optional LLM draft) and ``drafts.md`` (one row per episode with the
frames worth looking at). With ``--audit`` the latest human verdict of each episode is put next to the draft and the
agreement on ``root_cause`` is counted. Nothing is written to the audit database.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.experiments import audit_events
from digital_twin_armigo.experiments.contract import ROOT_CAUSES

VIEWER = "http://127.0.0.1:8767/#"
MECHANISM_CHOICES = [
	"calibration_drift",
	"brick_pose_error",
	"brick_yaw_error",
	"bowl_pose_error",
	"view_belief_error",
	"brick_toppled",
	"none",
]
LLM_SCHEMA = {
	"type": "object",
	"properties": {
		"root_cause": {"type": "string", "enum": list(ROOT_CAUSES)},
		"mechanism": {"type": "string", "enum": MECHANISM_CHOICES},
		"confidence": {"type": "string", "enum": ["high", "medium", "low"]},
		"note": {"type": "string"},
	},
	"required": ["root_cause", "mechanism", "confidence", "note"],
	"additionalProperties": False,
}
LLM_SYSTEM = (
	"你是机械臂分拣实验的审计员。给你一个回合里积木的物理事件（来自仿真时间序列）和机器人自报的故障。"
	"判断失败的根因和机制。root_cause 只能从给定枚举里选；物理上分拣成功的回合 root_cause 为 none。"
	"抓取时把积木碰翻或弹飞，机制用 brick_toppled；纯粹没夹住且感知位置误差大，用 brick_pose_error。"
	"note 用一两句中文说明依据，并写出关键帧号。只输出 JSON。"
)


def traj_id(path: str, runs_root: Path) -> str:
	try:
		return Path(path).resolve().relative_to(runs_root.resolve()).as_posix()
	except ValueError:
		return Path(path).as_posix()


def wanted(row: dict, all_rows: bool) -> bool:
	if all_rows:
		return True
	verdict = row.get("verdict_final_cycle") or row.get("verdict")
	return row.get("physical_success") is False or verdict not in ("SUCCESS", None)


def llm_draft(client, ev: dict) -> dict:
	slim = {k: ev[k] for k in ev if k != "path"}
	result = client.chat(
		[{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": json.dumps(slim, ensure_ascii=False)}],
		json_schema=LLM_SCHEMA,
	)
	return json.loads(result.content)


def human_verdicts(audit_path: Path | None) -> dict[str, dict]:
	if audit_path is None or not audit_path.is_file():
		return {}
	from digital_twin_armigo.inventory import audit

	return audit.latest_all(audit_path)


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--scores", type=Path, required=True)
	ap.add_argument("--runs-root", type=Path, default=local_path("runs", "runs"))
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--audit", type=Path)
	ap.add_argument("--llm", help="OpenAI-compatible base URL (e.g. the local Qwen vLLM); omitted = rule draft only")
	ap.add_argument("--all", action="store_true", help="draft every episode, not only failed ones")
	ap.add_argument("--group", action="append", help="only these experiment groups (repeatable)")
	a = ap.parse_args(argv)

	client = None
	if a.llm:
		from digital_twin_armigo.agent.llm import OpenAICompatLLM

		client = OpenAICompatLLM(a.llm, max_tokens=400, max_model_len=8192)
	humans = human_verdicts(a.audit)
	a.out.mkdir(parents=True, exist_ok=True)
	rows_out = []
	with a.scores.open(encoding="utf-8") as f:
		rows = [json.loads(line) for line in f if line.strip()]
	for row in rows:
		if a.group and row.get("group") not in a.group:
			continue
		if not wanted(row, a.all) or not row.get("has_episode", True):
			continue
		tid = traj_id(row["path"], a.runs_root)
		try:
			ev = audit_events.extract(row["path"])
		except FileNotFoundError as exc:
			rows_out.append({"traj_id": tid, "error": str(exc)})
			continue
		rec = {"traj_id": tid, "events": ev, "draft": audit_events.draft(ev)}
		if client is not None:
			try:
				rec["llm_draft"] = llm_draft(client, ev)
			except (
				OSError,
				ValueError,
				RuntimeError,
			) as exc:  # the rule draft stands alone; record why the LLM one is missing
				rec["llm_draft"] = {"error": f"{type(exc).__name__}: {exc}"}
		if tid in humans:
			h = humans[tid]
			rec["human"] = {
				k: h.get(k) for k in ("state", "root_cause", "mechanism", "physical_outcome", "reviewer", "id")
			}
		rows_out.append(rec)

	with (a.out / "drafts.jsonl").open("w", encoding="utf-8", newline="\n") as f:
		for rec in rows_out:
			f.write(json.dumps(rec, ensure_ascii=False) + "\n")
	(a.out / "drafts.md").write_text(render(rows_out, a.scores), encoding="utf-8", newline="\n")
	agree = [r for r in rows_out if "human" in r]
	n_ok = sum(r["draft"]["root_cause"] == r["human"]["root_cause"] for r in agree)
	print(f"drafted {sum('draft' in r for r in rows_out)} episodes -> {a.out}")
	if agree:
		print(f"rule draft vs human root_cause: {n_ok}/{len(agree)}")
	return 0


def render(rows: list[dict], scores: Path) -> str:
	lines = [
		f"# 审计草稿 — {scores.parent.name}",
		"",
		(
			"草稿由积木时间序列的规则生成，只用来帮你定位；以人工裁定为准。"
			"打开链接后，把回放拖到“看这几帧”列的帧号（已提前约半秒）。"
		),
		"",
		"| 回合 | 落点 | 草稿根因 | 机制 | 把握 | 看这几帧 | 说明 | 人工根因 |",
		"|---|---|---|---|---|---|---|---|",
	]
	order = {"low": 0, "medium": 1, "high": 2}
	for r in sorted(rows, key=lambda r: (order.get(r.get("draft", {}).get("confidence"), -1), r["traj_id"])):
		if "draft" not in r:
			lines.append(f"| `{r['traj_id']}` | — | 读取失败 | | | | {r.get('error', '')} | |")
			continue
		d, ev = r["draft"], r["events"]
		mech = d.get("mechanism") or "—"
		if d.get("proposed_mechanism"):
			mech += f"（建议新增 {d['proposed_mechanism']}）"
		frames = ", ".join(str(x["frame"]) for x in d["look_at"])
		human = r.get("human", {}).get("root_cause") or ""
		if human and human != d["root_cause"]:
			human = f"**{human}**"
		lines.append(
			f"| [{r['traj_id'].split('/')[-2]}/{r['traj_id'].split('/')[-1]}]({VIEWER}{r['traj_id']}) | {ev['physical_outcome']} | "
			f"{d['root_cause']} | {mech} | {d['confidence']} | {frames} | {d['note']} | {human} |"
		)
	return "\n".join(lines) + "\n"


if __name__ == "__main__":
	raise SystemExit(main())

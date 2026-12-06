"""Evaluate a frozen PPO value head on captured M3 r1 trajectories by held-out layout."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ppo_followup_probe import requests, trials

from digital_twin_armigo.vla.contract import STUDENT_CAMERAS
from digital_twin_armigo.vla.grasp_prior import PRIOR_FIELD
from digital_twin_armigo.vla.grpo import HandoffRewardConfig, LearnerConfig, handoff_reward
from digital_twin_armigo.vla.grpo_server import OBS_STATE, GRPOLearner, act_chunk_mean
from digital_twin_armigo.vla.models import load_vla_checkpoint
from digital_twin_armigo.vla.server import _infer_checkpoint_contract, _shapes_from_model, validate_predict_payload


def examples(root: Path):
	for (condition, seed), case, row in trials(root):
		first = row.get("first")
		if row.get("crash") or row.get("prefix_error") or not first or first.get("fallback"):
			continue
		reward, _, valid = handoff_reward(first, HandoffRewardConfig())
		if not valid:
			continue
		events = [json.loads(line) for line in (case / "events.jsonl").read_text(encoding="utf-8").splitlines()]
		captured = requests(case)
		decision, elapsed = 0, 0
		for phase in ("grasp", "lift"):
			start = next(
				(e["frame"] for e in events if e.get("kind") == "segment" and e.get("segment_kind") == phase), None
			)
			stop = next(
				(e["frame"] for e in events if e.get("kind") == "segment_end" and e.get("segment_kind") == phase), None
			)
			if start is None or stop is None or start >= first["end_frame"]:
				continue
			n_frames = min(stop, first["end_frame"]) - start
			played = [r["input"] for r in captured if r["input"]["task"]["kind"] == phase]
			frames = [p["segment_frame"] for p in played]
			if frames != sorted(set(frames)):
				raise ValueError(f"{condition}/{seed}: duplicate or unordered {phase} input frames")
			for payload, frame, end in zip(played, frames, [*frames[1:], n_frames]):
				if frame >= n_frames:
					continue
				if phase == "grasp" and "grasp_prior" not in payload:
					raise ValueError(f"{condition}/{seed}: missing perceived prior for grasp")
				extra = GRPOLearner._value_extra(decision, elapsed)
				yield payload, extra, reward, (condition, seed, phase, elapsed)
				elapsed += min(end, n_frames) - frame
				decision += 1


def diagnose(root: Path, ckpt: Path, first_validation_seed: int, device: str) -> dict:
	dev = torch.device(device)
	if dev.type == "cuda":
		torch.backends.cuda.matmul.allow_tf32 = False
		torch.backends.cudnn.allow_tf32 = False
	model = load_vla_checkpoint(ckpt, device=dev).eval()
	contract = _infer_checkpoint_contract(ckpt, model)
	shapes = _shapes_from_model(model)
	weights = torch.load(ckpt / "ppo_value_head.pt", map_location=dev, weights_only=True)
	cfg = LearnerConfig(value_hidden=weights["1.weight"].shape[0])
	learner = SimpleNamespace(value=None, cfg=cfg, dev=dev)
	GRPOLearner._ensure_value(learner, weights["0.weight"].numel())
	learner.value.load_state_dict(weights)
	learner.value.eval()
	records, items, inputs = [], [], []

	def infer() -> None:
		batch = {
			cam: torch.as_tensor(np.stack([item["images"][cam] for item in items]), device=dev)
			for cam in STUDENT_CAMERAS
		}
		batch[OBS_STATE] = torch.as_tensor(np.stack([item["state"] for item in items]), device=dev)
		if model.grasp_prior:
			batch[PRIOR_FIELD] = torch.as_tensor(np.stack([item["grasp_prior"] for item in items]), device=dev)
		with torch.no_grad():
			features: list = []
			act_chunk_mean(model, batch, bf16=False, with_end=True, feats_out=features)
			extra = torch.as_tensor(np.array([data[0] for data in inputs], dtype=np.float32), device=dev)
			predicted = learner.value(torch.cat((features[0], extra), dim=-1)).squeeze(-1).cpu().numpy()
		for (_, reward, info), value in zip(inputs, predicted, strict=True):
			records.append((*info, reward, float(value)))
		items.clear()
		inputs.clear()

	for payload, extra, reward, info in examples(root):
		items.append(validate_predict_payload(payload, shapes, input_contract=contract, uint8_images=True))
		inputs.append((extra, reward, info))
		if len(items) == 16:
			infer()
	if items:
		infer()
	baseline = [r for r in records if r[1] < first_validation_seed]
	test = [r for r in records if r[1] >= first_validation_seed]
	if not baseline or not test:
		raise ValueError("a nonempty baseline fit set and validation set are required")

	def design(rows):
		return np.array([(1, row[2] == "lift", row[3] / 300) for row in rows])

	targets = np.array([r[4] for r in baseline])
	coef = np.linalg.lstsq(design(baseline), targets, rcond=None)[0]
	results = {}
	for phase in ("all", "grasp", "lift"):
		rows = test if phase == "all" else [r for r in test if r[2] == phase]
		y = np.array([r[4] for r in rows])
		variance = np.var(y)
		predictions = {
			"critic": np.array([r[5] for r in rows]),
			"constant": np.full(len(rows), targets.mean()),
			"phase_elapsed": design(rows) @ coef,
		}
		results[phase] = {
			"n": len(y),
			**{
				name: {
					"mse": float(np.mean((y - pred) ** 2)),
					"ev": float(1 - np.var(y - pred) / variance) if variance > 1e-12 else None,
				}
				for name, pred in predictions.items()
			},
		}
	return {
		"checkpoint": str(ckpt),
		"actor_collecting_holdout": "r1",
		"reference": str(root),
		"first_validation_seed": first_validation_seed,
		"fit_baseline_decisions": len(baseline),
		"validation_layouts": len({r[1] for r in test}),
		"validation_conditions": dict(Counter(r[0] for r in test)),
		"results": results,
	}


if __name__ == "__main__":
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--reference", type=Path, required=True)
	p.add_argument("--ckpt", type=Path, required=True)
	p.add_argument("--out", type=Path, required=True)
	p.add_argument("--first-validation-seed", type=int, default=9740061)
	p.add_argument("--device", default="cuda")
	a = p.parse_args()
	result = diagnose(a.reference, a.ckpt, a.first_validation_seed, a.device)
	a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
	print(json.dumps(result), flush=True)

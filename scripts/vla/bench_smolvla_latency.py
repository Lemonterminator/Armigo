#!/usr/bin/env python
"""SmolVLA sort policy latency + numeric-parity bench (run in the LeRobot environment).

Two subcommands:

``make-inputs``: sample N real observations (3 cameras uint8, v3 state, task) from a sort dataset, plus one seeded
flow-noise draw per sample, into a single ``.npz`` so that every variant sees identical inputs.

``run``: time one inference variant from the host uint8 frames to host actions. This is the server's predict path
without HTTP or payload validation. It reports batch-1 and batch-8 p50/p90/p99, the summed CUDA kernel time and kernel
count of one batch-1 call, and peak memory. It saves the batch-1 actions and end-step probabilities of every input.
With ``--ref`` it compares them against a reference run (max/mean |Δaction|, end-step argmax agreement).

Variants (combinable):
  ``--cuda-graph``: ``SmolVLAGraphRunner`` (vla/smolvla_cuda_graph.py)
  ``--num-steps N``: override the flow Euler steps (L2; changes numerics)
  ``--hoist-kv`` / ``--fuse-proj``: vla/smolvla_fast_expert.py patches of the denoise loop
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "vla") not in sys.path:
	sys.path.insert(0, str(ROOT / "scripts" / "vla"))
from digital_twin_armigo.core.local_paths import local_path

DEFAULT_CKPT = local_path("scratch", "smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last")


def _sync() -> None:
	torch.cuda.synchronize()


def make_inputs(args: argparse.Namespace) -> None:
	from digital_twin_armigo.vla.contract import STUDENT_CAMERAS
	from digital_twin_armigo.vla.sort_dataset import SortCarryDataset

	root = Path(args.dataset)
	eps = sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").is_file())
	rng = np.random.default_rng(args.seed)
	pick_eps = sorted(rng.choice(len(eps), size=min(args.episodes, len(eps)), replace=False).tolist())
	ds = SortCarryDataset(root, episode_dirs=[eps[i] for i in pick_eps], uint8_images=True)
	idx = np.sort(rng.choice(len(ds), size=args.n, replace=False))
	imgs: dict[str, list[np.ndarray]] = {c: [] for c in STUDENT_CAMERAS}
	states, tasks = [], []
	for i in idx:
		s = ds[int(i)]
		for c in STUDENT_CAMERAS:
			imgs[c].append(np.asarray(s[c], dtype=np.uint8))
		states.append(np.asarray(s["observation.state"], dtype=np.float32))
		tasks.append(str(s["task"]))
	state_arr = np.stack(states)
	state_arr[:, 31:34] = 0.0  # v3 zero_bowl, as the policy server enforces
	g = torch.Generator().manual_seed(args.seed)
	noise = torch.randn((args.n, 50, 32), generator=g, dtype=torch.float32).numpy()
	out = {c.replace(".", "__"): np.stack(v) for c, v in imgs.items()}
	np.savez(args.out, state=state_arr, task=np.asarray(tasks), noise=noise, src_index=idx, **out)
	print(json.dumps({"out": str(args.out), "n": args.n, "episodes": len(pick_eps), "tasks": sorted(set(tasks))}))


def _load_inputs(path: Path) -> dict[str, Any]:
	from digital_twin_armigo.vla.contract import STUDENT_CAMERAS

	z = np.load(path, allow_pickle=False)
	return {
		"images": {c: z[c.replace(".", "__")] for c in STUDENT_CAMERAS},
		"state": z["state"],
		"task": [str(t) for t in z["task"]],
		"noise": z["noise"],
	}


def _batch(inp: dict[str, Any], rows: list[int], device: str) -> tuple[dict[str, Any], torch.Tensor]:
	b: dict[str, Any] = {
		c: torch.from_numpy(np.ascontiguousarray(a[rows])).to(device, non_blocking=True).float().div_(255.0)
		for c, a in inp["images"].items()
	}
	b["observation.state"] = torch.from_numpy(np.ascontiguousarray(inp["state"][rows])).to(device)
	b["task"] = [inp["task"][r] for r in rows]
	return b, torch.from_numpy(np.ascontiguousarray(inp["noise"][rows]))


def _kernel_profile(fn) -> dict[str, float]:
	from torch.profiler import ProfilerActivity, profile

	fn()
	_sync()
	with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
		fn()
		_sync()
	n_k, gpu_us = 0, 0.0
	for e in prof.events():
		if e.device_type == torch.autograd.DeviceType.CUDA:
			n_k += 1
			gpu_us += e.device_time
	return {"cuda_kernels": n_k, "gpu_kernel_ms": round(gpu_us / 1000.0, 3)}


def _stats(lat: list[float]) -> dict[str, float]:
	a = np.asarray(lat)
	return {
		"n": len(a),
		"p50_ms": round(float(np.median(a)), 3),
		"p90_ms": round(float(np.quantile(a, 0.9)), 3),
		"p99_ms": round(float(np.quantile(a, 0.99)), 3),
		"mean_ms": round(float(a.mean()), 3),
	}


def run(args: argparse.Namespace) -> None:
	import sort_policy_server as sps

	model, _ = sps.load_sort_model(
		ckpt=args.ckpt,
		init_from=None,
		normalizer_path=None,
		init_seed=20261202,
		device="cuda",
		precision=args.precision,
	)
	if args.num_steps is not None:
		model.num_steps = int(args.num_steps)
		model.policy.config.num_steps = int(args.num_steps)
		model.policy.model.config.num_steps = int(args.num_steps)
	if args.bf16_linears:
		n_cast = 0
		for mod in model.policy.model.modules():
			if isinstance(mod, torch.nn.Linear) and mod.weight.dtype == torch.float32:
				mod.to(torch.bfloat16)
				n_cast += 1
		print(f"bf16_linears: cast {n_cast} fp32 nn.Linear modules", flush=True)
	if args.sdpa:
		from digital_twin_armigo.vla.smolvla_cuda_graph import use_sdpa_attention

		use_sdpa_attention(model)
	if args.hoist_kv or args.fuse_proj:
		from digital_twin_armigo.vla.smolvla_fast_expert import apply_fast_expert

		print("fast expert:", apply_fast_expert(model, hoist_kv=args.hoist_kv, fuse_proj=args.fuse_proj), flush=True)
	if args.fused_expert:
		from digital_twin_armigo.vla.smolvla_fused_expert import apply_fused_expert

		apply_fused_expert(model)
	predict = model.predict_chunk
	runner = None
	if args.cuda_graph:
		from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner

		runner = SmolVLAGraphRunner(model, warmup=args.graph_warmup, compile_mode=args.compile)
		predict = runner.predict_chunk

	inp = _load_inputs(args.inputs)
	n = len(inp["state"])
	dev = "cuda"

	def call(rows: list[int]) -> tuple[np.ndarray, np.ndarray]:
		with torch.inference_mode():
			b, nz = _batch(inp, rows, dev)
			a, p = predict(b, noise=nz)
			return a.float().cpu().numpy(), p.float().cpu().numpy()

	t_cap = time.perf_counter()
	call([0])
	_sync()
	first_call_s = time.perf_counter() - t_cap
	for i in range(args.warmup):
		call([i % n])

	# batch-1 latency over every input (also the parity record)
	lat1, acts, probs = [], [], []
	for i in range(n):
		_sync()
		t0 = time.perf_counter()
		a, p = call([i])
		lat1.append((time.perf_counter() - t0) * 1000.0)
		acts.append(a[0])
		probs.append(p[0])
	acts_np, probs_np = np.stack(acts), np.stack(probs)

	res: dict[str, Any] = {
		"variant": args.name,
		"precision": args.precision,
		"cuda_graph": bool(args.cuda_graph),
		"bf16_linears": bool(args.bf16_linears),
		"compile": args.compile,
		"sdpa": bool(args.sdpa),
		"hoist_kv": bool(args.hoist_kv),
		"fuse_proj": bool(args.fuse_proj),
		"fused_expert": bool(args.fused_expert),
		"num_steps": int(model.policy.config.num_steps),
		"torch": torch.__version__,
		"gpu": torch.cuda.get_device_name(0),
		"first_call_s": round(first_call_s, 2),
		"b1": _stats(lat1),
	}
	res["b1"].update(_kernel_profile(lambda: call([0])))

	if args.batch8:
		call(list(range(8)))
		lat8 = []
		for k in range(0, n - 7, 8):
			rows = list(range(k, k + 8))
			_sync()
			t0 = time.perf_counter()
			call(rows)
			lat8.append((time.perf_counter() - t0) * 1000.0)
		res["b8"] = _stats(lat8)
		res["b8"]["per_sample_ms"] = round(res["b8"]["p50_ms"] / 8, 3)
	res["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)

	out = Path(args.out)
	out.parent.mkdir(parents=True, exist_ok=True)
	np.savez(out.with_suffix(".outputs.npz"), actions=acts_np, probs=probs_np)
	if args.ref is not None:
		ref = np.load(Path(args.ref).with_suffix(".outputs.npz"))
		da = np.abs(acts_np.astype(np.float64) - ref["actions"].astype(np.float64))
		res["parity_vs"] = str(args.ref)
		res["parity"] = {
			"bitwise_equal_actions": bool(np.array_equal(acts_np, ref["actions"])),
			"bitwise_equal_probs": bool(np.array_equal(probs_np, ref["probs"])),
			"max_abs_action_rad": float(da.max()),
			"mean_abs_action_rad": float(da.mean()),
			"p99_abs_action_rad": float(np.quantile(da.max(axis=(1, 2)), 0.99)),
			"first_action_max_abs_rad": float(da[:, 0].max()),
			"end_step_argmax_agree": float(np.mean(probs_np.argmax(-1) == ref["probs"].argmax(-1))),
			"max_abs_prob": float(np.abs(probs_np - ref["probs"]).max()),
		}
	out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
	print(json.dumps(res, indent=2))


def main() -> None:
	ap = argparse.ArgumentParser(description=__doc__)
	sub = ap.add_subparsers(dest="cmd", required=True)
	m = sub.add_parser("make-inputs")
	m.add_argument("--dataset", default=str(local_path("scratch", "smolvla-sort-2026-12-02/datasets/train512")))
	m.add_argument("--n", type=int, default=200)
	m.add_argument("--episodes", type=int, default=100)
	m.add_argument("--seed", type=int, default=20261209)
	m.add_argument("--out", type=Path, required=True)
	r = sub.add_parser("run")
	r.add_argument("--name", required=True)
	r.add_argument("--inputs", type=Path, required=True)
	r.add_argument("--out", type=Path, required=True)
	r.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
	r.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
	r.add_argument("--cuda-graph", action="store_true")
	r.add_argument("--num-steps", type=int, default=None)
	r.add_argument(
		"--compile", default=None, help="torch.compile mode for sample_actions inside the graph runner (needs Triton)"
	)
	r.add_argument("--graph-warmup", type=int, default=2)
	r.add_argument(
		"--sdpa", action="store_true", help="SDPA attention instead of LeRobot's eager attention (changes numerics)"
	)
	r.add_argument(
		"--bf16-linears", action="store_true", help="pre-cast fp32 nn.Linear weights inside the autocast region to bf16"
	)
	r.add_argument(
		"--hoist-kv", action="store_true", help="compute the expert's cross-attention K/V once per prefix (bitwise)"
	)
	r.add_argument(
		"--fuse-proj", action="store_true", help="one GEMM for expert q/k/v and gate/up (may change numerics)"
	)
	r.add_argument(
		"--fused-expert", action="store_true", help="Triton layer-fused flow expert for denoise steps (changes numerics)"
	)
	r.add_argument("--warmup", type=int, default=5)
	r.add_argument("--batch8", action="store_true")
	r.add_argument("--ref", type=Path, default=None, help="reference run JSON (its .outputs.npz is compared)")
	args = ap.parse_args()
	make_inputs(args) if args.cmd == "make-inputs" else run(args)


if __name__ == "__main__":
	main()

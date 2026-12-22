#!/usr/bin/env python
"""DSRL (noise-space SAC) for the frozen SmolVLA sort policy P1. Runs in the LeRobot environment.

Each round: sample training layouts, run ``sort_eval.py`` (MuJoCo ``.venv``) with the current numpy actor in sample
mode (the eval writes one npz of latent decisions per branch), add them to the replay buffer, run SAC updates on the
GPU (the policy server has exited by then), export the next actor. Plan: docs/vla/SMOLVLA_SORT_DSRL_PLAN_2026-12-05.md.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.vla.dsrl import (  # noqa: E402
	LATENT_BOUND,
	LATENT_DIMS,
	LATENT_HORIZON,
	LOG_STD_MAX,
	LOG_STD_MIN,
	LOW_DIM,
	write_init_actor,
)

SCRATCH = local_path("scratch", "smolvla-sort-2026-12-02")
P1_CKPT = SCRATCH / "bc_v3/bc_base_train512_10k/last"
VENV_PY = ROOT / ".venv/Scripts/python.exe"
DEFAULT_POOLS = ("train512", "train_narrow", "train_selfimit_narrow", "train_dagger_r1_narrow", "train_dagger_r1_wide")
N_LAT = LATENT_HORIZON * LATENT_DIMS


def mlp(d_in: int, hidden: int, d_out: int, n_hidden: int = 2, layer_norm: bool = False) -> nn.Sequential:
	layers: list[nn.Module] = []
	d = d_in
	for _ in range(n_hidden):
		layers += [nn.Linear(d, hidden)] + ([nn.LayerNorm(hidden)] if layer_norm else []) + [nn.ReLU()]
		d = hidden
	layers.append(nn.Linear(d, d_out))
	return nn.Sequential(*layers)


class Actor(nn.Module):
	def __init__(self, d_in: int, hidden: int = 256) -> None:
		super().__init__()
		self.net = mlp(d_in, hidden, 2 * N_LAT)
		self.register_buffer("in_mean", torch.zeros(d_in))
		self.register_buffer("in_std", torch.ones(d_in))

	def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		h = self.net((x - self.in_mean) / self.in_std)
		return h[:, :N_LAT], h[:, N_LAT:].clamp(LOG_STD_MIN, LOG_STD_MAX)

	def sample_kl(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		"""w ~ pi(.|x) and KL(pi(.|x) || prior) in pre-tanh space; the prior N(0, 1) is the round-0 actor (exact, the
		tanh*bound map is shared)."""
		mu, log_std = self(x)
		std = log_std.exp()
		u = mu + std * torch.randn_like(mu)
		kl = (-log_std + 0.5 * (std.pow(2) + mu.pow(2)) - 0.5).sum(-1)
		return LATENT_BOUND * torch.tanh(u), kl

	def sample(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		mu, log_std = self(x)
		std = log_std.exp()
		u = mu + std * torch.randn_like(mu)
		t = torch.tanh(u)
		logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
		logp = logp - torch.log(LATENT_BOUND * (1 - t.pow(2)) + 1e-6).sum(-1)
		return LATENT_BOUND * t, logp

	def export_npz(self, path: Path) -> None:
		lin = [m for m in self.net if isinstance(m, nn.Linear)]
		arrs = {"in_mean": self.in_mean.cpu().numpy(), "in_std": self.in_std.cpu().numpy(), "bound": np.asarray(LATENT_BOUND, np.float32)}
		for i, m in enumerate(lin):
			arrs[f"W{i}"] = m.weight.detach().T.contiguous().cpu().numpy().astype(np.float32)
			arrs[f"b{i}"] = m.bias.detach().cpu().numpy().astype(np.float32)
		tmp = path.with_suffix(".tmp.npz")
		np.savez(tmp, **arrs)
		tmp.replace(path)


class Critic(nn.Module):
	def __init__(self, d_in: int, hidden: int = 512) -> None:
		super().__init__()
		self.q1 = mlp(d_in + N_LAT, hidden, 1, layer_norm=True)
		self.q2 = mlp(d_in + N_LAT, hidden, 1, layer_norm=True)
		self.register_buffer("in_mean", torch.zeros(d_in))
		self.register_buffer("in_std", torch.ones(d_in))

	def forward(self, x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		z = torch.cat([(x - self.in_mean) / self.in_std, w / LATENT_BOUND], -1)
		return self.q1(z).squeeze(-1), self.q2(z).squeeze(-1)


class Replay:
	"""GPU replay: obs = [feat (f16) | low (f32)] stored as f16 for feat and f32 for low."""

	def __init__(self, feat_dim: int, cap: int, device: str) -> None:
		self.feat = torch.zeros((cap, feat_dim), dtype=torch.float16, device=device)
		self.low = torch.zeros((cap, LOW_DIM), dtype=torch.float32, device=device)
		self.w = torch.zeros((cap, N_LAT), dtype=torch.float32, device=device)
		self.r = torch.zeros(cap, dtype=torch.float32, device=device)
		self.d = torch.zeros(cap, dtype=torch.float32, device=device)
		self.nxt = torch.zeros(cap, dtype=torch.long, device=device)  # index of s' (self if done)
		self.n = 0
		self.cap = cap

	def add_branch(self, z: dict[str, np.ndarray]) -> int:
		k = int(z["w"].shape[0])
		if k == 0:
			return 0
		if self.n + k > self.cap:
			raise RuntimeError("replay full")
		sl = slice(self.n, self.n + k)
		dev = self.feat.device
		self.feat[sl] = torch.from_numpy(z["feat"]).to(dev)
		self.low[sl] = torch.from_numpy(z["low"]).to(dev)
		self.w[sl] = torch.from_numpy(z["w"].reshape(k, -1)).to(dev)
		r = torch.zeros(k)
		r[-1] = float(z["reward"])
		d = torch.zeros(k)
		d[-1] = 1.0
		self.r[sl] = r.to(dev)
		self.d[sl] = d.to(dev)
		idx = torch.arange(self.n, self.n + k) + 1
		idx[-1] = self.n + k - 1
		self.nxt[sl] = idx.to(dev)
		self.n += k
		return k

	def obs(self, i: torch.Tensor) -> torch.Tensor:
		return torch.cat([self.feat[i].float(), self.low[i]], -1)


def make_round_starts(pool_dirs: list[Path], n: int, rng: random.Random, out: Path) -> list[Path]:
	chosen = rng.sample(pool_dirs, n)
	out.mkdir(parents=True, exist_ok=True)
	(out / "starts_summary.json").write_text(
		json.dumps({"accepted_dirs": [str(p) for p in chosen], "upstream_attempts": n, "upstream_held_successes": n}, indent=1), encoding="utf-8"
	)
	return chosen


def run_collect(round_dir: Path, actor_npz: Path, starts_root: Path, *, replicas: int, latent_seed: int, mode: str, name: str) -> dict:
	cmd = [
		str(VENV_PY), "-u", str(ROOT / "scripts/vla/sort_eval.py"), "--name", name, "--arm-type", "policy", "--ckpt", str(P1_CKPT),
		"--protocol", str(SCRATCH / "protocol_v3.json"), "--starts-root", str(starts_root), "--replicas", str(replicas),
		"--aa-repeat-n", "0", "--server-mode", "batched", "--max-batch", "8", "--max-wait-ms", "5", "--pad-to-max",
		"--ema-alpha", "0.35", "--stop-commit-max-k", "15", "--latent-actor", str(actor_npz), "--latent-mode", mode,
		"--latent-seed", str(latent_seed), "--transitions-dir", str(round_dir / "trans"), "--out", str(round_dir / "eval"),
	]
	with open(round_dir / "collect.log", "w", encoding="utf-8") as log:
		subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
	return json.loads((round_dir / "eval" / "eval_summary.json").read_text(encoding="utf-8"))


def load_round(replay: Replay, round_dir: Path) -> dict:
	n_br = n_dec = 0
	rewards: list[float] = []
	succ = 0
	for f in sorted((round_dir / "trans").glob("*.npz")):
		z = dict(np.load(f))
		n_dec += replay.add_branch(z)
		n_br += 1
		rewards.append(float(z["reward"]))
		succ += int(bool(z["success"]))
	return {"branches": n_br, "decisions": n_dec, "mean_reward": float(np.mean(rewards)) if rewards else None, "success": succ}


def sac_updates(actor: Actor, critic: Critic, critic_t: Critic, opts: dict, replay: Replay, *, steps: int, batch: int, gamma: float, tau: float, beta: float, actor_delay: int, q_lo: float, q_hi: float) -> dict:
	"""KL-regularised actor-critic (SAC with the max-entropy bonus replaced by -beta*KL(pi || prior)).

	A plain SAC entropy bonus on a 300-dim latent pays ~alpha*|H| per step and inflated Q (run1 diverged); the KL to
	the round-0 prior is 0 for P1-like behaviour and only charges for moving away from it. Targets are clipped to the
	reachable return range [q_lo, q_hi]."""
	stats = {"q_loss": 0.0, "pi_loss": 0.0, "kl": 0.0, "q_mean": 0.0, "mu_abs": 0.0}
	n_pi = 0
	dev = replay.w.device
	for it in range(steps):
		i = torch.randint(0, replay.n, (batch,), device=dev)
		s, w, r, d = replay.obs(i), replay.w[i], replay.r[i], replay.d[i]
		s2 = replay.obs(replay.nxt[i])
		with torch.no_grad():
			w2, kl2 = actor.sample_kl(s2)
			q1t, q2t = critic_t(s2, w2)
			y = (r + gamma * (1 - d) * (torch.min(q1t, q2t) - beta * kl2)).clamp(q_lo, q_hi)
		q1, q2 = critic(s, w)
		q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
		opts["q"].zero_grad(set_to_none=True)
		q_loss.backward()
		nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
		opts["q"].step()
		with torch.no_grad():
			for p, pt in zip(critic.parameters(), critic_t.parameters(), strict=True):
				pt.mul_(1 - tau).add_(tau * p)
		stats["q_loss"] += float(q_loss.detach())
		stats["q_mean"] += float(q1.detach().mean())
		if actor_delay > 0 and it % actor_delay == 0:
			wn, kl = actor.sample_kl(s)
			q1n, q2n = critic(s, wn)
			pi_loss = (beta * kl - torch.min(q1n, q2n)).mean()
			opts["pi"].zero_grad(set_to_none=True)
			pi_loss.backward()
			nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
			opts["pi"].step()
			stats["pi_loss"] += float(pi_loss.detach())
			stats["kl"] += float(kl.detach().mean())
			with torch.no_grad():
				stats["mu_abs"] += float(actor(s)[0].abs().mean())
			n_pi += 1
	for k in ("q_loss", "q_mean"):
		stats[k] /= max(1, steps)
	for k in ("pi_loss", "kl", "mu_abs"):
		stats[k] /= max(1, n_pi)
	return stats


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--out", type=Path, required=True)
	p.add_argument("--rounds", type=int, default=40)
	p.add_argument("--layouts-per-round", type=int, default=96)
	p.add_argument("--replicas", type=int, default=12)
	p.add_argument("--pools", nargs="+", default=list(DEFAULT_POOLS))
	p.add_argument("--updates-per-round", type=int, default=1000)
	p.add_argument("--batch", type=int, default=512)
	p.add_argument("--gamma", type=float, default=0.99)
	p.add_argument("--tau", type=float, default=0.005)
	p.add_argument("--lr", type=float, default=1e-4)
	p.add_argument("--beta", type=float, default=0.01, help="KL-to-prior coefficient (per decision, summed over 300 dims)")
	p.add_argument("--seed-replay", nargs="*", type=Path, default=[], help="earlier round dirs whose trans/*.npz pre-fill the replay (first one also fixes the input normalisation)")
	p.add_argument("--actor-delay", type=int, default=2)
	p.add_argument("--actor-warmup-rounds", type=int, default=1, help="rounds of critic-only updates before the actor moves")
	p.add_argument("--deadline-utc", type=str, default=None, help="stop starting new rounds after this ISO time")
	p.add_argument("--seed", type=int, default=20261205)
	p.add_argument("--replay-cap", type=int, default=600_000)
	args = p.parse_args(argv)

	out: Path = args.out
	out.mkdir(parents=True, exist_ok=True)
	rng = random.Random(args.seed)
	torch.manual_seed(args.seed)
	dev = "cuda"
	pool_dirs: list[Path] = []
	seen: set[int] = set()
	for name in args.pools:
		for d in sorted((SCRATCH / "starts" / name).glob("case-*")):
			m = json.loads((d / "start_meta.json").read_text(encoding="utf-8"))
			s = int(m["case"][0])
			if s not in seen:
				seen.add(s)
				pool_dirs.append(d)
	print(f"pool {len(pool_dirs)} layouts from {args.pools}", flush=True)
	deadline = None
	if args.deadline_utc:
		from datetime import datetime, timezone

		deadline = datetime.fromisoformat(args.deadline_utc).replace(tzinfo=timezone.utc).timestamp()

	state_path = out / "state.pt"
	log_path = out / "rounds.jsonl"
	actor = critic = critic_t = None
	replay = None
	opts: dict = {}
	start_round = 0
	if state_path.is_file():
		raise SystemExit(f"{state_path} exists; resume not implemented, use a new --out")

	for rnd in range(start_round, args.rounds):
		if deadline is not None and time.time() > deadline:
			print("deadline reached", flush=True)
			break
		t0 = time.time()
		rd = out / f"round-{rnd:03d}"
		actor_npz = rd / "actor.npz"
		rd.mkdir(parents=True, exist_ok=True)
		if rnd == 0:
			# Round 0 actor = mu 0 / log_std 0 (feature dim unknown until the first server reply): probe-free trick,
			# write with a placeholder dim from P1's VLM (pooled = mean + state token = 2 x hidden).
			feat_dim = int(json.loads((SCRATCH / "dsrl/feat_dim.json").read_text())["feat_dim"]) if (SCRATCH / "dsrl/feat_dim.json").is_file() else 1920
			write_init_actor(actor_npz, feat_dim, seed=args.seed)
		else:
			actor.export_npz(actor_npz)
		starts = rd / "starts"
		make_round_starts(pool_dirs, args.layouts_per_round, rng, starts)
		summ = run_collect(rd, actor_npz, starts, replicas=args.replicas, latent_seed=args.seed + rnd, mode="sample", name=f"dsrl_r{rnd:03d}")
		t_col = time.time() - t0

		norm_n = None
		if replay is None:
			f0 = next((rd / "trans").glob("*.npz"))
			feat_dim = int(np.load(f0)["feat"].shape[1])
			replay = Replay(feat_dim, args.replay_cap, dev)
			for j, sd in enumerate(args.seed_replay):
				ss = load_round(replay, sd)
				print(f"seeded replay from {sd}: {ss}", flush=True)
				if j == 0:
					norm_n = replay.n
		rs = load_round(replay, rd)
		if actor is None:
			d_in = replay.feat.shape[1] + LOW_DIM
			actor = Actor(d_in).to(dev)
			critic = Critic(d_in).to(dev)
			# freeze the input normalisation from round-0 data (P1-like behaviour)
			allx = replay.obs(torch.arange(norm_n if norm_n else replay.n, device=dev))
			mean, std = allx.mean(0), allx.std(0).clamp_min(1e-3)
			for m in (actor, critic):
				m.in_mean.copy_(mean)
				m.in_std.copy_(std)
			with torch.no_grad():
				last = [m for m in actor.net if isinstance(m, nn.Linear)][-1]
				last.weight.zero_()
				last.bias.zero_()
			critic_t = Critic(d_in).to(dev)
			critic_t.load_state_dict(critic.state_dict())
			opts = {
				"q": torch.optim.Adam(critic.parameters(), lr=args.lr),
				"pi": torch.optim.Adam(actor.parameters(), lr=args.lr),
			}
		t1 = time.time()
		train_actor = rnd >= args.actor_warmup_rounds
		st = sac_updates(actor, critic, critic_t, opts, replay, steps=args.updates_per_round, batch=args.batch, gamma=args.gamma, tau=args.tau, beta=args.beta, actor_delay=args.actor_delay if train_actor else 0, q_lo=-1.0, q_hi=1.0)
		t_train = time.time() - t1
		s = summ["summary"]
		row = {
			"round": rnd,
			"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
			"layouts": args.layouts_per_round,
			"dual": s.get("dual_success"),
			"branch_success": rs["success"],
			"branches": rs["branches"],
			"decisions": rs["decisions"],
			"mean_reward": rs["mean_reward"],
			"replay_n": replay.n,
			"collect_s": round(t_col, 1),
			"train_s": round(t_train, 1),
			"actor_trained": train_actor,
			**{k: round(v, 5) for k, v in st.items()},
		}
		with open(log_path, "a", encoding="utf-8") as f:
			f.write(json.dumps(row) + "\n")
		print(json.dumps(row), flush=True)
		torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "critic_t": critic_t.state_dict(), "round": rnd}, out / "state.pt")
		actor.export_npz(out / "actor_latest.npz")
	print("DSRL_DONE", flush=True)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

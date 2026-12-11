"""Layer-fused Triton kernels for the SmolVLA flow expert's denoise steps (batch-1 latency, scheme A).

At batch 1 one denoise step of the 16-layer expert issues ~267 small kernels (cuBLAS GEMMs with M = 50 plus Inductor
pointwise kernels) and is bound by per-kernel latency, not by compute or bandwidth. This module replaces the expert's
part of ``SmolVLMWithExpertModel.forward`` for denoise calls (``fill_kv_cache=False``, prefix embeddings ``None``) with
five Triton kernels per layer:

1. RMSNorm prologue + Q/K/V GEMM + RoPE epilogue (cross-attention layers: Q only)
2. attention over the cached prefix (and, in self-attention layers, the suffix) keys, GQA, boolean mask
3. o_proj GEMM + residual add
4. RMSNorm prologue + gate/up GEMM + SiLU * up epilogue
5. down GEMM + residual add

The prefix (vision, VLM) path is untouched. The kernels reproduce LeRobot's rounding points under bf16 autocast
(bf16 GEMM outputs, fp32 RoPE, bf16-rounded attention scores, fp32 softmax, bf16 probabilities), but accumulation
order differs from cuBLAS, so results are close to, not bitwise equal to, eager (Tier B, like ``torch.compile``).

Per-inference work that depends only on the prefix (the cross-attention layers' expert K/V projection of the cached
VLM keys/values, the RoPE tables) is done once, on the first denoise call of each prefix.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

try:
	import triton
	import triton.language as tl
except ImportError:  # pragma: no cover - exercised only in envs without Triton
	triton = None
	tl = None

_FUSED_STATE = "_fused_expert_state"

if triton is not None:

	@triton.jit
	def _linear_kernel(
		x_ptr,
		w_ptr,
		nw_ptr,
		out_ptr,
		res_ptr,
		cos_ptr,
		sin_ptr,
		ws_ptr,
		cnt_ptr,
		M,
		K,
		N_OUT,
		stride_xm,
		stride_wn,
		stride_om,
		stride_rm,
		eps,
		n_rope_tiles,
		hi_offset,
		plain_base,
		NORM: tl.constexpr,
		EPI: tl.constexpr,  # 0: q/k/v (rope tiles, then plain tiles)  1: swiglu  2: residual add
		BM: tl.constexpr,
		BH: tl.constexpr,
		BK: tl.constexpr,
		HALF: tl.constexpr,  # rope half width (head_dim // 2)
		HEAD: tl.constexpr,
		SPLIT_K: tl.constexpr,
	):
		"""``out = epilogue(prologue(x) @ W^T)`` for one BM x (2 * BH) output tile, computed as two BH-wide halves.

		Column mapping of the two halves (``lo`` / ``hi``) per epilogue:
		- EPI 0: tile t < n_rope_tiles is a RoPE pair: head t // (HALF // BH), lo = head * HEAD + j0, hi = lo + HALF;
		  later tiles are plain: lo = plain_base + 2 * BH * (t - n_rope_tiles), hi = lo + BH. Output at the same columns.
		- EPI 1: lo = t * BH (gate rows of W), hi = lo + hi_offset (up rows); output column lo.
		- EPI 2: lo = 2 * BH * t, hi = lo + BH; out = bf16(bf16(acc) + res).

		SPLIT_K > 1: program_id(2) takes one K slice and writes fp32 partials to ``ws``; the last slice to arrive (atomic
		counter per tile, reset by that program) sums them and runs the epilogue.
		"""
		pid_m = tl.program_id(0)
		pid_n = tl.program_id(1)
		pid_k = tl.program_id(2)
		rows = pid_m * BM + tl.arange(0, BM)
		row_ok = rows < M
		jj = tl.arange(0, BH)
		kk = tl.arange(0, BK)

		if EPI == 0:
			tiles_per_head = HALF // BH
			is_rope = pid_n < n_rope_tiles
			head = pid_n // tiles_per_head
			j0 = (pid_n % tiles_per_head) * BH
			t_plain = pid_n - n_rope_tiles
			c_lo = tl.where(is_rope, head * HEAD + j0, plain_base + 2 * BH * t_plain)
			c_hi = tl.where(is_rope, c_lo + HALF, c_lo + BH)
		elif EPI == 1:
			c_lo = pid_n * BH
			c_hi = c_lo + hi_offset
		else:
			c_lo = pid_n * 2 * BH
			c_hi = c_lo + BH
		cols_lo = c_lo + jj
		cols_hi = c_hi + jj
		if EPI == 2:
			ok_lo = cols_lo < N_OUT
			ok_hi = cols_hi < N_OUT
		else:
			ok_lo = cols_lo >= 0
			ok_hi = cols_hi >= 0

		if NORM:
			ss = tl.zeros((BM,), dtype=tl.float32)
			for k0 in range(0, K, BK):
				kmask = (k0 + kk) < K
				xv = tl.load(
					x_ptr + rows[:, None] * stride_xm + (k0 + kk)[None, :],
					mask=row_ok[:, None] & kmask[None, :],
					other=0.0,
				).to(tl.float32)
				ss += tl.sum(xv * xv, axis=1)
			rstd = 1.0 / tl.sqrt(ss / K + eps)

		acc_lo = tl.zeros((BM, BH), dtype=tl.float32)
		acc_hi = tl.zeros((BM, BH), dtype=tl.float32)
		k_chunk = tl.cdiv(tl.cdiv(K, SPLIT_K), BK) * BK
		k_beg = pid_k * k_chunk
		k_end = tl.minimum(k_beg + k_chunk, K)
		for k0 in range(k_beg, k_end, BK):
			kmask = (k0 + kk) < k_end
			a = tl.load(
				x_ptr + rows[:, None] * stride_xm + (k0 + kk)[None, :],
				mask=row_ok[:, None] & kmask[None, :],
				other=0.0,
			)
			if NORM:
				hn = (a.to(tl.float32) * rstd[:, None]).to(tl.bfloat16)
				nw = tl.load(nw_ptr + k0 + kk, mask=kmask, other=0.0)
				a = (nw.to(tl.float32)[None, :] * hn.to(tl.float32)).to(tl.bfloat16)
			w_lo = tl.load(
				w_ptr + cols_lo[:, None] * stride_wn + (k0 + kk)[None, :],
				mask=ok_lo[:, None] & kmask[None, :],
				other=0.0,
			)
			w_hi = tl.load(
				w_ptr + cols_hi[:, None] * stride_wn + (k0 + kk)[None, :],
				mask=ok_hi[:, None] & kmask[None, :],
				other=0.0,
			)
			acc_lo = tl.dot(a, tl.trans(w_lo), acc_lo)
			acc_hi = tl.dot(a, tl.trans(w_hi), acc_hi)

		if SPLIT_K > 1:
			tile = pid_m * tl.num_programs(1) + pid_n
			mm = tl.arange(0, BM)
			base = ws_ptr + (tile * SPLIT_K + pid_k) * (BM * 2 * BH)
			tl.store(base + mm[:, None] * (2 * BH) + jj[None, :], acc_lo)
			tl.store(base + mm[:, None] * (2 * BH) + BH + jj[None, :], acc_hi)
			tl.debug_barrier()
			prev = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
			tl.debug_barrier()
			if prev == SPLIT_K - 1:
				acc_lo = tl.zeros((BM, BH), dtype=tl.float32)
				acc_hi = tl.zeros((BM, BH), dtype=tl.float32)
				for z in range(SPLIT_K):
					bz = ws_ptr + (tile * SPLIT_K + z) * (BM * 2 * BH)
					acc_lo += tl.load(bz + mm[:, None] * (2 * BH) + jj[None, :], cache_modifier=".cg")
					acc_hi += tl.load(bz + mm[:, None] * (2 * BH) + BH + jj[None, :], cache_modifier=".cg")
				tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
				_epilogue(
					acc_lo,
					acc_hi,
					rows,
					row_ok,
					cols_lo,
					cols_hi,
					ok_lo,
					ok_hi,
					j0_or_zero(EPI, pid_n, HALF, BH),
					is_rope_or_false(EPI, pid_n, n_rope_tiles),
					out_ptr,
					res_ptr,
					cos_ptr,
					sin_ptr,
					stride_om,
					stride_rm,
					EPI,
					BH,
					HALF,
				)
		else:
			_epilogue(
				acc_lo,
				acc_hi,
				rows,
				row_ok,
				cols_lo,
				cols_hi,
				ok_lo,
				ok_hi,
				j0_or_zero(EPI, pid_n, HALF, BH),
				is_rope_or_false(EPI, pid_n, n_rope_tiles),
				out_ptr,
				res_ptr,
				cos_ptr,
				sin_ptr,
				stride_om,
				stride_rm,
				EPI,
				BH,
				HALF,
			)

	@triton.jit
	def j0_or_zero(EPI: tl.constexpr, pid_n, HALF: tl.constexpr, BH: tl.constexpr):
		if EPI == 0:
			return (pid_n % (HALF // BH)) * BH
		else:
			return pid_n * 0

	@triton.jit
	def is_rope_or_false(EPI: tl.constexpr, pid_n, n_rope_tiles):
		if EPI == 0:
			return pid_n < n_rope_tiles
		else:
			return pid_n < 0

	@triton.jit
	def _epilogue(
		acc_lo,
		acc_hi,
		rows,
		row_ok,
		cols_lo,
		cols_hi,
		ok_lo,
		ok_hi,
		j0,
		is_rope,
		out_ptr,
		res_ptr,
		cos_ptr,
		sin_ptr,
		stride_om,
		stride_rm,
		EPI: tl.constexpr,
		BH: tl.constexpr,
		HALF: tl.constexpr,
	):
		jj = tl.arange(0, BH)
		lo = acc_lo.to(tl.bfloat16).to(tl.float32)
		hi = acc_hi.to(tl.bfloat16).to(tl.float32)
		if EPI == 0:
			jr = j0 + jj
			cs = tl.load(cos_ptr + rows[:, None] * HALF + jr[None, :], mask=row_ok[:, None], other=1.0)
			sn = tl.load(sin_ptr + rows[:, None] * HALF + jr[None, :], mask=row_ok[:, None], other=0.0)
			r_lo = lo * cs - hi * sn
			r_hi = hi * cs + lo * sn
			o_lo = tl.where(is_rope, r_lo, lo).to(tl.bfloat16)
			o_hi = tl.where(is_rope, r_hi, hi).to(tl.bfloat16)
			tl.store(out_ptr + rows[:, None] * stride_om + cols_lo[None, :], o_lo, mask=row_ok[:, None])
			tl.store(out_ptr + rows[:, None] * stride_om + cols_hi[None, :], o_hi, mask=row_ok[:, None])
		elif EPI == 1:
			g = lo
			sg = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
			o = (sg * hi).to(tl.bfloat16)
			tl.store(out_ptr + rows[:, None] * stride_om + cols_lo[None, :], o, mask=row_ok[:, None])
		else:
			r_lo = tl.load(
				res_ptr + rows[:, None] * stride_rm + cols_lo[None, :],
				mask=row_ok[:, None] & ok_lo[None, :],
				other=0.0,
			).to(tl.float32)
			r_hi = tl.load(
				res_ptr + rows[:, None] * stride_rm + cols_hi[None, :],
				mask=row_ok[:, None] & ok_hi[None, :],
				other=0.0,
			).to(tl.float32)
			tl.store(
				out_ptr + rows[:, None] * stride_om + cols_lo[None, :],
				(lo + r_lo).to(tl.bfloat16),
				mask=row_ok[:, None] & ok_lo[None, :],
			)
			tl.store(
				out_ptr + rows[:, None] * stride_om + cols_hi[None, :],
				(hi + r_hi).to(tl.bfloat16),
				mask=row_ok[:, None] & ok_hi[None, :],
			)

	@triton.jit
	def _attn_kernel(
		q_ptr,
		kp_ptr,
		vp_ptr,
		ks_ptr,
		vs_ptr,
		mask_ptr,
		out_ptr,
		Lq,
		Lp,
		Lk,
		stride_qm,
		stride_kpb,
		stride_kpl,
		stride_vpb,
		stride_vpl,
		stride_ksm,
		stride_mb,
		stride_mq,
		stride_om,
		scale,
		H: tl.constexpr,
		GROUPS: tl.constexpr,
		D: tl.constexpr,
		HAS_SUFFIX: tl.constexpr,
		BQ: tl.constexpr,
		BN: tl.constexpr,
	):
		"""One (batch, head, query block): two-pass softmax over prefix keys [0, Lp) and suffix keys [Lp, Lk)."""
		pid_bh = tl.program_id(0)
		pid_q = tl.program_id(1)
		b = pid_bh // H
		h = pid_bh % H
		kvh = h // GROUPS
		qi = pid_q * BQ + tl.arange(0, BQ)
		q_ok = qi < Lq
		dd = tl.arange(0, D)
		nn = tl.arange(0, BN)
		q = tl.load(q_ptr + (b * Lq + qi)[:, None] * stride_qm + (h * D + dd)[None, :], mask=q_ok[:, None], other=0.0)
		neg = -3.4028234663852886e38

		m_i = tl.full((BQ,), neg, dtype=tl.float32)
		l_i = tl.zeros((BQ,), dtype=tl.float32)
		for n0 in range(0, Lk, BN):
			idx = n0 + nn
			in_pre = idx < Lp
			k = tl.load(
				kp_ptr + b * stride_kpb + idx[:, None] * stride_kpl + (kvh * D + dd)[None, :],
				mask=in_pre[:, None],
				other=0.0,
			)
			if HAS_SUFFIX:
				in_suf = (idx >= Lp) & (idx < Lk)
				k += tl.load(
					ks_ptr + (b * Lq + idx - Lp)[:, None] * stride_ksm + (kvh * D + dd)[None, :],
					mask=in_suf[:, None],
					other=0.0,
				)
			s = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
			s = (s * scale).to(tl.bfloat16).to(tl.float32)
			mk = tl.load(
				mask_ptr + b * stride_mb + qi[:, None] * stride_mq + idx[None, :],
				mask=q_ok[:, None] & (idx < Lk)[None, :],
				other=0,
			)
			s = tl.where(mk != 0, s, neg)
			s = tl.where((idx < Lk)[None, :], s, float("-inf"))
			m_new = tl.maximum(m_i, tl.max(s, axis=1))
			l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(s - m_new[:, None]), axis=1)
			m_i = m_new

		acc = tl.zeros((BQ, D), dtype=tl.float32)
		for n0 in range(0, Lk, BN):
			idx = n0 + nn
			in_pre = idx < Lp
			k = tl.load(
				kp_ptr + b * stride_kpb + idx[:, None] * stride_kpl + (kvh * D + dd)[None, :],
				mask=in_pre[:, None],
				other=0.0,
			)
			v = tl.load(
				vp_ptr + b * stride_vpb + idx[:, None] * stride_vpl + (kvh * D + dd)[None, :],
				mask=in_pre[:, None],
				other=0.0,
			)
			if HAS_SUFFIX:
				in_suf = (idx >= Lp) & (idx < Lk)
				k += tl.load(
					ks_ptr + (b * Lq + idx - Lp)[:, None] * stride_ksm + (kvh * D + dd)[None, :],
					mask=in_suf[:, None],
					other=0.0,
				)
				v += tl.load(
					vs_ptr + (b * Lq + idx - Lp)[:, None] * stride_ksm + (kvh * D + dd)[None, :],
					mask=in_suf[:, None],
					other=0.0,
				)
			s = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
			s = (s * scale).to(tl.bfloat16).to(tl.float32)
			mk = tl.load(
				mask_ptr + b * stride_mb + qi[:, None] * stride_mq + idx[None, :],
				mask=q_ok[:, None] & (idx < Lk)[None, :],
				other=0,
			)
			s = tl.where(mk != 0, s, neg)
			s = tl.where((idx < Lk)[None, :], s, float("-inf"))
			p = (tl.exp(s - m_i[:, None]) / l_i[:, None]).to(tl.bfloat16)
			acc = tl.dot(p, v, acc)
		tl.store(
			out_ptr + (b * Lq + qi)[:, None] * stride_om + (h * D + dd)[None, :],
			acc.to(tl.bfloat16),
			mask=q_ok[:, None],
		)


def _rope_tables(positions: Tensor, head_dim: int, max_wavelength: float = 10_000.0) -> tuple[Tensor, Tensor]:
	"""cos/sin [B * L, head_dim // 2] exactly as LeRobot ``apply_rope`` computes them."""
	d_half = head_dim // 2
	freq_exponents = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32, device=positions.device)
	timescale = max_wavelength**freq_exponents
	radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)
	return torch.cos(radians).reshape(-1, d_half).contiguous(), torch.sin(radians).reshape(-1, d_half).contiguous()


class FusedExpert:
	"""Holds packed expert weights and runs the fused denoise forward. Build with :func:`apply_fused_expert`."""

	BH = 16
	# Per-op launch configs (BM, BK, SPLIT_K, num_warps, num_stages); attention (BQ, BN, num_warps). Tuned on an
	# RTX 5090 at batch 1 (M = 50); see :meth:`set_config`.
	DEFAULT_CFG: dict[str, tuple[int, ...]] = {
		"qkv": (16, 64, 1, 4, 3),
		"q": (16, 64, 1, 4, 3),
		"o": (32, 64, 2, 4, 4),
		"gu": (64, 64, 1, 4, 3),
		"down": (32, 32, 4, 2, 4),
		"attn": (16, 128, 8),
	}

	def __init__(self, model: Any) -> None:
		if triton is None:
			raise RuntimeError("fused expert needs Triton")
		vwe = model.policy.model.vlm_with_expert
		if "cross" not in vwe.attention_mode or vwe.num_expert_layers != vwe.num_vlm_layers:
			raise ValueError("fused expert supports cross_attn mode with one expert layer per VLM layer")
		if getattr(vwe, "_hoist_cross_kv", False) or getattr(vwe, "_fused_expert_proj", False):
			raise ValueError("fused expert replaces --hoist-kv / --fuse-proj; do not combine them")
		self.vwe = vwe
		ex = vwe.lm_expert
		cfg = ex.config
		self.H = int(cfg.num_attention_heads)
		self.KVH = int(cfg.num_key_value_heads)
		self.D = int(cfg.head_dim)
		self.hidden = int(cfg.hidden_size)
		self.inter = int(cfg.intermediate_size)
		self.eps = float(cfg.rms_norm_eps)
		if self.D // 2 % self.BH != 0:
			raise ValueError("head_dim / 2 must be a multiple of the tile width")
		self.layers = []
		for i, layer in enumerate(ex.layers):
			sa, mlp = layer.self_attn, layer.mlp
			cross = vwe.self_attn_every_n_layers > 0 and i % vwe.self_attn_every_n_layers != 0
			for lin in (sa.q_proj, sa.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
				if lin.bias is not None or lin.weight.dtype != torch.bfloat16:
					raise ValueError("fused expert expects bias-free bf16 q/o/mlp projections")
			if cross:
				w_attn = sa.q_proj.weight.detach().contiguous()
			else:
				w_attn = torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], 0).detach().contiguous()
			self.layers.append(
				{
					"cross": cross,
					"layer": layer,
					"w_attn": w_attn,
					"nw1": layer.input_layernorm.weight.detach().contiguous(),
					"nw2": layer.post_attention_layernorm.weight.detach().contiguous(),
					"w_o": sa.o_proj.weight.detach().contiguous(),
					"w_gu": torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], 0).detach().contiguous(),
					"w_d": mlp.down_proj.weight.detach().contiguous(),
				}
			)
		self._state_key: int | None = None
		self._state: dict[str, Any] = {}
		self.cfg = dict(self.DEFAULT_CFG)
		self._ws: dict[Any, tuple[Tensor, Tensor]] = {}

	def set_config(self, **cfg: tuple[int, ...]) -> None:
		"""Override launch configs, e.g. ``set_config(down=(64, 64, 4, 4, 3), attn=(16, 64, 4))``."""
		for k, v in cfg.items():
			if k not in self.DEFAULT_CFG:
				raise KeyError(k)
			self.cfg[k] = tuple(v)

	def _workspace(self, dev: torch.device, n_tiles: int, split: int, bm: int) -> tuple[Tensor, Tensor]:
		"""fp32 partials + per-tile arrival counters for split-K (zeroed once; the last arriver resets its counter).
		Allocated outside CUDA-graph capture by the warm-up call that first needs it."""
		key = (str(dev), n_tiles, split, bm)
		buf = self._ws.get(key)
		if buf is None:
			if torch.cuda.is_current_stream_capturing():
				raise RuntimeError("fused expert split-K workspace must be allocated before capture (warm up first)")
			ws = torch.empty((n_tiles * split * bm * 2 * self.BH,), dtype=torch.float32, device=dev)
			cnt = torch.zeros((n_tiles,), dtype=torch.int32, device=dev)
			buf = (ws, cnt)
			self._ws[key] = buf
		return buf

	# ------------------------------------------------------------------ per-prefix state
	def _prepare(self, attention_mask: Tensor, position_ids: Tensor, past_key_values: dict) -> dict[str, Any]:
		"""Prefix-only work, once per prefix: RoPE tables and the cross layers' expert K/V (as LeRobot computes them)."""
		if self._state_key == id(past_key_values) and self._state.get("pkv") is past_key_values:
			return self._state
		st: dict[str, Any] = {"pkv": past_key_values}
		st["cos_self"], st["sin_self"] = _rope_tables(position_ids, self.D)
		rel = position_ids - torch.min(position_ids, dim=1, keepdim=True).values
		st["cos_cross"], st["sin_cross"] = _rope_tables(rel, self.D)
		kv = {}
		for i, L in enumerate(self.layers):
			if not L["cross"]:
				continue
			sa = L["layer"].self_attn
			ks = past_key_values[i]["key_states"]
			vs = past_key_values[i]["value_states"]
			_k = ks.to(dtype=sa.k_proj.weight.dtype).view(*ks.shape[:2], -1)
			_v = vs.to(dtype=sa.v_proj.weight.dtype).view(*vs.shape[:2], -1)
			ek = sa.k_proj(_k)
			ev = sa.v_proj(_v)
			# Attention runs in bf16 under autocast (scores and P @ V): keep the bf16 rounding of K and V.
			kv[i] = (ek.to(torch.bfloat16).contiguous(), ev.to(torch.bfloat16).contiguous())
		st["cross_kv"] = kv
		self._state_key = id(past_key_values)
		self._state = st
		return st

	# ------------------------------------------------------------------ kernels
	def _linear(self, op, x, w, out, *, nw=None, res=None, cos=None, sin=None, epi, n_rope_tiles=0, plain_base=0):
		M, K = x.shape
		BH = self.BH
		bm, bk, split, warps, stages = self.cfg[op]
		if epi == 0:
			n_plain = (w.shape[0] - plain_base) // (2 * BH)
			n_tiles = n_rope_tiles + n_plain
			n_out = w.shape[0]
			hi_offset = 0
		elif epi == 1:
			n_tiles = self.inter // BH
			n_out = self.inter
			hi_offset = self.inter
		else:
			n_out = w.shape[0]
			n_tiles = triton.cdiv(n_out, 2 * BH)
			hi_offset = 0
		grid = (triton.cdiv(M, bm), n_tiles, split)
		if split > 1:
			ws, cnt = self._workspace(x.device, grid[0] * n_tiles, split, bm)
		else:
			ws = cnt = out
		_linear_kernel[grid](
			x,
			w,
			nw if nw is not None else x,
			out,
			res if res is not None else out,
			cos if cos is not None else x,
			sin if sin is not None else x,
			ws,
			cnt,
			M,
			K,
			n_out,
			x.stride(0),
			w.stride(0),
			out.stride(0),
			res.stride(0) if res is not None else 0,
			self.eps,
			n_rope_tiles,
			hi_offset,
			plain_base,
			NORM=nw is not None,
			EPI=epi,
			BM=bm,
			BH=BH,
			BK=bk,
			HALF=self.D // 2,
			HEAD=self.D,
			SPLIT_K=split,
			num_warps=warps,
			num_stages=stages,
		)
		return out

	def _attention(self, qkv, kp, vp, ks, vs, mask, out, *, B, Lq, Lp, Lk, has_suffix):
		bq, bn, warps = self.cfg["attn"]
		grid = (B * self.H, triton.cdiv(Lq, bq))
		_attn_kernel[grid](
			qkv,
			kp,
			vp,
			ks if ks is not None else qkv,
			vs if vs is not None else qkv,
			mask,
			out,
			Lq,
			Lp,
			Lk,
			qkv.stride(0),
			kp.stride(0),
			kp.stride(1),
			vp.stride(0),
			vp.stride(1),
			ks.stride(0) if ks is not None else 0,
			mask.stride(0),
			mask.stride(1),
			out.stride(0),
			float(self.D) ** -0.5,
			H=self.H,
			GROUPS=self.H // self.KVH,
			D=self.D,
			HAS_SUFFIX=has_suffix,
			BQ=bq,
			BN=bn,
			num_warps=warps,
			num_stages=2,
		)
		return out

	@torch.no_grad()
	def forward(self, attention_mask: Tensor, position_ids: Tensor, past_key_values: dict, x: Tensor) -> Tensor:
		"""Expert stack for one denoise step: ``x`` [B, Lq, hidden] bf16 -> hidden states before the final norm."""
		B, Lq, hid = x.shape
		M = B * Lq
		st = self._prepare(attention_mask, position_ids, past_key_values)
		mask = attention_mask if attention_mask.dtype != torch.bool else attention_mask.view(torch.uint8)
		if mask.stride(-1) != 1:
			mask = mask.contiguous()
		h = x.reshape(M, hid).to(torch.bfloat16).contiguous()
		dev = x.device
		qd, kvd = self.H * self.D, self.KVH * self.D
		att = torch.empty((M, qd), dtype=torch.bfloat16, device=dev)
		tiles_q = self.H * (self.D // 2 // self.BH)
		tiles_kv_rope = self.KVH * (self.D // 2 // self.BH)
		for i, L in enumerate(self.layers):
			pkv = past_key_values[i]
			kp, vp = pkv["key_states"], pkv["value_states"]
			Lp = int(kp.shape[1])
			if L["cross"]:
				q = torch.empty((M, qd), dtype=torch.bfloat16, device=dev)
				self._linear(
					"q",
					h,
					L["w_attn"],
					q,
					nw=L["nw1"],
					cos=st["cos_cross"],
					sin=st["sin_cross"],
					epi=0,
					n_rope_tiles=tiles_q,
					plain_base=qd,
				)
				ek, ev = st["cross_kv"][i]
				self._attention(
					q,
					ek,
					ev,
					None,
					None,
					mask,
					att,
					B=B,
					Lq=Lq,
					Lp=Lp,
					Lk=Lp,
					has_suffix=False,
				)
			else:
				qkv = torch.empty((M, qd + 2 * kvd), dtype=torch.bfloat16, device=dev)
				self._linear(
					"qkv",
					h,
					L["w_attn"],
					qkv,
					nw=L["nw1"],
					cos=st["cos_self"],
					sin=st["sin_self"],
					epi=0,
					n_rope_tiles=tiles_q + tiles_kv_rope,
					plain_base=qd + kvd,
				)
				kp2 = kp.reshape(B, Lp, kvd)
				vp2 = vp.reshape(B, Lp, kvd)
				self._attention(
					qkv,
					kp2,
					vp2,
					qkv[:, qd : qd + kvd],
					qkv[:, qd + kvd :],
					mask,
					att,
					B=B,
					Lq=Lq,
					Lp=Lp,
					Lk=Lp + Lq,
					has_suffix=True,
				)
			h1 = torch.empty_like(h)
			self._linear("o", att, L["w_o"], h1, res=h, epi=2)
			g = torch.empty((M, self.inter), dtype=torch.bfloat16, device=dev)
			self._linear("gu", h1, L["w_gu"], g, nw=L["nw2"], epi=1)
			h2 = torch.empty_like(h)
			self._linear("down", g, L["w_d"], h2, res=h1, epi=2)
			h = h2
		return h.view(B, Lq, hid)


def apply_fused_expert(model: Any) -> FusedExpert:
	"""Route the expert's denoise forward through :class:`FusedExpert` (prefix fill and other calls stay LeRobot's)."""
	vwe = model.policy.model.vlm_with_expert
	if getattr(vwe, _FUSED_STATE, None) is not None:
		return getattr(vwe, _FUSED_STATE)
	fe = FusedExpert(model)
	orig_forward = vwe.forward

	@torch._dynamo.disable
	def forward(
		attention_mask=None,
		position_ids=None,
		past_key_values=None,
		inputs_embeds=None,
		use_cache=None,
		fill_kv_cache=None,
	):
		if fill_kv_cache or not past_key_values or inputs_embeds is None or inputs_embeds[0] is not None:
			return orig_forward(
				attention_mask=attention_mask,
				position_ids=position_ids,
				past_key_values=past_key_values,
				inputs_embeds=inputs_embeds,
				use_cache=use_cache,
				fill_kv_cache=fill_kv_cache,
			)
		hs = fe.forward(attention_mask, position_ids, past_key_values, inputs_embeds[1])
		return [None, vwe.lm_expert.norm(hs)], past_key_values

	vwe.forward = forward
	setattr(vwe, _FUSED_STATE, fe)
	return fe

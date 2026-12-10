"""Less redundant work in the SmolVLA flow expert's denoise loop (inference only, per model instance).

``sample_actions`` runs the action expert ``num_steps`` (10) times against the VLM prefix KV cache. Two patches:

``hoist_cross_kv`` (bitwise equal to the unpatched model)
	In ``cross_attn`` mode every other expert layer attends to the cached prefix keys / values. LeRobot's
	``forward_cross_attn_layer`` re-projects them through the expert's ``k_proj`` / ``v_proj`` and re-expands them for
	GQA (incl. the fp32 key upcast of its eager attention) on every denoise step, although they only depend on the
	prefix. The patch runs exactly those ops once, right after the prefix pass, stores the results next to the cache
	entry, and the denoise steps reuse them. Same ops on the same inputs, so the outputs are bit for bit the same;
	per call it saves 9 of the 10 copies of 16 GEMMs (M = prefix length) and their elementwise kernels.

``fuse_expert_projections`` (not guaranteed bitwise: one wider GEMM may pick another cuBLAS kernel)
	The expert's self-attention layers project the same input through ``q_proj``, ``k_proj`` and ``v_proj``, and every
	expert MLP through ``gate_proj`` and ``up_proj``. The patch concatenates those weights and runs one GEMM each,
	splitting the result: 32 fewer GEMM launches per denoise step.

Both patches are inert for the prefix pass and for anything but LeRobot's eager attention (e.g. ``use_sdpa_attention``
installs its own; the cross-KV hoist then falls back to the original method).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

_EXPERT_KV = "_expert_kv"


def _modules():
	from lerobot.policies.smolvla import smolvlm_with_expert as swe

	return swe


def _is_cross_layer(vwe: Any, layer_idx: int) -> bool:
	"""Mirrors SmolVLMWithExpertModel.forward's choice for the denoise pass (fill_kv_cache=False)."""
	if "cross" not in vwe.attention_mode:
		return False
	return not (vwe.self_attn_every_n_layers > 0 and layer_idx % vwe.self_attn_every_n_layers == 0)


def _uses_eager_attention(vwe: Any) -> bool:
	fn = vwe.get_attention_interface()
	return getattr(fn, "__func__", None) is type(vwe).eager_attention_forward


def _expand_kv(vwe: Any, states: Tensor, batch_size: int, head_dim: int) -> Tensor:
	"""The GQA expand + reshape of LeRobot's ``eager_attention_forward`` (same ops)."""
	n_kv = vwe.num_key_value_heads
	groups = vwe.num_attention_heads // n_kv
	seq = states.shape[1]
	states = states[:, :, :, None, :].expand(batch_size, seq, n_kv, groups, head_dim)
	return states.reshape(batch_size, seq, n_kv * groups, head_dim)


def hoist_cross_kv(model: Any) -> None:
	"""Compute the expert's cross-attention K/V (projection + GQA expand + fp32 keys) once per prefix, not per step."""
	vwe = model.policy.model.vlm_with_expert
	if "cross" not in vwe.attention_mode:
		return
	if getattr(vwe, "_hoist_cross_kv", False):
		return
	if not _uses_eager_attention(vwe):
		raise ValueError("hoist_cross_kv reproduces LeRobot's eager attention; apply it before any attention swap")
	swe = _modules()
	orig_forward = vwe.forward
	orig_cross = vwe.forward_cross_attn_layer

	def forward(
		attention_mask=None,
		position_ids=None,
		past_key_values=None,
		inputs_embeds=None,
		use_cache=None,
		fill_kv_cache=None,
	):
		out, pkv = orig_forward(
			attention_mask=attention_mask,
			position_ids=position_ids,
			past_key_values=past_key_values,
			inputs_embeds=inputs_embeds,
			use_cache=use_cache,
			fill_kv_cache=fill_kv_cache,
		)
		if not (fill_kv_cache and use_cache and pkv):
			return out, pkv
		layers = vwe.get_model_layers([vwe.get_vlm_model().text_model, vwe.lm_expert])
		head_dim = vwe.vlm.config.text_config.head_dim
		for layer_idx in range(vwe.num_vlm_layers):
			expert_layer = layers[1][layer_idx]
			if expert_layer is None or not _is_cross_layer(vwe, layer_idx) or layer_idx not in pkv:
				continue
			key_states = pkv[layer_idx]["key_states"]
			value_states = pkv[layer_idx]["value_states"]
			batch_size = key_states.shape[0]
			# --- as in forward_cross_attn_layer ---
			_key_states = key_states.to(dtype=expert_layer.self_attn.k_proj.weight.dtype).view(
				*key_states.shape[:2], -1
			)
			expert_key_states = expert_layer.self_attn.k_proj(_key_states).view(
				*_key_states.shape[:-1], -1, expert_layer.self_attn.head_dim
			)
			_value_states = value_states.to(dtype=expert_layer.self_attn.v_proj.weight.dtype).view(
				*value_states.shape[:2], -1
			)
			expert_value_states = expert_layer.self_attn.v_proj(_value_states).view(
				*_value_states.shape[:-1], -1, expert_layer.self_attn.head_dim
			)
			# --- as in eager_attention_forward (key/value side only) ---
			k = _expand_kv(vwe, expert_key_states, batch_size, head_dim).to(dtype=torch.float32)
			v = _expand_kv(vwe, expert_value_states, batch_size, head_dim)
			pkv[layer_idx][_EXPERT_KV] = (k, v, int(expert_key_states.shape[1]))
		return out, pkv

	def forward_cross_attn_layer(
		model_layers,
		inputs_embeds,
		layer_idx,
		position_ids,
		attention_mask,
		batch_size,
		head_dim,
		use_cache: bool = True,
		fill_kv_cache: bool = True,
		past_key_values=None,
	):
		cached = None
		if not fill_kv_cache and past_key_values and layer_idx in past_key_values:
			cached = past_key_values[layer_idx].get(_EXPERT_KV)
		expert_layer = model_layers[1][layer_idx]
		if cached is None or expert_layer is None or len(inputs_embeds) != 2 or inputs_embeds[0] is not None:
			return orig_cross(
				model_layers,
				inputs_embeds,
				layer_idx,
				position_ids,
				attention_mask,
				batch_size,
				head_dim,
				use_cache=use_cache,
				fill_kv_cache=fill_kv_cache,
				past_key_values=past_key_values,
			)
		k32, v, kv_len = cached
		# --- as in forward_cross_attn_layer, expert branch, with the K/V side precomputed ---
		expert_hidden_states = expert_layer.input_layernorm(inputs_embeds[1])
		expert_input_shape = expert_hidden_states.shape[:-1]
		expert_hidden_shape = (*expert_input_shape, -1, expert_layer.self_attn.head_dim)
		expert_hidden_states = expert_hidden_states.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
		expert_query_state = expert_layer.self_attn.q_proj(expert_hidden_states).view(expert_hidden_shape)
		expert_position_id = position_ids - torch.min(position_ids, dim=1, keepdim=True).values
		expert_attention_mask = attention_mask[:, -inputs_embeds[1].shape[1] :, :kv_len:]
		expert_query_states = swe.apply_rope(expert_query_state, expert_position_id)
		# --- as in eager_attention_forward, query side ---
		n_heads = vwe.num_attention_heads
		query_states = expert_query_states.to(dtype=torch.float32).transpose(1, 2)
		key_states = k32.transpose(1, 2)
		att_weights = torch.matmul(query_states, key_states.transpose(2, 3))
		att_weights *= head_dim**-0.5
		att_weights = att_weights.to(dtype=torch.float32)
		big_neg = torch.finfo(att_weights.dtype).min
		masked_att_weights = torch.where(expert_attention_mask[:, None, :, :], att_weights, big_neg)
		probs = torch.nn.functional.softmax(masked_att_weights, dim=-1)
		probs = probs.to(dtype=v.dtype)
		att_output = torch.matmul(probs, v.permute(0, 2, 1, 3))
		att_output = att_output.permute(0, 2, 1, 3)
		att_output = att_output.reshape(batch_size, -1, n_heads * head_dim)
		return [att_output], past_key_values  # the expert-only branch of the original returns a 1-element list

	vwe.forward = forward
	vwe.forward_cross_attn_layer = forward_cross_attn_layer
	vwe._hoist_cross_kv = True


def _concat_linear(mods: list[torch.nn.Linear]) -> tuple[Tensor, Tensor | None, list[int]]:
	w = torch.cat([m.weight.detach() for m in mods], dim=0).contiguous()
	if any(m.bias is not None for m in mods):
		b = torch.cat([m.bias.detach() if m.bias is not None else torch.zeros_like(m.weight[:, 0]) for m in mods])
	else:
		b = None
	return w, b, [int(m.out_features) for m in mods]


def fuse_expert_projections(model: Any) -> None:
	"""One GEMM for the expert's self-attention q/k/v and one for every expert MLP's gate/up projection."""
	vwe = model.policy.model.vlm_with_expert
	if getattr(vwe, "_fused_expert_proj", False):
		return
	swe = _modules()

	for layer in vwe.lm_expert.layers:
		mlp = layer.mlp
		w, b, sizes = _concat_linear([mlp.gate_proj, mlp.up_proj])

		def mlp_forward(x, _w=w, _b=b, _sizes=sizes, _mlp=mlp):
			gate, up = F.linear(x, _w, _b).split(_sizes, dim=-1)
			return _mlp.down_proj(_mlp.act_fn(gate) * up)

		mlp.forward = mlp_forward
		attn = layer.self_attn
		if attn.k_proj.in_features == attn.q_proj.in_features:  # self-attention layer (cross layers read prefix KV)
			attn._qkv = _concat_linear([attn.q_proj, attn.k_proj, attn.v_proj])

	orig_attn = vwe.forward_attn_layer

	def forward_attn_layer(
		model_layers,
		inputs_embeds,
		layer_idx,
		position_ids,
		attention_mask,
		batch_size,
		head_dim,
		use_cache: bool = True,
		fill_kv_cache: bool = True,
		past_key_values=None,
	):
		expert_layer = model_layers[1][layer_idx] if len(model_layers) > 1 else None
		fusable = (
			not fill_kv_cache
			and len(inputs_embeds) == 2
			and inputs_embeds[0] is None
			and inputs_embeds[1] is not None
			and expert_layer is not None
			and getattr(expert_layer.self_attn, "_qkv", None) is not None
		)
		if not fusable:
			return orig_attn(
				model_layers,
				inputs_embeds,
				layer_idx,
				position_ids,
				attention_mask,
				batch_size,
				head_dim,
				use_cache=use_cache,
				fill_kv_cache=fill_kv_cache,
				past_key_values=past_key_values,
			)
		# --- as in forward_attn_layer for the expert stream alone, with one q/k/v GEMM ---
		layer = expert_layer
		hidden_states = layer.input_layernorm(inputs_embeds[1])
		input_shape = hidden_states.shape[:-1]
		hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
		hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
		w, b, sizes = layer.self_attn._qkv
		q, k, v = F.linear(hidden_states, w, b).split(sizes, dim=-1)
		# the original concatenates the (single) stream on dim 1, which also makes contiguous copies
		query_states = torch.cat([q.view(hidden_shape)], dim=1)
		key_states = torch.cat([k.view(hidden_shape)], dim=1)
		value_states = torch.cat([v.view(hidden_shape)], dim=1)
		seq_len = query_states.shape[1]
		if seq_len < position_ids.shape[1]:
			_position_ids = position_ids[:, :seq_len]
			_attention_mask = attention_mask[:, :seq_len, :seq_len]
		else:
			_position_ids = position_ids
			_attention_mask = attention_mask
		query_states = swe.apply_rope(query_states, _position_ids)
		key_states = swe.apply_rope(key_states, _position_ids)
		if use_cache:
			key_states = torch.cat([past_key_values[layer_idx]["key_states"], key_states], dim=1)
			value_states = torch.cat([past_key_values[layer_idx]["value_states"], value_states], dim=1)
		att_output = vwe.get_attention_interface()(
			_attention_mask, batch_size, head_dim, query_states, key_states, value_states
		)
		return [att_output], past_key_values

	vwe.forward_attn_layer = forward_attn_layer
	vwe._fused_expert_proj = True


def apply_fast_expert(model: Any, *, hoist_kv: bool = True, fuse_proj: bool = False) -> list[str]:
	"""Apply the selected patches; returns their names (for health / logs)."""
	applied = []
	if hoist_kv:
		hoist_cross_kv(model)
		applied.append("hoist_cross_kv")
	if fuse_proj:
		fuse_expert_projections(model)
		applied.append("fuse_expert_proj")
	return applied

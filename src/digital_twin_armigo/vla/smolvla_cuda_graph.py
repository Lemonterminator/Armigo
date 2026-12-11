"""CUDA-graph runner for ``SmolVLAWithEndHead.predict_chunk`` (batch-1 latency is launch-bound in eager mode).

Eager SmolVLA issues ~15.7k CUDA kernels per chunk; on an RTX 5090 the GPU is busy for ~34 ms of a ~200 ms call. This
runner captures the whole GPU part of ``predict_chunk`` (image resize/pad, SigLIP, VLM prefix KV fill, the
``num_steps`` flow-expert Euler steps, End-Step Head) once per batch size and replays it.

Bitwise equality with eager is the design goal. Capture needs a few data-independent host-side pieces made static. Each
one is computed eagerly once, outside the capture, and then reused, so the replayed kernels are exactly the eager ones:

- SigLIP position ids: ``bucketize`` + a boolean-mask scatter, which is a host sync. For a fixed image size they depend
  only on the patch grid, the same constant folding the Intel/OpenVINO export needed.
- SigLIP ``patch_attention_mask``: built on the CPU per call. It is now a cached all-ones device tensor, and the derived
  attention mask is the one eager produced.
- LeRobot ``torch.tensor(<python list/scalar>, device=cuda)`` constants (attention-mask lists, the image-embedding
  scale) and the image special-token ids are cached on the device.

Language tokens are produced outside the graph (``model.tokenize_tasks``, CPU cache) and copied into a static buffer,
so tasks may differ per call and per row. Noise is likewise copied in; ``noise=None`` draws it exactly like LeRobot's
``sample_noise`` (``torch.normal`` on the device) before replay.

The patches live only inside :meth:`SmolVLAGraphRunner._patched` (warm-up + capture). Replay runs no Python model code.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Mapping
from typing import Any

import torch
from torch import Tensor

from .contract import STUDENT_CAMERAS

OBS_STATE = "observation.state"
OBS_LANGUAGE_TOKENS = "observation.language.tokens"
OBS_LANGUAGE_ATTENTION_MASK = "observation.language.attention_mask"


class _CachedTensorTorch:
	"""Proxy for the ``torch`` module seen by ``modeling_smolvla``: ``torch.tensor(<python data>, device=cuda)`` returns
	a cached device tensor (keyed by value, dtype, device), and everything else passes through."""

	def __init__(self, real_torch: Any, cache: dict[tuple[str, str, str], Tensor]) -> None:
		self._torch = real_torch
		self._cache = cache

	def _tensor(self, data: Any, *args: Any, **kwargs: Any) -> Tensor:
		dev = kwargs.get("device")
		if isinstance(data, (list, tuple, float, int, bool)) and dev is not None and torch.device(dev).type == "cuda":
			key = (repr(data), str(kwargs.get("dtype")), str(dev))
			t = self._cache.get(key)
			if t is None:
				if torch.cuda.is_current_stream_capturing():
					raise RuntimeError(f"uncached torch.tensor constant during capture: {key}")
				t = self._torch.tensor(data, *args, **kwargs)
				self._cache[key] = t
			return t
		return self._torch.tensor(data, *args, **kwargs)

	def __getattr__(self, name: str) -> Any:
		if name == "tensor":
			return self._tensor
		return getattr(self._torch, name)


class _GraphEntry:
	__slots__ = ("graph", "inputs", "noise", "actions", "probs", "pooled")

	def __init__(self) -> None:
		self.graph: torch.cuda.CUDAGraph | None = None
		self.inputs: dict[str, Tensor] = {}
		self.noise: Tensor | None = None
		self.actions: Tensor | None = None
		self.probs: Tensor | None = None
		self.pooled: Tensor | None = None


class SmolVLAGraphRunner:
	"""Drop-in replacement for ``model.predict_chunk(batch, noise=...)`` that replays a per-batch-size CUDA graph.

	Inputs must keep the model's camera shapes. ``batch`` holds float images in [0, 1] (as the policy server builds
	them), ``observation.state`` and either ``task`` (list of str) or pre-tokenized language tensors.

	Returned tensors are fresh copies; ``model.last_pooled_prefix`` is set as eager ``predict_chunk`` would.
	"""

	def __init__(self, model: Any, *, warmup: int = 2, compile_mode: str | None = None) -> None:
		"""``compile_mode``: optionally ``torch.compile`` the flow model's ``sample_actions`` (Inductor kernel fusion,
		needs Triton; e.g. ``"max-autotune-no-cudagraphs"``) before capture. Fusion can change bf16 rounding, so it is
		not bitwise with eager."""
		if model.action_mean.device.type != "cuda":
			raise ValueError("SmolVLAGraphRunner needs a CUDA model")
		self.model = model
		self.device = model.action_mean.device
		self.warmup = int(warmup)
		self.max_action_dim = int(model.policy.config.max_action_dim)
		self._entries: dict[int, _GraphEntry] = {}
		self._pool = torch.cuda.graph_pool_handle()
		self._lock = threading.RLock()
		self._tensor_cache: dict[tuple[str, str, str], Tensor] = {}
		self._pos_ids: dict[tuple[int, int, int], Tensor] = {}
		self._ones_masks: dict[tuple[int, int, int], Tensor] = {}
		self._bidir_masks: dict[tuple[Any, ...], Any] = {}
		pm = model.policy.model
		self.compile_mode = compile_mode
		if compile_mode:
			pm.sample_actions = torch.compile(pm.sample_actions, mode=compile_mode, dynamic=False)
		# Special-token ids are CPU attributes moved to the device on every call; keep them on the device.
		for name in ("global_image_start_token", "image_end_token"):
			tok = getattr(pm, name, None)
			if isinstance(tok, Tensor):
				setattr(pm, name, tok.to(self.device))

	# ------------------------------------------------------------------ patches
	@contextlib.contextmanager
	def _patched(self) -> Iterator[None]:
		import lerobot.policies.smolvla.modeling_smolvla as msv
		import transformers.models.smolvlm.modeling_smolvlm as msvlm

		vwe = self.model.policy.model.vlm_with_expert
		vision = vwe.get_vlm_model().vision_model
		emb = vision.embeddings
		runner = self

		orig_msv_torch = msv.torch
		orig_bidir = msvlm.create_bidirectional_mask
		orig_emb_forward = emb.forward
		orig_embed_image = vwe.embed_image

		def emb_forward(pixel_values: Tensor, patch_attention_mask: Tensor) -> Tensor:
			key = (int(pixel_values.shape[0]), int(pixel_values.shape[2]), int(pixel_values.shape[3]))
			pos = runner._pos_ids.get(key)
			if pos is None:
				if torch.cuda.is_current_stream_capturing():
					raise RuntimeError(f"SigLIP position ids not precomputed for {key}")
				pos = runner._compute_pos_ids(emb, pixel_values, patch_attention_mask)
				runner._pos_ids[key] = pos
			patch_embeds = emb.patch_embedding(pixel_values)
			embeddings = patch_embeds.flatten(2).transpose(1, 2)
			return embeddings + emb.position_embedding(pos)

		def embed_image(image: Tensor) -> Tensor:
			vm = vwe.get_vlm_model().vision_model
			ps = vm.config.patch_size
			key = (int(image.shape[0]), int(image.shape[2]) // ps, int(image.shape[3]) // ps)
			mask = runner._ones_masks.get(key)
			if mask is None:
				mask = torch.ones(key, dtype=torch.bool, device=image.device)
				runner._ones_masks[key] = mask
			hs = vm(pixel_values=image.to(dtype=vm.dtype), patch_attention_mask=mask).last_hidden_state
			return vwe.get_vlm_model().connector(hs)

		def bidir_mask(*args: Any, **kwargs: Any) -> Any:
			embeds = kwargs.get("inputs_embeds")
			key = (tuple(embeds.shape), str(embeds.dtype)) if embeds is not None else None
			if key is not None and key in runner._bidir_masks:
				return runner._bidir_masks[key]
			if torch.cuda.is_current_stream_capturing():
				raise RuntimeError(f"SigLIP attention mask not precomputed for {key}")
			out = orig_bidir(*args, **kwargs)
			if key is not None:
				runner._bidir_masks[key] = out
			return out

		msv.torch = _CachedTensorTorch(orig_msv_torch, self._tensor_cache)
		msvlm.create_bidirectional_mask = bidir_mask
		emb.forward = emb_forward
		vwe.embed_image = embed_image
		try:
			yield
		finally:
			msv.torch = orig_msv_torch
			msvlm.create_bidirectional_mask = orig_bidir
			emb.forward = orig_emb_forward
			vwe.embed_image = orig_embed_image

	@staticmethod
	def _compute_pos_ids(emb: Any, pixel_values: Tensor, patch_attention_mask: Tensor) -> Tensor:
		"""SmolVLM ``SmolVLMVisionEmbeddings`` position ids, evaluated eagerly (same ops as transformers 5.x)."""
		batch_size, _, max_im_h, max_im_w = pixel_values.shape
		nps = emb.num_patches_per_side
		max_h, max_w = max_im_h // emb.patch_size, max_im_w // emb.patch_size
		boundaries = torch.arange(1 / nps, 1.0, 1 / nps, device=pixel_values.device)
		position_ids = torch.full(size=(batch_size, max_h * max_w), fill_value=0, device=pixel_values.device)
		nb_h = patch_attention_mask[:, :, 0].sum(dim=1)
		nb_w = patch_attention_mask[:, 0, :].sum(dim=1)
		h_idx = torch.arange(patch_attention_mask.size(1), device=pixel_values.device, dtype=torch.float32)
		w_idx = torch.arange(patch_attention_mask.size(2), device=pixel_values.device, dtype=torch.float32)
		fh = torch.clamp(h_idx[None, :] * (1.0 / nb_h)[:, None], max=(1.0 - 1e-6)).to(pixel_values.dtype)
		fw = torch.clamp(w_idx[None, :] * (1.0 / nb_w)[:, None], max=(1.0 - 1e-6)).to(pixel_values.dtype)
		bh = torch.bucketize(fh, boundaries, right=True)
		bw = torch.bucketize(fw, boundaries, right=True)
		pos = (bh[:, :, None] * nps + bw[:, None, :]).reshape(batch_size, -1)
		flat = patch_attention_mask.view(batch_size, -1)
		position_ids[flat] = pos[flat]
		return position_ids

	# ------------------------------------------------------------------ capture / replay
	def _static_batch(self, entry: _GraphEntry) -> dict[str, Tensor]:
		return dict(entry.inputs)

	def _core(self, entry: _GraphEntry) -> tuple[Tensor, Tensor, Tensor]:
		actions, probs = self.model.predict_chunk(self._static_batch(entry), noise=entry.noise)
		return actions, probs, self.model.last_pooled_prefix

	def _capture(self, staged: Mapping[str, Tensor], noise: Tensor) -> _GraphEntry:
		bsz = int(noise.shape[0])
		entry = _GraphEntry()
		entry.inputs = {k: v.clone() for k, v in staged.items()}
		entry.noise = noise.clone()
		with self._patched(), torch.inference_mode():
			side = torch.cuda.Stream(device=self.device)
			side.wait_stream(torch.cuda.current_stream(self.device))
			with torch.cuda.stream(side):
				for _ in range(max(1, self.warmup)):
					self._core(entry)
			torch.cuda.current_stream(self.device).wait_stream(side)
			g = torch.cuda.CUDAGraph()
			with torch.cuda.graph(g, pool=self._pool):
				entry.actions, entry.probs, entry.pooled = self._core(entry)
		entry.graph = g
		self._entries[bsz] = entry
		return entry

	def _stage(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
		dev = self.device
		staged: dict[str, Tensor] = {}
		for cam in STUDENT_CAMERAS:
			staged[cam] = batch[cam].to(device=dev, dtype=torch.float32)
		staged[OBS_STATE] = batch[OBS_STATE].to(device=dev, dtype=torch.float32)
		if OBS_LANGUAGE_TOKENS in batch and OBS_LANGUAGE_ATTENTION_MASK in batch:
			staged[OBS_LANGUAGE_TOKENS] = batch[OBS_LANGUAGE_TOKENS].to(device=dev, dtype=torch.long)
			staged[OBS_LANGUAGE_ATTENTION_MASK] = batch[OBS_LANGUAGE_ATTENTION_MASK].to(device=dev, dtype=torch.bool)
		else:
			toks, mask = self.model.tokenize_tasks(list(batch["task"]), device=dev)
			staged[OBS_LANGUAGE_TOKENS] = toks
			staged[OBS_LANGUAGE_ATTENTION_MASK] = mask
		return staged

	def _noise(self, noise: Tensor | None, bsz: int) -> Tensor:
		horizon = int(self.model.horizon)
		if noise is None:
			# Same draw as LeRobot ``VLAFlowMatching.sample_noise`` in eager mode.
			return torch.normal(
				0.0, 1.0, size=(bsz, horizon, self.max_action_dim), dtype=torch.float32, device=self.device
			)
		noise = noise.to(device=self.device, dtype=torch.float32)
		if noise.shape[-1] < self.max_action_dim:
			pad = torch.zeros(
				(*noise.shape[:-1], self.max_action_dim - noise.shape[-1]), dtype=noise.dtype, device=self.device
			)
			noise = torch.cat([noise, pad], dim=-1)
		return noise

	@torch.no_grad()
	def predict_chunk(self, batch: Mapping[str, Any], *, noise: Tensor | None = None) -> tuple[Tensor, Tensor]:
		with self._lock:
			staged = self._stage(batch)
			bsz = int(staged[OBS_STATE].shape[0])
			nz = self._noise(noise, bsz)
			entry = self._entries.get(bsz)
			if entry is None:
				entry = self._capture(staged, nz)
			for k, v in staged.items():
				dst = entry.inputs[k]
				if dst.shape != v.shape:
					raise ValueError(f"input {k} shape {tuple(v.shape)} != captured {tuple(dst.shape)}")
				dst.copy_(v)
			entry.noise.copy_(nz)
			entry.graph.replay()
			self.model.last_pooled_prefix = entry.pooled.clone()
			return entry.actions.clone(), entry.probs.clone()

	def captured_batch_sizes(self) -> list[int]:
		return sorted(self._entries)


def use_sdpa_attention(model: Any) -> None:
	"""Replace the SmolVLA VLM/expert ``eager_attention_forward`` (fp32-upcast matmul + masked softmax) with
	``F.scaled_dot_product_attention`` on this model instance. Inference only, and it changes numerics (Tier B).

	The boolean mask becomes an additive float mask (0 / dtype min). A query row whose keys are all masked (padding
	tokens) then gets a uniform softmax, as in eager, instead of the NaN a boolean SDPA mask would give.
	"""
	import torch.nn.functional as F

	vwe = model.policy.model.vlm_with_expert

	def sdpa_attention_forward(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
		n_heads = vwe.num_attention_heads
		q = query_states.transpose(1, 2)
		k = key_states.transpose(1, 2)
		v = value_states.transpose(1, 2)
		if k.dtype != q.dtype:
			k = k.to(q.dtype)
		if v.dtype != q.dtype:
			v = v.to(q.dtype)
		neg = torch.finfo(q.dtype).min
		bias = torch.zeros(attention_mask.shape, dtype=q.dtype, device=q.device).masked_fill(~attention_mask, neg)[
			:, None
		]
		out = F.scaled_dot_product_attention(
			q, k, v, attn_mask=bias, scale=head_dim**-0.5, enable_gqa=k.shape[1] != n_heads
		)
		return out.transpose(1, 2).reshape(batch_size, -1, n_heads * head_dim)

	vwe.eager_attention_forward = sdpa_attention_forward

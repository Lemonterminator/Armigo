"""Background sampler of hardware use during a training run (GPU via NVML, CPU / RAM via psutil).

Each sample goes to ``hw.jsonl`` and, when a tracker is given, to MLflow as ``hw.*`` metrics at the current training
step. ``summary()`` returns means and peaks plus throughput, which is what sizing a rented GPU needs.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any


class HardwareMonitor:
	def __init__(self, out_path: Path, *, interval_s: float = 10.0, tracker: Any = None, gpu_index: int = 0):
		self.out_path = Path(out_path)
		self.interval_s = float(interval_s)
		self.tracker = tracker
		self.step = 0  # updated by the training loop
		self._stop = threading.Event()
		self._thread: threading.Thread | None = None
		self._samples: list[dict[str, float]] = []
		self._t0 = time.perf_counter()
		self._nvml = None
		self._handle = None
		self.static: dict[str, Any] = {}
		try:
			import pynvml

			pynvml.nvmlInit()
			self._nvml = pynvml
			self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
			name = pynvml.nvmlDeviceGetName(self._handle)
			self.static["gpu_name"] = name.decode() if isinstance(name, bytes) else str(name)
			self.static["gpu_mem_total_mib"] = pynvml.nvmlDeviceGetMemoryInfo(self._handle).total / 2**20
			self.static["gpu_driver"] = str(pynvml.nvmlSystemGetDriverVersion())
		except Exception as exc:  # noqa: BLE001 - monitoring must never stop training
			self.static["gpu_error"] = repr(exc)
		try:
			import psutil

			self._psutil = psutil
			self._proc = psutil.Process(os.getpid())
			self._children: dict = {}
			self._proc.cpu_percent(None)
			psutil.cpu_percent(None)
			self.static["cpu_logical"] = psutil.cpu_count(logical=True)
			self.static["ram_total_gib"] = psutil.virtual_memory().total / 2**30
		except Exception as exc:  # noqa: BLE001
			self._psutil = None
			self.static["psutil_error"] = repr(exc)

	def _sample(self) -> dict[str, float]:
		row: dict[str, float] = {"t_s": round(time.perf_counter() - self._t0, 2), "step": self.step}
		if self._handle is not None:
			n = self._nvml
			try:
				util = n.nvmlDeviceGetUtilizationRates(self._handle)
				mem = n.nvmlDeviceGetMemoryInfo(self._handle)
				row.update(
					gpu_util_pct=float(util.gpu),
					gpu_mem_util_pct=float(util.memory),
					gpu_mem_used_mib=mem.used / 2**20,
					gpu_power_w=n.nvmlDeviceGetPowerUsage(self._handle) / 1000.0,
					gpu_temp_c=float(n.nvmlDeviceGetTemperature(self._handle, n.NVML_TEMPERATURE_GPU)),
					gpu_sm_clock_mhz=float(n.nvmlDeviceGetClockInfo(self._handle, n.NVML_CLOCK_SM)),
					# NVML samples PCIe over a ~20 ms window: a snapshot, bursty at batch uploads; read the mean.
					pcie_rx_mb_s=n.nvmlDeviceGetPcieThroughput(self._handle, n.NVML_PCIE_UTIL_RX_BYTES) / 1024.0,
					pcie_tx_mb_s=n.nvmlDeviceGetPcieThroughput(self._handle, n.NVML_PCIE_UTIL_TX_BYTES) / 1024.0,
				)
			except Exception:  # noqa: BLE001, S110
				pass
		try:
			import torch

			if torch.cuda.is_available():
				row["torch_alloc_mib"] = torch.cuda.memory_allocated() / 2**20
				row["torch_reserved_mib"] = torch.cuda.memory_reserved() / 2**20
				row["torch_peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
		except Exception:  # noqa: BLE001, S110
			pass
		if self._psutil is not None:
			try:
				# Keep one Process object per pid: cpu_percent() measures since that object's previous call, so a
				# fresh object per sample always reads 0 and the workers' CPU went uncounted.
				live = {c.pid: c for c in self._proc.children(recursive=True)}
				self._children = {pid: self._children.get(pid, c) for pid, c in live.items()}
				procs = [self._proc, *self._children.values()]  # main + DataLoader workers
				rss = 0.0
				cpu = 0.0
				for p in procs:
					try:
						rss += p.memory_info().rss
						cpu += p.cpu_percent(None)
					except Exception:  # noqa: BLE001, S110 - a worker may exit between listing and reading
						pass
				vm = self._psutil.virtual_memory()
				row.update(
					proc_rss_gib=rss / 2**30,
					proc_cpu_pct=cpu,
					n_procs=float(len(procs)),
					sys_cpu_pct=self._psutil.cpu_percent(None),
					sys_ram_used_gib=(vm.total - vm.available) / 2**30,
				)
			except Exception:  # noqa: BLE001, S110
				pass
		return row

	def _loop(self) -> None:
		with self.out_path.open("a", encoding="utf-8") as fh:
			while not self._stop.wait(self.interval_s):
				row = self._sample()
				self._samples.append(row)
				fh.write(json.dumps(row) + "\n")
				fh.flush()
				if self.tracker is not None:
					try:
						self.tracker.log_metrics(
							{f"hw.{k}": v for k, v in row.items() if k not in ("t_s", "step")}, step=int(row["step"])
						)
					except Exception:  # noqa: BLE001, S110
						pass

	def start(self) -> HardwareMonitor:
		self._thread = threading.Thread(target=self._loop, name="hw-monitor", daemon=True)
		self._thread.start()
		return self

	def stop(self) -> None:
		self._stop.set()
		if self._thread is not None:
			self._thread.join(timeout=self.interval_s + 5)

	def summary(self) -> dict[str, Any]:
		out: dict[str, Any] = {"static": self.static, "samples": len(self._samples), "interval_s": self.interval_s}
		keys = sorted({k for r in self._samples for k in r} - {"t_s", "step"})
		for k in keys:
			vals = [r[k] for r in self._samples if k in r]
			if vals:
				out[k] = {"mean": round(sum(vals) / len(vals), 2), "max": round(max(vals), 2)}
		return out

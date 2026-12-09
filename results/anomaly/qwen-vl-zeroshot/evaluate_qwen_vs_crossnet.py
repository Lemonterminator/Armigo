"""Zero-shot Qwen3.8-27B (local vLLM) vs CrossNet on the same 384 px test views.

Test set = the CrossNet r384 test split (results/anomaly/sup-res/scores-r384.npz, test_idx), labels from
dataset-v4/metadata.jsonl. As in the CrossNet report, recall counts `abnormal` views (>= 25 visible defect px) and
FPR counts `normal` views; `hidden_defect` views (defect on a face the camera cannot see) are excluded.
CrossNet decision = seg score >= the pooled seg threshold stored in report-r384.json.

Usage: python evaluate_qwen_vs_crossnet.py --out run.json [--limit N] [--thinking]
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import re

import cv2
import httpx
import numpy as np

ROOT = Path("E:/digital_twin_armigo/results/anomaly")
PROMPT = (
	"This is a close-up crop from a robot camera of a toy building brick on a table. "
	"Some bricks are defective: a thin black X (cross) mark is printed on one of their faces. "
	"The mark can be small, seen at an angle, or partly cut off. "
	"Is a black X mark visible anywhere on the brick in this image? "
	"Return JSON with one field 'label': 'cross_visible' or 'no_cross_visible'."
)


def load_rows() -> tuple[list[dict], float]:
	z = np.load(ROOT / "sup-res/scores-r384.npz", allow_pickle=True)
	meta = {}
	with open(ROOT / "dataset-v4/metadata.jsonl", encoding="utf-8") as f:
		for line in f:
			r = json.loads(line)
			meta[r["path"]] = r
	report = json.loads((ROOT / "sup-res/report-r384.json").read_text(encoding="utf-8"))
	thr = report["models"]["seg/pooled"]["threshold"]
	rows = []
	for i in z["test_idx"]:
		path = str(z["paths"][i])
		m = meta[path]
		if m["label"] not in ("normal", "abnormal"):
			continue
		rows.append(
			{
				"path": path,
				"camera": m["camera"],
				"label": m["label"],
				"defect_px": m.get("defect_px", 0),
				"seg": float(z["seg"][i]),
				"crossnet": bool(z["seg"][i] >= thr),
			}
		)
	return rows, thr


def ask(client: httpx.Client, url: str, model: str, row: dict, thinking: bool, upscale: int = 0) -> dict:
	path = ROOT / "dataset-v4" / row["path"]
	if upscale:
		im = cv2.resize(cv2.imread(str(path)), (upscale, upscale), interpolation=cv2.INTER_CUBIC)
		image = base64.b64encode(cv2.imencode(".png", im)[1].tobytes()).decode()
	else:
		image = base64.b64encode(path.read_bytes()).decode()
	started = time.perf_counter()
	label, raw = "invalid", ""
	for attempt in range(3):
		try:
			reply = client.post(
				url.rstrip("/") + "/chat/completions",
				json={
					"model": model,
					"temperature": 0,
					"max_tokens": 4096 if thinking else 40,
					"chat_template_kwargs": {"enable_thinking": thinking},
					**({} if thinking else {"response_format": {"type": "json_object"}}),
					"messages": [
						{
							"role": "user",
							"content": [
								{"type": "text", "text": PROMPT},
								{"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
							],
						}
					],
				},
			)
			reply.raise_for_status()
			raw = reply.json()["choices"][0]["message"]["content"] or ""
			found = re.findall(r"\{[^{}]*\}", raw.split("</think>")[-1])
			label = json.loads(found[-1] if found else raw)["label"]
			break
		except (httpx.HTTPError, TypeError, KeyError, ValueError):
			time.sleep(2)
	return {**row, "qwen_label": label, "qwen": label == "cross_visible", "latency_s": round(time.perf_counter() - started, 3)}


def rates(rows: list[dict], key: str) -> dict:
	pos = [r for r in rows if r["label"] == "abnormal"]
	neg = [r for r in rows if r["label"] == "normal"]
	tp = sum(r[key] for r in pos)
	fp = sum(r[key] for r in neg)
	return {"n_pos": len(pos), "n_neg": len(neg), "tp": tp, "fp": fp,
		"recall": round(tp / max(1, len(pos)), 4), "fpr": round(fp / max(1, len(neg)), 4)}


def main() -> None:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--url", default="http://127.0.0.1:8038/v1")
	p.add_argument("--model", default="qwen3.8-vllm")
	p.add_argument("--out", required=True, type=Path)
	p.add_argument("--limit", type=int, default=0, help="stratified random subset per label (0 = all)")
	p.add_argument("--thinking", action="store_true")
	p.add_argument("--workers", type=int, default=4)
	p.add_argument("--upscale", type=int, default=0, help="resize the crop to this size before sending (0 = as is)")
	a = p.parse_args()

	rows, thr = load_rows()
	if a.limit:
		rng = random.Random(23)
		pos = [r for r in rows if r["label"] == "abnormal"]
		neg = [r for r in rows if r["label"] == "normal"]
		rows = rng.sample(pos, min(a.limit, len(pos))) + rng.sample(neg, min(a.limit, len(neg)))
	print(f"{len(rows)} views, CrossNet seg threshold {thr:.4f}", flush=True)

	results = []
	with httpx.Client(timeout=180) as client, ThreadPoolExecutor(a.workers) as pool:
		futs = [pool.submit(ask, client, a.url, a.model, r, a.thinking, a.upscale) for r in rows]
		for k, f in enumerate(futs, 1):
			results.append(f.result())
			if k % 200 == 0:
				print(k, json.dumps(rates(results, "qwen")), flush=True)

	summary = {
		"model": a.model,
		"thinking": a.thinking,
		"upscale": a.upscale,
		"prompt": PROMPT,
		"crossnet_threshold": thr,
		"n_invalid": sum(r["qwen_label"] not in ("cross_visible", "no_cross_visible") for r in results),
		"latency_median_s": float(np.median([r["latency_s"] for r in results])),
		"all": {"crossnet": rates(results, "crossnet"), "qwen": rates(results, "qwen")},
		"by_camera": {
			cam: {"crossnet": rates([r for r in results if r["camera"] == cam], "crossnet"),
				"qwen": rates([r for r in results if r["camera"] == cam], "qwen")}
			for cam in sorted({r["camera"] for r in results})
		},
	}
	a.out.parent.mkdir(parents=True, exist_ok=True)
	a.out.write_text(json.dumps({"summary": summary, "rows": results}, indent=1), encoding="utf-8")
	print(json.dumps(summary, indent=1))


if __name__ == "__main__":
	main()

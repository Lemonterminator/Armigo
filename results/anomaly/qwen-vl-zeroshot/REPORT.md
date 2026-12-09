# Qwen3.8-27B zero-shot vs CrossNet on the r384 test views (2026-12-07)

Question: why route defect evidence through a small supervised detector instead of letting the local VLM read the image?

## Setup

- Views: the CrossNet r384 test split (`../sup-res/scores-r384.npz`, `test_idx`) with labels from `../dataset-v4/metadata.jsonl`. As in the CrossNet report, recall counts `abnormal` views (at least 25 visible defect px, n = 897). FPR counts `normal` views (n = 2,078). `hidden_defect` views are excluded. Wrist and top views are pooled.
- CrossNet decision: seg score ≥ the pooled seg threshold in `report-r384.json` (3.8094). This reproduces the report exactly: 811/897 = 90.41 %, 42/2078 = 2.02 %.
- Qwen: `nvidia/Qwen3.8-27B-NVFP4` on local vLLM (`scripts/agent/serve_armigo_qwen.sh`, RTX 5090). Temperature 0, JSON output, same 256 px PNG crop as CrossNet. The prompt (in the script) explains the task and that the X mark may be small, oblique or cut off. An invalid reply is counted as "no cross".
- Script: `evaluate_qwen_vs_crossnet.py`. Full run: `full_nothink.json` (thinking off, 4 concurrent requests).

## Result (thinking off, all 2,975 views)

| | recall | FPR | latency |
|---|---|---|---|
| CrossNet | 90.4 % (811/897) | 2.0 % (42/2078) | ms, batched |
| Qwen zero-shot | 70.6 % (633/897) | 1.5 % (32/2078) | median 1.47 s per view |

Recall by visible defect area:

| defect px | n | Qwen | CrossNet |
|---|---|---|---|
| 25–60 | 253 | 30.4 % | 66.8 % |
| 60–150 | 188 | 64.4 % | 99.5 % |
| 150–400 | 61 | 80.3 % | 98.4 % |
| ≥ 400 | 395 | 97.7 % | 100 % |

- Qwen caught none of CrossNet's 86 misses. CrossNet caught 178 of Qwen's misses.
- 20 invalid replies (18 on normal views, 2 on defective views). All are counted as "no cross".
- By camera: wrist recall is 70.3 % for Qwen against 89.6 % for CrossNet, with FPR 0.6 % against 0.8 %. Top recall is 71.2 % against 92.3 %, with FPR 3.0 % against 3.8 %.

## Reading

On large, clear marks the general VLM nearly matches the detector. The gap is entirely in small marks, which are exactly the ones that matter for "look again or not". This supports the design split: the detector looks, and Qwen decides where to look next.

## Is it the prompt mode or the resolution? (same 200 views, 100 abnormal + 100 normal, seed 23)

| setting | recall | FPR | median latency |
|---|---|---|---|
| Qwen, JSON mode (as in the full run) | 64/100 | 1/100 | 1.5 s |
| Qwen, crop upscaled to 512 px (256 visual tokens instead of 64) | 67/100 | 1/100 | 1.5 s |
| Qwen, thinking on (no JSON response_format; answer parsed after `</think>`) | 61/100 | 3/100 | 27 s |
| CrossNet | 87/100 | 3/100 | ms |

- `response_format: json_object` silently suppresses Qwen3.8's reasoning in vLLM: `sub200_jsonmode_nothinking.json` was meant as a thinking run, but it produced about 14 completion tokens and no `<think>`. The real thinking run is `sub200_think.json`, with 4 unparsable replies counted as "no cross".
- Neither more pixels nor reasoning closes the gap. The 256 px crop is encoded as only 64 visual tokens, but upscaling to 512 px gains just 3 points.

# Controlled 3-Renderer × 3-Neural-Network Comparison (2026-12-18)

Identical simulator states, camera poses, depth, proprioception, instructions and noise seeds rendered with:
1. `mj`: MuJoCo rasterizer
2. `isaac_rt`: Isaac Sim Real-Time (`RayTracedLighting`)
3. `isaac_rtx`: Isaac Sim Path Tracing (`PathTracing`, 64 spp)
(`mj2`: second MuJoCo render of identical state as shadow-noise floor.)

## 1. CrossNet defect detector (32 held-out layouts, 16 defective / 16 normal)

| Renderer | AUROC | Spearman ρ vs MJ | Mean |Δscore| vs MJ | Default acc | Local-thr acc |
|---|---:|---:|---:|---:|---:|
| `mj` | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `mj2` | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| `isaac_rt` | 1.0000 | 0.8779 | 0.3040 | 1.0000 | 1.0000 |
| `isaac_rtx` | 1.0000 | 0.9402 | 0.3049 | 1.0000 | 1.0000 |

## 2. ACT grasp policy (16 val layouts × 10 anchors = 160 states)

| Renderer | |Δa| vs MJ (j0–j2, mrad) | |Δa| vs MJ (deg) | Teacher chunk MAE (mrad) | Δ Teacher MAE | End-step MAE (frames) |
|---|---:|---:|---:|---:|---:|
| `mj` | 0.00 | 0.000° | 14.91 | +0.00 | 7.51 |
| `mj2` | 0.10 | 0.006° | 14.91 | -0.01 | 7.51 |
| `isaac_rt` | 6.42 | 0.368° | 15.78 | +0.86 | 7.51 |
| `isaac_rtx` | 6.43 | 0.369° | 16.00 | +1.09 | 7.48 |

## 3. SmolVLA P1 + DSRL (16 confirm400 starts × 2 instructions = 32 queries; instruction-swap signal |green − pink| on MJ = 81.2 mrad)

| Variant / Renderer | |Δa| vs MJ (j0–j4, mrad) | |Δa| vs MJ (deg) | Step-0 |Δa₀| (mrad) | End-step shift (frames) |
|---|---:|---:|---:|---:|
| `p1/mj` | 0.00 | 0.000° | 0.00 | 0.000 |
| `p1/mj2` | 0.33 | 0.019° | 0.33 | 0.000 |
| `p1/isaac_rt` | 8.15 | 0.467° | 3.26 | 0.000 |
| `p1/isaac_rtx` | 8.27 | 0.474° | 3.49 | 0.000 |
| `dsrl/mj` | 0.00 | 0.000° | 0.00 | 0.000 |
| `dsrl/mj2` | 0.34 | 0.019° | 0.34 | 0.000 |
| `dsrl/isaac_rt` | 8.55 | 0.490° | 3.06 | 0.000 |
| `dsrl/isaac_rtx` | 8.68 | 0.498° | 3.56 | 0.000 |

## 4. Render quality check

{
  "crossnet": {
    "mj": {
      "median_rgb": 155.9,
      "edge_align_within_2px": 1.0
    },
    "isaac_rt": {
      "median_rgb": 148.4,
      "edge_align_within_2px": 0.421
    },
    "isaac_rtx": {
      "median_rgb": 149.3,
      "edge_align_within_2px": 0.421
    }
  },
  "smolvla": {
    "mj": {
      "median_rgb": 158.2,
      "edge_align_within_2px": 1.0
    },
    "isaac_rt": {
      "median_rgb": 145.8,
      "edge_align_within_2px": 0.369
    },
    "isaac_rtx": {
      "median_rgb": 147.3,
      "edge_align_within_2px": 0.388
    }
  }
}

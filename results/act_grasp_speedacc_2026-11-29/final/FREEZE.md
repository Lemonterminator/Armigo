# M3 freeze (2026-11-29, before any run on 8100001-8100400)

Approved by the user 2026-11-29 ("ok" to: candidate = r1 first grasp everywhere + scripted retry, then the sealed test).

## Frozen

- Code: the commit that adds this file (scripts/vla/final_m3.py, final_stats.py, recovery_pairs._recover / _summary,
  agent/grasp_perturb.py, agent/handoff.py handoff-v1, Isaac `set_brick` for the shift perturbation).
- Candidate: F:/scratch/grpo/r1/iter-0060, fp32, ChunkClientPolicy replan 50, public executor, perceived prior, live
  wrist. sha256: model.safetensors fc09cb59…76c6f, normalizer.safetensors 50906f8b…baada, normalizer.json
  80f362d0…65b3d, vla_config.json 0e337d96…5e8b, grpo_noise.json 48189bca…70380 (full hashes in checkpoint_sha256.txt).
- Baseline (main script): scripted open grasp, hover_move_s and descend_s × 0.80 (M0 open arm).
- Both arms: G0 contract prefix (drift cameras, vote localise + wrist ring, drift alarm with one recalibration),
  handoff-v1 (grip 4 frames, stable 10, carry z ≥ 48 mm, budget 300 frames, verify 90). After a first grasp that fails
  on an error code: one scripted retry (let go, rest pose, re-localise, open 0.80× grasp), bias not re-applied.
- Perturbations: agent/grasp_perturb.plan_for(seed, condition): bias 6–8 mm + signed 4° on the grasp perception;
  shift 6–8 mm at rest when the TCP is 40 mm above the brick top (Isaac: teleport through the bridge, validated on dev).
- Engines: MuJoCo (5090 GL); Isaac CPU PhysX soft contact (ARMIGO_ISAAC_ALIGN contact 3e4 / 300) = second main engine;
  Isaac default rigid contact = stress test, reported apart.
- Seeds: FINAL_TEST_SEEDS 8100001-8100400, every layout × {static, bias, shift} × {script, candidate}.

## Preregistered analysis (scripts/vla/final_stats.py)

Per engine and condition, paired by layout, candidate − script:

1. First stable hand-off: Newcombe paired difference, one-sided 95 % lower bound. Static: non-inferior if > −2 pts.
   Bias and shift: the candidate is better if > 0 (primary claim, both main engines needed for "cross-engine").
2. Overall success (first + one scripted retry): same intervals, secondary.
3. Time: paired median ratio of the first hand-off frames (both succeed), layout bootstrap 10 000, one-sided 95 % upper
   bound; speed claim only if < 0.90 (not expected: dev static ratio 1.14).
4. Reported: hand-off within 5 s, P95 of common successes, exit reasons, undetected failures, false holds, policy-fault
   fallbacks, bricks tipped after the first failure, crashes (infrastructure: rerun linked, the original row kept).

Dev validation of the runner (F:/scratch/speedacc/final_dev): MuJoCo 8 layouts × 3 × 2 incl. recoveries; Isaac soft
6 × 3 × 2 (bias event and Isaac shift teleport verified); Isaac rigid script bias/shift (recovery path on Isaac).
Results on these 8100001-8100400 layouts are final: any later model change is development feedback, the next version
takes unused layouts.

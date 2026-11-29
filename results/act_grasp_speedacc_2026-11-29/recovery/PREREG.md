# Recovery pairing: preregistration (2026-11-29, before the full run)

Question: once the scripted first grasp (open 0.80x, the M2a open arm) fails on a deployable signal, is the retry
better done by the script or by the frozen r1 ACT (F:/scratch/grpo/r1/iter-0060, fp32, live wrist, public executor)?

- Layouts: 9730001-9730400 (new reserved block `SPEEDACC_RECOVERY_RANGE`, eval_seeds.py), conditions static / bias /
  shift (agent/grasp_perturb.py, same draws as M2a). Code: scripts/vla/recovery_pairs.py.
- Per failure: snapshot the post-failure state; each arm restores it, lets go, goes to rest (clear top view),
  re-localises (vote + ring, drift alarm), then one grasp. Smoke: snapshot restore reproduces the scripted retry exactly.
- Bias: `fresh` (bias not re-applied; primary, the M2a bias is a one-shot perception error) and `persist` (secondary).
- Outcome: stable hand-off (handoff-v1, truth verified) of the retry. Undetected first failures (no error code) get no
  retry and count as failures of both arms.
- Primary: pooled over static + bias(fresh) + shift, paired retry success ACT vs script: exact McNemar and Newcombe
  paired 95 % interval. Secondary: per condition, bias persist, overall success (first + retry), frames from failure to
  hand-off (paired, both succeed), ACT policy-fault fallbacks, brick tilt after the first failure.
- Decision: ACT retry goes into the route only if the pooled lower bound > 0. Interval containing 0: keep the script
  (simpler, no GPU). Lower bound of script - ACT > 0: script.

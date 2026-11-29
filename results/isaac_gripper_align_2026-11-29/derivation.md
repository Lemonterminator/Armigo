# SO-101 gripper: parameter table and real-servo force derivation

## 1. MuJoCo vs Isaac gripper parameters (as the code sets them)

Both engines read the **same** `config/sim/physics_params.json` (`gripper_actuator`, `gripper_pad`).

| quantity | MuJoCo | Isaac (bridge) | same? |
|---|---|---|---|
| position gain (stiffness) | 30 N·m/rad (`cell._apply_physics_spec`: `gainprm[0]`, `biasprm[1]=-30`) | 30 (`ImplicitActuatorCfg.stiffness`, `bridge_server.build_scene_cfg`) | yes |
| damping | 2.5 N·m·s/rad (`biasprm[2]`) | 2.5 | yes |
| torque limit | ±0.55 N·m (`actuator_forcerange`) | 0.55 (`effort_limit_sim`; also the USD drive `maxForce` in `so101_physx.usda`) | yes |
| velocity limit | none in the MJCF (the PD law is the only limit) | 5.45 rad/s (`velocity_limit_sim`) | MuJoCo has none; never reached (jaws close at ≈1.8 rad/s) |
| armature (reflected rotor inertia) | 0.015 kg·m² | 0.015 | yes |
| joint damping / frictionloss | 0.3 / 0.03 | 0.3 (viscous) / 0.03 | yes |
| pad friction (static/dynamic) | 1.45 (slide; torsion 0.005, roll 0.0005) | 1.45 / 1.25, combine mode max | yes |
| brick friction | 0.35–0.40 | 0.40 / 0.35 | yes |
| contact model | soft constraint: brick `solref="0.009 1"`, default elsewhere; 480 Hz (dt 2.083 ms), elliptic cone, impratio 10 | rigid PhysX contact (no compliance), 240 Hz, 32 position / 8 velocity iterations | **no** |
| arm joints | kp 180, kv 12, ±2.94 N·m, armature 0.028 | same | yes |

The MJCF's own `sts3215` class (`kp=998.22 kv=2.731 forcerange ±2.94`) is overwritten by the spec at load time, so it plays no role.

Verified at run time from the old telemetry (`F:/scratch/isaac-robust/tel`): in all 14 reruns the gripper torque reading
saturates at exactly 0.550 N·m in both engines, and the steady holding force in MuJoCo is 7.1–7.2 N per jaw.

## 2. Real servo

Sources: Feetech STS3215 datasheet and vendor listings (DFRobot, Waveshare, Seeed, RobotShop; see the end), the LeRobot
SO-101 docs, and the user's Drive folder. The Drive folder (`dev2`, `dev3`, `intel-home`, `studio-volume`) holds no
servo datasheet. It holds `armkit/feetech.py`, `servo.py` and `restore_gripper.py` of the real-arm driver, which show
that the torque limit is a register in permille (0–1000) and that the gripper was restored with 500 permille. It gives
no force numbers.

| STS3215 variant | stall torque | rated torque | stall current |
|---|---|---|---|
| 7.4 V, 1:345 (SO-101 follower) | 19.5 kg·cm = **1.91 N·m** | ≈5 kg·cm = 0.49 N·m | 2.5 A |
| 12 V, 1:345 | 30 kg·cm = **2.94 N·m** | – | 2.7 A |

- The arm `effort_limit` of 2.94 N·m in the spec is the 12 V stall torque.
- The gripper `effort_limit` of 0.55 N·m is 29 % of the 7.4 V stall torque (19 % of 12 V) and 1.1× the rated torque.
- LeRobot's SO-101 setup limits the gripper to `Max_Torque_Limit` 500 (50 %), `Protection_Current` 250 (50 %) and
  `Overload_Torque` 25 (25 % once overloaded). The Mintlify mirror of the LeRobot docs lists these; the snippet does not
  say they are gripper-only, so the numbers are taken as the usual setup, not as measured on this arm.
  50 % of the 7.4 V stall torque is 0.96 N·m. The overload fallback (25 %) is 0.48 N·m, close to the 0.55 N·m in the sim.

## 3. Fingertip force

The moving jaw is driven by the servo through the joint at `moving_jaw_so101_v1`; the fixed jaw reacts. The jaw pad
contact is at 0.068–0.079 m from the joint axis (MJCF: tip spheres at (-0.012, -0.078), pads at (-0.0113, -0.076) and
(-0.0093, -0.067), in the jaw frame, axis z). The MuJoCo hold force of 7.1 N at 0.55 N·m gives an effective lever of
0.55 / 7.1 = 0.0775 m, so L = 0.077 m is used.

`F = τ / L`:

| servo torque | N·m | clamp force per jaw |
|---|---|---|
| sim limit | 0.55 | 7.1 N |
| 7.4 V rated | 0.49 | 6.4 N |
| 7.4 V, LeRobot 50 % limit | 0.96 | 12.4 N |
| 7.4 V stall | 1.91 | 24.8 N |
| 12 V stall | 2.94 | 38.2 N |

Assumptions: static (jaw not moving, so the damping and armature terms are zero), contact normal perpendicular to the
lever, the jaw pad contact at 0.077 m from the axis, friction at the joint ignored (it only lowers the force), no
gear-train efficiency loss (it lowers the force again, so the table is an upper bound). The real arm's supply voltage
is not known; the table brackets it.

**Conclusion of the derivation.** A real SO-101 gripper cannot hold more than about 25 N (7.4 V, stall) or 38 N (12 V,
stall) per jaw statically, and the usual protected setting gives ≈12 N. The sim limit of 0.55 N·m (7.1 N) sits at the
low end of that range. A spike of 56 N, 84 N or 209 N cannot be produced by the servo torque; it is an impact (see
`REPORT.md`).

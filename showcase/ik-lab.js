/* SO-101 Inverse Kinematics & 5th-Order Min-Jerk Trajectory Lab (#ik-lab, on learn.html)
 * Self-contained planar sagittal kinematics + multi-seed DLS solver + SVG renderer.
 * Right-click (or drag green crosshair) = initial pose; Left-click = target pose.
 */
(function () {
  "use strict";

  function tr(zh) {
    return window.ARMIGO_PREFS ? window.ARMIGO_PREFS.t(zh) : zh;
  }

  const SVG_NS = "http://www.w3.org/2000/svg";
  const D2R = Math.PI / 180;

  /* Real SO-101 sagittal kinematics parameters (mm & deg) */
  const R0 = 69.2;
  const Z0 = 116.6;
  const L1 = 116.0;
  const L2 = 135.0;
  const L3 = 159.7;
  const BASE1 = 76.0;
  const OFF2 = -73.8;
  const OFF3 = 2.8;

  const JOINTS = [
    { name: "肩部抬升", min: -100.0, max: 100.0 },
    { name: "肘部弯曲", min: -96.8, max: 96.8 },
    { name: "腕部俯仰", min: -95.0, max: 95.0 }
  ];

  const READY_Q = [11.5, -51.6, 85.9];

  const PRESETS = [
    { id: "grasp", label: "抓桌上的积木", startR: 185, startZ: 68, r: 245, z: 22, lockVertical: true, targetPhi: -90 },
    { id: "place", label: "越过碗边放下", startR: 225, startZ: 28, r: 290, z: 35, lockVertical: true, targetPhi: -90 },
    { id: "bottom", label: "举起来看底面", startR: 245, startZ: 24, r: 245, z: 225, lockVertical: false, targetPhi: -25 }
  ];

  /* World <-> SVG coordinate mapping (viewBox 0 0 640 420)
   * r: -20..470 mm -> x: 38..612
   * z: -35..365 mm -> y: 388..22
   */
  const R_MIN = -20;
  const R_MAX = 470;
  const Z_MIN = -35;
  const Z_MAX = 365;
  const X0 = 38;
  const X1 = 612;
  const Y0 = 388;
  const Y1 = 22;

  function rToX(r) {
    return X0 + ((r - R_MIN) / (R_MAX - R_MIN)) * (X1 - X0);
  }
  function zToY(z) {
    return Y0 - ((z - Z_MIN) / (Z_MAX - Z_MIN)) * (Y0 - Y1);
  }
  function xToR(x) {
    return R_MIN + ((x - X0) / (X1 - X0)) * (R_MAX - R_MIN);
  }
  function yToZ(y) {
    return Z_MIN + ((Y0 - y) / (Y0 - Y1)) * (Z_MAX - Z_MIN);
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function wrapDeg(a) {
    return ((((a + 180) % 360) + 360) % 360) - 180;
  }

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        node.setAttribute(k, String(attrs[k]));
      });
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function clear(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  function fk(q) {
    const th1 = (BASE1 - q[0]) * D2R;
    const th2 = th1 + (OFF2 - q[1]) * D2R;
    const th3 = th2 + (OFF3 - q[2]) * D2R;
    const r1 = R0 + L1 * Math.cos(th1);
    const z1 = Z0 + L1 * Math.sin(th1);
    const r2 = r1 + L2 * Math.cos(th2);
    const z2 = z1 + L2 * Math.sin(th2);
    const r3 = r2 + L3 * Math.cos(th3);
    const z3 = z2 + L3 * Math.sin(th3);
    return {
      r0: R0,
      z0: Z0,
      r1: r1,
      z1: z1,
      r2: r2,
      z2: z2,
      r3: r3,
      z3: z3,
      th1: th1,
      th2: th2,
      th3: th3,
      phiDeg: th3 / D2R
    };
  }

  function solve3x3(A, b) {
    const M = [
      [A[0][0], A[0][1], A[0][2], b[0]],
      [A[1][0], A[1][1], A[1][2], b[1]],
      [A[2][0], A[2][1], A[2][2], b[2]]
    ];
    for (let col = 0; col < 3; col++) {
      let piv = col;
      for (let row = col + 1; row < 3; row++) {
        if (Math.abs(M[row][col]) > Math.abs(M[piv][col])) piv = row;
      }
      const tmp = M[col];
      M[col] = M[piv];
      M[piv] = tmp;
      if (Math.abs(M[col][col]) < 1e-12) continue;
      for (let row = col + 1; row < 3; row++) {
        const f = M[row][col] / M[col][col];
        for (let k = col; k <= 3; k++) M[row][k] -= f * M[col][k];
      }
    }
    const x = [0, 0, 0];
    for (let i = 2; i >= 0; i--) {
      let s = M[i][3];
      for (let j = i + 1; j < 3; j++) s -= M[i][j] * x[j];
      x[i] = Math.abs(M[i][i]) > 1e-12 ? s / M[i][i] : 0;
    }
    return x;
  }

  function runDls(targetR, targetZ, lockVertical, qSeed, targetPhiDeg) {
    const q = [qSeed[0], qSeed[1], qSeed[2]];
    const lam = 8.0;
    const phiGoal = targetPhiDeg === undefined ? -90.0 : targetPhiDeg;
    const rawHistory = [];
    let iters = 0;

    for (let it = 0; it < 35; it++) {
      iters = it + 1;
      const f = fk(q);
      rawHistory.push({ q: [q[0], q[1], q[2]], fk: f });
      const er = targetR - f.r3;
      const ez = targetZ - f.z3;
      const posErr = Math.hypot(er, ez);

      const s1 = L1 * Math.sin(f.th1);
      const c1 = L1 * Math.cos(f.th1);
      const s2 = L2 * Math.sin(f.th2);
      const c2 = L2 * Math.cos(f.th2);
      const s3 = L3 * Math.sin(f.th3);
      const c3 = L3 * Math.cos(f.th3);

      const J00 = s1 + s2 + s3;
      const J01 = s2 + s3;
      const J02 = s3;
      const J10 = -(c1 + c2 + c3);
      const J11 = -(c2 + c3);
      const J12 = -c3;

      if (lockVertical) {
        let ePhi = (phiGoal - f.phiDeg) * D2R;
        while (ePhi > Math.PI) ePhi -= 2 * Math.PI;
        while (ePhi < -Math.PI) ePhi += 2 * Math.PI;
        if (posErr < 0.12 && Math.abs(ePhi) < 0.004) break;
        const wPhi = 120.0;
        const J = [
          [J00, J01, J02],
          [J10, J11, J12],
          [-wPhi, -wPhi, -wPhi]
        ];
        const e = [er, ez, wPhi * ePhi];
        const H = [
          [0, 0, 0],
          [0, 0, 0],
          [0, 0, 0]
        ];
        const g = [0, 0, 0];
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            let sum = i === j ? lam * lam : 0;
            for (let r = 0; r < 3; r++) sum += J[r][i] * J[r][j];
            H[i][j] = sum;
          }
          for (let r = 0; r < 3; r++) g[i] += J[r][i] * e[r];
        }
        const dqRad = solve3x3(H, g);
        for (let i = 0; i < 3; i++) {
          q[i] = clamp(q[i] + clamp(dqRad[i] / D2R, -18, 18), JOINTS[i].min, JOINTS[i].max);
        }
      } else {
        if (posErr < 0.12) break;
        const a = J00 * J00 + J01 * J01 + J02 * J02 + lam * lam;
        const b = J00 * J10 + J01 * J11 + J02 * J12;
        const d = J10 * J10 + J11 * J11 + J12 * J12 + lam * lam;
        const det = a * d - b * b;
        const y0 = (d * er - b * ez) / det;
        const y1 = (-b * er + a * ez) / det;
        const dqRad = [J00 * y0 + J10 * y1, J01 * y0 + J11 * y1, J02 * y0 + J12 * y1];
        for (let i = 0; i < 3; i++) {
          q[i] = clamp(q[i] + clamp(dqRad[i] / D2R, -18, 18), JOINTS[i].min, JOINTS[i].max);
        }
      }
    }

    const finalFk = fk(q);
    const posErr = Math.hypot(targetR - finalFk.r3, targetZ - finalFk.z3);
    const ghosts = [];
    if (rawHistory.length >= 2) {
      const count = Math.min(4, rawHistory.length - 1);
      for (let k = 0; k < count; k++) {
        const idx = Math.floor((k * (rawHistory.length - 1)) / count);
        ghosts.push(rawHistory[idx]);
      }
    }
    return { q: q, fk: finalFk, iters: iters, posErr: posErr, ghosts: ghosts };
  }

  function analyticalWristSeeds(targetR, targetZ, phiDeg) {
    const rw = targetR - L3 * Math.cos(phiDeg * D2R);
    const zw = targetZ - L3 * Math.sin(phiDeg * D2R);
    const dr = rw - R0;
    const dz = zw - Z0;
    const d = Math.hypot(dr, dz);
    if (d < 1e-3 || d > L1 + L2) return [];
    const alpha = Math.atan2(dz, dr) / D2R;
    const cosB = clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
    const beta = Math.acos(cosB) / D2R;
    const out = [];
    [1, -1].forEach(function (s) {
      const th1 = alpha + s * beta;
      const th2 = Math.atan2(zw - (Z0 + L1 * Math.sin(th1 * D2R)), rw - (R0 + L1 * Math.cos(th1 * D2R))) / D2R;
      out.push([
        clamp(wrapDeg(BASE1 - th1), JOINTS[0].min, JOINTS[0].max),
        clamp(wrapDeg(OFF2 - (th2 - th1)), JOINTS[1].min, JOINTS[1].max),
        clamp(wrapDeg(OFF3 - (phiDeg - th2)), JOINTS[2].min, JOINTS[2].max)
      ]);
    });
    return out;
  }

  function jointTravel(qA, qB) {
    return Math.hypot(qA[0] - qB[0], qA[1] - qB[1], qA[2] - qB[2]);
  }

  function solveIK(targetR, targetZ, lockVertical, qSeed, targetPhiDeg) {
    const refSeed = qSeed || READY_Q;
    const phiGoal = targetPhiDeg === undefined ? -90.0 : targetPhiDeg;
    const seeds = [refSeed, READY_Q];
    if (lockVertical) {
      analyticalWristSeeds(targetR, targetZ, phiGoal).forEach(function (sd) {
        seeds.push(sd);
      });
    } else {
      seeds.push([15, 10, 70], [-40, 20, 60], [-15, -50, -60], [50, -60, -40]);
    }

    let best = null;
    for (let i = 0; i < seeds.length; i++) {
      const res = runDls(targetR, targetZ, lockVertical, seeds[i], phiGoal);
      if (!best) {
        best = res;
      } else {
        const resOk = res.posErr <= 1.0;
        const bestOk = best.posErr <= 1.0;
        if (resOk && bestOk) {
          if (jointTravel(res.q, refSeed) < jointTravel(best.q, refSeed)) best = res;
        } else if (res.posErr < best.posErr - 0.3) {
          best = res;
        }
      }
      if (i === 0 && best.posErr <= 0.5) break;
    }
    return best;
  }

  /* Exact scanline-span reachable workspace occupancy (no concave/doughnut chord artifacts) */
  function buildWorkspaceSpans(lockVertical) {
    const step = 6;
    const cols = 80;
    const rows = 66;
    const zBase = -24;
    const grid = new Uint8Array(rows * cols);

    function mark(r, z) {
      const c = Math.floor(r / step);
      const row = Math.floor((z - zBase) / step);
      if (c >= 0 && c < cols && row >= 0 && row < rows) {
        grid[row * cols + c] = 1;
      }
    }

    if (lockVertical) {
      for (let q1 = -100; q1 <= 100; q1 += 1) {
        for (let q2 = -96.8; q2 <= 96.8; q2 += 1) {
          const q3 = 95.0 - q1 - q2;
          if (q3 < -95.0 || q3 > 95.0) continue;
          const f = fk([q1, q2, q3]);
          if (f.z3 >= -20) mark(f.r3, f.z3);
        }
      }
    } else {
      for (let q1 = -100; q1 <= 100; q1 += 4) {
        for (let q2 = -96.8; q2 <= 96.8; q2 += 4) {
          for (let q3 = -95.0; q3 <= 95.0; q3 += 5) {
            const f = fk([q1, q2, q3]);
            if (f.z3 >= -20) mark(f.r3, f.z3);
          }
        }
      }
    }

    /* Interior single-cell pinhole fill */
    const copy = new Uint8Array(grid);
    for (let r = 1; r < rows - 1; r++) {
      for (let c = 1; c < cols - 1; c++) {
        const idx = r * cols + c;
        if (!copy[idx]) {
          const n = copy[idx - 1] + copy[idx + 1] + copy[idx - cols] + copy[idx + cols];
          if (n >= 3) grid[idx] = 1;
        }
      }
    }

    const spans = [];
    for (let row = 0; row < rows; row++) {
      let startCol = -1;
      for (let c = 0; c <= cols; c++) {
        const on = c < cols && grid[row * cols + c] === 1;
        if (on && startCol === -1) {
          startCol = c;
        } else if (!on && startCol !== -1) {
          const rStart = startCol * step;
          const rEnd = c * step;
          const zLow = zBase + row * step;
          const zHigh = zLow + step;
          const x = rToX(rStart);
          const w = rToX(rEnd) - x;
          const y = zToY(zHigh);
          const h = zToY(zLow) - y;
          spans.push({ x: x, y: y, w: w, h: h });
          startCol = -1;
        }
      }
    }
    return spans;
  }

  /* Probe vertical-mode workspace ceiling across [rA, rB] so cruise height stays strictly reachable */
  function findVerticalSafeCeiling(rA, rB, zFloor) {
    const loR = Math.min(rA, rB);
    const hiR = Math.max(rA, rB);
    let minCeil = 85;
    for (let s = 0; s <= 8; s++) {
      const r = loR + ((hiR - loR) * s) / 8;
      let bestZ = zFloor;
      for (let z = 82; z >= zFloor; z -= 2) {
        const seeds = analyticalWristSeeds(r, z, -90);
        let ok = false;
        for (let k = 0; k < seeds.length; k++) {
          const f = fk(seeds[k]);
          if (Math.hypot(r - f.r3, z - f.z3) < 1.0) {
            ok = true;
            break;
          }
        }
        if (ok) {
          bestZ = z;
          break;
        }
      }
      if (bestZ < minCeil) minCeil = bestZ;
    }
    return minCeil;
  }

  /* Smooth multi-waypoint obstacle-clearance trajectory path */
  function buildClearancePath(rStart, zStart, rEnd, zEnd, lockVertical) {
    const baseMax = Math.max(zStart, zEnd);
    let zClear;
    if (lockVertical) {
      const safeCeil = findVerticalSafeCeiling(rStart, rEnd, baseMax);
      zClear = Math.max(baseMax, Math.min(baseMax + 32, safeCeil - 6));
    } else {
      zClear = Math.min(Math.max(baseMax, 155), 275);
    }

    const raw = [
      { r: rStart, z: zStart },
      { r: rStart, z: zClear },
      { r: rEnd, z: zClear },
      { r: rEnd, z: zEnd }
    ];
    let pts = [];
    for (let s = 0; s < raw.length - 1; s++) {
      const a = raw[s];
      const b = raw[s + 1];
      const steps = 12;
      for (let k = 0; k < steps; k++) {
        const t = k / steps;
        pts.push({ r: a.r + (b.r - a.r) * t, z: a.z + (b.z - a.z) * t });
      }
    }
    pts.push(raw[raw.length - 1]);

    for (let pass = 0; pass < 2; pass++) {
      const next = [pts[0]];
      for (let i = 1; i < pts.length - 1; i++) {
        next.push({
          r: 0.25 * pts[i - 1].r + 0.5 * pts[i].r + 0.25 * pts[i + 1].r,
          z: 0.25 * pts[i - 1].z + 0.5 * pts[i].z + 0.25 * pts[i + 1].z
        });
      }
      next.push(pts[pts.length - 1]);
      pts = next;
    }

    const cum = [0];
    let total = 0;
    for (let i = 1; i < pts.length; i++) {
      total += Math.hypot(pts[i].r - pts[i - 1].r, pts[i].z - pts[i - 1].z);
      cum.push(total);
    }
    return { pts: pts, cum: cum, total: total || 1 };
  }

  function samplePath(path, u) {
    const targetDist = clamp(u, 0, 1) * path.total;
    const pts = path.pts;
    const cum = path.cum;
    for (let i = 1; i < cum.length; i++) {
      if (cum[i] >= targetDist) {
        const segLen = cum[i] - cum[i - 1] || 1;
        const frac = (targetDist - cum[i - 1]) / segLen;
        return {
          r: pts[i - 1].r + (pts[i].r - pts[i - 1].r) * frac,
          z: pts[i - 1].z + (pts[i].z - pts[i - 1].z) * frac
        };
      }
    }
    return pts[pts.length - 1];
  }

  /* Pre-compute a 48-sample continuous joint-space trajectory (zero mid-flight branch flips) */
  function buildSmoothJointTrajectory(startRes, targetRes, rStart, zStart, rEnd, zEnd, lockVertical) {
    const N = 48;
    const q0 = startRes.q;
    const qN = targetRes.q;
    const path = buildClearancePath(rStart, zStart, rEnd, zEnd, lockVertical);

    function maxJointStep(qA, qB) {
      return Math.max(Math.abs(qA[0] - qB[0]), Math.abs(qA[1] - qB[1]), Math.abs(qA[2] - qB[2]));
    }

    function buildJointBlend() {
      const blend = [];
      for (let i = 0; i <= N; i++) {
        const t = i / N;
        const bump = Math.sin(Math.PI * t);
        const qi = [
          clamp(q0[0] + (qN[0] - q0[0]) * t - 14 * bump, JOINTS[0].min, JOINTS[0].max),
          clamp(q0[1] + (qN[1] - q0[1]) * t + 6 * bump, JOINTS[1].min, JOINTS[1].max),
          clamp(q0[2] + (qN[2] - q0[2]) * t + (lockVertical ? 8 : 3) * bump, JOINTS[2].min, JOINTS[2].max)
        ];
        blend.push(qi);
      }
      blend[0] = [q0[0], q0[1], q0[2]];
      blend[N] = [qN[0], qN[1], qN[2]];
      return blend;
    }

    let qTraj = null;
    if (startRes.posErr <= 3.0 && targetRes.posErr <= 3.0) {
      const candidate = [[q0[0], q0[1], q0[2]]];
      const startPhi = startRes.fk.phiDeg;
      const endPhi = lockVertical ? -90 : targetRes.fk.phiDeg;
      let prevQ = q0;
      let ok = true;

      for (let i = 1; i < N; i++) {
        const t = i / N;
        const pt = samplePath(path, t);
        const phiInterp = lockVertical ? -90 : startPhi + (endPhi - startPhi) * t;
        const stepRes = runDls(pt.r, pt.z, lockVertical, prevQ, phiInterp);
        if (stepRes.posErr > 2.5 || maxJointStep(stepRes.q, prevQ) > 12.0) {
          ok = false;
          break;
        }
        candidate.push(stepRes.q);
        prevQ = stepRes.q;
      }

      if (ok && maxJointStep(qN, prevQ) <= 14.0) {
        candidate.push([qN[0], qN[1], qN[2]]);
        /* 2 passes of interior joint-space smoothing keeping endpoints exact */
        let smoothed = candidate;
        for (let pass = 0; pass < 2; pass++) {
          const next = [[q0[0], q0[1], q0[2]]];
          for (let i = 1; i < N; i++) {
            next.push([
              clamp(0.25 * smoothed[i - 1][0] + 0.5 * smoothed[i][0] + 0.25 * smoothed[i + 1][0], JOINTS[0].min, JOINTS[0].max),
              clamp(0.25 * smoothed[i - 1][1] + 0.5 * smoothed[i][1] + 0.25 * smoothed[i + 1][1], JOINTS[1].min, JOINTS[1].max),
              clamp(0.25 * smoothed[i - 1][2] + 0.5 * smoothed[i][2] + 0.25 * smoothed[i + 1][2], JOINTS[2].min, JOINTS[2].max)
            ]);
          }
          next.push([qN[0], qN[1], qN[2]]);
          smoothed = next;
        }
        qTraj = smoothed;
      }
    }

    if (!qTraj) {
      qTraj = buildJointBlend();
    }

    const arcPts = qTraj.map(function (q) {
      const f = fk(q);
      return { r: f.r3, z: f.z3 };
    });

    return { qTraj: qTraj, arcPts: arcPts };
  }

  function sampleJointTraj(qTraj, u) {
    const N = qTraj.length - 1;
    const scaled = clamp(u, 0, 1) * N;
    const idx0 = Math.min(N, Math.floor(scaled));
    const idx1 = Math.min(N, idx0 + 1);
    const frac = scaled - idx0;
    const qA = qTraj[idx0];
    const qB = qTraj[idx1];
    return [
      qA[0] + (qB[0] - qA[0]) * frac,
      qA[1] + (qB[1] - qA[1]) * frac,
      qA[2] + (qB[2] - qA[2]) * frac
    ];
  }

  function minJerkS(tau) {
    const t = clamp(tau, 0, 1);
    return 10 * t * t * t - 15 * t * t * t * t + 6 * t * t * t * t * t;
  }
  function minJerkVel(tau) {
    const t = clamp(tau, 0, 1);
    return 30 * t * t * (1 - t) * (1 - t);
  }
  function minJerkJerk(tau) {
    const t = clamp(tau, 0, 1);
    return 60 * (1 - 6 * t + 6 * t * t);
  }

  function initIkLab() {
    const root = document.getElementById("ik-lab");
    if (!root) return;

    const svg = document.getElementById("ik-canvas");
    const presetWrap = document.getElementById("ik-presets");
    const lockBtn = document.getElementById("ik-lock-btn");
    const playBtn = document.getElementById("ik-play-btn");
    const diagWrap = document.getElementById("ik-diagnostics");
    const gaugesWrap = document.getElementById("ik-joint-gauges");
    const chartSvg = document.getElementById("ik-curve-svg");
    const chartTabs = document.getElementById("ik-curve-tabs");

    if (!svg || !diagWrap || !gaugesWrap || !chartSvg) return;

    const spansVert = buildWorkspaceSpans(true);
    const spansFree = buildWorkspaceSpans(false);

    let activePresetId = PRESETS[0].id;
    let lockVertical = PRESETS[0].lockVertical;
    let targetPhi = PRESETS[0].targetPhi;
    let startR = PRESETS[0].startR;
    let startZ = PRESETS[0].startZ;
    let targetR = PRESETS[0].r;
    let targetZ = PRESETS[0].z;

    let startResult = solveIK(startR, startZ, lockVertical, READY_Q, targetPhi);
    let targetResult = solveIK(targetR, targetZ, lockVertical, startResult.q, targetPhi);
    let displayResult = targetResult;
    let activeFocus = "target";
    let activeCurveMode = "vel_jerk";

    let animRaf = null;
    let animStartTs = 0;
    let animTau = -1;
    let activeTraj = null;
    let dragMode = null;

    /* Suppress native context menu on #ik-canvas so right-click sets initial pose smoothly */
    svg.addEventListener("contextmenu", function (ev) {
      ev.preventDefault();
    });

    /* Build static + dynamic SVG layers */
    clear(svg);
    const bgGroup = svgEl("g");
    const envGroup = svgEl("g");
    const arcEl = svgEl("polyline", {
      fill: "none",
      stroke: "var(--dia-cyan)",
      "stroke-width": "1.6",
      "stroke-dasharray": "5 4",
      opacity: "0.72"
    });
    const startGhostGroup = svgEl("g", { opacity: "0.32" });
    const ghostGroup = svgEl("g");
    const errLine = svgEl("line", {
      stroke: "var(--bad)",
      "stroke-width": "1.5",
      "stroke-dasharray": "4 3",
      visibility: "hidden"
    });
    const armGroup = svgEl("g");
    const startGroup = svgEl("g", { class: "ik-start-group" });
    const targetGroup = svgEl("g", { class: "ik-target-group" });

    /* Millimeter grid (r: 0..450, z: 0..350) */
    for (let r = 0; r <= 450; r += 50) {
      const gx = rToX(r);
      bgGroup.appendChild(svgEl("line", { x1: gx, y1: Y1, x2: gx, y2: zToY(0), stroke: "var(--line)", "stroke-width": "1" }));
      if (r % 100 === 0) {
        bgGroup.appendChild(
          svgEl("text", { x: gx, y: zToY(-22), fill: "var(--faint)", "font-size": "12", "text-anchor": "middle", "font-family": "JetBrains Mono, Consolas, monospace" }, r + "mm")
        );
      }
    }
    for (let z = 0; z <= 350; z += 50) {
      const gy = zToY(z);
      bgGroup.appendChild(svgEl("line", { x1: rToX(0), y1: gy, x2: X1, y2: gy, stroke: "var(--line)", "stroke-width": "1" }));
      if (z % 100 === 0) {
        bgGroup.appendChild(
          svgEl("text", { x: rToX(-6), y: gy + 3, fill: "var(--faint)", "font-size": "12", "text-anchor": "end", "font-family": "JetBrains Mono, Consolas, monospace" }, z)
        );
      }
    }

    /* Table surface z = 0 */
    bgGroup.appendChild(svgEl("line", { x1: X0, y1: zToY(0), x2: X1, y2: zToY(0), stroke: "var(--line-strong)", "stroke-width": "2" }));
    bgGroup.appendChild(
      svgEl("text", { x: rToX(455), y: zToY(6), fill: "var(--grey)", "font-size": "12.5", "text-anchor": "end" }, "桌面")
    );

    /* Dashed sorting bowl silhouette (r = 255..335 mm, height = 42 mm) */
    const bx0 = rToX(255);
    const bx1 = rToX(335);
    const byTop = zToY(42);
    const byBot = zToY(0);
    bgGroup.appendChild(
      svgEl("polygon", {
        points: bx0 + "," + byTop + " " + (bx0 + 10) + "," + byBot + " " + (bx1 - 10) + "," + byBot + " " + bx1 + "," + byTop,
        fill: "color-mix(in srgb, var(--dia-rose) 8%, transparent)",
        stroke: "var(--dia-rose)",
        "stroke-width": "1.3",
        "stroke-dasharray": "4 3"
      })
    );

    /* SO-101 base pedestal */
    const baseLeft = rToX(0);
    const baseRight = rToX(R0 + 18);
    bgGroup.appendChild(
      svgEl("rect", {
        x: baseLeft,
        y: zToY(Z0),
        width: baseRight - baseLeft,
        height: zToY(0) - zToY(Z0),
        rx: 5,
        fill: "var(--s3)",
        stroke: "var(--line-strong)",
        "stroke-width": "1.5"
      })
    );
    bgGroup.appendChild(
      svgEl("text", { x: (baseLeft + baseRight) / 2, y: zToY(48), fill: "var(--grey)", class: "ik-base", "text-anchor": "middle" }, "SO-101 基座")
    );

    svg.appendChild(bgGroup);
    svg.appendChild(envGroup);
    svg.appendChild(arcEl);
    svg.appendChild(startGhostGroup);
    svg.appendChild(ghostGroup);
    svg.appendChild(errLine);
    svg.appendChild(armGroup);
    svg.appendChild(startGroup);
    svg.appendChild(targetGroup);

    /* Arm elements */
    const link1Line = svgEl("line", { stroke: "var(--ik-arm)", "stroke-width": "10", "stroke-linecap": "round" });
    const link2Line = svgEl("line", { stroke: "var(--ik-arm)", "stroke-width": "8.5", "stroke-linecap": "round" });
    const link3Line = svgEl("line", { stroke: "var(--ink)", "stroke-width": "5", "stroke-linecap": "round" });
    const jawLeft = svgEl("polyline", { fill: "none", stroke: "var(--ink)", "stroke-width": "2.4", "stroke-linecap": "round", "stroke-linejoin": "round" });
    const jawRight = svgEl("polyline", { fill: "none", stroke: "var(--ink)", "stroke-width": "2.4", "stroke-linecap": "round", "stroke-linejoin": "round" });
    const pin0 = svgEl("circle", { r: "6", fill: "var(--s1)", stroke: "var(--ik-arm)", "stroke-width": "2.2" });
    const pin1 = svgEl("circle", { r: "5.2", fill: "var(--s1)", stroke: "var(--ik-arm)", "stroke-width": "2" });
    const pin2 = svgEl("circle", { r: "4.5", fill: "var(--s1)", stroke: "var(--ink)", "stroke-width": "2" });
    const tipDot = svgEl("circle", { r: "3.5", fill: "var(--dia-cyan)" });

    armGroup.appendChild(link1Line);
    armGroup.appendChild(link2Line);
    armGroup.appendChild(link3Line);
    armGroup.appendChild(jawLeft);
    armGroup.appendChild(jawRight);
    armGroup.appendChild(pin0);
    armGroup.appendChild(pin1);
    armGroup.appendChild(pin2);
    armGroup.appendChild(tipDot);

    /* Identical Crosshair Helper */
    function buildCrosshair(group, strokeColor, fillColor) {
      const ring = svgEl("circle", { r: "14", fill: fillColor, stroke: strokeColor, "stroke-width": "1.6" });
      const ch = svgEl("line", { x1: -18, y1: 0, x2: 18, y2: 0, stroke: strokeColor, "stroke-width": "1.4" });
      const cv = svgEl("line", { x1: 0, y1: -18, x2: 0, y2: 18, stroke: strokeColor, "stroke-width": "1.4" });
      group.appendChild(ring);
      group.appendChild(ch);
      group.appendChild(cv);
      return {
        /* Each point keeps its own colour; a broken ring means the arm cannot get there. */
        setReach: function (out) {
          ring.setAttribute("stroke-dasharray", out ? "4 4" : "none");
        }
      };
    }

    const startCross = buildCrosshair(startGroup, "var(--ok)", "color-mix(in srgb, var(--ok) 16%, transparent)");
    const targetCross = buildCrosshair(targetGroup, "var(--dia-cyan)", "color-mix(in srgb, var(--dia-cyan) 14%, transparent)");

    /* Render workspace occupancy spans cleanly */
    let lastDrawnEnvLock = null;
    function syncWorkspaceVisual() {
      if (lastDrawnEnvLock === lockVertical) return;
      lastDrawnEnvLock = lockVertical;
      clear(envGroup);
      const spans = lockVertical ? spansVert : spansFree;
      spans.forEach(function (sp) {
        envGroup.appendChild(
          svgEl("rect", {
            x: sp.x.toFixed(1),
            y: sp.y.toFixed(1),
            width: Math.max(0.5, sp.w).toFixed(1),
            height: Math.max(0.5, sp.h).toFixed(1),
            fill: "color-mix(in srgb, var(--dia-cyan) 10%, transparent)"
          })
        );
      });
    }

    /* Diagnostics DOM */
    function pointReadout(name, dot) {
      const el = document.createElement("div");
      el.className = "ik-diag-pill ik-point";
      const mark = document.createElement("i");
      mark.className = "legend-dot " + dot;
      const label = document.createElement("span");
      label.textContent = name;
      const val = document.createElement("strong");
      el.append(mark, label, " ", val);
      return {
        el: el,
        set: function (r, z, out) {
          val.textContent = Math.round(r) + ", " + Math.round(z);
          el.classList.toggle("is-out", out);
        }
      };
    }
    const startPoint = pointReadout("起点", "is-emerald");
    const targetPoint = pointReadout("目标", "is-cyan");

    const diagIters = document.createElement("div");
    diagIters.className = "ik-diag-pill is-count";
    const diagItersVal = document.createElement("strong");
    diagIters.appendChild(document.createTextNode("修正次数 "));
    diagIters.appendChild(diagItersVal);

    const diagErr = document.createElement("div");
    diagErr.className = "ik-diag-pill";
    const diagErrVal = document.createElement("strong");
    diagErr.appendChild(document.createTextNode("还差 "));
    diagErr.appendChild(diagErrVal);

    const diagStatus = document.createElement("span");
    diagStatus.className = "status-badge is-ok";
    diagStatus.setAttribute("role", "status");
    function setStatus(kind, zh) {
      const text = tr(zh);
      if (diagStatus.textContent === text) return;
      diagStatus.className = "status-badge " + kind;
      diagStatus.textContent = text;
    }

    clear(diagWrap);
    diagWrap.append(startPoint.el, targetPoint.el);
    diagWrap.appendChild(diagIters);
    diagWrap.appendChild(diagErr);
    diagWrap.appendChild(diagStatus);

    /* Joint Gauges DOM */
    const gaugeNodes = [];
    clear(gaugesWrap);
    JOINTS.forEach(function (j) {
      const card = document.createElement("div");
      card.className = "ik-gauge-row";
      const nameSpan = document.createElement("span");
      nameSpan.textContent = j.name;
      const valSpan = document.createElement("span");
      valSpan.className = "mono is-value";

      const barTrack = document.createElement("div");
      barTrack.className = "ik-gauge-track";
      const zeroTick = document.createElement("div");
      zeroTick.className = "ik-gauge-zero";
      const marker = document.createElement("div");
      marker.className = "ik-gauge-fill";
      barTrack.appendChild(zeroTick);
      barTrack.appendChild(marker);

      const loSpan = document.createElement("span");
      loSpan.className = "mono is-limit is-low";
      loSpan.textContent = j.min.toFixed(0) + "°";
      const hiSpan = document.createElement("span");
      hiSpan.className = "mono is-limit";
      hiSpan.textContent = "+" + j.max.toFixed(0) + "°";

      card.append(nameSpan, loSpan, barTrack, hiSpan, valSpan);
      gaugesWrap.appendChild(card);
      gaugeNodes.push({ card: card, valSpan: valSpan, marker: marker, min: j.min, max: j.max });
    });

    /* Curve Comparison Chart */
    let playheadEl = null;

    function renderCurveChart() {
      clear(chartSvg);
      const W = 420;
      const H = 165;
      const padL = 34;
      const padR = 14;
      const padT = 22;
      const padB = 26;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      chartSvg.appendChild(svgEl("line", { x1: padL, y1: padT + plotH, x2: W - padR, y2: padT + plotH, stroke: "var(--line)", "stroke-width": "1" }));
      chartSvg.appendChild(svgEl("line", { x1: padL, y1: padT, x2: padL, y2: padT + plotH, stroke: "var(--line)", "stroke-width": "1" }));
      chartSvg.appendChild(svgEl("text", { x: padL, y: H - 7, fill: "var(--faint)", "font-size": "12", "font-family": "JetBrains Mono, Consolas, monospace" }, "τ = 0.0"));
      chartSvg.appendChild(svgEl("text", { x: W - padR, y: H - 7, fill: "var(--faint)", "font-size": "12", "text-anchor": "end", "font-family": "JetBrains Mono, Consolas, monospace" }, "τ = 1.0 (2.2s)"));

      const N = 80;
      function mapPt(tau, normY) {
        const x = padL + tau * plotW;
        const y = padT + (1 - clamp(normY, 0, 1)) * plotH;
        return x.toFixed(1) + "," + y.toFixed(1);
      }

      const linPts = [];
      const mjPts = [];
      const jerkPts = [];

      for (let i = 0; i <= N; i++) {
        const tau = i / N;
        if (activeCurveMode === "pos") {
          linPts.push(mapPt(tau, tau));
          mjPts.push(mapPt(tau, minJerkS(tau)));
        } else if (activeCurveMode === "vel") {
          const vLin = i === 0 || i === N ? 0 : 1.0 / 1.875;
          const vMj = minJerkVel(tau) / 1.875;
          linPts.push(mapPt(tau, vLin));
          mjPts.push(mapPt(tau, vMj));
        } else {
          const vLin = i === 0 || i === N ? 0 : 1.0 / 1.875;
          const vMj = minJerkVel(tau) / 1.875;
          const jNorm = 0.5 + minJerkJerk(tau) / 130.0;
          linPts.push(mapPt(tau, vLin));
          mjPts.push(mapPt(tau, vMj));
          jerkPts.push(mapPt(tau, jNorm));
        }
      }

      if (activeCurveMode === "vel_jerk") {
        chartSvg.appendChild(
          svgEl("line", { x1: padL, y1: padT + plotH * 0.5, x2: W - padR, y2: padT + plotH * 0.5, stroke: "var(--line)", "stroke-width": "1", "stroke-dasharray": "2 3" })
        );
        chartSvg.appendChild(svgEl("polyline", { points: jerkPts.join(" "), fill: "none", stroke: "var(--warn)", "stroke-width": "1.6", "stroke-dasharray": "3 3" }));
      }

      chartSvg.appendChild(svgEl("polyline", { points: linPts.join(" "), fill: "none", stroke: "var(--faint)", "stroke-width": "1.7", "stroke-dasharray": "5 4" }));
      chartSvg.appendChild(svgEl("polyline", { points: mjPts.join(" "), fill: "none", stroke: "var(--dia-cyan)", "stroke-width": "2.3" }));

      chartSvg.appendChild(svgEl("line", { x1: padL, y1: 11, x2: padL + 16, y2: 11, stroke: "var(--faint)", "stroke-width": "1.7", "stroke-dasharray": "4 3" }));
      chartSvg.appendChild(svgEl("text", { x: padL + 20, y: 14, fill: "var(--grey)", "font-size": "12" }, activeCurveMode === "pos" ? tr("匀速走") : tr("匀速走")));

      chartSvg.appendChild(svgEl("line", { x1: padL + 132, y1: 11, x2: padL + 148, y2: 11, stroke: "var(--dia-cyan)", "stroke-width": "2.3" }));
      chartSvg.appendChild(svgEl("text", { x: padL + 152, y: 14, fill: "var(--ink)", "font-size": "12" }, activeCurveMode === "pos" ? tr("平滑走") : tr("平滑走")));

      if (activeCurveMode === "vel_jerk") {
        chartSvg.appendChild(svgEl("line", { x1: padL + 244, y1: 11, x2: padL + 260, y2: 11, stroke: "var(--warn)", "stroke-width": "1.6", "stroke-dasharray": "3 2" }));
        chartSvg.appendChild(svgEl("text", { x: padL + 264, y: 14, fill: "var(--warn)", "font-size": "12" }, tr("平滑走的加加速度")));
      }

      playheadEl = svgEl("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + plotH,
        stroke: "var(--dia-cyan)",
        "stroke-width": "1.6",
        visibility: animTau >= 0 ? "visible" : "hidden"
      });
      chartSvg.appendChild(playheadEl);
      updatePlayhead();
    }

    function updatePlayhead() {
      if (!playheadEl) return;
      if (animTau < 0) {
        playheadEl.setAttribute("visibility", "hidden");
        return;
      }
      const x = 34 + clamp(animTau, 0, 1) * (420 - 34 - 14);
      playheadEl.setAttribute("x1", x.toFixed(1));
      playheadEl.setAttribute("x2", x.toFixed(1));
      playheadEl.setAttribute("visibility", "visible");
    }

    function updatePlannedArc() {
      activeTraj = buildSmoothJointTrajectory(startResult, targetResult, startR, startZ, targetR, targetZ, lockVertical);
      arcEl.setAttribute(
        "points",
        activeTraj.arcPts
          .map(function (p) {
            return rToX(p.r).toFixed(1) + "," + zToY(p.z).toFixed(1);
          })
          .join(" ")
      );
      arcEl.setAttribute("opacity", "0.72");
    }

    function renderScene() {
      syncWorkspaceVisual();

      /* Faint green start-pose ghost arm */
      clear(startGhostGroup);
      const sf = startResult.fk;
      const startPoly = [
        rToX(sf.r0).toFixed(1) + "," + zToY(sf.z0).toFixed(1),
        rToX(sf.r1).toFixed(1) + "," + zToY(sf.z1).toFixed(1),
        rToX(sf.r2).toFixed(1) + "," + zToY(sf.z2).toFixed(1),
        rToX(sf.r3).toFixed(1) + "," + zToY(sf.z3).toFixed(1)
      ].join(" ");
      startGhostGroup.appendChild(
        svgEl("polyline", {
          points: startPoly,
          fill: "none",
          stroke: "var(--ok)",
          "stroke-width": "5",
          "stroke-linecap": "round",
          "stroke-linejoin": "round"
        })
      );

      /* Active arm (either target pose, start pose while dragging start, or animated frame) */
      const res = displayResult;
      const f = res.fk;
      const activeOut = res.posErr > 3.0;
      const startOut = startResult.posErr > 3.0;
      const targetOut = targetResult.posErr > 3.0;

      /* DLS convergence ghost trail */
      clear(ghostGroup);
      res.ghosts.forEach(function (g, idx) {
        const gf = g.fk;
        const op = (0.14 + idx * 0.045).toFixed(2);
        const poly = [
          rToX(gf.r0).toFixed(1) + "," + zToY(gf.z0).toFixed(1),
          rToX(gf.r1).toFixed(1) + "," + zToY(gf.z1).toFixed(1),
          rToX(gf.r2).toFixed(1) + "," + zToY(gf.z2).toFixed(1),
          rToX(gf.r3).toFixed(1) + "," + zToY(gf.z3).toFixed(1)
        ].join(" ");
        ghostGroup.appendChild(
          svgEl("polyline", {
            points: poly,
            fill: "none",
            stroke: activeFocus === "start" ? "var(--ok)" : "var(--dia-cyan)",
            "stroke-width": "4",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
            opacity: op
          })
        );
      });

      /* Main arm links */
      const x0 = rToX(f.r0);
      const y0 = zToY(f.z0);
      const x1 = rToX(f.r1);
      const y1 = zToY(f.z1);
      const x2 = rToX(f.r2);
      const y2 = zToY(f.z2);
      const x3 = rToX(f.r3);
      const y3 = zToY(f.z3);

      link1Line.setAttribute("x1", x0);
      link1Line.setAttribute("y1", y0);
      link1Line.setAttribute("x2", x1);
      link1Line.setAttribute("y2", y1);

      link2Line.setAttribute("x1", x1);
      link2Line.setAttribute("y1", y1);
      link2Line.setAttribute("x2", x2);
      link2Line.setAttribute("y2", y2);

      link3Line.setAttribute("x1", x2);
      link3Line.setAttribute("y1", y2);
      link3Line.setAttribute("x2", x3);
      link3Line.setAttribute("y2", y3);

      pin0.setAttribute("cx", x0);
      pin0.setAttribute("cy", y0);
      pin1.setAttribute("cx", x1);
      pin1.setAttribute("cy", y1);
      pin2.setAttribute("cx", x2);
      pin2.setAttribute("cy", y2);
      tipDot.setAttribute("cx", x3);
      tipDot.setAttribute("cy", y3);

      const ux = Math.cos(f.th3);
      const uy = -Math.sin(f.th3);
      const nx = -uy;
      const ny = ux;
      const wx = x3 - ux * 16;
      const wy = y3 - uy * 16;
      jawLeft.setAttribute(
        "points",
        (wx + nx * 9).toFixed(1) + "," + (wy + ny * 9).toFixed(1) + " " +
        (x3 + nx * 7).toFixed(1) + "," + (y3 + ny * 7).toFixed(1)
      );
      jawRight.setAttribute(
        "points",
        (wx - nx * 9).toFixed(1) + "," + (wy - ny * 9).toFixed(1) + " " +
        (x3 - nx * 7).toFixed(1) + "," + (y3 - ny * 7).toFixed(1)
      );

      /* Green Start Crosshair */
      const sx = rToX(startR);
      const sy = zToY(startZ);
      startGroup.setAttribute("transform", "translate(" + sx.toFixed(1) + "," + sy.toFixed(1) + ")");
      startCross.setReach(startOut);
      startPoint.set(startR, startZ, startOut);

      /* Cyan Target Crosshair */
      const tx = rToX(targetR);
      const ty = zToY(targetZ);
      targetGroup.setAttribute("transform", "translate(" + tx.toFixed(1) + "," + ty.toFixed(1) + ")");
      targetCross.setReach(targetOut);
      targetPoint.set(targetR, targetZ, targetOut);

      if (activeOut) {
        const focusX = activeFocus === "start" ? sx : tx;
        const focusY = activeFocus === "start" ? sy : ty;
        errLine.setAttribute("x1", x3);
        errLine.setAttribute("y1", y3);
        errLine.setAttribute("x2", focusX);
        errLine.setAttribute("y2", focusY);
        errLine.setAttribute("visibility", "visible");
      } else {
        errLine.setAttribute("visibility", "hidden");
      }

      /* Diagnostics & Joint Limit Gauges */
      diagItersVal.textContent = String(res.iters);
      /* While the arm moves, this is how far the fingertip still has to go. */
      const left = activeFocus === "anim" ? Math.hypot(f.r3 - targetR, f.z3 - targetZ) : res.posErr;
      diagErrVal.textContent = left.toFixed(1) + " mm";

      let nearLimit = false;
      res.q.forEach(function (deg, i) {
        const g = gaugeNodes[i];
        const span = g.max - g.min;
        const pct = ((deg - g.min) / span) * 100;
        const margin = Math.min(deg - g.min, g.max - deg) / span;
        const warn = margin <= 0.12;
        if (warn) nearLimit = true;
        g.valSpan.textContent = (deg >= 0 ? "+" : "") + deg.toFixed(1) + "°";
        g.card.classList.toggle("is-warn", warn);
        g.marker.style.left = clamp(pct, 2, 98).toFixed(1) + "%";
      });

      if (activeOut) setStatus("is-bad", "够不着，停在最近的姿势");
      else if (nearLimit) setStatus("is-warn", "够得着，有关节快到极限");
      else setStatus("is-ok", "够得着");
    }

    function stopTrajectoryAnim() {
      if (animRaf) cancelAnimationFrame(animRaf);
      animRaf = null;
      animTau = -1;
      updatePlayhead();
      if (playBtn) playBtn.textContent = tr("播放动作");
    }

    /* Bring the arm and its numbers on screen together before anything moves. */
    const grid = root.querySelector(".ik-lab-grid");
    function showStage() {
      if (grid) grid.scrollIntoView({ block: grid.offsetHeight > window.innerHeight - 100 ? "start" : "nearest", behavior: "smooth" });
    }

    function playObstacleTrajectory() {
      stopTrajectoryAnim();
      updatePlannedArc();
      showStage();

      const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (reduceMotion) {
        activeFocus = "target";
        displayResult = targetResult;
        renderScene();
        return;
      }

      if (playBtn) playBtn.textContent = tr("播放中……");
      const durationMs = 2200;
      const qTraj = activeTraj.qTraj;
      animStartTs = 0;

      function step(ts) {
        if (!animStartTs) animStartTs = ts;
        const tau = clamp((ts - animStartTs) / durationMs, 0, 1);
        animTau = tau;
        if (tau >= 1) {
          animRaf = null;
          activeFocus = "target";
          displayResult = targetResult;
          renderScene();
          updatePlayhead();
          if (playBtn) playBtn.textContent = tr("播放动作");
          return;
        }
        const u = minJerkS(tau);
        const q = sampleJointTraj(qTraj, u);
        activeFocus = "anim";
        displayResult = { q: q, fk: fk(q), iters: targetResult.iters, posErr: 0, ghosts: [] };
        renderScene();
        updatePlayhead();
        animRaf = requestAnimationFrame(step);
      }
      animRaf = requestAnimationFrame(step);
    }

    function syncControlButtons() {
      if (presetWrap) {
        presetWrap.querySelectorAll("button[data-preset]").forEach(function (btn) {
          const act = btn.getAttribute("data-preset") === activePresetId;
          btn.classList.toggle("is-active", act);
          btn.setAttribute("aria-pressed", act ? "true" : "false");
        });
      }
      if (lockBtn) {
        lockBtn.classList.toggle("is-active", lockVertical);
        lockBtn.setAttribute("aria-pressed", lockVertical ? "true" : "false");
        lockBtn.textContent = lockVertical ? tr("夹爪朝下：开") : tr("夹爪朝下：关");
      }
    }

    /* Wire Presets */
    if (presetWrap) {
      clear(presetWrap);
      PRESETS.forEach(function (p) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "tab-pill" + (p.id === activePresetId ? " is-active" : "");
        btn.setAttribute("data-preset", p.id);
        btn.setAttribute("aria-pressed", p.id === activePresetId ? "true" : "false");
        btn.textContent = p.label;
        btn.addEventListener("click", function () {
          activePresetId = p.id;
          lockVertical = p.lockVertical;
          targetPhi = p.targetPhi;
          startR = p.startR;
          startZ = p.startZ;
          targetR = p.r;
          targetZ = p.z;
          startResult = solveIK(startR, startZ, lockVertical, READY_Q, targetPhi);
          targetResult = solveIK(targetR, targetZ, lockVertical, startResult.q, targetPhi);
          syncControlButtons();
          playObstacleTrajectory();
        });
        presetWrap.appendChild(btn);
      });
    }

    if (lockBtn) {
      lockBtn.addEventListener("click", function () {
        stopTrajectoryAnim();
        lockVertical = !lockVertical;
        targetPhi = lockVertical ? -90 : targetResult.fk.phiDeg;
        startResult = solveIK(startR, startZ, lockVertical, startResult.q, targetPhi);
        targetResult = solveIK(targetR, targetZ, lockVertical, targetResult.q, targetPhi);
        activeFocus = "target";
        displayResult = targetResult;
        syncControlButtons();
        updatePlannedArc();
        renderScene();
      });
    }

    if (playBtn) {
      playBtn.addEventListener("click", function () {
        playObstacleTrajectory();
      });
    }

    if (chartTabs) {
      chartTabs.addEventListener("click", function (ev) {
        const btn = ev.target.closest("button[data-curve]");
        if (!btn) return;
        activeCurveMode = btn.getAttribute("data-curve") || "vel_jerk";
        chartTabs.querySelectorAll("button[data-curve]").forEach(function (b) {
          const act = b === btn;
          b.classList.toggle("is-active", act);
          b.setAttribute("aria-pressed", act ? "true" : "false");
        });
        renderCurveChart();
      });
    }

    /* Pointer Drag / Click on SVG: Right-Click = Start (Green), Left-Click = Target (Cyan) */
    function clientToWorld(clientX, clientY) {
      const rect = svg.getBoundingClientRect();
      if (!rect.width || !rect.height) return { r: targetR, z: targetZ, sx: rToX(targetR), sy: zToY(targetZ) };
      const sx = ((clientX - rect.left) / rect.width) * 640;
      const sy = ((clientY - rect.top) / rect.height) * 420;
      return {
        sx: sx,
        sy: sy,
        r: clamp(xToR(sx), 15, 460),
        z: clamp(yToZ(sy), -20, 355)
      };
    }

    function applyDrag(pt) {
      if (dragMode === "start") {
        startR = pt.r;
        startZ = pt.z;
        startResult = solveIK(startR, startZ, lockVertical, startResult.q, targetPhi);
        activeFocus = "start";
        displayResult = startResult;
      } else {
        targetR = pt.r;
        targetZ = pt.z;
        targetResult = solveIK(targetR, targetZ, lockVertical, targetResult.q, targetPhi);
        activeFocus = "target";
        displayResult = targetResult;
      }
      updatePlannedArc();
      renderScene();
    }

    svg.addEventListener("pointerdown", function (ev) {
      stopTrajectoryAnim();
      activePresetId = "";
      syncControlButtons();
      const pt = clientToWorld(ev.clientX, ev.clientY);
      const distToStartPx = Math.hypot(pt.sx - rToX(startR), pt.sy - zToY(startZ));
      if (ev.button === 2 || (ev.button === 0 && distToStartPx <= 18)) {
        dragMode = "start";
      } else if (ev.button === 0) {
        dragMode = "target";
      } else {
        return;
      }
      svg.setPointerCapture(ev.pointerId);
      applyDrag(pt);
    });

    svg.addEventListener("pointermove", function (ev) {
      if (!dragMode) return;
      applyDrag(clientToWorld(ev.clientX, ev.clientY));
    });

    svg.addEventListener("pointerup", function () {
      dragMode = null;
    });
    svg.addEventListener("pointercancel", function () {
      dragMode = null;
    });

    syncControlButtons();
    renderCurveChart();
    updatePlannedArc();
    renderScene();
    if (playBtn) playBtn.textContent = tr("播放动作");
    if (window.ARMIGO_PREFS) window.ARMIGO_PREFS.refresh(root);
    document.addEventListener("armigo:langchange", function () {
      stopTrajectoryAnim();
      syncControlButtons();
      renderCurveChart();
      renderScene();
    });
  }

  document.addEventListener("DOMContentLoaded", initIkLab);
})();

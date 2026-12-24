import {
  WebGPURenderer, Scene, PerspectiveCamera, Mesh, Group, BufferGeometry, BufferAttribute, MeshStandardMaterial, PlaneGeometry,
  HemisphereLight, DirectionalLight, Color, Fog, Vector3, Quaternion, PCFShadowMap, NeutralToneMapping, SRGBColorSpace, DoubleSide,
} from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';

async function load(url) {
  const r = await fetch(url); if (!r.ok) throw new Error('3D data ' + r.status);
  const buf = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const n = new DataView(buf).getUint32(0, true);
  return { head: JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), buf, base: 4 + n };
}

// The camera follows the action: [frame of the run, azimuth, elevation (deg), distance (m), target (m)]; z is up.
const SHOTS = [
  [0, -58, 26, 1.12, [0.19, 0, 0.07]],
  [191, -45, 23, 1.0, [0.21, 0, 0.09]],
  [357, -62, 23, 0.95, [0.2, 0, 0.08]],
  [553, -84, 26, 0.93, [0.19, -0.02, 0.08]],
  [760, -64, 25, 1.02, [0.2, 0, 0.09]],
  [1080, -42, 27, 0.96, [0.22, 0, 0.08]],
  [1300, -22, 38, 0.9, [0.26, -0.01, 0.13]],
  [1413, -14, 40, 0.88, [0.26, -0.01, 0.14]],
  [1570, -28, 35, 0.96, [0.24, -0.01, 0.11]],
  [1780, -60, 27, 0.96, [0.2, -0.02, 0.08]],
  [1910, -70, 26, 0.92, [0.2, -0.05, 0.07]],
  [2032, -58, 26, 1.05, [0.19, 0, 0.07]],
];
const FLAT = SHOTS.map(([f, az, el, d, t]) => [f, az, el, d, ...t]);

function shot(frame) { // Hermite through the shots, so the camera never stops between them
  let k = 0;
  while (k < FLAT.length - 2 && FLAT[k + 1][0] <= frame) k++;
  const [p, a, b, n] = [FLAT[Math.max(k - 1, 0)], FLAT[k], FLAT[k + 1], FLAT[Math.min(k + 2, FLAT.length - 1)]];
  const w = b[0] - a[0], x = Math.min(Math.max((frame - a[0]) / w, 0), 1), x2 = x * x, x3 = x2 * x;
  return a.slice(1).map((v, i) => {
    const ma = p === a ? 0 : (b[i + 1] - p[i + 1]) / (b[0] - p[0]) * w, mb = n === b ? 0 : (n[i + 1] - v) / (n[0] - a[0]) * w;
    return (2 * x3 - 3 * x2 + 1) * v + (x3 - 2 * x2 + x) * ma + (3 * x2 - 2 * x3) * b[i + 1] + (x3 - x2) * mb;
  });
}

// The table and the background behind it, for the dark and the light theme. [table (linear), background]
const TABLE = [[new Color().setRGB(0.085, 0.09, 0.1), new Color(0x55585c)], [new Color().setRGB(1.25,1.28,1.32), new Color().setRGB(1.2,1.2,1.19)]];

// onLost(message) is called once when the canvas can no longer show the scene: the graphics device went away, or the picture is empty.
export async function mount(host, { data, forceWebGL = false, light = false, onLost = () => {} } = {}) {
  const { head, buf, base } = await load(data);
  const renderer = new WebGPURenderer({ antialias: true, forceWebGL });
  let gone = false;
  const lose = why => { if (gone) return; gone = true; renderer.setAnimationLoop(null); onLost(why); };
  const report = renderer.onDeviceLost;
  renderer.onDeviceLost = info => { report.call(renderer, info); lose(info.message); };
  await renderer.init();
  if (gone) throw new Error('graphics device lost'); // before the canvas enters the page: another scene may be there already
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = PCFShadowMap;
  renderer.toneMapping = NeutralToneMapping; renderer.toneMappingExposure = 1.0;
  host.append(renderer.domElement);

  const scene = new Scene(), bg = TABLE[+light][1].clone();
  scene.background = bg; scene.fog = new Fog(bg, 1.8, 4.5);
  const cam = new PerspectiveCamera(32, 4 / 3, 0.02, 20); cam.up.set(0, 0, 1);
  const ctl = new OrbitControls(cam, renderer.domElement);
  Object.assign(ctl, { enableDamping: true, dampingFactor: 0.08, minDistance: 0.28, maxDistance: 1.7, maxPolarAngle: 1.5, enablePan: false, zoomSpeed: 1 });

  let taken = false; // somebody turned the view
  let zoom = 1; // of the camera that follows the run
  // Dragging and the arrow keys turn the view, the wheel and a pinch zoom. The page does not scroll from here.
  const el = renderer.domElement; el.tabIndex = 0; el.style.touchAction = 'none';
  el.setAttribute('role', 'img');
  host.addEventListener('wheel', e => { // as long as nobody turned the view, the camera keeps following while it zooms
    if (taken) return;
    e.preventDefault(); e.stopImmediatePropagation();
    zoom = Math.min(Math.max(zoom * Math.exp(e.deltaY * [1, 33, 300][e.deltaMode] * (e.ctrlKey ? 5 : 1) * 0.0005), 0.35), 1.5); // a trackpad pinch sends ctrl and small steps
  }, { capture: true, passive: false });
  el.addEventListener('keydown', e => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]; if (!d) return;
    e.preventDefault(); taken = true; const o = cam.position.clone().sub(ctl.target), r = o.length();
    const az = Math.atan2(o.y, o.x) + d[0] * 0.12, po = Math.min(1.5, Math.max(0.05, Math.acos(o.z / r) + d[1] * 0.08));
    cam.position.set(Math.sin(po) * Math.cos(az), Math.sin(po) * Math.sin(az), Math.cos(po)).multiplyScalar(r).add(ctl.target);
  });

  scene.add(new HemisphereLight(0xf4f6ff, 0x8a8a90, 2.6));
  const sun = new DirectionalLight(0xfff6e8, 2.0); sun.position.set(0.55, -0.5, 1.2); sun.target.position.set(0.18, 0, 0);
  sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.radius = 7; sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.0015;
  Object.assign(sun.shadow.camera, { left: -0.5, right: 0.5, top: 0.5, bottom: -0.5, near: 0.3, far: 2.4 });
  scene.add(sun, sun.target);
  const table = new Mesh(new PlaneGeometry(12, 12), new MeshStandardMaterial({ color: TABLE[+light][0].clone(), roughness: 0.95 }));
  table.receiveShadow = true; scene.add(table);

  const bodies = {};
  const body = n => bodies[n] || (bodies[n] = scene.add(new Group()) && scene.children.at(-1));
  for (const p of head.parts) {
    const q = new Uint16Array(buf, base + p.v, p.nv * 3), pos = new Float32Array(q.length);
    for (let k = 0; k < q.length; k++) pos[k] = q[k] * p.s + p.lo[k % 3];
    const ix = new (p.w === 2 ? Uint16Array : Uint32Array)(buf, base + p.i, p.ni);
    let g = new BufferGeometry(); g.setAttribute('position', new BufferAttribute(pos, 3)); g.setIndex(new BufferAttribute(ix, 1));
    g = toCreasedNormals(g, 0.6);
    const isBrick = p.body === 'brick', dark = Math.max(...p.rgb) < 0.2, bowl = p.body.endsWith('_bowl');
    const color = isBrick && !dark ? new Color().setRGB(0.06, 0.55, 0.84) : dark || bowl ? new Color().setRGB(...p.rgb, SRGBColorSpace) : new Color(0xffdc1d);
    const mesh = new Mesh(g, new MeshStandardMaterial({ color, roughness: bowl ? 0.32 : dark ? 0.55 : 0.5, side: DoubleSide }));
    mesh.castShadow = !(isBrick && dark); mesh.receiveShadow = true; body(p.body).add(mesh);
  }
  for (const [n, r] of Object.entries(head.rest)) { bodies[n].position.fromArray(r); bodies[n].quaternion.fromArray(r, 3); }

  const F = head.frames, M = new Int16Array(buf, base + head.motion, F * head.moving.length * 7), a = new Quaternion(), b = new Quaternion();
  function pose(u) { // u in 0..1
    const x = Math.min(Math.max(u, 0), 1) * (F - 1), k = Math.min(Math.floor(x), F - 2), t = x - k;
    head.moving.forEach((n, m) => {
      const at = (c, i) => M[(m * 7 + c) * F + i] / 32767, o = bodies[n];
      o.position.set(...[0, 1, 2].map(c => at(c, k) * (1 - t) + at(c, k + 1) * t));
      a.set(at(3, k), at(4, k), at(5, k), at(6, k)); b.set(at(3, k + 1), at(4, k + 1), at(5, k + 1), at(6, k + 1));
      o.quaternion.copy(a.slerp(b, t)).normalize();
    });
  }
  // A narrow picture needs more distance to keep both bowls in view.
  let now = () => 0, on = true, wide = 1, back = 0;
  const from = new Vector3(), fromTarget = new Vector3(), to = new Vector3(), toTarget = new Vector3();
  function follow() {
    const [az, el, d, x, y, z] = shot(now() * (F - 1) * head.every), r = Math.PI / 180;
    toTarget.set(x, y, z);
    to.set(Math.cos(el * r) * Math.cos(az * r), Math.cos(el * r) * Math.sin(az * r), Math.sin(el * r)).multiplyScalar(d * wide * zoom).add(toTarget);
    back = Math.min(back + 1 / 50, 1);
    const s = back * back * (3 - 2 * back);
    cam.position.lerpVectors(from, to, s); ctl.target.lerpVectors(fromTarget, toTarget, s);
  }
  const fit = () => {
    const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2, Math.sqrt(5e6 / (w * h))));
    renderer.setSize(w, h, false); cam.aspect = w / h;
    // The title stands at the top left, so a wide picture shows the scene a little further away and to the right.
    const aside = Math.min(Math.max(cam.aspect - 1.1, 0) / 0.4, 1);
    const low = Math.min(Math.max(1 - cam.aspect, 0) / 0.4, 1); // an upright picture has the title and the step above the scene
    cam.setViewOffset(w, h, -0.11 * aside * w, -(0.02 * aside + 0.08 * low) * h, w, h);
    wide = Math.max(1, 1.2 / cam.aspect) ** 0.92 * (1 + 0.14 * aside); ctl.maxDistance = 1.7 * wide; scene.fog.near = 1.8 * wide; scene.fog.far = 4.5 * wide;
  };
  ctl.addEventListener('start', () => { taken = true; });
  const ro = new ResizeObserver(fit); ro.observe(host); fit(); back = 1; follow(); ctl.update(); pose(0);
  await renderer.compileAsync(scene, cam);
  if (gone) throw new Error('graphics device lost');
  // The background is opaque, so a transparent pixel means that nothing was drawn. Reading a picture back is slow: only two are checked.
  const probe = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  const empty = () => { probe.clearRect(0, 0, 1, 1); probe.drawImage(el, 0, 0, 1, 1); return probe.getImageData(0, 0, 1, 1).data[3] === 0; };
  let drawn = 0, shade = +light;
  renderer.setAnimationLoop(() => {
    if (!on) return;
    if (shade !== +light) { // the change of theme takes half a second
      shade = light ? Math.min(shade + 1 / 30, 1) : Math.max(shade - 1 / 30, 0);
      table.material.color.lerpColors(TABLE[0][0], TABLE[1][0], shade); bg.lerpColors(TABLE[0][1], TABLE[1][1], shade); scene.fog.color.copy(bg);
    }
    pose(now()); if (!taken) follow(); ctl.update(); renderer.render(scene, cam);
    drawn++;
    if ((drawn === 5 || drawn === 90) && empty()) lose('empty picture');
  });
  return {
    canvas: el, backend: renderer.backend.isWebGPUBackend ? 'WebGPU' : 'WebGL2', camera: cam, seconds: (F - 1) * head.every / 30,
    // fn returns the place in the run, 0..1. The camera follows it until somebody turns the view; direct() takes it back.
    light(v) { light = v; },
    follow(fn) { now = fn; }, active(v) { on = v; }, get taken() { return taken; },
    direct() { if (taken) { from.copy(cam.position); fromTarget.copy(ctl.target); back = 0; taken = false; zoom = 1; } },
    dispose() { gone = true; renderer.setAnimationLoop(null); ro.disconnect(); renderer.dispose(); host.replaceChildren(); },
  };
}

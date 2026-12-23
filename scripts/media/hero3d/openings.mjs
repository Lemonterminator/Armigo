// Pictures for the title screens: the 3D scene of the recorded run, seen from a fixed camera.
// node scripts/media/hero3d/openings.mjs <out folder> [name] [folder of calibration_poses.py]   writes <name>.png (1920 x 1080) and <name>_tall.png (900 x 1600)
import { readFile, mkdir } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { launch, serve } from '../../site/browser.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const [out, only, poses] = process.argv.slice(2);
// frame of the run, azimuth and elevation (deg), distance (m), target (m), and where the target stands in the picture (0..1).
// trail: earlier frames, for a picture that also shows the way the arm came. mesh: draw the triangles of the models.
// calibration: a pose of the calibration session instead of a frame, seen from the place of the top camera with a wider lens (fov).
const SHOTS = JSON.parse(await readFile(join(here, 'openings.json'), 'utf8'));

const expose = { name: 'expose', setup(b) {
  b.onLoad({ filter: /viewer\.js$/ }, async ({ path }) => {
    const s = await readFile(path, 'utf8'), hook = 'canvas: el,';
    if (!s.includes(hook)) throw new Error('viewer.js changed');
    return { contents: "import * as THREE from 'three/webgpu';\n" + s.replace(hook, hook + ' THREE, renderer, ctl, scene, bodies, hold() { taken = true; ro.disconnect(); ctl.enableDamping = false; ctl.minDistance = 0; ctl.maxDistance = 9; },'), loader: 'js' };
  });
} };
const { outputFiles } = await build({ entryPoints: [join(here, 'viewer.js')], bundle: true, format: 'esm', write: false, minify: true, plugins: [expose] });
const code = outputFiles[0].text;

await mkdir(out, { recursive: true });
const { base, close } = await serve(), browser = await launch(['--enable-unsafe-webgpu']);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
async function calibrate(s, cal, png, w, h) {
  const { THREE: T, bodies, scene, camera } = v, pose = cal.poses.find((p) => p.pose === s.calibration);
  v.active(false);
  bodies.brick.visible = false;
  for (const [n, p] of Object.entries(pose.bodies)) if (bodies[n]) { bodies[n].position.fromArray(p); bodies[n].quaternion.fromArray(p, 3); }
  const img = new Image(); img.src = 'data:image/png;base64,' + png; await img.decode();
  const map = new T.Texture(img); map.colorSpace = T.SRGBColorSpace; map.anisotropy = 16; map.needsUpdate = true;
  const card = new T.Group(), a = cal.card_side, paper = new T.MeshStandardMaterial({ color: 0xf4f4f0, roughness: 0.8 });
  const add = (g, m, x, z) => { const o = new T.Mesh(g, m); o.position.set(x, 0, z); o.castShadow = o.receiveShadow = true; card.add(o); };
  add(new T.BoxGeometry(a, a, 0.002), paper, 0, 0);
  add(new T.BoxGeometry(0.05, 0.012, 0.003), paper, -a / 2 - 0.02, 0); // the handle in the gripper
  for (const side of [1, -1]) { const f = new T.Mesh(new T.PlaneGeometry(a, a), new T.MeshStandardMaterial({ map, roughness: 0.8 })); f.position.z = side * 0.0012; if (side < 0) f.rotation.x = Math.PI; card.add(f); }
  card.applyMatrix4(new T.Matrix4().set(...pose.card.flat())); scene.add(card);
  const m = cal.camera.world_from_cam, up = new T.Vector3(-m[0][1], -m[1][1], -m[2][1]);
  camera.position.set(m[0][3], m[1][3], m[2][3]); camera.up.copy(up); camera.fov = s.fov; camera.lookAt(...s.target);
  camera.setViewOffset(w, h, (0.5 - s.at[0]) * w, (0.5 - s.at[1]) * h, w, h); camera.updateProjectionMatrix();
  scene.fog.near = 3; scene.fog.far = 8;
  const draw = () => { v.renderer.render(scene, camera); requestAnimationFrame(draw); }; draw();
}
async function run(name, size, [w, h]) {
  const c = await browser.createBrowserContext(), tab = await c.newPage();
  await tab.setViewport({ width: w, height: h });
  await tab.goto(base + 'sim.html');
  await tab.setContent(`<base href="${base}"><body style="margin:0"><div id="h" style="width:${w}px;height:${h}px"></div>`);
  await tab.evaluate(async (code, data) => {
    const m = await import(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })));
    window.v = await m.mount(document.getElementById('h'), { data }); v.hold();
  }, code, base + 'showcase/hero3d/hero3d.bin');
  const s = { ...SHOTS[name], ...SHOTS[name][size] };
  if (s.calibration !== undefined) {
    const cal = JSON.parse(await readFile(join(poses, 'poses.json'), 'utf8')), card = (await readFile(join(poses, 'card.png'))).toString('base64');
    await tab.evaluate(calibrate, s, cal, card, w, h);
    await tab.bringToFront(); await wait(500);
    await tab.screenshot({ path: join(out, name + (size === 'tall' ? '_tall' : '') + '.png') });
    return c.close();
  }
  await tab.evaluate((s, w, h) => {
    const r = Math.PI / 180, [x, y, z] = s.target;
    v.ctl.target.set(x, y, z);
    v.camera.position.set(x + s.dist * Math.cos(s.el * r) * Math.cos(s.az * r), y + s.dist * Math.cos(s.el * r) * Math.sin(s.az * r), z + s.dist * Math.sin(s.el * r));
    v.camera.setViewOffset(w, h, (0.5 - s.at[0]) * w, (0.5 - s.at[1]) * h, w, h);
    v.scene.fog.near = s.dist * 2; v.scene.fog.far = s.dist * 5;
    if (s.mesh) for (const n of Object.keys(v.bodies)) v.bodies[n].traverse((o) => { if (o.isMesh && !/bowl|brick/.test(n)) o.material.wireframe = true; });
  }, s, w, h);
  const snap = async (file, frame, bare) => {
    await tab.evaluate((f, bare) => { v.follow(() => f / 2032); for (const [n, b] of Object.entries(v.bodies)) b.visible = !bare || n.endsWith('_bowl'); }, frame, bare);
    await tab.bringToFront(); await wait(500);
    await tab.screenshot({ path: join(out, file + '.png') });
  };
  const file = name + (size === 'tall' ? '_tall' : '');
  await snap(file, s.frame, false);
  if (s.trail) { await snap(file + '_bare', s.frame, true); for (const [i, f] of s.trail.entries()) await snap(`${file}_t${i}`, f, false); }
  await c.close();
}
for (const name of Object.keys(SHOTS)) if (!only || name.startsWith(only)) for (const [size, wh] of [['wide', [1920, 1080]], ['tall', [900, 1600]]]) await run(name, size, wh);
await browser.close(); close();

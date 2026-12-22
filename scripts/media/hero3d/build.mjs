// Simplify the exported meshes, quantise and gzip them; bundle viewer.js.
// Usage: node build.mjs RAW_DIR [OUT_DIR] [TOLERANCE_M]     (RAW_DIR is written by scripts/media/export_hero_3d.py)
import fs from 'node:fs'; import zlib from 'node:zlib';
import { MeshoptSimplifier as S } from 'meshoptimizer';
import { build } from 'esbuild';
await S.ready;
const [RAW, OUT = '../../../showcase/hero3d', TOL = 0.00025] = process.argv.slice(2); // tolerance: largest surface error, metres
const meta = JSON.parse(fs.readFileSync(`${RAW}/meta.json`));
const f32 = n => { const b = fs.readFileSync(`${RAW}/${n}`); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const u32 = n => { const b = fs.readFileSync(`${RAW}/${n}`); return new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const chunks = []; let at = 0, tris = 0;
const put = a => { const b = Buffer.from(a.buffer, a.byteOffset, a.byteLength); const pad = (4 - b.length % 4) % 4; chunks.push(b, Buffer.alloc(pad)); const o = at; at += b.length + pad; return o; };
const parts = [];
for (const p of meta.parts) {
  const pos = f32(p.id + '.pos'), idx = u32(p.id + '.idx');
  const thin = p.tris < 100;
  const [out] = thin ? [idx] : S.simplify(idx, pos, 3, 0, +TOL, ['ErrorAbsolute', 'Prune']);
  const map = new Map(), V = [], I = new Array(out.length);
  out.forEach((v, k) => { let n = map.get(v); if (n === undefined) { n = map.size; map.set(v, n); V.push(pos[3 * v], pos[3 * v + 1], pos[3 * v + 2]); } I[k] = n; });
  let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  V.forEach((x, k) => { lo[k % 3] = Math.min(lo[k % 3], x); hi[k % 3] = Math.max(hi[k % 3], x); });
  const s = Math.max(...hi.map((h, k) => h - lo[k])) / 65535;
  const q = Uint16Array.from(V, (x, k) => Math.round((x - lo[k % 3]) / s));
  const ix = map.size < 65536 ? Uint16Array.from(I) : Uint32Array.from(I);
  parts.push({ body: p.body, rgb: p.rgb.map(c => +c.toFixed(3)), lo, s, v: put(q), nv: map.size, i: put(ix), ni: I.length, w: ix.BYTES_PER_ELEMENT });
  tris += I.length / 3;
}
const P = f32('poses.f32'), nb = meta.bodies.length, moving = meta.bodies.filter(b => !meta.still.includes(b));
const M = new Int16Array(meta.frames * moving.length * 7), rest = {};
meta.bodies.forEach((b, j) => {
  rest[b] = Array.from(P.slice(j * 7, j * 7 + 7), x => +x.toFixed(5));
  const m = moving.indexOf(b); if (m < 0) return;
  for (let k = 0; k < meta.frames; k++) for (let c = 0; c < 7; c++) M[(m * 7 + c) * meta.frames + k] = Math.round(P[(k * nb + j) * 7 + c] * 32767); // metres < 1, unit quaternions
});
const head = Buffer.from(JSON.stringify({ parts, rest, moving, motion: put(M), frames: meta.frames, every: meta.every, marks: meta.marks }));
const len = Buffer.alloc(4); const hp = Buffer.concat([head, Buffer.alloc((4 - head.length % 4) % 4, 32)]); len.writeUInt32LE(hp.length);
fs.mkdirSync(OUT, { recursive: true });
const bin = zlib.gzipSync(Buffer.concat([len, hp, ...chunks]), { level: 9 });
fs.writeFileSync(`${OUT}/hero3d.bin`, bin);
await build({ entryPoints: ['viewer.js'], bundle: true, minify: true, format: 'esm', outfile: `${OUT}/hero3d.js`, target: 'es2022', legalComments: 'eof' });
const js = fs.readFileSync(`${OUT}/hero3d.js`);
console.log({ tris, bin_KB: bin.length >> 10, js_KB: js.length >> 10, js_gz_KB: zlib.gzipSync(js).length >> 10 });

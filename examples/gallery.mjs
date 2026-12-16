import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { zstdDecompressSync } from "node:zlib";
import { readBake, BAKER_REVISION } from "../js/src/bake.ts";
import { decodeBC5, rgb9e5 } from "../js/src/bc.ts";
import { readKtx2 } from "../js/src/ktx2.ts";
import { lightmapUVs } from "../js/src/uv.ts";
import * as scenes from "./scenes.mjs";

const width = 2400,
  height = 1600;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => a.map((v, i) => v - b[i]);
const norm = (a) => a.map((v) => v / Math.hypot(...a));
const cross = ([x, y, z], [u, v, w]) => [y * w - z * v, z * u - x * w, x * v - y * u];
const clamp = (x) => Math.max(0, Math.min(1, x));

function sample(data, w, h, stride, channel, u, v) {
  const x = u * w - 0.5,
    y = v * h - 0.5,
    i = Math.floor(x),
    j = Math.floor(y);
  const a = (j * w + i) * stride + channel,
    b = a + w * stride;
  return (
    ((1 - x + i) * data[a] + (x - i) * data[a + stride]) * (1 - y + j) +
    ((1 - x + i) * data[b] + (x - i) * data[b + stride]) * (y - j)
  );
}

function irradiance(bake) {
  const indirect = readKtx2(bake.indirect, (bytes) => zstdDecompressSync(bytes));
  const words = new DataView(indirect.data.buffer, indirect.data.byteOffset, indirect.data.length);
  const gi = new Float32Array(indirect.width * indirect.height * 3);
  for (let i = 0; i < gi.length / 3; i++) gi.set(rgb9e5(words.getUint32(i * 4, true)), i * 3);
  return gi;
}

function render(scene, bake, gi) {
  const { sun } = scene;
  const [cx, cy, cz, f] = scene.camera;
  const occlusion = Buffer.alloc(width * height),
    pixels = Buffer.alloc(width * height * 3),
    depth = new Float32Array(width * height);
  const direct = readKtx2(bake.direct, (bytes) => zstdDecompressSync(bytes));
  const { indirectWidth, indirectHeight } = bake.header.atlas;
  const bc = decodeBC5(direct.data, direct.width, direct.height);
  const light = norm(sun.direction);
  let first = 0;
  for (const [index, p] of scene.positions.entries()) {
    const mat = scene.materials[scene.meshes[index].material];
    const uv = lightmapUVs(p, first, bake.triangleCharts, bake.charts, direct.width, direct.height);
    first += p.length / 9;
    for (let t = 0; t < p.length / 9; t++) {
      const points = [0, 1, 2].map((k) => Array.from(p.subarray(t * 9 + k * 3, t * 9 + k * 3 + 3)));
      const [a, b, c] = points;
      const n = norm(cross(sub(b, a), sub(c, a)));
      if (dot(n, sub([cx, cy, cz], a)) <= 0) continue;
      const cosine = Math.max(0, dot(n, light));
      const projected = points.map(([x, y, z]) => [
        width * (0.5 + (f * (x - cx)) / (cz - z)),
        height * 0.5 - (width * f * (y - cy)) / (cz - z),
        1 / (cz - z),
      ]);
      const [[ax, ay, az], [bx, by, bz], [ex, ey, ez]] = projected;
      const det = (by - ey) * (ax - ex) + (ex - bx) * (ay - ey);
      if (!det) continue;
      const xmin = Math.max(0, Math.floor(Math.min(ax, bx, ex))),
        xmax = Math.min(width, Math.ceil(Math.max(ax, bx, ex)));
      const ymin = Math.max(0, Math.floor(Math.min(ay, by, ey))),
        ymax = Math.min(height, Math.ceil(Math.max(ay, by, ey)));
      for (let y = ymin; y < ymax; y++)
        for (let x = xmin; x < xmax; x++) {
          const dx = x + 0.5 - ex,
            dy = y + 0.5 - ey;
          const l = ((by - ey) * dx + (ex - bx) * dy) / det,
            m = ((ey - ay) * dx + (ax - ex) * dy) / det,
            r = 1 - l - m;
          if (Math.min(l, m, r) < -1e-8) continue;
          const z = l * az + m * bz + r * ez,
            pixel = y * width + x;
          if (z <= depth[pixel]) continue;
          depth[pixel] = z;
          const i = t * 6;
          const u = (l * az * uv[i] + m * bz * uv[i + 2] + r * ez * uv[i + 4]) / z;
          const v = (l * az * uv[i + 1] + m * bz * uv[i + 3] + r * ez * uv[i + 5]) / z;
          occlusion[pixel] = Math.round(sample(bc, direct.width, direct.height, 2, 1, u, v));
          const shadow = clamp(
            (sample(bc, direct.width, direct.height, 2, 0, u, v) / 255 - 0.5) * 8 + 0.5,
          );
          for (let k = 0; k < 3; k++) {
            const bounce = sample(gi, indirectWidth, indirectHeight, 3, k, u, v);
            const radiance =
              mat.emission[k] +
              (mat.albedo[k] * (bounce + sun.irradiance[k] * cosine * shadow)) / Math.PI;
            if (!Number.isFinite(radiance)) throw Error("Invalid lightmap sample");
            pixels[pixel * 3 + k] = Math.round(
              255 * (1 - Math.exp(-scene.exposure * radiance)) ** (1 / 2.2),
            );
          }
        }
    }
  }
  return { pixels, occlusion };
}

const dir = "target/gallery";
mkdirSync(dir, { recursive: true });
const circuits = ["warm", "cool", "panel"];
function switchable(bounces = 1) {
  const scene = scenes.threshold([]);
  const lit = scenes.threshold();
  const lamps = circuits.map((id) => {
    const mesh = lit.meshes.findIndex((m) => m.name === (id === "panel" ? "pendant" : id));
    const p = lit.positions[mesh];
    const bounds = [0, 1, 2].map((c) => {
      const axis = p.filter((_, i) => i % 3 === c);
      return [Math.min(...axis), Math.max(...axis)];
    });
    const [[x0, x1], [y], [z0, z1]] = bounds;
    const area = (x1 - x0) * (z1 - z0);
    return {
      id,
      position: [(x0 + x1) / 2, y - 0.01, (z0 + z1) / 2],
      axis: x1 - x0 > z1 - z0 ? [x1 - x0, 0, 0] : [0, 0, z1 - z0],
      range: 12,
      intensity: lit.materials[lit.meshes[mesh].material].emission.map((v) => v * area),
    };
  });
  return { ...lit, encode: () => scene.encode(lamps, bounces) };
}
const inputs = [
  ...Object.entries(scenes),
  ["switchable", switchable],
  ["direct", () => switchable(0)],
  ["closed", () => scenes.threshold(["panel"], true)],
  ...circuits.map((id) => [id, () => scenes.threshold([id])]),
].map(([name, make]) => {
  const scene = make(),
    bytes = scene.encode(),
    path = dir + "/" + name + ".lbscene";
  writeFileSync(path, bytes);
  return { name, scene, path };
});
execFileSync(
  "cargo",
  [
    "run",
    "--locked",
    "--release",
    "-p",
    "lightbaker-cli",
    "--",
    ...inputs.map((i) => i.path),
    "--cache",
    dir + "/cache",
  ],
  { stdio: "inherit" },
);
const layers = new Map();
for (const { name, scene } of inputs) {
  const bake = await readBake(Uint8Array.from(readFileSync(dir + "/" + name + ".lbake")).buffer);
  if (bake?.header.revision !== BAKER_REVISION) throw Error("Wrong baker revision");
  const gi = irradiance(bake);
  layers.set(name, { bake, gi });
  if (name === "switchable" || name === "direct") {
    assert.equal(bake.lamps.size, circuits.length);
    assert(gi.every((v) => v === 0), "Switchable light leaked into the base");
    for (const id of circuits) {
      const { pixels } = bake.lamps.get(id);
      assert(pixels.length > 0);
      for (let i = 0; i < pixels.length; i += 2) {
        const rgb = rgb9e5(pixels[i + 1]);
        for (let c = 0; c < 3; c++) gi[3 * pixels[i] + c] += rgb[c];
      }
    }
    save(name, scene, bake, gi);
  } else if (name === "closed") {
    const { pixels } = render(scene, bake, gi);
    const brightest = pixels.reduce((a, b) => Math.max(a, b), 0);
    console.log("Closed partition, brightest visible byte:", brightest);
    assert(brightest <= 255 * 0.001 ** (1 / 2.2), "Leak above 0.1% linear display intensity");
  } else if (!circuits.includes(name)) save(name, scene, bake, gi);
}
function save(name, scene, bake, gi) {
  const { pixels, occlusion } = render(scene, bake, gi);
  if (name === "courtyard")
    execFileSync(
      "magick",
      [
        "-size",
        width + "x" + height,
        "-depth",
        "8",
        "gray:-",
        "-resize",
        "1200x800",
        "-quality",
        "94",
        "docs/images/courtyard-ao.webp",
      ],
      { input: occlusion },
    );
  const image = execFileSync(
    "magick",
    [
      "-size",
      width + "x" + height,
      "-depth",
      "8",
      "rgb:-",
      "-resize",
      "1200x800",
      "-quality",
      "94",
      "webp:-",
    ],
    { input: pixels },
  );
  if (name) writeFileSync("docs/images/" + name + ".webp", image);
  return "data:image/webp;base64," + image.toString("base64");
}

const reference = layers.get("threshold");
const camera = scenes.threshold();
const target = render(camera, reference.bake, reference.gi).pixels;
function displayError(name) {
  const { bake, gi } = layers.get(name);
  assert.deepEqual(bake.charts, reference.bake.charts);
  const { pixels } = render(camera, bake, gi);
  let delta = 0;
  for (let i = 0; i < pixels.length; i++) delta += Math.abs(pixels[i] - target[i]);
  return delta / pixels.length;
}
const directError = displayError("direct"), bounceError = displayError("switchable");
console.log("Mean absolute display error against four bounces (0–255), direct vs one bounce:", directError, bounceError);
assert(bounceError < directError, "The bounce must bring the visible scene closer to the reference");
function compose(active) {
  const combined = new Float32Array(reference.gi.length);
  for (const id of active) {
    const { bake, gi } = layers.get(id);
    assert.deepEqual(bake.header.atlas, reference.bake.header.atlas);
    assert.deepEqual(bake.charts, reference.bake.charts);
    assert.deepEqual(bake.triangleCharts, reference.bake.triangleCharts);
    for (let i = 0; i < gi.length; i++) combined[i] += gi[i];
  }
  return combined;
}
const all = compose(circuits);
let delta = 0,
  energy = 0;
for (let i = 0; i < all.length; i++) {
  delta += Math.abs(all[i] - reference.gi[i]);
  energy += reference.gi[i];
}
console.log("Relative L1 irradiance error:", delta / energy);
assert(energy > 0 && delta / energy < 0.015);
const views = Array.from({ length: 8 }, (_, mask) => {
  const active = circuits.filter((_, bit) => mask & (1 << bit));
  const name = mask === 4 ? "threshold-outage" : mask === 7 ? "threshold-restored" : null;
  return save(name, scenes.threshold(active), reference.bake, compose(active));
});
const template = readFileSync("examples/circuits.html", "utf8");
const placeholder = "const views = [];";
assert(template.includes(placeholder));
writeFileSync(dir + "/circuits.html", template.replace(placeholder, "const views = " + JSON.stringify(views) + ";"));

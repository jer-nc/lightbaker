import { writeScene } from "../js/src/scene.ts";

const black = [0, 0, 0];
const material = (name, albedo, emission = black) => ({
  name,
  albedo,
  emission,
  receives: true,
  casts: true,
});
const white = material("plaster", [0.73, 0.71, 0.66]);
const red = material("red", [0.68, 0.035, 0.018]);
const jade = material("green", [0.045, 0.48, 0.15]);
const panel = material("panel", black, [12, 11.6, 10.8]);
const clay = material("clay", [0.63, 0.21, 0.08]);
const blue = material("blue", [0.035, 0.18, 0.34]);

function room(daylight) {
  const positions = [],
    materials = [],
    meshes = [];
  function box(name, mat, [x, y, z], [w, h, d], angle = 0) {
    const points = [];
    const c = Math.cos(angle),
      s = Math.sin(angle);
    for (const [a, b, e, f] of [
      [0, 4, 6, 2],
      [1, 3, 7, 5],
      [0, 1, 5, 4],
      [2, 6, 7, 3],
      [0, 2, 3, 1],
      [4, 5, 7, 6],
    ]) {
      for (const i of [a, b, e, a, e, f]) {
        const u = (i & 1 ? 0.5 : -0.5) * w,
          v = (i & 4 ? 0.5 : -0.5) * d;
        points.push(x + u * c - v * s, y + (i & 2 ? h : 0), z + u * s + v * c);
      }
    }
    if (!materials.includes(mat)) materials.push(mat);
    meshes.push({ name, material: materials.indexOf(mat), triangles: 12 });
    positions.push(new Float32Array(points));
  }
  const sun = {
    direction: [-0.85, 1, 0.58],
    radiusDeg: 0.4,
    irradiance: daylight ? [5, 4.35, 3.55] : black,
  };
  function encode(lamps = [], giBounces = 4) {
    return writeScene(
      {
        sun,
        lamps,
        sky: daylight
          ? { zenith: [0.15, 0.28, 0.52], horizon: [0.42, 0.48, 0.56], ground: [0.14, 0.12, 0.1] }
          : { zenith: black, horizon: black, ground: black },
        materials,
        meshes,
        lightmap: {
          texelsPerMeter: 32,
          tileSize: 16,
          chartAngleDeg: 40,
          padding: 4,
          atlasWidth: 2048,
          indirectDownscale: 2,
        },
        bake: {
          sunSamples: 16,
          aoRays: 128,
          aoReach: 0.48,
          aoStrength: 1,
          aoFloor: 0.18,
          aoContrast: 1,
          sdfRadius: 3,
          giRays: 1536,
          giBounces,
          giReach: 24,
          insideShare: 0.25,
          giFilter: 2,
        },
      },
      positions,
    );
  }
  return { box, sun, encode, positions, meshes, materials };
}

export function cornell() {
  const scene = room(false),
    { box } = scene;
  box("floor", white, [0, -0.12, 0], [5, 0.12, 5]);
  box("back", white, [0, 0, -2.56], [5, 4, 0.12]);
  box("left", red, [-2.56, 0, 0], [0.12, 4, 5]);
  box("right", jade, [2.56, 0, 0], [0.12, 4, 5]);
  box("ceiling", white, [0, 4, 0], [5, 0.12, 5]);
  box("light", panel, [0, 3.96, 0], [1.65, 0.04, 1.35]);
  box("tall", white, [0.94, 0, -0.78], [1.44, 2.52, 1.44], 0.29);
  box("short", white, [-0.88, 0, 0.67], [1.42, 1.22, 1.42], -0.31);
  return { ...scene, camera: [0, 2, 6.05, 0.72], exposure: 2.2 };
}

export function courtyard() {
  const scene = room(true),
    { box } = scene;
  box("floor", white, [0, -0.16, 1], [16, 0.16, 13]);
  box("rear", clay, [0, 0, -4], [16, 8, 0.35]);
  box("return", white, [4.5, 0, -1], [0.25, 6, 6]);
  for (let i = 0; i < 7; i++) {
    box("step-" + i, white, [2.65, 0, 1.85 - i * 0.48], [3, (i + 1) * 0.25, 0.48]);
  }
  box("landing", white, [2.65, 0, -2.57], [3, 1.75, 2.6]);
  box("door", blue, [2.5, 1.75, -3.77], [1.35, 2.55, 0.14]);
  for (let i = 0; i < 5; i++) {
    const x = 0.5 - i * 1.6;
    box("pier-" + i, white, [x, 0, -0.65], [0.42, 3.5, 0.52]);
    box("beam-" + i, white, [x, 3.5, -1.85], [0.42, 0.38, 4]);
  }
  box("lintel", white, [-2.7, 3.16, -0.65], [6.8, 0.34, 0.52]);
  box("seat", blue, [-1.6, 0, 1.6], [2, 0.55, 0.72], -0.32);
  return { ...scene, camera: [0, 1.94, 7.8, 0.84], exposure: 0.73 };
}

export function threshold(active = ["warm", "cool", "panel"], closed = false) {
  const scene = room(false),
    { box } = scene;
  box("floor", white, [0, -0.12, 0.5], [9, 0.12, 9]);
  box("rear", white, [0, 0, -4], [9, 4, 0.15]);
  box("ceiling", white, [0, 4, 0.5], [9, 0.12, 9]);
  for (const side of [-1, 1]) {
    box("wall-" + side, white, [side * 4.5, 0, 0.5], [0.15, 4, 9]);
    box("partition-" + side, white, [side * 2.85, 0, 0], [3.3, 4, 0.12]);
    const circuit = side < 0 ? "warm" : "cool";
    box(
      circuit,
      material(circuit, black, side < 0 ? [12, 3, 0.6] : [0.55, 4, 14]),
      [side * 2.65, 3.93, 2.3],
      [0.24, 0.07, 4],
    );
  }
  box("header", white, [0, 3, 0], [2.4, 1, 0.12]);
  if (closed) box("door", white, [0, 0, 0], [2.4, 3, 0.12]);
  box("pendant", { ...panel }, [0, 3.9, -2.4], [2, 0.1, 1.2]);
  for (const mat of scene.materials)
    if (mat.emission !== black && !active.includes(mat.name)) mat.emission = black;
  box("plinth", white, [0, 0, -2.2], [1, 1.18, 1], 0.45);
  box("sculpture", clay, [0, 1.18, -2.2], [0.58, 0.58, 0.58], -0.36);
  return { ...scene, camera: [0, 1.8, 5.3, 0.695], exposure: 1.65 };
}

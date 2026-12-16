import assert from 'node:assert/strict';
import { test } from 'node:test';
import { deflateRawSync } from 'node:zlib';
import { readBake } from '../src/bake.ts';
import { addRgb9e5, packRgb9e5, rgb9e5 } from '../src/bc.ts';
import { addLampProbes } from '../src/volume.ts';

test('disjoint probe updates produce the same coefficients as a full projection', () => {
  const grid = { origin: [0, 0, 0], step: 1, size: [3, 1, 1], data: new Float32Array(48).fill(0.25) };
  const partial = { ...grid, data: grid.data.slice() };
  const at = [1, 3, 2];
  const probes = Uint32Array.of(0, packRgb9e5(1, 2, 1), 2, packRgb9e5(2, 1, 3));
  addLampProbes(grid, at, probes);
  addLampProbes(partial, at, probes, Uint8Array.of(0, 0, 1));
  assert.ok(partial.data.subarray(0, 32).every(value => value === 0.25));
  addLampProbes(partial, at, probes, Uint8Array.of(1, 0, 0));
  assert.deepEqual(partial.data, grid.data);
});

function fixture(words, lamps = [['A', 3], ['B', 1]]) {
  const chunks = [];
  const data = [];
  let offset = 0;
  for (const name of ['direct', 'indirect', 'charts', 'triangleCharts', 'lamps']) {
    const bytes = deflateRawSync(name === 'lamps' ? new Uint32Array(words) : new Uint32Array(0));
    chunks.push({ name, offset, length: bytes.length });
    const padded = Buffer.alloc(Math.ceil(bytes.length / 8) * 8);
    padded.set(bytes);
    data.push(padded);
    offset += padded.length;
  }
  const json = Buffer.from(JSON.stringify({
    atlas: { indirectWidth: 3, indirectHeight: 2 },
    volume: { size: [2, 2, 2] },
    lamps, chunks,
  }));
  const header = Buffer.alloc(Math.ceil((12 + json.length) / 8) * 8);
  header.write('LBAK');
  header.writeUInt32LE(1, 4);
  header.writeUInt32LE(json.length, 8);
  header.set(json, 12);
  return Uint8Array.from(Buffer.concat([header, ...data])).buffer;
}

test('delta indices restart per lamp and probe indices start after the atlas', async () => {
  const bake = await readBake(fixture([0, 10, 5, 11, 1, 12, 13, 13]));
  assert.deepEqual([...bake.lamps.get('A').pixels], [0, 10, 5, 11]);
  assert.deepEqual([...bake.lamps.get('A').probes], [0, 12]);
  assert.deepEqual([...bake.lamps.get('B').probes], [7, 13]);
  assert.equal(bake.lamps.get('B').pixels.length, 0);
});

test('lamp data rejects aliases, invalid deltas, overruns and incomplete payloads', async () => {
  await assert.rejects(readBake(fixture([0, 1, 1, 2], [['A', 1], ['A', 1]])), /directory/);
  await assert.rejects(readBake(fixture([0, 1, 0, 2], [['A', 2]])), /duplicate/);
  await assert.rejects(readBake(fixture([14, 1], [['A', 1]])), /outside/);
  await assert.rejects(readBake(fixture([1, 2, 3])), /truncated/);
  await assert.rejects(readBake(fixture([1, 2], [['A', 0]])), /trailing/);
});

test('RGB9E5 preserves powers of two, handles a shared exponent carry and saturates', () => {
  for (let e = -24; e <= 15; e++) {
    const value = 2 ** e;
    assert.deepEqual(rgb9e5(packRgb9e5(0, value, value)), [0, value, value]);
  }
  assert.deepEqual(rgb9e5(packRgb9e5(511.5 / 512, 0, 0)), [1, 0, 0]);
  const max = packRgb9e5(65408, 0, 0);
  assert.equal(addRgb9e5(max, max), max);
});

// hr-eval-runner.mjs — GH runner for eval-bin.js over one HR-081 cell (full 2282-row stream, both orientations).
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { webcrypto } from 'node:crypto';
if (!globalThis.crypto) globalThis.crypto = webcrypto;
const arm = process.env.ARM;
const seed = Number(process.env.SEED);
if (!['unstrat', 'strat', 'lsd'].includes(arm) || ![17, 31, 47].includes(seed)) throw new Error('invalid arm/seed');
await mkdir('scratch/halt-r/hr081-eval-out', { recursive: true });
globalThis.fs = {
  readTextFile: async p => readFile(p, 'utf8'),
  readFile: async p => new Uint8Array(await readFile(p)),
  writeFile: async (p, b) => writeFile(p, b),
  writeTextFile: async (p, s) => writeFile(p, s, 'utf8'),
};
const target = arm === 'lsd' ? 'lsd' : 'msd';
const stream = JSON.parse(await readFile('scratch/halt-r/hr081-stream.json', 'utf8'));
globalThis.EVAL_CFG = {
  binPath: `scratch/halt-r/hr081-bins/hr-100k-${arm}-s${seed}.bin`,
  arm: target, E: 64, layers: 2, H: 2, F: 170, items: stream,
};
const code = await readFile('scratch/halt-r/eval-bin.js', 'utf8');
const runnerCode = code.replace('https://esm.sh/@tensorflow/tfjs@4.22.0?bundle', '@tensorflow/tfjs');
try {
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const res = await new AsyncFunction(runnerCode)();
  const out = { arm, seed, target, trainExactFull: res.exact, trainN: res.n, trainAccFull: res.accuracy, unitsAccuracy: res.unitsAccuracy, invalidRate: res.invalidRate, perDigitAccuracy: res.perDigitAccuracy };
  await writeFile(`scratch/halt-r/hr081-eval-out/hr081-eval-${arm}-s${seed}.json`, JSON.stringify(out));
  console.log(JSON.stringify({ ok: true, ...out }));
} catch (error) {
  await writeFile(`scratch/halt-r/hr081-eval-out/hr081-eval-${arm}-s${seed}-failure.json`, JSON.stringify({ ok: false, arm, seed, error: String(error?.stack || error) }));
  console.error(String(error?.stack || error));
  throw error;
}

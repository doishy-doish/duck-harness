import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { webcrypto } from 'node:crypto';
if (!globalThis.crypto) globalThis.crypto = webcrypto;
await mkdir('scratch/halt-r', { recursive: true });
globalThis.fs = {
  readTextFile: async p => readFile(p, 'utf8'),
  readFile: async p => new Uint8Array(await readFile(p)),
  writeFile: async (p, b) => writeFile(p, b),
  writeTextFile: async (p, s) => writeFile(p, s, 'utf8'),
};
globalThis.THINKACT_DIR = 'scratch/halt-r/';
globalThis.THINKACT_BATCH = {
  arms: ['hybrid'],
  seeds: [Number(process.env.SEED || 47)],
  skipFinalEval: true,
  outputPath: 'scratch/halt-r/tiny-thinkact-batch-hybrid-s47.json',
};
const code = await readFile('scratch/halt-r/tiny-thinkact-run.js', 'utf8');
const runner = code.replace('https://esm.sh/@tensorflow/tfjs@4.22.0?bundle', '@tensorflow/tfjs');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const receipt = await new AsyncFunction(runner)();
console.log(JSON.stringify({ id: receipt.id, steps: receipt.steps, seeds: receipt.seeds, arms: receipt.arms, trained: receipt.trained, parentParityMaxAbs: receipt.parentParityMaxAbs, resultsPath: receipt.resultsPath }));

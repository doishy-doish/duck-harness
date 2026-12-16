// hr081-runner.mjs — GitHub runner for HR-081 (mirrors tiny-thinkact-followup-runner.mjs pattern).
// Matrix: arm1 `unstrat` = direct MSD, unstratified sampler (control)
//         arm2 `strat`   = direct MSD, orientation-stratified sampler
//         arm3 `lsd`     = LSD-first reversed target, orientation-stratified (only diff vs arm2 = answer order)
// Seeds 17/31/47. 600 Adam steps, batch16, 9600 target positions. Parent continuation (100K).
// Env overrides for smoke only: HR_STEPS (default 600), HR_STREAM_LIMIT (default all 2282), HR_PRIMARY_LIMIT.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { createHash, webcrypto } from 'node:crypto';
if (!globalThis.crypto) globalThis.crypto = webcrypto;
const arm = process.env.ARM;
const seed = Number(process.env.SEED);
if (!['unstrat', 'strat', 'lsd'].includes(arm) || ![17, 31, 47].includes(seed)) throw new Error('invalid preregistered arm/seed');
await mkdir('scratch/halt-r/hr081-out', { recursive: true });
globalThis.fs = {
  readTextFile: async p => readFile(p, 'utf8'),
  readFile: async p => new Uint8Array(await readFile(p)),
  writeFile: async (p, b) => writeFile(p, b),
  writeTextFile: async (p, s) => writeFile(p, s, 'utf8'),
};
const ARMS = {
  unstrat: { armName: 'arm1-direct-unstratified', target: 'msd', sampler: 'unstratified' },
  strat:   { armName: 'arm2-direct-stratified',   target: 'msd', sampler: 'stratified' },
  lsd:     { armName: 'arm3-lsd-stratified',      target: 'lsd', sampler: 'stratified' },
};
const spec = ARMS[arm];
const steps = Number(process.env.HR_STEPS || 600);
const streamLimit = Number(process.env.HR_STREAM_LIMIT || 0);
const primaryLimit = Number(process.env.HR_PRIMARY_LIMIT || 0);
let stream = JSON.parse(await readFile('scratch/halt-r/hr081-stream.json', 'utf8'));
if (streamLimit > 0) stream = stream.slice(0, streamLimit);
const primRaw = JSON.parse(await readFile('scratch/halt-r/hr081-primary.json', 'utf8'));
let primary = primRaw.map(p => ({ a: p[0], b: p[1] }));
if (primaryLimit > 0) primary = primary.slice(0, primaryLimit);
const outName = `hr-100k-${arm}-s${seed}`;
globalThis.HR_CFG = {
  sizeTag: '100k', E: 64, layers: 2, H: 2, F: 170, expectedParams: 100032,
  arm: spec.target, sampler: spec.sampler, anchorFrac: 0, carryBalanced: false,
  init: 'parent', parentPath: 'scratch/halt-r/sleep-tinygpt-smoke.gguf',
  refsPath: 'scratch/halt-r/sleep-ref-smoke.json',
  seed, steps, stream, primary, skipEval: false,
  outDir: 'scratch/halt-r/hr081-out', outName,
};
const codePath = 'scratch/halt-r/hr-trainer.js';
const code = await readFile(codePath, 'utf8');
const digest = x => createHash('sha256').update(x).digest('hex');
const manifest = {
  study: 'HR-081', arm, armName: spec.armName, seed, steps, batchRows: 16,
  targetPositionsPerUpdate: 16, targetPositionsTotal: steps * 16,
  context: 32, params: 100032,
  sourceSha256: digest(code),
  runnerSha256: digest(await readFile('scratch/halt-r/hr081-runner.mjs')),
  parentSha256: digest(await readFile('scratch/halt-r/sleep-tinygpt-smoke.gguf')),
  streamSha256: digest(await readFile('scratch/halt-r/hr081-stream.json')),
  streamRows: stream.length,
  primarySha256: digest(await readFile('scratch/halt-r/hr081-primary.json')),
  primaryOrderedPairs: primary.length * 2,
  nodeVersion: process.version, tfjs: '4.22.0',
};
const receiptPath = `scratch/halt-r/hr081-out/hr081-${arm}-s${seed}-receipt.json`;
try {
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const runnerCode = code.replace('https://esm.sh/@tensorflow/tfjs@4.22.0?bundle', '@tensorflow/tfjs');
  const receipt = await new AsyncFunction(runnerCode)();
  if (receipt.params !== 100032) throw new Error('params invariant failed');
  if (receipt.parentParity === null || receipt.parentParity >= 2e-4) throw new Error('parent parity gate failed: ' + receipt.parentParity);
  if (receipt.counts.rows !== steps * 16) throw new Error('target count invariant failed');
  if (!receipt.artifact?.sha256) throw new Error('artifact invariant failed');
  const full = { ...receipt, runManifest: manifest };
  await writeFile(receiptPath, JSON.stringify(full));
  console.log(JSON.stringify({ ok: true, study: 'HR-081', arm, armName: spec.armName, seed, steps, sourceSha256: manifest.sourceSha256, parentParity: receipt.parentParity, artifact: receipt.artifact, evalExact: receipt.eval?.exact, evalN: receipt.eval?.n, counts: receipt.counts }));
} catch (error) {
  const failure = { ok: false, manifest, error: String(error?.stack || error), at: new Date().toISOString() };
  await writeFile(`scratch/halt-r/hr081-out/hr081-${arm}-s${seed}-failure.json`, JSON.stringify(failure));
  console.error(failure.error);
  throw error;
}

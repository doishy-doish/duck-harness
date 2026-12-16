// hr083-runner.mjs — GitHub runner for HR-083 (mirrors hr081-runner.mjs pattern).
// Arms: a1 = C3 range-complete pad3 MSD unstratified (control)
//       a2 = a1 + cell-balanced sampler
//       a3 = a2 sampler + B1 carry-token LSD scratchpad, varlen final answer
// Seeds 17/31/47/53/67. 2400 steps, checkpoint evals @600/1200, full primary @2400.
// Env smoke overrides: HR_STEPS, HR_STREAM_LIMIT, HR_PRIMARY_LIMIT, HR_CKPT_LIMIT.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { createHash, webcrypto } from 'node:crypto';
if (!globalThis.crypto) globalThis.crypto = webcrypto;
const arm = process.env.ARM;
const seed = Number(process.env.SEED);
if (!['a1', 'a2', 'a3'].includes(arm) || ![17, 31, 47, 53, 67].includes(seed)) throw new Error('invalid preregistered arm/seed');
await mkdir('scratch/halt-r/hr083-out', { recursive: true });
globalThis.fs = {
  readTextFile: async p => readFile(p, 'utf8'),
  readFile: async p => new Uint8Array(await readFile(p)),
  writeFile: async (p, b) => writeFile(p, b),
  writeTextFile: async (p, s) => writeFile(p, s, 'utf8'),
};
const ARMS = {
  a1: { armName: 'a1-c3-pad3-unstratified', arm: 'msd', format: 'pad3', sampler: 'unstratified' },
  a2: { armName: 'a2-c3-pad3-cellbalanced', arm: 'msd', format: 'pad3', sampler: 'cellbalanced' },
  a3: { armName: 'a3-c3-b1-cellbalanced', arm: 'b1', format: 'varlen', sampler: 'cellbalanced' },
};
const spec = ARMS[arm];
const steps = Number(process.env.HR_STEPS || 2400);
let stream = JSON.parse(await readFile('scratch/halt-r/hr083-stream.json', 'utf8'));
const streamLimit = Number(process.env.HR_STREAM_LIMIT || 0);
if (streamLimit > 0) stream = stream.slice(0, streamLimit);
const primRaw = JSON.parse(await readFile('scratch/halt-r/hr081-primary.json', 'utf8'));
let primary = primRaw.map(p => ({ a: p[0], b: p[1] }));
const primaryLimit = Number(process.env.HR_PRIMARY_LIMIT || 0);
if (primaryLimit > 0) primary = primary.slice(0, primaryLimit);
const ckptLimit = Number(process.env.HR_CKPT_LIMIT || 300);
const checkpointItems = primary.slice(0, ckptLimit);
const outName = `hr-100k-hr83${arm}-s${seed}`;
globalThis.HR_CFG = {
  sizeTag: '100k', E: 64, layers: 2, H: 2, F: 170, expectedParams: 100032,
  arm: spec.arm, format: spec.format, sampler: spec.sampler, anchorFrac: 0, carryBalanced: false,
  init: 'parent', parentPath: 'scratch/halt-r/sleep-tinygpt-smoke.gguf',
  refsPath: 'scratch/halt-r/sleep-ref-smoke.json',
  seed, steps, stream, primary, skipEval: false,
  checkpoints: [600, 1200], checkpointItems,
  outDir: 'scratch/halt-r/hr083-out', outName,
};
const code = await readFile('scratch/halt-r/hr-trainer.js', 'utf8');
const digest = x => createHash('sha256').update(x).digest('hex');
const manifest = {
  study: 'HR-083', arm, armName: spec.armName, seed, steps, batchRows: 16,
  targetPositionsPerUpdate: 16, targetPositionsTotal: steps * 16,
  context: 32, params: 100032, format: spec.format, sampler: spec.sampler, targetArm: spec.arm,
  sourceSha256: digest(code),
  runnerSha256: digest(await readFile('scratch/halt-r/hr083-runner.mjs')),
  parentSha256: digest(await readFile('scratch/halt-r/sleep-tinygpt-smoke.gguf')),
  streamSha256: digest(await readFile('scratch/halt-r/hr083-stream.json')),
  streamRows: stream.length,
  primarySha256: digest(await readFile('scratch/halt-r/hr081-primary.json')),
  primaryOrderedPairs: primary.length,
  checkpointItems: checkpointItems.length,
  nodeVersion: process.version, tfjs: '4.22.0',
};
const receiptPath = `scratch/halt-r/hr083-out/hr083-${arm}-s${seed}-receipt.json`;
try {
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const runnerCode = code.replace('https://esm.sh/@tensorflow/tfjs@4.22.0?bundle', '@tensorflow/tfjs');
  const receipt = await new AsyncFunction(runnerCode)();
  if (receipt.params !== 100032) throw new Error('params invariant failed');
  if (receipt.parentParity === null || receipt.parentParity >= 2e-4) throw new Error('parent parity gate failed: ' + receipt.parentParity);
  if (receipt.counts.rows !== steps * 16) throw new Error('target count invariant failed');
  if (!receipt.artifact?.sha256) throw new Error('artifact invariant failed');
  await writeFile(receiptPath, JSON.stringify({ ...receipt, runManifest: manifest }));
  console.log(JSON.stringify({ ok: true, study: 'HR-083', arm, armName: spec.armName, seed, steps, sourceSha256: manifest.sourceSha256, parentParity: receipt.parentParity, artifact: receipt.artifact, evalExact: receipt.eval?.exact, evalN: receipt.eval?.n, checkpoints: receipt.checkpoints, counts: receipt.counts }));
} catch (error) {
  const failure = { ok: false, manifest, error: String(error?.stack || error), at: new Date().toISOString() };
  await writeFile(`scratch/halt-r/hr083-out/hr083-${arm}-s${seed}-failure.json`, JSON.stringify(failure));
  console.error(failure.error);
  throw error;
}

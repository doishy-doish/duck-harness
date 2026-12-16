import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { createHash, webcrypto } from 'node:crypto';
if (!globalThis.crypto) globalThis.crypto = webcrypto;
const arm = process.env.ARM;
const seed = Number(process.env.SEED);
if (!['direct', 'corrected'].includes(arm) || ![17, 31, 47].includes(seed)) throw new Error('invalid preregistered arm/seed');
await mkdir('scratch/halt-r', { recursive: true });
globalThis.fs = {
  readTextFile: async p => readFile(p, 'utf8'),
  readFile: async p => new Uint8Array(await readFile(p)),
  writeFile: async (p, b) => writeFile(p, b),
  writeTextFile: async (p, s) => writeFile(p, s, 'utf8'),
};
globalThis.THINKACT_DIR = 'scratch/halt-r/';
globalThis.THINKACT_BATCH = {
  arms: [arm], seeds: [seed], skipFinalEval: true, attemptCap: 20,
  outputPath: `scratch/halt-r/tiny-thinkact-followup-${arm}-s${seed}.json`,
};
const codePath = 'scratch/halt-r/tiny-thinkact-followup-run.js';
const code = await readFile(codePath, 'utf8');
const testsCode = await readFile('scratch/halt-r/tiny-thinkact-followup-tests.js', 'utf8');
const digest = x => createHash('sha256').update(x).digest('hex');
const manifest = {
  study: 'TINY-THINKACT-002', arm, seed, steps: 600, batchRows: 16,
  targetPositionsPerRow: 1, targetPositionsPerUpdate: 16, targetPositionsTotal: 9600,
  attemptCapPerUnorderedPairIncludingFirst: 20,
  sourceSha256: digest(code),
  samplerTestsSha256: digest(testsCode),
  parentSha256: digest(await readFile('scratch/halt-r/sleep-tinygpt-smoke.gguf')),
  splitFileSha256: digest(await readFile('scratch/halt-r/tiny-thinkact-splits.json')),
  splitKeys: Object.keys(JSON.parse(await readFile('scratch/halt-r/tiny-thinkact-splits.json', 'utf8'))),
  nodeVersion: process.version,
  tfjs: '4.22.0',
};
try {
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const testResult = await new AsyncFunction(testsCode)();
  if (!testResult?.ok) throw new Error('sampler tests failed');
  const runner = code.replace('https://esm.sh/@tensorflow/tfjs@4.22.0?bundle', '@tensorflow/tfjs');
  const receipt = await new AsyncFunction(runner)();
  const resultPath = globalThis.THINKACT_BATCH.outputPath;
  const result = JSON.parse(await readFile(resultPath, 'utf8'));
  result.runManifest = manifest;
  await writeFile(resultPath, JSON.stringify(result));
  const row = result.arms[`${arm}-s${seed}`];
  if (!row?.checkpoint?.sha256 || row.trainingTargetTokens !== 9600) throw new Error('receipt/checkpoint invariant failed');
  if (arm === 'corrected' && row.rollouts.length !== 24) throw new Error(`expected 24 collections, got ${row.rollouts.length}`);
  console.log(JSON.stringify({ ok: true, study: result.id, arm, seed, sourceSha256: manifest.sourceSha256, checkpointSha256: row.checkpoint.sha256, parentParityMaxAbs: result.parentParityMaxAbs, trainingTargetTokens: row.trainingTargetTokens, collectionCount: row.rollouts.length, resultsPath: resultPath }));
} catch (error) {
  const failure = { ok: false, manifest, error: String(error?.stack || error), partialCollection: error?.tinyThinkactPartial ?? null, at: new Date().toISOString() };
  await writeFile(`scratch/halt-r/tiny-thinkact-followup-${arm}-s${seed}-failure.json`, JSON.stringify(failure));
  console.error(failure.error);
  throw error;
}

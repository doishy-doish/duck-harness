# hr084-torch-parity-runner.py — candidate side of the parity harness (doc37).
# Loads bin + fixture, forward + CE loss over answer positions, backward; dumps candidate JSON; self-checks gates.
import json, sys, time
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
m = import_module('hr084-torch-model')
TinyLM = m.TinyLM

BIN = sys.argv[1] if len(sys.argv) > 1 else 'tiny-thinkact/hr083-bins/run49858163601-a1-s53.bin'
FIX = sys.argv[2] if len(sys.argv) > 2 else 'parity-fixture-a1s53.json'
OUT = sys.argv[3] if len(sys.argv) > 3 else 'parity-candidate-torch.json'

fx = json.load(open(FIX))
model = TinyLM(E=fx['meta']['E'], layers=fx['meta']['layers'], H=fx['meta']['H'], F=fx['meta']['F'])
model.load_bin(BIN)
model.train()
inputs = torch.tensor(fx['inputs'], dtype=torch.long)
predPos, targets = fx['predPos'], fx['targets']
t0 = time.time()
logits = model(inputs)
losses = []
for r in range(len(fx['inputs'])):
    for kk, pos in enumerate(predPos[r]):
        losses.append(Fn.cross_entropy(logits[r, pos].unsqueeze(0), torch.tensor([targets[r][kk]])))
loss = torch.stack(losses).mean()
loss.backward()
dt = time.time() - t0
grads = {}
for name, o, i in fx['meta']['spec']:
    g = model.p[name].grad
    grads[name] = [round(float(x), 8) for x in g.reshape(-1).tolist()]
cand = {'logits': [round(float(x), 8) for x in logits.detach().reshape(-1).tolist()],
        'loss': round(float(loss.item()), 10), 'grads': grads}
json.dump(cand, open(OUT, 'w'))
# self-check vs fixture gates
def maxdiff(a, b):
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)
ld = maxdiff(fx['logits'], cand['logits'])
worst = ('', 0.0); worst_rel = ('', 0.0)
for name in grads:
    d = maxdiff(fx['grads'][name], grads[name])
    refmax = max(abs(x) for x in fx['grads'][name])
    rel = d / (refmax + 1e-8)
    if d > worst[1]: worst = (name, d)
    if rel > worst_rel[1]: worst_rel = (name, rel)
g_loss = abs(fx['loss'] - cand['loss'])
ok = ld <= 1e-4 and worst[1] <= 1e-3 and worst_rel[1] <= 1e-3 and g_loss <= 1e-6
print(json.dumps({'verdict': 'PARITY-PASS' if ok else 'PARITY-FAIL', 'logitsDiff': ld, 'lossDiff': g_loss,
                  'worstGrad': worst, 'worstGradRel': worst_rel, 'sec': round(dt, 3),
                  'drawsPerSec_proxy': round(4 * 3 / dt, 2) if dt > 0 else None}))

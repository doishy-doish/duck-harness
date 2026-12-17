# hr086-thinking-probe.py — does extra training build carry representations, or sharpen existing ones?
# For each checkpoint bin: behavioral slice/TF-units + linear probes on ln_f hidden states:
#  P1 h@pos5 (predicting hundreds) -> carry into hundreds (0/1)
#  P2 h@pos6 (predicting tens)     -> carry into tens from units (0/1)
#  P3 h@pos7 (predicting units)    -> true units digit (10-class)
import argparse, json, sys
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--parent-bin', default='tiny-thinkact/parent-spec.bin')
ap.add_argument('--out', default='receipt.json')
args = ap.parse_args()

BINS = [
    ('parent', None),  # uses --parent-bin
    ('a1-s17-2400', 'tiny-thinkact/bin-a1-s17-2400.bin'),
    ('a1-s53-2400', 'tiny-thinkact/bin-a1-s53-2400.bin'),
    ('a1-s17-4800', 'tiny-thinkact/bin-a1-s17-4800.bin'),
    ('a1-s53-4800', 'tiny-thinkact/bin-a1-s53-4800.bin'),
    ('i1-s53-4800', 'tiny-thinkact/bin-i1-s53-4800.bin'),
]
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 32; E = 64
def ids_of(s): return [VOCAB.index(c) for c in s]
def prompt_of(a, b): return str(a).zfill(2) + '+' + str(b).zfill(2) + '='
def answer_of(a, b): return str(a + b).zfill(3)

def gen(rng, n):
    return [(int(rng.integers(0, 100)), int(rng.integers(0, 100))) for _ in range(n)]

def hidden_states(model, items):
    seqs = [ids_of(prompt_of(a, b) + answer_of(a, b)) for a, b in items]
    xx = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
    with torch.no_grad():
        n = xx.shape[0]
        x = Fn.embedding(xx, model.p['tok.weight'])
        for l in range(model.layers):
            k = lambda z: f'blk.{l}.{z}'
            qkv = model._lin(model._norm(x, k('ln1.w')), k('attn.qkv_w'), 3 * E)
            q, kk, v = qkv.chunk(3, dim=-1)
            heads = lambda a: a.reshape(n, L, model.H, model.D).transpose(1, 2)
            q, kk, v = heads(q), heads(kk), heads(v)
            scores = (model._rot(q) @ model._rot(kk).transpose(-1, -2)) * (1.0 / (model.D ** 0.5)) + model.maskT
            prob = torch.softmax(scores, dim=-1)
            z = (prob @ v).transpose(1, 2).reshape(n, L, E)
            x = x + model._lin(z, k('attn.out_w'), E)
            y = model._norm(x, k('ln2.w'))
            g = model._lin(y, k('mlp.gate_w'), model.F)
            x = x + model._lin(Fn.silu(g) * model._lin(y, k('mlp.up_w'), model.F), k('mlp.down_w'), E)
        h = model._norm(x, 'ln_f.w')
    return h

def probe(Xtr, ytr, Xte, yte, ncls):
    mu = Xtr.mean(0, keepdim=True); sd = Xtr.std(0, keepdim=True) + 1e-6
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    torch.manual_seed(0)
    lin = torch.nn.Linear(E, ncls)
    opt = torch.optim.Adam(lin.parameters(), lr=0.01)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    for step in range(400):
        loss = Fn.cross_entropy(lin(Xtr), ytr_t)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = lin(Xte).argmax(-1).numpy()
        maj = max(np.bincount(yte, minlength=ncls)) / len(yte)
    return {'testAccPct': round(100.0 * float((pred == np.array(yte)).mean()), 2),
            'majorityPct': round(100.0 * float(maj), 2)}

def greedy_exact(model, items):
    seqs = [ids_of(prompt_of(a, b)) for a, b in items]
    outs = [''] * len(seqs)
    model.eval()
    with torch.no_grad():
        for s in range(3):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = model(xx)
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item())
                outs[i] += VOCAB[k]; sq.append(k)
    exact = sum(1 for (a, b), o in zip(items, outs) if o == answer_of(a, b))
    # TF-units: gold prefix prompt+ans[:2], argmax at pos7 vs gold units
    ok = 0
    with torch.no_grad():
        for s0 in range(0, len(items), 256):
            chunk = items[s0:s0+256]
            sqs = [ids_of(prompt_of(a, b) + answer_of(a, b)[:2]) for a, b in chunk]
            xx = torch.zeros(len(sqs), L, dtype=torch.long)
            for i, sq in enumerate(sqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = model(xx)
            for i, (a, b) in enumerate(chunk):
                k = int(torch.argmax(logits[i, 7]).item())
                if VOCAB[k] == answer_of(a, b)[2]: ok += 1
    return {'greedyExactPct': round(100.0 * exact / len(items), 2),
            'tfUnitsPct': round(100.0 * ok / len(items), 2)}

rng_tr = np.random.default_rng(31337); rng_te = np.random.default_rng(555)
train_items = gen(rng_tr, 2000); test_items = gen(rng_te, 500)
def labels(items):
    uc = np.array([1 if (a % 10) + (b % 10) >= 10 else 0 for a, b in items])
    tc = np.array([1 if (a // 10) % 10 + (b // 10) % 10 + u >= 10 else 0 for (a, b), u in zip(items, uc)])
    ud = np.array([(a + b) % 10 for a, b in items])
    return uc, tc, ud
ytr_uc, ytr_tc, ytr_ud = labels(train_items)
yte_uc, yte_tc, yte_ud = labels(test_items)

results = {}
for name, path in BINS:
    model = TinyLM()
    model.load_bin(args.parent_bin if path is None else path)
    model.eval()
    beh = greedy_exact(model, test_items)
    Htr = hidden_states(model, train_items); Hte = hidden_states(model, test_items)
    p1 = probe(Htr[:, 5].clone(), ytr_tc, Hte[:, 5].clone(), yte_tc, 2)
    p2 = probe(Htr[:, 6].clone(), ytr_uc, Hte[:, 6].clone(), yte_uc, 2)
    p3 = probe(Htr[:, 7].clone(), ytr_ud, Hte[:, 7].clone(), yte_ud, 10)
    results[name] = {'behavior': beh, 'probeCarryIntoHundreds@pos5': p1,
                     'probeCarryIntoTens@pos6': p2, 'probeUnitsDigit@pos7': p3}
    print(name, json.dumps(results[name]), flush=True)

receipt = {'checkpoints': results}
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

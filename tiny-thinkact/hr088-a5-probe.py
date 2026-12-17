# hr088-a5-probe.py — A5 selectivity controls (Council R36 Haiku falsifiers).
# Q: is parent carry decodability (HR-086: 79.8/84.2%) a computed carry or operand-presence readout?
# Tests on parent (+ i1-s53-4800 reference):
#  T1 linear probe h@pos6 -> carryTens (replicate HR-086)
#  T2 linear probe h@pos6 -> CONTROL random label table of (a0,b0) (Haiku#1: >=75% voids)
#  T3 linear probe h@pos6 -> permuted carry labels (selectivity baseline)
#  T4 MLP on raw digits (one-hot units+tens) -> carryTens (Haiku#2: >=78% voids operand-presence distinction)
#  T5 linear probe on raw one-hot digits -> carryTens and -> control table
import argparse, json, sys
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--parent-bin', default='tiny-thinkact/parent-spec.bin')
ap.add_argument('--i1-bin', default='tiny-thinkact/bin-i1-s53-4800.bin')
ap.add_argument('--out', default='receipt.json')
args = ap.parse_args()

VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 32; E = 64
def ids_of(s): return [VOCAB.index(c) for c in s]
def prompt_of(a, b): return str(a).zfill(2) + '+' + str(b).zfill(2) + '='
def answer_of(a, b): return str(a + b).zfill(3)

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

def probe(Xtr, ytr, Xte, yte, hidden=0, steps=400, lr=0.01):
    Xtr = torch.tensor(np.asarray(Xtr), dtype=torch.float32); Xte = torch.tensor(np.asarray(Xte), dtype=torch.float32)
    mu = Xtr.mean(0, keepdim=True); sd = Xtr.std(0, keepdim=True) + 1e-6
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    torch.manual_seed(0)
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, 2))
    else:
        net = torch.nn.Linear(Xtr.shape[1], 2)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    for step in range(steps):
        loss = Fn.cross_entropy(net(Xtr), ytr_t)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(Xte).argmax(-1).numpy()
    return round(100.0 * float((pred == np.asarray(yte)).mean()), 2)

rng = np.random.default_rng(7)
NTR, NTE = 2000, 500
items_tr = [(int(rng.integers(0, 100)), int(rng.integers(0, 100))) for _ in range(NTR)]
items_te = [(int(rng.integers(0, 100)), int(rng.integers(0, 100))) for _ in range(NTE)]
def carry_tens(items): return np.array([1 if (a % 10) + (b % 10) >= 10 else 0 for a, b in items])
table = rng.integers(0, 2, size=(10, 10))
def control_lab(items): return np.array([table[a % 10, b % 10] for a, b in items])
def onehot(items):
    X = np.zeros((len(items), 40), dtype=np.float32)
    for i, (a, b) in enumerate(items):
        X[i, a % 10] = 1; X[i, 10 + b % 10] = 1; X[i, 20 + a // 10] = 1; X[i, 30 + b // 10] = 1
    return X
ytr_c, yte_c = carry_tens(items_tr), carry_tens(items_te)
ytr_k, yte_k = control_lab(items_tr), control_lab(items_te)
perm = rng.permutation(len(ytr_c)); ytr_p = ytr_c[perm]
maj_c = round(100.0 * max(yte_c.mean(), 1 - yte_c.mean()), 2)
maj_k = round(100.0 * max(yte_k.mean(), 1 - yte_k.mean()), 2)
Xtr_oh, Xte_oh = onehot(items_tr), onehot(items_te)

results = {'majority': {'carry': maj_c, 'control': maj_k}}
for name, path in [('parent', args.parent_bin), ('i1-s53-4800', args.i1_bin)]:
    model = TinyLM(); model.load_bin(path); model.eval()
    Htr = hidden_states(model, items_tr)[:, 6].numpy(); Hte = hidden_states(model, items_te)[:, 6].numpy()
    r = {
        'T1_carry_linear_hidden': probe(Htr, ytr_c, Hte, yte_c),
        'T2_control_linear_hidden': probe(Htr, ytr_k, Hte, yte_k),
        'T3_permuted_carry_linear_hidden': probe(Htr, ytr_p, Hte, yte_c),
        'T5a_carry_linear_onehot_raw': probe(Xtr_oh, ytr_c, Xte_oh, yte_c),
        'T5b_control_linear_onehot_raw': probe(Xtr_oh, ytr_k, Xte_oh, yte_k),
        'T4_carry_MLP_onehot_raw': probe(Xtr_oh, ytr_c, Xte_oh, yte_c, hidden=1, lr=0.005),
    }
    results[name] = r
    print(name, json.dumps(r), flush=True)
receipt = {'results': results}
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

# hr107-padprobe.py — E0 zero-cost probe (council R49, Haiku design): padded-width eval on hop5 bins.
# Decides position-span vs content-length failure: format W6/W7 with operands of only <=4 digits of content
# (zero-padded). If sig0 stays >=70% padded but ~40% true-width, failure tracks position span (addressing);
# if padded sig0 also ~40%, failure tracks content/width regime.
# --- PURE HELPERS BEGIN (no torch; exercised by live-compiler smoke) ---
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 32
def ids_of(s): return [VOCAB.index(c) for c in s]
def prompt_of_W(a, b, W): return f'{a:0{W}d}+{b:0{W}d}='
def answer_of_W(a, b, W): return str(a + b).zfill(W + 1)
def posids_for(W, mode):
    if mode == 'normal': return list(range(L))
    sigs = list(range(W - 1, -1, -1))
    ids = sigs + [W] + sigs + [W + 1] + list(range(W, -1, -1))
    ids += list(range(W + 2, L))
    assert len(ids) >= L, (W, len(ids))
    return ids[:L]
def sample_with_len(rng, ln):
    lo = 0 if ln == 1 else 10 ** (ln - 1)
    return int(rng.integers(lo, 10 ** ln))
# --- PURE HELPERS END ---
import argparse, json, sys, math, time
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--label', required=True)
ap.add_argument('--bin', required=True)
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--out', default='receipt.json')
args = ap.parse_args()

def rot(model, a, pos):
    n, Hh, _, D = a.shape
    r = a.reshape(n, Hh, L, D // 2, 2)
    e, o = r[..., 0], r[..., 1]
    cos = model.cosT[0, 0][pos].view(1, 1, L, D // 2); sin = model.sinT[0, 0][pos].view(1, 1, L, D // 2)
    out = torch.stack([e * cos - o * sin, e * sin + o * cos], dim=-1)
    return out.reshape(n, Hh, L, D)

def forward_pos(model, t, pos):
    n = t.shape[0]; E, H, D, F = model.E, model.H, model.D, model.F
    x = Fn.embedding(t, model.p['tok.weight'])
    for l in range(model.layers):
        k = lambda z: f'blk.{l}.{z}'
        qkv = model._lin(model._norm(x, k('ln1.w')), k('attn.qkv_w'), 3 * E)
        q, kk, v = qkv.chunk(3, dim=-1)
        def heads(a): return a.reshape(n, L, H, D).transpose(1, 2)
        q, kk, v = heads(q), heads(kk), heads(v)
        scores = (rot(model, q, pos) @ rot(model, kk, pos).transpose(-1, -2)) * (1.0 / math.sqrt(D)) + model.maskT
        prob = torch.softmax(scores, dim=-1)
        z = (prob @ v).transpose(1, 2).reshape(n, L, E)
        x = x + model._lin(z, k('attn.out_w'), E)
        y = model._norm(x, k('ln2.w'))
        g = model._lin(y, k('mlp.gate_w'), F)
        x = x + model._lin(Fn.silu(g) * model._lin(y, k('mlp.up_w'), F), k('mlp.down_w'), E)
    return model._lin(model._norm(x, 'ln_f.w'), 'head.weight', 13)

def greedy(model, prompts, W, pos):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts); model.eval()
    with torch.no_grad():
        for _ in range(W + 1):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = forward_pos(model, xx, pos)
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
    model.train(); return outs

def eval_case(model, Wfmt, maxlen, n, rng, pad):
    pos = torch.tensor(posids_for(Wfmt, 'abacus'), dtype=torch.long)
    if pad:
        pairs = [(int(rng.integers(0, 10 ** maxlen)), int(rng.integers(0, 10 ** maxlen))) for _ in range(n)]
    else:
        pairs = [(sample_with_len(rng, Wfmt), sample_with_len(rng, Wfmt)) for _ in range(n)]
    outs = []
    for s in range(0, len(pairs), 256):
        outs += greedy(model, [prompt_of_W(a, b, Wfmt) for a, b in pairs[s:s + 256]], Wfmt, pos)
    ex = 0; place = {}
    for (a, b), o in zip(pairs, outs):
        gold = answer_of_W(a, b, Wfmt); odig = ''.join(c for c in o if c.isdigit())
        ex += 1 if odig == gold else 0
        for p in range(Wfmt + 1):
            gch = gold[-1 - p]; och = odig[-1 - p] if p < len(odig) else None
            d = place.setdefault(p, [0, 0]); d[1] += 1; d[0] += 1 if och == gch else 0
    return {'exact': ex, 'n': len(pairs), 'acc': round(ex / len(pairs), 4),
            'sig0': round(place[0][0] / place[0][1], 4),
            'perPlaceBySig': {str(p): round(v[0] / v[1], 4) for p, v in sorted(place.items())}}

model = TinyLM(); model.load_bin(args.bin); model.eval()
rng = np.random.default_rng(424242)
t0 = time.time()
receipt = {'label': args.label, 'bin': args.bin, 'n': args.n, 'L': L, 'eval': {}}
for name, Wfmt, maxlen, pad in [('W5true', 5, 5, False), ('W6pad4', 6, 4, True), ('W6true', 6, 6, False), ('W7pad4', 7, 4, True)]:
    receipt['eval'][name] = eval_case(model, Wfmt, maxlen, args.n, rng, pad)
receipt['evalSec'] = round(time.time() - t0, 1)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps({'label': args.label, 'eval': {k: {'acc': v['acc'], 'sig0': v['sig0']} for k, v in receipt['eval'].items()}}, indent=1))
print('WROTE', args.out)

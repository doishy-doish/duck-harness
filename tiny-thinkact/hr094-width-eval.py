# hr094-width-eval.py — frozen width-transfer eval (doc72 follow-up).
# Loads a banked HR-093 bin (control or abacus, parent@2400), evaluates GREEDY on:
#  W4 sanity (pad4 fmt, lengths1-4 pooled) — must reproduce receipt tier (~78-91%).
#  W5 frozen (pad5 fmt, 5-digit cells) and W6 frozen (pad6 fmt) — NEVER TRAINED.
# Modes: native (control bin->sequential ids, abacus bin->dynamic significance ids)
#        and cross  (the other id scheme) — ablation isolates position scheme at eval.
# Significance ids are DYNAMIC per width W: operand digits sig W-1..0, '+' sig W,
# '=' sig W+1, answer digits sig W..0, then W+2..31. For W=4 this equals the HR-093
# static ABACUS_POS template exactly (asserted in smoke).
# --- PURE HELPERS BEGIN (no torch; exercised by live-compiler smoke) ---
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 32
def ids_of(s): return [VOCAB.index(c) for c in s]
def prompt_of_W(a, b, W): return f'{a:0{W}d}+{b:0{W}d}='
def answer_of_W(a, b, W): return str(a + b).zfill(W + 1)
def posids_for(W, mode):
    if mode == 'normal': return list(range(L))
    ids = list(range(W - 1, -1, -1)) + [W] + list(range(W - 1, -1, -1)) + [W + 1] + list(range(W, -1, -1))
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
ap.add_argument('--arch', required=True, choices=['control', 'abacus'])
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--bin', required=True)
ap.add_argument('--n', type=int, default=200, help='per-cell n')
ap.add_argument('--out', default='receipt.json')
args = ap.parse_args()

def rot(model, a, mode, pos):
    if mode == 'normal': return model._rot(a)
    n, Hh, _, D = a.shape
    r = a.reshape(n, Hh, L, D // 2, 2)
    e, o = r[..., 0], r[..., 1]
    cos = model.cosT[0, 0][pos].view(1, 1, L, D // 2); sin = model.sinT[0, 0][pos].view(1, 1, L, D // 2)
    out = torch.stack([e * cos - o * sin, e * sin + o * cos], dim=-1)
    return out.reshape(n, Hh, L, D)

def trunk2(model, t, mode, pos):
    n = t.shape[0]; E, H, D, F = model.E, model.H, model.D, model.F
    x = Fn.embedding(t, model.p['tok.weight'])
    for l in range(model.layers):
        k = lambda z: f'blk.{l}.{z}'
        qkv = model._lin(model._norm(x, k('ln1.w')), k('attn.qkv_w'), 3 * E)
        q, kk, v = qkv.chunk(3, dim=-1)
        def heads(a): return a.reshape(n, L, H, D).transpose(1, 2)
        q, kk, v = heads(q), heads(kk), heads(v)
        scores = (rot(model, q, mode, pos) @ rot(model, kk, mode, pos).transpose(-1, -2)) * (1.0 / math.sqrt(D)) + model.maskT
        prob = torch.softmax(scores, dim=-1)
        z = (prob @ v).transpose(1, 2).reshape(n, L, E)
        x = x + model._lin(z, k('attn.out_w'), E)
        y = model._norm(x, k('ln2.w'))
        g = model._lin(y, k('mlp.gate_w'), F)
        x = x + model._lin(Fn.silu(g) * model._lin(y, k('mlp.up_w'), F), k('mlp.down_w'), E)
    return model._lin(model._norm(x, 'ln_f.w'), 'head.weight', 13)

def greedy(model, prompts, W, mode, pos):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts)
    with torch.no_grad():
        for _ in range(W + 1):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = trunk2(model, xx, mode, pos)
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
    return outs

def eval_cells(model, cells, W, mode, n_per, rng):
    pos = torch.tensor(posids_for(W, mode), dtype=torch.long)
    res = {}
    for (la, lb) in cells:
        pairs = [(sample_with_len(rng, la), sample_with_len(rng, lb)) for _ in range(n_per)]
        outs = []
        for s in range(0, len(pairs), 256):
            outs += greedy(model, [prompt_of_W(a, b, W) for a, b in pairs[s:s+256]], W, mode, pos)
        ex = 0; place_ok = {}
        for (a, b), o in zip(pairs, outs):
            gold = answer_of_W(a, b, W)
            odig = ''.join(c for c in o if c.isdigit())
            ok = 1 if odig == gold else 0; ex += ok
            gz = gold.rjust(len(odig), '0') if len(odig) > len(gold) else gold
            for p in range(W + 1):
                gch = gold[-1 - p] if p < len(gold) else '0'
                och = odig[-1 - p] if p < len(odig) else None
                d = place_ok.setdefault(p, [0, 0]); d[1] += 1; d[0] += 1 if och == gch else 0
        res[f'{la}x{lb}'] = {'exact': ex, 'n': len(pairs), 'acc': round(ex / len(pairs), 4),
                             'perPlaceBySig': {str(p): round(v[0] / v[1], 4) for p, v in sorted(place_ok.items())}}
    return res

model = TinyLM(); model.load_bin(args.bin); model.eval()
rng = np.random.default_rng(424242)
t0 = time.time()
native = 'abacus' if args.arch == 'abacus' else 'normal'
cross = 'normal' if args.arch == 'abacus' else 'abacus'
tiers = {
    'W4sanity': (4, [(la, lb) for la in range(1, 5) for lb in range(1, 5)], args.n),
    'W5': (5, [(5, 5), (5, 4), (4, 5), (5, 1), (1, 5), (5, 2), (2, 5)], args.n),
    'W6': (6, [(6, 6), (6, 1), (1, 6)], args.n),
}
receipt = {'arch': args.arch, 'seed': args.seed, 'bin': args.bin, 'nPerCell': args.n, 'evalRngSeed': 424242, 'modes': {}}
for mode, label in [(native, 'native'), (cross, 'cross')]:
    receipt['modes'][label] = {'mode': mode}
    for tier, (W, cells, nper) in tiers.items():
        r = eval_cells(model, cells, W, mode, nper, rng)
        tot_ex = sum(v['exact'] for v in r.values()); tot_n = sum(v['n'] for v in r.values())
        receipt['modes'][label][tier] = {'cells': r, 'acc': round(tot_ex / tot_n, 4), 'exact': tot_ex, 'n': tot_n}
receipt['evalSec'] = round(time.time() - t0, 1)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps({k: {m: {t: receipt['modes'][m][t]['acc'] for t in tiers} for m in receipt['modes']} for k in ['modes']}, indent=1))
print('WROTE', args.out)

# hr088-battery.py — HR-087-style false/true battery adapted for HR-088 arms B (ordered pool) and D-LSD (units-first emission).
# MEMgap: pool-sample exact minus frozen-unseen exact (frozen regenerated deterministically seed 424242, excl primary oriented).
# Digit positions: tens is emission index 1 under both MSD-first [H,T,U] and LSD-first [U,T,H]; PATCH reads logits[:,6] (predicts pos7=tens) in both.
import argparse, json, sys
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--bin', required=True)
ap.add_argument('--lsd', type=int, default=0)
ap.add_argument('--tag', required=True)
ap.add_argument('--primary', default='tiny-thinkact/hr081-primary.json')
ap.add_argument('--out', default='receipt.json')
args = ap.parse_args()
LSD = bool(args.lsd)

VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 32; E = 64
def ids_of(s): return [VOCAB.index(c) for c in s]
def prompt_of(a, b): return str(a).zfill(2) + '+' + str(b).zfill(2) + '='
def answer_of(a, b):
    s = str(a + b).zfill(3)
    return s[::-1] if LSD else s
def num_of(emission):
    s = emission[::-1] if LSD else emission
    return int(s) if s.isdigit() and len(s) == 3 else None

def greedy(model, prompts, width):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts)
    model.eval()
    with torch.no_grad():
        for s in range(width):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = model(xx)
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item())
                outs[i] += VOCAB[k]; sq.append(k)
    return outs

def acc_of(model, items):
    outs = greedy(model, [prompt_of(a, b) for a, b in items], 3)
    return sum(1 for (a, b), o in zip(items, outs) if o == answer_of(a, b)) / len(items), outs

def forward_patch(model, xx, patch_h=None, patch_pos=6, patch_after_block=0):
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
        if patch_h is not None and l == patch_after_block:
            x = x.clone(); x[:, patch_pos] = patch_h
    return model._lin(model._norm(x, 'ln_f.w'), 'head.weight', 13)

def capture_residual(model, xx, pos, after_block):
    n = xx.shape[0]
    x = Fn.embedding(xx, model.p['tok.weight'])
    with torch.no_grad():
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
            if l == after_block:
                return x[:, pos].clone()
    return x[:, pos].clone()

prim = json.load(open(args.primary))
prim_items = [(int(x[0]), int(x[1])) for x in prim if isinstance(x, list) and len(x) == 2]
grid = [(a, b) for a in range(100) for b in range(100)]
candidates = [p for p in grid if p not in set(prim_items)]
frng = np.random.default_rng(424242)
fidx = frng.choice(len(candidates), size=1000, replace=False)
fset = set(int(i) for i in fidx)
frozen = [candidates[int(i)] for i in sorted(fset)]
pool = [p for j, p in enumerate(candidates) if j not in fset]
assert len(pool) == 6618 and len(frozen) == 1000, (len(pool), len(frozen))

rng = np.random.default_rng(2027)
def sample(pool_, n):
    idx = rng.choice(len(pool_), size=min(n, len(pool_)), replace=False)
    return [pool_[int(i)] for i in idx]

seen_items = sample(pool, 800)
unseen_items = frozen
swap_items = sample(grid, 500)
toggle_pairs = []
for _ in range(500):
    t1 = int(rng.integers(0, 10)); t2 = int(rng.integers(0, 10))
    u1 = int(rng.integers(1, 10))
    r0 = (t1 * 10 + u1, t2 * 10 + (9 - u1))
    r1_ = (t1 * 10 + u1, t2 * 10 + (10 - u1))
    toggle_pairs.append((r0, r1_))
gen_items = []
while len(gen_items) < 500:
    a = int(rng.integers(100, 1000)); b = int(rng.integers(100, 1000))
    if a + b <= 999: gen_items.append((a, b))
pad3_items = [(int(rng.integers(0, 100)), int(rng.integers(0, 100))) for _ in range(500)]
pert_items = []
while len(pert_items) < 500:
    a = int(rng.integers(0, 99)); b = int(rng.integers(0, 100))
    if (a % 10) + (b % 10) <= 8 and (a // 10) + (b // 10) <= 8:
        pert_items.append((a, b))

model = TinyLM(); model.load_bin(args.bin); model.eval()
out = {'tag': args.tag, 'lsdFirst': LSD, 'poolSize': len(pool), 'frozenN': len(frozen)}
seen_acc, _ = acc_of(model, seen_items)
unseen_acc, _ = acc_of(model, unseen_items)
out['seenAccPct'] = round(100 * seen_acc, 2); out['frozenUnseenAccPct'] = round(100 * unseen_acc, 2)
out['MEMgapPP'] = round(100 * (seen_acc - unseen_acc), 2)
o1 = greedy(model, [prompt_of(a, b) for a, b in swap_items], 3)
o2 = greedy(model, [prompt_of(b, a) for a, b in swap_items], 3)
out['swapAgreementPct'] = round(100 * sum(1 for x, y in zip(o1, o2) if x == y) / len(swap_items), 2)
inc = 0; ok0 = 0; ok1 = 0
base_items = [p[0] for p in toggle_pairs]; alt_items = [p[1] for p in toggle_pairs]
ob = greedy(model, [prompt_of(a, b) for a, b in base_items], 3)
oa = greedy(model, [prompt_of(a, b) for a, b in alt_items], 3)
for (r0, r1_), xb, xa in zip(toggle_pairs, ob, oa):
    tb = int(xb[1]) if len(xb) >= 2 and xb[1].isdigit() else -99
    ta = int(xa[1]) if len(xa) >= 2 and xa[1].isdigit() else -99
    if ta == tb + 1: inc += 1
    if xb == answer_of(*r0): ok0 += 1
    if xa == answer_of(*r1_): ok1 += 1
out['toggleIncrementsPct'] = round(100 * inc / len(toggle_pairs), 2)
out['toggleBaseExactPct'] = round(100 * ok0 / len(toggle_pairs), 2)
out['toggleCarryExactPct'] = round(100 * ok1 / len(toggle_pairs), 2)
og = greedy(model, [f'{a}+{b}=' for a, b in gen_items], 3)
out['genL3naturalPct'] = round(100 * sum(1 for (a, b), o in zip(gen_items, og) if o == answer_of(a, b)) / len(gen_items), 2)
op = greedy(model, [f'{a:03d}+{b:03d}=' for a, b in pad3_items], 3)
out['genPad3Pct'] = round(100 * sum(1 for (a, b), o in zip(pad3_items, op) if o == answer_of(a, b)) / len(pad3_items), 2)
p1outs = greedy(model, [prompt_of(a, b) for a, b in pert_items], 3)
p2outs = greedy(model, [prompt_of(a + 1, b) for a, b in pert_items], 3)
cons = 0
for x, y in zip(p1outs, p2outs):
    nx, ny = num_of(x), num_of(y)
    if nx is not None and ny is not None and ny - nx == 1: cons += 1
out['perturbConsistencyPct'] = round(100 * cons / len(pert_items), 2)
donor_items = alt_items[:300]; recip_items = base_items[:300]
def to_tensor(items):
    seqs = [ids_of(prompt_of(a, b) + answer_of(a, b)) for a, b in items]
    xx = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
    return xx
xx_r = to_tensor(recip_items); xx_d = to_tensor(donor_items)
for blk in (0, 1):
    dh = capture_residual(model, xx_d, 6, blk)
    with torch.no_grad():
        logits = forward_patch(model, xx_r, patch_h=dh, patch_pos=6, patch_after_block=blk)
        tens_pred = logits[:, 6].argmax(-1).numpy()
        logits0 = forward_patch(model, xx_r)
        tens_base = logits0[:, 6].argmax(-1).numpy()
    flips = sum(1 for i, (r0, r1_) in enumerate(toggle_pairs[:300])
                if VOCAB[int(tens_pred[i])] == answer_of(*r1_)[1] and VOCAB[int(tens_base[i])] == answer_of(*r0)[1])
    out[f'patchFlipBlock{blk}Pct'] = round(100 * flips / 300, 2)
receipt = {'checkpoint': out}
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

# hr091-trm-train.py - TRM-lite looped variant of hr090 varlen (MSD default). — variable-length addition arm: mixed operand lengths 1-4 digits, units-first (LSD) emission.
# Format: prompt f"{a:04d}+{b:04d}=" (fixed width 4), answer width 5: MSD str(a+b).zfill(5) or LSD reversed (flag).
# Sampler: per draw la,lb ~ U{1..4} indep, a ~ U[0,10^la), b ~ U[0,10^lb); excludes primary oriented set + frozen per-cell test sets.
# Test sets: per (la,lb) cell 250 seeded pairs (rng 999), disjoint from sampler by construction (sampler rejection).
# Loss: i1-style weight x3 on units position (emission index 0 if LSD else last). Parent or fresh init.
import argparse, json, sys, time, hashlib
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--steps', type=int, default=2400)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--lr', type=float, default=0.001)
ap.add_argument('--lsd', type=int, default=1)
ap.add_argument('--init', default='parent', choices=['parent', 'fresh'])
ap.add_argument('--parent-bin', default='tiny-thinkact/parent-spec.bin')
ap.add_argument('--primary', default='tiny-thinkact/hr081-primary.json')
ap.add_argument('--uweight', type=float, default=3.0)
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
ap.add_argument('--nsup', type=int, default=2)
ap.add_argument('--nlat', type=int, default=2)
args = ap.parse_args()
LSD = bool(args.lsd)

VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
V, L = 13, 32
def ids_of(s): return [VOCAB.index(c) for c in s]
def prompt_of(a, b): return f'{a:04d}+{b:04d}='
def answer_of(a, b):
    s = str(a + b).zfill(5)
    return s[::-1] if LSD else s

prim = json.load(open(args.primary))
prim_set = set((int(x[0]), int(x[1])) for x in prim if isinstance(x, list) and len(x) == 2)
assert len(prim_set) > 1000

# frozen per-cell test sets (seeded 999, identical across runs/seeds)
trng = np.random.default_rng(999)
test_cells = {}
test_all = set()
for la in range(1, 5):
    for lb in range(1, 5):
        cell = set()
        target = min(250, (10 ** la) * (10 ** lb))
        lo_a = 0 if la == 1 else 10 ** (la - 1); lo_b = 0 if lb == 1 else 10 ** (lb - 1)
        while len(cell) < target:
            a = int(trng.integers(lo_a, 10 ** la)); b = int(trng.integers(lo_b, 10 ** lb))
            if (a, b) in prim_set: continue
            cell.add((a, b))
        test_cells[(la, lb)] = sorted(cell)
        test_all |= cell
assert len(test_all) == 3850, len(test_all)

def draw_pair(rng):
    while True:
        la = int(rng.integers(1, 5)); lb = int(rng.integers(1, 5))
        a = int(rng.integers(0, 10 ** la)); b = int(rng.integers(0, 10 ** lb))
        if (a, b) in prim_set or (a, b) in test_all: continue
        return a, b

def build_row(a, b):
    s = prompt_of(a, b) + answer_of(a, b)
    tgt_start = len(prompt_of(a, b))
    row = ids_of(s); row = row + [0] * (L - len(row))
    return row, ids_of(s[tgt_start:]), tgt_start


def trunk_blocks(model, x):
    import math as _math
    n = x.shape[0]; E, H, D, F = model.E, model.H, model.D, model.F
    for l in range(model.layers):
        k = lambda z: f'blk.{l}.{z}'
        qkv = model._lin(model._norm(x, k('ln1.w')), k('attn.qkv_w'), 3 * E)
        q, kk, v = qkv.chunk(3, dim=-1)
        def heads(a):
            return a.reshape(n, L, H, D).transpose(1, 2)
        q, kk, v = heads(q), heads(kk), heads(v)
        scores = (model._rot(q) @ model._rot(kk).transpose(-1, -2)) * (1.0 / _math.sqrt(D)) + model.maskT
        prob = torch.softmax(scores, dim=-1)
        z = (prob @ v).transpose(1, 2).reshape(n, L, E)
        x = x + model._lin(z, k('attn.out_w'), E)
        y = model._norm(x, k('ln2.w'))
        g = model._lin(y, k('mlp.gate_w'), F)
        x = x + model._lin(Fn.silu(g) * model._lin(y, k('mlp.up_w'), F), k('mlp.down_w'), E)
    return x

def looped_logits(model, z0, t):
    n = t.shape[0]
    emb = Fn.embedding(t, model.p['tok.weight'])
    s = z0.unsqueeze(0).expand(n, L, model.E)
    outs = []
    for sup in range(args.nsup):
        for _ in range(args.nlat):
            s = trunk_blocks(model, emb + s)
        h = trunk_blocks(model, emb + s)
        outs.append(model._lin(model._norm(h, 'ln_f.w'), 'head.weight', V))
        s = s.detach()
    return outs

torch.manual_seed(args.seed)
model = TinyLM()
parent_bin_sha = None; init_label = 'fresh'
if args.init == 'parent':
    parent_bin_sha = hashlib.sha256(open(args.parent_bin, 'rb').read()).hexdigest()
    assert parent_bin_sha.startswith('30c89ac2'), parent_bin_sha
    model.load_bin(args.parent_bin); init_label = 'parent-spec'
else:
    with torch.no_grad():
        for name, o, i in model.SPEC:
            p = model.p[name]
            if i is None: p.fill_(1.0)
            else: p.normal_(0.0, 0.02)
torch.manual_seed(args.seed + 777)
z0 = torch.nn.Parameter(torch.randn(L, model.E) * 0.02)
opt = torch.optim.Adam(list(model.p.values()) + [z0], lr=args.lr)
rng = np.random.default_rng(args.seed + 31337)
w = torch.ones(5); w[0 if LSD else 4] = args.uweight

t0 = time.time(); first_loss = None
for step in range(args.steps):
    rows = []; tgt_rows = []; starts = None
    for _ in range(args.bs):
        a, b = draw_pair(rng)
        r, tg, st = build_row(a, b); rows.append(r); tgt_rows.append(tg); starts = st
    x = torch.tensor(rows, dtype=torch.long)
    tgt_t = torch.tensor(tgt_rows, dtype=torch.long)
    loss = 0
    for logits in looped_logits(model, z0, x):
        losses = [Fn.cross_entropy(logits[:, starts + k - 1], tgt_t[:, k]) for k in range(5)]
        loss = loss + (torch.stack(losses) * w).mean()
    loss = loss / args.nsup
    opt.zero_grad(); loss.backward(); opt.step()
    if step == 0: first_loss = float(loss.item())
    if (step + 1) % 600 == 0:
        print(f'step {step+1}/{args.steps} loss {float(loss.item()):.4f} elapsed {time.time()-t0:.1f}s', flush=True)
train_sec = time.time() - t0

def greedy(prompts, width=5):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts); model.eval()
    with torch.no_grad():
        for _ in range(width):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = looped_logits(model, z0, xx)[-1]
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
    model.train(); return outs

cells_out = {}; tot = 0; exact_n = 0
place_tot = [0] * 5; place_ok = [0] * 5  # places 0=units..4=ten-thousands
with torch.no_grad():
    for (la, lb), items in sorted(test_cells.items()):
        outs = []
        for s in range(0, len(items), 512):
            outs += greedy([prompt_of(a, b) for a, b in items[s:s+512]])
        ex = 0
        for (a, b), o in zip(items, outs):
            gold = answer_of(a, b); ok = 1 if o == gold else 0; ex += ok; tot += 1; exact_n += ok
            # place correctness: emission index e (MSD: place 4-e; LSD: place e where e=0 units)
            for e in range(5):
                place = e if LSD else 4 - e
                if e < len(o) and o[e] == gold[e]: place_ok[place] += 1
                place_tot[place] += 1
        cells_out[f'{la}x{lb}'] = {'exact': ex, 'n': len(items), 'acc': round(ex / len(items), 4)}
# length-marginal exact (by max operand length and by each operand length)
by_max = {}
for kk, v in cells_out.items():
    la, lb = int(kk[0]), int(kk[2]); mx = max(la, lb)
    d = by_max.setdefault(str(mx), [0, 0]); d[0] += v['exact']; d[1] += v['n']

receipt = {'arm': 'varlen-lsd' if LSD else 'varlen-msd', 'seed': args.seed, 'steps': args.steps, 'bs': args.bs, 'lr': args.lr,
           'init': init_label, 'parentBinSha256': parent_bin_sha, 'draws': int(args.steps * args.bs),
           'trainSec': round(train_sec, 2), 'lossFirst': round(first_loss, 4) if first_loss is not None else None,
           'testExact': exact_n, 'testN': tot, 'testAcc': round(exact_n / tot, 4) if tot else 0,
           'cells': cells_out, 'byMaxLen': {k: {'exact': v[0], 'n': v[1], 'acc': round(v[0] / v[1], 4)} for k, v in sorted(by_max.items())},
           'perPlacePct': [round(100.0 * place_ok[p] / place_tot[p], 2) if place_tot[p] else None for p in range(5)]}
if args.bin_out:
    flat = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float32)
    flat = np.concatenate([flat, z0.detach().numpy().reshape(-1)]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest(); receipt['binFloats'] = int(flat.size)
    receipt['trmLite'] = {'nsup': args.nsup, 'nlat': args.nlat, 'extraFloatsZ0': int(z0.numel())}
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

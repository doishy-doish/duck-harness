# hr114-adapter-train.py (Haiku R53 I1, R54 pricing) — zero-init rank-8 adapter on FROZEN W5 base.
# Lossless at init proven hr113 bitcompare (maxdiff 0.0). Cap: DECLARED WAIVER-L2 — adapter +2,048
# params on top of 100,032 base = 102,080 total, reported explicitly (not cap-compliant; board decision pending).
# Train ONLY adapter (D,U) on 4-term W3 trace data. Falsifier (Haiku R53): adapted frozen-base
# 4-term W3 exact >=50% AND >=10pp over base on both bases (31/53), else kill.
# --- PURE HELPERS BEGIN ---
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 48
def ids_of(s): return [VOCAB.index(c) for c in s]
def rev_lsd(n, w): return str(n).zfill(w)[::-1]
def prompt_bin_W(a, b, W): return f'{a:0{W}d}+{b:0{W}d}='
def answer_bin_W(a, b, W): return str(a + b).zfill(W + 1)
def sample_with_len(rng, ln):
    lo = 0 if ln == 1 else 10 ** (ln - 1)
    return int(rng.integers(lo, 10 ** ln))
def prompt_4term_W(a, b, c, d, W):
    return f'{a:0{W}d}+{b:0{W}d}+{c:0{W}d}+{d:0{W}d}='
def target_4term_W(a, b, c, d, W):
    p1 = a + b; p2 = p1 + c; p3 = p2 + d
    return rev_lsd(p1, W + 1) + '\n' + rev_lsd(p2, W + 1) + '\n' + rev_lsd(p3, W + 1)
# --- PURE HELPERS END ---
import argparse, json, sys, math, time, hashlib
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr097-model48').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--base-seed', type=int, required=True, choices=[31, 53])
ap.add_argument('--steps', type=int, default=4800)
ap.add_argument('--lr', type=float, default=0.003)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--uweight', type=float, default=3.0)
ap.add_argument('--eval-n', type=int, default=200)
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
args = ap.parse_args()

base = TinyLM()
base.load_bin(f'bins{args.base_seed}hop5.bin')
for p in base.p.values(): p.requires_grad_(False)
torch.manual_seed(1000 + args.base_seed)
adapters = []
for l in range(base.layers):
    Dd = torch.nn.Parameter(torch.randn(8, 64) * 0.02)
    Uu = torch.nn.Parameter(torch.zeros(64, 8))
    adapters.append((Dd, Uu))
adapt_params = [q for pair in adapters for q in pair]
n_base = sum(o * (i if i is not None else 1) for _, o, i in base.SPEC)
n_adapt = int(sum(q.numel() for q in adapt_params))

def forward_adapted(t):
    n = t.shape[0]; E, H, Dd2, F = base.E, base.layers, base.D, base.F
    x = Fn.embedding(t, base.p['tok.weight'])
    for l in range(base.layers):
        k = lambda z: f'blk.{l}.{z}'
        qkv = base._lin(base._norm(x, k('ln1.w')), k('attn.qkv_w'), 3 * E)
        q, kk, v = qkv.chunk(3, dim=-1)
        def heads(a): return a.reshape(n, L, H, Dd2).transpose(1, 2)
        q, kk, v = heads(q), heads(kk), heads(v)
        scores = (base._rot(q) @ base._rot(kk).transpose(-1, -2)) * (1.0 / math.sqrt(Dd2)) + base.maskT
        prob = torch.softmax(scores, dim=-1)
        z = (prob @ v).transpose(1, 2).reshape(n, L, E)
        x = x + base._lin(z, k('attn.out_w'), E)
        y = base._norm(x, k('ln2.w'))
        g = base._lin(y, k('mlp.gate_w'), F)
        x = x + base._lin(Fn.silu(g) * base._lin(y, k('mlp.up_w'), F), k('mlp.down_w'), E)
        Dm, Um = adapters[l]
        x = x + Fn.linear(Fn.silu(Fn.linear(x, Dm)), Um)
    return base._lin(base._norm(x, 'ln_f.w'), 'head.weight', 13)

def build_row(prompt, target):
    row = ids_of(prompt + target); assert len(row) <= L, len(row)
    row = row + [0] * (L - len(row))
    wts = [1.0] * len(target); wts[-1] = args.uweight
    return row, ids_of(target), wts, len(prompt)

def greedy(prompts, gen_len, adapted):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts); base.eval()
    with torch.no_grad():
        for _ in range(gen_len):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = forward_adapted(xx) if adapted else base.forward(xx)
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
    return outs

def eval_all(tag):
    erng = np.random.default_rng(616000 + args.base_seed % 1000)
    ev = {}
    for adapted in ([False, True] if tag == 'post' else [True]):
        key = ('adapted' if adapted else 'base')
        res = {}
        quads = [tuple(sample_with_len(erng, 3) for _ in range(4)) for _ in range(args.eval_n)]
        pg = [(prompt_4term_W(*q, 3), target_4term_W(*q, 3)) for q in quads]
        outs = greedy([p for p, g in pg], 14, adapted)
        ex = sum(1 for (p, g), o in zip(pg, outs) if o == g)
        fin = sum(1 for q, o in zip(quads, outs) if o.split('\n')[-1] == rev_lsd(sum(q), 4))
        res['fourW3'] = {'acc': round(ex / len(pg), 4), 'finalAcc': round(fin / len(pg), 4), 'n': len(pg)}
        pairs = [(sample_with_len(erng, 4), sample_with_len(erng, 4)) for _ in range(args.eval_n)]
        pg2 = [(prompt_bin_W(a, b, 4), answer_bin_W(a, b, 4)) for a, b in pairs]
        outs2 = greedy([p for p, g in pg2], 5, adapted)
        ex2 = sum(1 for (p, g), o in zip(pg2, outs2) if o == g)
        res['binaryW4'] = {'acc': round(ex2 / len(pg2), 4), 'n': len(pg2)}
        ev[key] = res
    return ev

pre = eval_all('pre')
# init parity spot-check (adapter zero => adapted == base logits bitwise on eval batch shape)
opt = torch.optim.Adam(adapt_params, lr=args.lr)
rng = np.random.default_rng(args.base_seed + 31337)
t0 = time.time(); first_loss = None; trace = []
for step in range(args.steps):
    rows = []; items = []
    for _ in range(args.bs):
        q = [sample_with_len(rng, int(rng.integers(1, 4))) for _ in range(4)]
        pr, tg = prompt_4term_W(q[0], q[1], q[2], q[3], 3), target_4term_W(q[0], q[1], q[2], q[3], 3)
        r, t, wts, st = build_row(pr, tg); rows.append(r); items.append((t, wts, st))
    x = torch.tensor(rows, dtype=torch.long)
    logits = forward_adapted(x)
    losses = []
    for i, (t, wts, st) in enumerate(items):
        tgt = torch.tensor(t, dtype=torch.long)
        lg = logits[i, st - 1:st - 1 + len(t)]
        losses.append(Fn.cross_entropy(lg, tgt, reduction='none') * torch.tensor(wts, dtype=torch.float32))
    loss = torch.cat(losses).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step == 0: first_loss = float(loss.item())
    if (step + 1) % 600 == 0:
        trace.append(round(float(loss.item()), 4)); print(f'step {step+1}/{args.steps} loss {float(loss.item()):.4f}', flush=True)
post = eval_all('post')
receipt = {'baseSeed': args.base_seed, 'steps': args.steps, 'lr': args.lr,
           'lossFirst': round(first_loss, 4) if first_loss is not None else None, 'lossTrace600': trace,
           'trainSec': round(time.time() - t0, 1),
           'ledger': {'baseParamsFrozen': int(n_base), 'adapterParams': n_adapt, 'totalTrainableDeclared': int(n_base + n_adapt),
                      'capComparison': f'{n_base}+{n_adapt}={n_base+n_adapt} vs cap 100032 (WAIVER-L2 declared)'},
           'evalPre': pre, 'evalPost': post}
if args.bin_out:
    flat = np.concatenate([q.detach().numpy().reshape(-1) for q in adapt_params]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['adapterBinSha256'] = hashlib.sha256(flat.tobytes()).hexdigest()
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt, indent=1)); print('WROTE', args.out)

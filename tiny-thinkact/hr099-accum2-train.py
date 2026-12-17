# hr099-accum2-train.py — two-field connection test (doc76): Field A binary addition <-> Field B ternary accumulator.
# Arms: init from hop7s31 specialist bin (connection) vs fresh (control), BOTH with abacus trace positions.
# Formats: binary pad4 MSD (abacus W4 ids); ternary pad3 trace rev4(P1)+'\n'+rev4(P2) LSD-inside-add.
# Trace posids (significance): operands sigs W-1..0, '+' sig W (W=3 -> 3), '=' W+1 (=4), partial LSD digits
# sig0..3 (units first), '\n' sig5, second partial sig0..3, tail 6...
# Evals: ternary trained (widths<=3), 4-term frozen (widths<=2), binary pad4 RETENTION, width6 frozen.
# --- PURE HELPERS BEGIN (no torch; exercised by live-compiler smoke) ---
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 32
def ids_of(s): return [VOCAB.index(c) for c in s]
def rev_lsd(n, w): return str(n).zfill(w)[::-1]
def prompt_bin(a, b): return f'{a:04d}+{b:04d}='
def answer_bin(a, b): return str(a + b).zfill(5)
def prompt_bin_W(a, b, W): return f'{a:0{W}d}+{b:0{W}d}='
def answer_bin_W(a, b, W): return str(a + b).zfill(W + 1)
def prompt_ter(a, b, c): return f'{a:03d}+{b:03d}+{c:03d}='
def target_ter(a, b, c): return rev_lsd(a + b, 4) + '\n' + rev_lsd(a + b + c, 4)
def prompt_4term(a, b, c, d): return f'{a:02d}+{b:02d}+{c:02d}+{d:02d}='
def target_4term(a, b, c, d):
    p1 = a + b; p2 = p1 + c; p3 = p2 + d
    return rev_lsd(p1, 3) + '\n' + rev_lsd(p2, 3) + '\n' + rev_lsd(p3, 3)
def posids_binary(W):
    sigs = list(range(W - 1, -1, -1))
    ids = sigs + [W] + sigs + [W + 1] + list(range(W, -1, -1)) + list(range(W + 2, L))
    return ids[:L]
def posids_ternary():
    ids = [2,1,0, 3, 2,1,0, 3, 2,1,0, 4, 0,1,2,3, 5, 0,1,2,3] + list(range(6, L))
    return ids[:L]
def posids_4term():
    ids = [1,0, 2, 1,0, 2, 1,0, 2, 1,0, 3, 0,1,2, 4, 0,1,2, 4, 0,1,2] + list(range(5, L))
    return ids[:L]
def sample_with_len(rng, ln):
    lo = 0 if ln == 1 else 10 ** (ln - 1)
    return int(rng.integers(lo, 10 ** ln))
# --- PURE HELPERS END ---
import argparse, json, sys, math, time, hashlib
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--steps', type=int, default=4800)
ap.add_argument('--lr', type=float, default=0.0005)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--uweight', type=float, default=3.0)
ap.add_argument('--eval-n', type=int, default=200)
ap.add_argument('--init-bin', default='')
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
args = ap.parse_args()

def rot(model, a, pos):
    # pos: [L] or [bs, L] long tensor
    n, Hh, _, D = a.shape
    r = a.reshape(n, Hh, L, D // 2, 2)
    e, o = r[..., 0], r[..., 1]
    if pos.dim() == 1:
        cos = model.cosT[0, 0][pos].view(1, 1, L, D // 2); sin = model.sinT[0, 0][pos].view(1, 1, L, D // 2)
    else:
        cos = model.cosT[0, 0][pos].unsqueeze(1); sin = model.sinT[0, 0][pos].unsqueeze(1)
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

POS_BIN4 = torch.tensor(posids_binary(4), dtype=torch.long)
POS_TER = torch.tensor(posids_ternary(), dtype=torch.long)
POS_BIN6 = torch.tensor(posids_binary(6), dtype=torch.long)
POS_4T = torch.tensor(posids_4term(), dtype=torch.long)

def greedy(model, prompts, gen_len, pos):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts); model.eval()
    with torch.no_grad():
        for _ in range(gen_len):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = forward_pos(model, xx, pos)
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
    model.train(); return outs

def build_row(prompt, target):
    row = ids_of(prompt + target); assert len(row) <= L, len(row)
    row = row + [0] * (L - len(row))
    wts = [1.0] * len(target); wts[-1] = args.uweight
    return row, ids_of(target), wts, len(prompt)

torch.manual_seed(args.seed + 777)
model = TinyLM()
init_label = 'fresh'
if args.init_bin:
    model.load_bin(args.init_bin); init_label = args.init_bin
else:
    with torch.no_grad():
        for name, o, i in model.SPEC:
            p = model.p[name]
            if i is None: p.fill_(1.0)
            else: p.normal_(0.0, 0.02)

opt = torch.optim.Adam(list(model.p.values()), lr=args.lr)
rng = np.random.default_rng(args.seed + 31337)
t0 = time.time(); first_loss = None
for step in range(args.steps):
    rows = []; items = []; poss = []
    for _ in range(args.bs):
        if rng.random() < 0.5:
            a = sample_with_len(rng, int(rng.integers(1, 4))); b = sample_with_len(rng, int(rng.integers(1, 4))); c = sample_with_len(rng, int(rng.integers(1, 4)))
            pr, tg, pos = prompt_ter(a, b, c), target_ter(a, b, c), POS_TER
        else:
            a = sample_with_len(rng, int(rng.integers(1, 5))); b = sample_with_len(rng, int(rng.integers(1, 5)))
            pr, tg, pos = prompt_bin(a, b), answer_bin(a, b), POS_BIN4
        r, t, wts, st = build_row(pr, tg); rows.append(r); items.append((t, wts, st)); poss.append(pos)
    x = torch.tensor(rows, dtype=torch.long)
    pos_b = torch.stack(poss)
    logits = forward_pos(model, x, pos_b)
    losses = []
    for i, (t, wts, st) in enumerate(items):
        tgt = torch.tensor(t, dtype=torch.long)
        lg = logits[i, st - 1:st - 1 + len(t)]
        losses.append(Fn.cross_entropy(lg, tgt, reduction='none') * torch.tensor(wts, dtype=torch.float32))
    loss = torch.cat(losses).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step == 0: first_loss = float(loss.item())
    if (step + 1) % 600 == 0: print(f'step {step+1}/{args.steps} loss {float(loss.item()):.4f}', flush=True)
train_sec = round(time.time() - t0, 1)

erng = np.random.default_rng(626000 + args.seed % 1000)
ev = {}
res = {}
for (la, lb, lc) in [(3, 3, 3), (2, 2, 2), (3, 1, 1), (1, 3, 2), (3, 3, 1)]:
    triples = [(sample_with_len(erng, la), sample_with_len(erng, lb), sample_with_len(erng, lc)) for _ in range(args.eval_n)]
    outs = []
    for s in range(0, len(triples), 256):
        outs += greedy(model, [prompt_ter(*t) for t in triples[s:s+256]], 9, POS_TER)
    ex = sum(1 for t, o in zip(triples, outs) if o == target_ter(*t))
    fin = sum(1 for t, o in zip(triples, outs) if o.split('\n')[-1] == rev_lsd(sum(t), 4))
    res[f'{la}x{lb}x{lc}'] = {'exact': ex, 'n': len(triples), 'acc': round(ex / len(triples), 4), 'finalAcc': round(fin / len(triples), 4)}
ev['ternaryTrained'] = res
res = {}
for lens in [(2, 2, 2, 2), (1, 2, 1, 2), (2, 1, 2, 1)]:
    quads = [tuple(sample_with_len(erng, ln) for ln in lens) for _ in range(args.eval_n)]
    outs = []
    for s in range(0, len(quads), 256):
        outs += greedy(model, [prompt_4term(*q) for q in quads[s:s+256]], 11, POS_4T)
    ex = sum(1 for q, o in zip(quads, outs) if o == target_4term(*q))
    fin = sum(1 for q, o in zip(quads, outs) if o.split('\n')[-1] == rev_lsd(sum(q), 3))
    res['x'.join(map(str, lens))] = {'exact': ex, 'n': len(quads), 'acc': round(ex / len(quads), 4), 'finalAcc': round(fin / len(quads), 4)}
ev['fourTermFrozen'] = res
for tier_name, W, pos, cells in [('binaryPad4Retention', 4, POS_BIN4, [(4, 4), (2, 2), (1, 4), (4, 1)]), ('width6Frozen', 6, POS_BIN6, [(6, 6), (6, 1), (1, 6)])]:
    res = {}
    for (la, lb) in cells:
        pairs = [(sample_with_len(erng, la), sample_with_len(erng, lb)) for _ in range(args.eval_n)]
        outs = []
        for s in range(0, len(pairs), 256):
            outs += greedy(model, [prompt_bin_W(a, b, W) for a, b in pairs[s:s+256]], W + 1, pos)
        ex = sum(1 for (a, b), o in zip(pairs, outs) if o == answer_bin_W(a, b, W))
        res[f'{la}x{lb}'] = {'exact': ex, 'n': len(pairs), 'acc': round(ex / len(pairs), 4)}
    ev[tier_name] = res

receipt = {'seed': args.seed, 'steps': args.steps, 'lr': args.lr, 'draws': int(args.steps * args.bs),
           'initBin': init_label, 'lossFirst': round(first_loss, 4) if first_loss is not None else None,
           'trainSec': train_sec, 'eval': ev}
if args.bin_out:
    flat = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest(); receipt['binFloats'] = int(flat.size)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps({'seed': args.seed, 'initBin': init_label, 'evalAcc': {k: {c: v['acc'] for c, v in tier.items()} for k, tier in ev.items()}}, indent=1))
print('WROTE', args.out)

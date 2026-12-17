# hr106-m6-train.py (derived hr096: M6 staged composition; stage=copy pairwise-accumulator trace emission, stage=pure ternary-only) — I1 pairwise accumulator trace (doc69 I1, doc74).
# Binary rehearsal: pad4 MSD plain 'AAAA+BBBB=SSSSS' (champion format).
# Ternary trace (pad3): 'AAA+BBB+CCC=' + rev4(A+B) + '\n' + rev4(A+B+C), rev = LSD emission.
# Positions: normal sequential (one ingredient at a time). Endpoints in-script:
# trained ternary (widths<=3), frozen 4-term (widths<=2, pad2 trace), frozen width5 binary, binary sanity.
# --- PURE HELPERS BEGIN (no torch; exercised by live-compiler smoke) ---
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 48
def ids_of(s): return [VOCAB.index(c) for c in s]
def rev_lsd(n, w): return str(n).zfill(w)[::-1]
def prompt_bin(a, b): return f'{a:04d}+{b:04d}='
def answer_bin(a, b): return str(a + b).zfill(5)
def prompt_ter(a, b, c): return f'{a:03d}+{b:03d}+{c:03d}='
def target_ter(a, b, c): return rev_lsd(a + b, 4) + '\n' + rev_lsd(a + b + c, 4)
def prompt_4term(a, b, c, d): return f'{a:02d}+{b:02d}+{c:02d}+{d:02d}='
def target_4term(a, b, c, d):
    p1 = a + b; p2 = p1 + c; p3 = p2 + d
    return rev_lsd(p1, 3) + '\n' + rev_lsd(p2, 3) + '\n' + rev_lsd(p3, 3)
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
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--steps', type=int, default=4800)
ap.add_argument('--lr', type=float, default=0.001)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--uweight', type=float, default=3.0)
ap.add_argument('--eval-n', type=int, default=200)
ap.add_argument('--init-bin', default='')
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
ap.add_argument('--stage', required=True, choices=['copy', 'pure', 'four', 'mix'])
args = ap.parse_args()

def forward_normal(model, t):
    return model.forward(t)

def greedy(model, prompts, gen_len):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts); model.eval()
    with torch.no_grad():
        for _ in range(gen_len):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = forward_normal(model, xx)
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
    rows = []; items = []
    for _ in range(args.bs):
        if args.stage == 'copy':
            a = sample_with_len(rng, int(rng.integers(1, 4))); b = sample_with_len(rng, int(rng.integers(1, 4)))
            pr, tg = f'{a:03d}+{b:03d}=', rev_lsd(a + b, 4)
        elif args.stage == 'pure':
            a = sample_with_len(rng, int(rng.integers(1, 4))); b = sample_with_len(rng, int(rng.integers(1, 4))); c = sample_with_len(rng, int(rng.integers(1, 4)))
            pr, tg = prompt_ter(a, b, c), target_ter(a, b, c)
        elif args.stage == 'four':
            q = [sample_with_len(rng, int(rng.integers(1, 4))) for _ in range(4)]
            pr, tg = prompt_4term_W(q[0], q[1], q[2], q[3], 3), target_4term_W(q[0], q[1], q[2], q[3], 3)
        else:
            u = rng.random()
            if u < 0.25:
                a = sample_with_len(rng, int(rng.integers(1, 5))); b = sample_with_len(rng, int(rng.integers(1, 5)))
                pr, tg = prompt_bin_W(a, b, 4), answer_bin_W(a, b, 4)
            elif u < 0.75:
                a = sample_with_len(rng, int(rng.integers(1, 4))); b = sample_with_len(rng, int(rng.integers(1, 4))); c = sample_with_len(rng, int(rng.integers(1, 4)))
                pr, tg = prompt_ter(a, b, c), target_ter(a, b, c)
            else:
                q = [sample_with_len(rng, int(rng.integers(1, 3))) for _ in range(4)]
                pr, tg = prompt_4term_W(q[0], q[1], q[2], q[3], 2), target_4term_W(q[0], q[1], q[2], q[3], 2)
        r, t, wts, st = build_row(pr, tg); rows.append(r); items.append((t, wts, st))
    x = torch.tensor(rows, dtype=torch.long)
    logits = forward_normal(model, x)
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

def eval_gen(prompts_golds, gen_len):
    outs = []
    ps = [p for p, g, gen_len2 in prompts_golds]
    outs = greedy(model, ps, gen_len)
    ex = 0; seg_ok = []
    for (p, g, gl), o in zip(prompts_golds, outs):
        ex += 1 if o == g else 0
    return ex, outs

erng = np.random.default_rng(616000 + args.seed % 1000)
ev = {}
# trained ternary (widths<=3): exact + final-segment exact
cells = [(3, 3, 3), (2, 2, 2), (3, 1, 1), (1, 3, 2), (3, 3, 1)]
res = {}
for (la, lb, lc) in cells:
    triples = [(sample_with_len(erng, la), sample_with_len(erng, lb), sample_with_len(erng, lc)) for _ in range(args.eval_n)]
    pg = [(prompt_ter(a, b, c), target_ter(a, b, c), 9) for a, b, c in triples]
    ex, outs = eval_gen(pg, 9)
    fin = sum(1 for (a, b, c), o in zip(triples, outs) if o.split('\n')[-1] == rev_lsd(a + b + c, 4))
    res[f'{la}x{lb}x{lc}'] = {'exact': ex, 'n': len(triples), 'acc': round(ex / len(triples), 4), 'finalAcc': round(fin / len(triples), 4)}
ev['ternaryTrained'] = res
# frozen 4-term (widths<=2)
res = {}
for lens in [(2, 2, 2, 2), (1, 2, 1, 2), (2, 1, 2, 1)]:
    quads = [tuple(sample_with_len(erng, ln) for ln in lens) for _ in range(args.eval_n)]
    pg = [(prompt_4term(*q), target_4term(*q), 11) for q in quads]
    ex, outs = eval_gen(pg, 11)
    fin = sum(1 for q, o in zip(quads, outs) if o.split('\n')[-1] == rev_lsd(sum(q), 3))
    res['x'.join(map(str, lens))] = {'exact': ex, 'n': len(quads), 'acc': round(ex / len(quads), 4), 'finalAcc': round(fin / len(quads), 4)}
ev['fourTermFrozen'] = res
# frozen width5 binary (pad5 MSD plain, normal positions)
res = {}
for (la, lb) in [(5, 5), (5, 1), (1, 5), (5, 3)]:
    pairs = [(sample_with_len(erng, la), sample_with_len(erng, lb)) for _ in range(args.eval_n)]
    pg = [(prompt_bin_W(a, b, 5), answer_bin_W(a, b, 5), 6) for a, b in pairs]
    ex, outs = eval_gen(pg, 6)
    res[f'{la}x{lb}'] = {'exact': ex, 'n': len(pairs), 'acc': round(ex / len(pairs), 4)}
ev['width5Frozen'] = res
# binary pad4 sanity
res = {}
for (la, lb) in [(4, 4), (2, 2), (1, 4), (4, 1)]:
    pairs = [(sample_with_len(erng, la), sample_with_len(erng, lb)) for _ in range(args.eval_n)]
    pg = [(prompt_bin(a, b), answer_bin(a, b), 5) for a, b in pairs]
    ex, outs = eval_gen(pg, 5)
    res[f'{la}x{lb}'] = {'exact': ex, 'n': len(pairs), 'acc': round(ex / len(pairs), 4)}
ev['binaryPad4'] = res

# 4-term by width (mix: W2 trained / W3 frozen; four: W3 trained / W4 frozen)
for _W in ([2, 3] if args.stage == 'mix' else [3, 4]):
    res = {}
    for lens in [(_W, _W, _W, _W), (_W, _W, 1, 1), (1, _W, 1, _W)]:
        quads = [tuple(sample_with_len(erng, ln) for ln in lens) for _ in range(args.eval_n)]
        pg = [(prompt_4term_W(*q, _W), target_4term_W(*q, _W), 3 * (_W + 1) + 2) for q in quads]
        ex, outs = eval_gen(pg, 3 * (_W + 1) + 2)
        fin = sum(1 for q, o in zip(quads, outs) if o.split('\n')[-1] == rev_lsd(sum(q), _W + 1))
        res['x'.join(map(str, lens))] = {'exact': ex, 'n': len(quads), 'acc': round(ex / len(quads), 4), 'finalAcc': round(fin / len(quads), 4)}
    ev[f'fourTermW{_W}'] = res
receipt = {'seed': args.seed, 'steps': args.steps, 'lr': args.lr, 'draws': int(args.steps * args.bs),
           'stage': args.stage, 'initBin': init_label, 'lossFirst': round(first_loss, 4) if first_loss is not None else None,
           'trainSec': train_sec, 'eval': ev}
if args.bin_out:
    flat = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest(); receipt['binFloats'] = int(flat.size)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps({'seed': args.seed, 'evalAcc': {k: {c: v['acc'] for c, v in tier.items()} for k, tier in ev.items()}}, indent=1))
print('WROTE', args.out)

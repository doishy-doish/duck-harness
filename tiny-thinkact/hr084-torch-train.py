# hr084-torch-train.py — Stage-1b test-out trainer (torch). Arms: a1 control (answer CE), i1 (per-digit aux: units-weighted CE x3), i2 (B1 full-trace CE).
# Paired design: identical init + identical pre-generated draw indices across arms per seed. Init: parent (SPEC-converted thinkact GGUF, sha-pinned) or fresh paired.
import argparse, hashlib, json, sys, time
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--arm', required=True, choices=['a1', 'i1', 'i2'])
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--steps', type=int, default=2400)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--lr', type=float, default=0.001)
ap.add_argument('--stream', default='tiny-thinkact/hr083-stream.json')
ap.add_argument('--primary', default='tiny-thinkact/hr081-primary.json')
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
ap.add_argument('--init', default='fresh', choices=['fresh', 'parent'])
ap.add_argument('--parent-bin', default='tiny-thinkact/parent-spec.bin')
args = ap.parse_args()

VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
V, L = 13, 32
def ids_of(s):
    return [VOCAB.index(c) for c in s]
def prompt_of(a, b):
    return str(a).zfill(2) + '+' + str(b).zfill(2) + '='
def answer_of(a, b):
    return str(a + b).zfill(3)
def trace_of(a, b):
    c = 0; out = ''
    x, y = a, b
    for _ in range(2):
        s = (x % 10) + (y % 10) + c
        out += str(s % 10) + str(1 if s >= 10 else 0)  # B1 interleaved (digit, carry-out)
        c = 1 if s >= 10 else 0
        x //= 10; y //= 10
    return out  # [o0, c1, o1, c2]

stream = json.load(open(args.stream))
pairs = [(int(x['a']), int(x['b'])) for x in stream]
rng = np.random.default_rng(args.seed)
draws = rng.integers(0, len(pairs), size=(args.steps, args.bs))

def build_row(a, b):
    if args.arm == 'i2':
        s = prompt_of(a, b) + trace_of(a, b) + '=' + answer_of(a, b)
        tgt_start = len(prompt_of(a, b))  # first predicted char index in s
    else:
        s = prompt_of(a, b) + answer_of(a, b)
        tgt_start = len(prompt_of(a, b))
    row = ids_of(s)
    row = row + [0] * (L - len(row))
    targets = ids_of(s[tgt_start:])
    return row, targets, tgt_start

torch.manual_seed(args.seed)
model = TinyLM()
parent_bin_sha = None
if args.init == 'parent':
    parent_bin_sha = hashlib.sha256(open(args.parent_bin, 'rb').read()).hexdigest()
    assert parent_bin_sha == '30c89ac2e2e1d3dda9fdfa544e100a3414ffc15925359f7c2f3c4da6e649acfd', f'parent bin sha {parent_bin_sha}'
    model.load_bin(args.parent_bin)
    init_label = 'parent-spec-thinkact-gguf8edc86a2'
else:
    with torch.no_grad():
        for name, o, i in model.SPEC:
            p = model.p[name]
            if i is None:
                p.fill_(1.0)
            else:
                p.normal_(0.0, 0.02)
    init_label = 'fresh-paired-seed-normal0.02-ln1'
opt = torch.optim.Adam(model.parameters() if False else list(model.p.values()), lr=args.lr)

def loss_weights(ntg):
    if args.arm == 'i1':
        w = [1.0] * ntg; w[-1] = 3.0
        return torch.tensor(w)
    return torch.ones(ntg)

t0 = time.time()
first_loss = None
for step in range(args.steps):
    rows = []; tgt_rows = []; starts = None
    for idx in draws[step]:
        a, b = pairs[int(idx)]
        r, tg, st = build_row(a, b)
        rows.append(r); tgt_rows.append(tg); starts = st
    x = torch.tensor(rows, dtype=torch.long)
    logits = model(x)
    ntg = len(tgt_rows[0])
    w = loss_weights(ntg)
    tgt_t = torch.tensor(tgt_rows, dtype=torch.long)  # [bs, ntg] per-row targets
    losses = []
    for k in range(ntg):
        pos = starts + k - 1
        losses.append(Fn.cross_entropy(logits[:, pos], tgt_t[:, k]))
    loss = (torch.stack(losses) * w).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step == 0: first_loss = float(loss.item())
    if (step + 1) % 600 == 0:
        print(f'step {step+1}/{args.steps} loss {float(loss.item()):.4f} elapsed {time.time()-t0:.1f}s', flush=True)
train_sec = time.time() - t0
last_loss = float(loss.item())

# ---- greedy eval on primary (oriented pairs as stored) ----
prim = json.load(open(args.primary))
items = [(int(x[0]), int(x[1])) for x in prim if isinstance(x, list) and len(x) == 2]
model.eval()
def greedy(prompts, width):
    seqs = [ids_of(p) for p in prompts]
    outs = [''] * len(prompts)
    with torch.no_grad():
        for s in range(width):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = model(xx)
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item())
                outs[i] += VOCAB[k]; sq.append(k)
    return outs

def cell_of(a, b):
    uc = 1 if (a % 10) + (b % 10) >= 10 else 0
    tc = 1 if (a // 10) % 10 + (b // 10) % 10 + uc >= 10 else 0
    return f"{uc}{tc}{1 if a + b >= 100 else 0}"

cells = {}
tot = 0; exact_n = 0
with torch.no_grad():
    outs_all = []
    CH = 512
    width = 8 if args.arm == 'i2' else 3
    for s in range(0, len(items), CH):
        chunk = items[s:s+CH]
        outs_all += greedy([prompt_of(a, b) for a, b in chunk], width)
for (a, b), out_s in zip(items, outs_all):
    gold = answer_of(a, b)
    if args.arm == 'i2':
        pred = out_s[5:] if len(out_s) >= 8 and out_s[4] == '=' else ''
    else:
        pred = out_s
    tot += 1; ex = 1 if pred == gold else 0; exact_n += ex
    c = cells.setdefault(cell_of(a, b), [0, 0]); c[0] += ex; c[1] += 1
eval_sec = time.time() - t0 - train_sec

receipt = {'arm': args.arm, 'seed': args.seed, 'steps': args.steps, 'bs': args.bs, 'lr': args.lr,
           'init': init_label, 'parentBinSha256': parent_bin_sha, 'draws': int(args.steps * args.bs),
           'trainSec': round(train_sec, 2), 'drawsPerSec': round(args.steps * args.bs / train_sec, 2),
           'lossFirst': round(first_loss, 4), 'lossLast': round(last_loss, 4),
           'evalExact': exact_n, 'evalN': tot, 'evalAcc': round(exact_n / tot, 4) if tot else 0,
           'cells': {k: {'exact': v[0], 'n': v[1], 'acc': round(v[0] / v[1], 4)} for k, v in sorted(cells.items())},
           'evalSec': round(eval_sec, 2)}
if args.bin_out:
    flat = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest()
    receipt['binFloats'] = int(flat.size)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

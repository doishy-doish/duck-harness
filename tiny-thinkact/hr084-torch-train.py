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
ap.add_argument('--arm', required=True, choices=['a1', 'i1', 'i2', 'c1', 'c2', 'i3'])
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
ap.add_argument('--compile', type=int, default=0)
ap.add_argument('--uweight', type=float, default=3.0)
ap.add_argument('--ordered-pool', action='store_true', help='draw oriented pairs uniformly from all 100x100 ordered pairs excl. primary oriented set (swap augmentation arm B)')
ap.add_argument('--ckpt-eval', default='', help='comma steps e.g. 100,300,600,1200,2400 for per-digit primary curve (silent arms)')
ap.add_argument('--lsd-first', action='store_true', help='emit answer units-first (reversed digit order); silent arms only')
ap.add_argument('--frozen-unseen', type=int, default=0, help='N oriented pairs (seeded 424242, excl primary) withheld from ordered pool as frozen unseen test')
args = ap.parse_args()

VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
V, L = 13, 32
def ids_of(s):
    return [VOCAB.index(c) for c in s]
def prompt_of(a, b):
    return str(a).zfill(2) + '+' + str(b).zfill(2) + '='
def answer_of(a, b):
    s = str(a + b).zfill(3)
    return s[::-1] if args.lsd_first else s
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
prim_early = json.load(open(args.primary))
prim_items = [(int(x[0]), int(x[1])) for x in prim_early if isinstance(x, list) and len(x) == 2]
assert len(prim_items) > 1000, f'primary parse failed: {len(prim_items)}'
frozen_unseen_pairs = []
if args.ordered_pool:
    assert args.arm not in ('i2', 'i3') or not args.lsd_first, 'lsd-first is silent-arm only'
    excl = set(prim_items)
    all_pairs = [(a, b) for a in range(100) for b in range(100) if (a, b) not in excl]
    if args.frozen_unseen > 0:
        frng = np.random.default_rng(424242)
        fidx = frng.choice(len(all_pairs), size=args.frozen_unseen, replace=False)
        fset = set(int(i) for i in fidx)
        frozen_unseen_pairs = [all_pairs[int(i)] for i in sorted(fset)]
        pairs = [p for j, p in enumerate(all_pairs) if j not in fset]
    else:
        pairs = all_pairs
    assert len(pairs) == 10000 - len(excl) - len(frozen_unseen_pairs), f'ordered pool size {len(pairs)}'
rng = np.random.default_rng(args.seed)
draws = rng.integers(0, len(pairs), size=(args.steps, args.bs))
exposure = np.bincount(draws.ravel(), minlength=len(pairs))
distinct_seen = int((exposure > 0).sum())

def build_row(a, b):
    if args.arm in ('i2', 'i3'):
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
compiled_flag = False
if args.compile:
    try:
        model = torch.compile(model)
        compiled_flag = True
    except Exception as e:
        print(f'torch.compile unavailable: {e}', flush=True)

# ---- curriculum (c1) machinery + probe helper (doc42) ----
def greedy_outs(prompts, width):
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

cur = None
if args.arm in ('c1', 'c2'):
    def cell_of_pair(a, b):
        uc = 1 if (a % 10) + (b % 10) >= 10 else 0
        tc = 1 if (a // 10) % 10 + (b // 10) % 10 + uc >= 10 else 0
        return f"{uc}{tc}{1 if a + b >= 100 else 0}"
    pools = {}
    for pi, (a, b) in enumerate(pairs): pools.setdefault(cell_of_pair(a, b), []).append(pi)
    prng = np.random.default_rng(args.seed + 777)
    probes = {c: [pool[int(i)] for i in prng.choice(len(pool), size=min(200, len(pool)), replace=False)] for c, pool in pools.items()}
    def probe_acc(cell):
        items_p = [pairs[i] for i in probes[cell]]
        outs = greedy_outs([prompt_of(a, b) for a, b in items_p], 3)
        ok = sum(1 for (a, b), o in zip(items_p, outs) if o == answer_of(a, b))
        return ok / len(items_p)
    cur = {'stage': 0, 'stage_start': 0, 'log': [], 'rng': np.random.default_rng(args.seed + 999983),
           'cells': ['000', '100', '011', '111'], 'gates': [0.90, 0.85, 0.85, 0.70], 'budgets': [500, 500, 600, 800],
           'acc': {}, 'last_probe_step': -1}
    cur['acc']['000'] = probe_acc('000')
    cur['log'].append({'stage': 0, 'cell': '000', 'startStep': 0, 'probeAtStart': round(cur['acc']['000'], 4)})

def curriculum_next(step):
    st = cur['stage']
    if st < 4 and step > cur['stage_start'] and step % 150 == 0:
        cell = cur['cells'][st]
        acc = probe_acc(cell); cur['acc'][cell] = acc
        if acc >= cur['gates'][st] or (step - cur['stage_start']) >= cur['budgets'][st]:
            cur['log'].append({'stage': st, 'cell': cell, 'endStep': step, 'probeAcc': round(acc, 4), 'gate': cur['gates'][st], 'advancedBy': 'gate' if acc >= cur['gates'][st] else 'budget'})
            cur['stage'] += 1; cur['stage_start'] = step
            if cur['stage'] == 4:
                for c in cur['cells']: cur['acc'][c] = probe_acc(c)
                cur['log'].append({'stage': 4, 'cell': 'mixed', 'startStep': step, 'accAtEntry': {c: round(cur['acc'][c], 4) for c in cur['cells']}})
            st = cur['stage']
    if st < 4:
        pool = pools[cur['cells'][st]]
        if args.arm == 'c2':
            # 75% current stage + 25% rehearsal across all cells (anti-forgetting)
            n_stage = int(round(0.75 * args.bs))
            idxs = [pool[int(i)] for i in cur['rng'].integers(0, len(pool), size=n_stage)]
            for _ in range(args.bs - n_stage):
                c = cur['cells'][int(cur['rng'].integers(0, 4))]
                idxs.append(pools[c][int(cur['rng'].integers(0, len(pools[c])))])
            return idxs
        return [pool[int(i)] for i in cur['rng'].integers(0, len(pool), size=args.bs)]
    if step - cur['last_probe_step'] >= 200 and step > cur['stage_start']:
        for c in cur['cells']: cur['acc'][c] = probe_acc(c)
        cur['last_probe_step'] = step
    w = np.array([1.05 - cur['acc'].get(c, 0.5) for c in cur['cells']], dtype=float); w = w / w.sum()
    chosen = cur['rng'].choice(4, size=args.bs, p=w)
    return [pools[cur['cells'][int(ci)]][int(cur['rng'].integers(0, len(pools[cur['cells'][int(ci)]])))] for ci in chosen]

def loss_weights(ntg):
    if args.arm in ('i1', 'c2', 'i3'):
        w = [1.0] * ntg; w[0 if args.lsd_first else -1] = args.uweight
        return torch.tensor(w)
    return torch.ones(ntg)

ckpt_steps = [int(x) for x in args.ckpt_eval.split(',') if x.strip()] if args.ckpt_eval else []
ckpt_curve = []
def eval_curve_at(step_done):
    model.eval()
    per_digit = [0, 0, 0]; exact_n = 0; tot = 0
    joint = {'u_t': [[0, 0], [0, 0]], 't_h': [[0, 0], [0, 0]]}
    with torch.no_grad():
        for s in range(0, len(prim_items), 512):
            chunk = prim_items[s:s+512]
            seqs = [ids_of(prompt_of(a, b)) for a, b in chunk]
            outs = [''] * len(chunk)
            for _ in range(3):
                xx = torch.zeros(len(seqs), L, dtype=torch.long)
                for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
                logits = model(xx)
                for i, sq in enumerate(seqs):
                    k = int(torch.argmax(logits[i, len(sq) - 1]).item())
                    outs[i] += VOCAB[k]; sq.append(k)
            for (a, b), pred in zip(chunk, outs):
                gold = answer_of(a, b); tot += 1
                if pred == gold: exact_n += 1
                dig = [(d < len(pred) and pred[d] == gold[d]) for d in range(3)]
                # digitOrder: MSD-first indices [H,T,U]; LSD-first [U,T,H]. Map to (U,T,H) correctness:
                u_ok, t_ok, h_ok = (dig[2], dig[1], dig[0]) if not args.lsd_first else (dig[0], dig[1], dig[2])
                joint['u_t'][u_ok][t_ok] += 1; joint['t_h'][t_ok][h_ok] += 1
                for d in range(3):
                    if dig[d]: per_digit[d] += 1
    model.train()
    def cond_gap(tab):
        # P(second|first correct) - P(second|first wrong), percent
        a, b, c, d = tab[1][1], tab[1][0], tab[0][1], tab[0][0]
        if a + b == 0 or c + d == 0: return None
        return round(100.0 * (a / (a + b) - c / (c + d)), 2)
    rec = {'step': step_done, 'exactPct': round(100.0 * exact_n / tot, 2), 'perDigitPctHTU': [round(100.0 * v / tot, 2) for v in per_digit], 'n': tot,
           'condGapT_given_U_pp': cond_gap(joint['u_t']), 'condGapH_given_T_pp': cond_gap(joint['t_h'])}
    ckpt_curve.append(rec); print('CKPT', json.dumps(rec), flush=True)
    return rec

t0 = time.time()
first_loss = None
for step in range(args.steps):
    rows = []; tgt_rows = []; starts = None
    batch_idx = curriculum_next(step) if args.arm in ('c1', 'c2') else draws[step]
    for idx in batch_idx:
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
    if (step + 1) in ckpt_steps and args.arm not in ('i2', 'i3'):
        eval_curve_at(step + 1)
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
    width = 8 if args.arm in ('i2', 'i3') else 3
    for s in range(0, len(items), CH):
        chunk = items[s:s+CH]
        outs_all += greedy([prompt_of(a, b) for a, b in chunk], width)
for (a, b), out_s in zip(items, outs_all):
    gold = answer_of(a, b)
    if args.arm in ('i2', 'i3'):
        pred = out_s[5:] if len(out_s) >= 8 and out_s[4] == '=' else ''
    else:
        pred = out_s
    tot += 1; ex = 1 if pred == gold else 0; exact_n += ex
    c = cells.setdefault(cell_of(a, b), [0, 0]); c[0] += ex; c[1] += 1
eval_sec = time.time() - t0 - train_sec

# per-digit greedy + gold-prefix TF-units (all arms; i2 TF-units skipped)
per_digit = [0, 0, 0]
for (a, b), out_s in zip(items, outs_all):
    gold = answer_of(a, b)
    pred = out_s[5:] if (args.arm in ('i2', 'i3') and len(out_s) >= 8 and out_s[4] == '=') else out_s
    for d in range(3):
        if d < len(pred) and pred[d] == gold[d]: per_digit[d] += 1
tf_units_pct = None
if args.arm not in ('i2', 'i3'):
    ok_u = 0
    with torch.no_grad():
        for s in range(0, len(items), 512):
            chunk = items[s:s+512]
            seqs = [ids_of(prompt_of(a, b) + ('' if args.lsd_first else answer_of(a, b)[:2])) for a, b in chunk]
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = model(xx)
            for i, (a, b) in enumerate(chunk):
                k = int(torch.argmax(logits[i, 5 if args.lsd_first else 7]).item())
                if VOCAB[k] == answer_of(a, b)[0 if args.lsd_first else 2]: ok_u += 1
    tf_units_pct = round(100.0 * ok_u / len(items), 2)
per_digit_pct = [round(100.0 * v / len(items), 2) for v in per_digit]

receipt = {'arm': args.arm, 'seed': args.seed, 'steps': args.steps, 'bs': args.bs, 'lr': args.lr,
           'init': init_label, 'parentBinSha256': parent_bin_sha, 'draws': int(args.steps * args.bs),
           'trainSec': round(train_sec, 2), 'drawsPerSec': round(args.steps * args.bs / train_sec, 2),
           'lossFirst': round(first_loss, 4), 'lossLast': round(last_loss, 4),
           'evalExact': exact_n, 'evalN': tot, 'evalAcc': round(exact_n / tot, 4) if tot else 0,
           'cells': {k: {'exact': v[0], 'n': v[1], 'acc': round(v[0] / v[1], 4)} for k, v in sorted(cells.items())},
           'evalSec': round(eval_sec, 2), 'perDigitPctHTU': per_digit_pct, 'tfUnitsGoldPct': tf_units_pct,
           'curriculum': (cur['log'] if cur else None), 'compile': compiled_flag, 'uweight': args.uweight,
           'orderedPool': bool(args.ordered_pool), 'poolSize': len(pairs), 'ckptCurve': ckpt_curve,
           'lsdFirst': bool(args.lsd_first), 'digitOrder': ('LSD-first' if args.lsd_first else 'MSD-first'),
           'frozenUnseen': [[a, b] for a, b in frozen_unseen_pairs], 'distinctPairsSeen': distinct_seen}
if args.bin_out:
    flat = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest()
    receipt['binFloats'] = int(flat.size)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

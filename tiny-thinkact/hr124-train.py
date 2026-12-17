# hr124-train.py (derived hr123-train.py) — loop Round 4 distill arm (doc124).
# Arm stagedistill: phase1 pure ternary (steps/2) -> M1 snapshot + teacher = frozen phase1 model;
# phase2 batches 12 four + 4 ternary per 16 (73/27): loss = CE(all) + alpha * KL(teacher||student)
# on ternary target positions (temperature 1). --distill-alpha default 1.0. Ledger: teacher frozen
# +100,032 runtime params (not trainable), recorded in receipt. All else = hr123 (bugfix included).
# FIX vs hr122: M1 snapshot exact comparator was o == prompt+target (never true, 21 vs 9 chars);
# now o == target_ter only. All snapshot acc values before this fix are invalid (finalAcc was correct).
# Additions: arm jointshuf (joint shares, binary labels shuffled - Haiku R55 lethal test);
# arm jointpc (PCGrad gradient-conflict mitigation, sub-batches 3bin/5tern/8four - Luna R55). All else = hr121.
# Additions: arms ternpure (100% ternary single-stage) / ternbin (80% ternary + 20% binary);
# --no-opt-reset flag (staged arm keeps Adam state across phase switch). All else = hr116.
# Changes vs hr113: (1) --replay-ternary-share (phase2 ternary dose, default 0.10; hr116 uses 0.27 derived doc116 s5);
# (2) loss trace every 100 steps (receipt lossTrace100); (3) M1 phase-boundary snapshot at staged/replay switch:
# ternary 3x3x3 eval (n=100) + phase1 bin saved next to --bin-out; receipt phase1Eval. All else identical to hr113.
# Arms (fresh seeds, matched total draws = steps*bs):
#  joint   : single-stage mix 20% binW4 / 30% ternary / 50% fourW3  (retention-ratio baseline)
#  staged  : phase1 pure ternary (steps/2) -> phase2 fourW3 only (steps/2), optimizer reset at switch (mirrors banked init-bin chain)
#  replay  : staged, but phase2 batches = 80% fourW3 + 10% binW4 + 10% ternary (K2; Haiku R52 10-20% old)
#  mixu    : hr110 mix uniform (25% binW4 / 50% ternary / 25% fourW2)
#  mixb    : mixu proportions/lengths, operands carry-balanced by rejection (guarded: holdout arity classes stay out of BOTH arms)
# Falsifiers (Luna R53 adopted): replay confirm = retention >=85% of same-seed joint AND >=10pp over staged-ctrl; kill = <5pp gain both seeds.
# Sampler confirm = frozen arity (fourTermFrozen/fourTermW3) >=50% and >=10pp over mixu; kill <5pp both seeds.
# --- PURE HELPERS BEGIN (no torch) ---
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
def carry_count(vals):
    # total carry-out positions across cumulative pairwise sums (digit positions <13)
    tot = 0; s = 0
    for v in vals:
        carry = 0; x = s; y = v
        while x > 0 or y > 0 or carry:
            if x % 10 + y % 10 + carry >= 10: tot += 1
            carry = 1 if x % 10 + y % 10 + carry >= 10 else 0
            x //= 10; y //= 10
        s += v
    return tot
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
ap.add_argument('--arm', required=True, choices=['joint', 'staged', 'replay', 'mixu', 'mixb', 'ternpure', 'ternbin', 'jointshuf', 'jointpc', 'stagedistill'])
ap.add_argument('--steps', type=int, default=4800)
ap.add_argument('--lr', type=float, default=0.001)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--uweight', type=float, default=3.0)
ap.add_argument('--eval-n', type=int, default=200)
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
ap.add_argument('--replay-ternary-share', type=float, default=0.10)
ap.add_argument('--no-opt-reset', action='store_true')
ap.add_argument('--distill-alpha', type=float, default=1.0)
args = ap.parse_args()

def greedy(model, prompts, gen_len):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts); model.eval()
    with torch.no_grad():
        for _ in range(gen_len):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = model.forward(xx)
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
with torch.no_grad():
    for name, o, i in model.SPEC:
        p = model.p[name]
        if i is None: p.fill_(1.0)
        else: p.normal_(0.0, 0.02)
n_params = sum(o * (i if i is not None else 1) for _, o, i in model.SPEC)
rng = np.random.default_rng(args.seed + 31337)
bal_bucket = [0]
def draw_balanced(draw_fn, max_bucket):
    # rejection-sample operand tuple until carry_count == target bucket (round-robin), fallback after 80 tries
    for _try in range(80):
        vals = draw_fn()
        if carry_count(vals) == bal_bucket[0]:
            bal_bucket[0] = (bal_bucket[0] + 1) % (max_bucket + 1)
            return vals
    return vals

def item_binary(W, balanced):
    if balanced:
        a, b = draw_balanced(lambda: (sample_with_len(rng, int(rng.integers(1, W + 1))), sample_with_len(rng, int(rng.integers(1, W + 1)))), W)
    else:
        a = sample_with_len(rng, int(rng.integers(1, W + 1))); b = sample_with_len(rng, int(rng.integers(1, W + 1)))
    return prompt_bin_W(a, b, W), answer_bin_W(a, b, W)
def item_binary_shuf():
    a = sample_with_len(rng, int(rng.integers(1, 5))); b = sample_with_len(rng, int(rng.integers(1, 5)))
    a2 = sample_with_len(rng, int(rng.integers(1, 5))); b2 = sample_with_len(rng, int(rng.integers(1, 5)))
    return prompt_bin_W(a, b, 4), answer_bin_W(a2, b2, 4)
def item_ternary(balanced):
    if balanced:
        a, b, c = draw_balanced(lambda: tuple(sample_with_len(rng, int(rng.integers(1, 4))) for _ in range(3)), 4)
    else:
        a = sample_with_len(rng, int(rng.integers(1, 4))); b = sample_with_len(rng, int(rng.integers(1, 4))); c = sample_with_len(rng, int(rng.integers(1, 4)))
    return prompt_ter(a, b, c), target_ter(a, b, c)
def item_four(W, lmax, balanced):
    if balanced:
        q = draw_balanced(lambda: tuple(sample_with_len(rng, int(rng.integers(1, lmax + 1))) for _ in range(4)), W + 2)
    else:
        q = [sample_with_len(rng, int(rng.integers(1, lmax + 1))) for _ in range(4)]
    return prompt_4term_W(q[0], q[1], q[2], q[3], W), target_4term_W(q[0], q[1], q[2], q[3], W)

def draw_item(phase):
    u = rng.random()
    if args.arm == 'ternpure': return item_ternary(False)
    if args.arm == 'ternbin':
        if u < 0.20: return item_binary(4, False)
        return item_ternary(False)
    if args.arm == 'jointshuf':
        if u < 0.20: return item_binary_shuf()
        if u < 0.50: return item_ternary(False)
        return item_four(3, 3, False)
    if args.arm == 'jointpc':
        if u < 0.20: return item_binary(4, False)
        if u < 0.50: return item_ternary(False)
        return item_four(3, 3, False)
    if args.arm == 'joint':
        if u < 0.20: return item_binary(4, False)
        if u < 0.50: return item_ternary(False)
        return item_four(3, 3, False)
    if args.arm == 'stagedistill':
        if phase == 1: return item_ternary(False)
        if u < 0.73: return item_four(3, 3, False)
        return item_ternary(False)
    if args.arm in ('staged', 'replay'):
        if phase == 1: return item_ternary(False)
        if args.arm == 'staged': return item_four(3, 3, False)
        if u < 0.90 - args.replay_ternary_share: return item_four(3, 3, False)
        if u < 0.90: return item_binary(4, False)
        return item_ternary(False)
    # mixu / mixb (hr110 mix proportions)
    bal = (args.arm == 'mixb')
    if u < 0.25: return item_binary(4, bal)
    if u < 0.75: return item_ternary(bal)
    return item_four(2, 2, bal)

opt = torch.optim.Adam(list(model.p.values()), lr=args.lr)
two_phase = args.arm in ('staged', 'replay', 'stagedistill')
teacher = None
phase1_steps = args.steps // 2 if two_phase else args.steps
t0 = time.time(); first_loss = None; losses_seen = []; phase1_eval = None
for step in range(args.steps):
    phase = 1 if (two_phase and step < phase1_steps) else 2
    if two_phase and step == phase1_steps:
        try:
            prng = np.random.default_rng(777000 + args.seed % 1000)
            trips1 = [(sample_with_len(prng, 3), sample_with_len(prng, 3), sample_with_len(prng, 3)) for _ in range(100)]
            outs1 = greedy(model, [prompt_ter(a, b, c) for a, b, c in trips1], 9)
            ex1 = sum(1 for (a, b, c), o in zip(trips1, outs1) if o == target_ter(a, b, c))
            fin1 = sum(1 for (a, b, c), o in zip(trips1, outs1) if o.split('\n')[-1] == rev_lsd(a + b + c, 4))
            phase1_eval = {'3x3x3': {'exact': int(ex1), 'n': len(trips1), 'acc': round(ex1 / len(trips1), 4), 'finalAcc': round(fin1 / len(trips1), 4)}}
            if args.bin_out:
                p1bin = (args.bin_out[:-4] + '-phase1.bin') if args.bin_out.endswith('.bin') else (args.bin_out + '-phase1.bin')
                np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float32).tofile(p1bin)
                phase1_eval['bin'] = p1bin
        except Exception as e:
            phase1_eval = {'error': str(e)}
        print(f'M1 phase1Eval {phase1_eval}', flush=True)
        if not args.no_opt_reset:
            opt = torch.optim.Adam(list(model.p.values()), lr=args.lr)  # fresh Adam at switch (banked chain parity)
        print(f'phase switch at step {step}', flush=True)
        if args.arm == 'stagedistill' and args.bin_out:
            p1bin_t = (args.bin_out[:-4] + '-phase1.bin') if args.bin_out.endswith('.bin') else (args.bin_out + '-phase1.bin')
            teacher = TinyLM()
            teacher.load_bin(p1bin_t)
            for p in teacher.p.values(): p.requires_grad_(False)
            teacher.eval()
            print(f'distill teacher loaded from {p1bin_t}', flush=True)
    if args.arm == 'jointpc':
        def task_grad(make_item, cnt):
            rows_pc = []; items_pc = []
            for _ in range(cnt):
                pr, tg = make_item()
                r, t, wts, st = build_row(pr, tg); rows_pc.append(r); items_pc.append((t, wts, st))
            xx = torch.tensor(rows_pc, dtype=torch.long)
            lg_all = model.forward(xx)
            ls = []
            for i, (t, wts, st) in enumerate(items_pc):
                tgt = torch.tensor(t, dtype=torch.long)
                lg = lg_all[i, st - 1:st - 1 + len(t)]
                ls.append(Fn.cross_entropy(lg, tgt, reduction='none') * torch.tensor(wts, dtype=torch.float32))
            lpc = torch.cat(ls).mean()
            gpc = torch.autograd.grad(lpc, list(model.p.values()))
            return lpc, [gg.clone() for gg in gpc]
        lb, gb = task_grad(lambda: item_binary(4, False), 3)
        lt, gt = task_grad(lambda: item_ternary(False), 5)
        lf, gf = task_grad(lambda: item_four(3, 3, False), 8)
        grads_all = [gb, gt, gf]
        order_pc = [0, 1, 2] if step % 2 == 0 else [2, 1, 0]
        proj = [[gg.clone() for gg in g] for g in grads_all]
        for pos_i, ii in enumerate(order_pc):
            for jj in order_pc[:pos_i]:
                dot = sum(float((proj[ii][k] * grads_all[jj][k]).sum()) for k in range(len(proj[ii])))
                nj = sum(float((grads_all[jj][k] * grads_all[jj][k]).sum()) for k in range(len(proj[ii])))
                if dot < 0 and nj > 0:
                    proj[ii] = [proj[ii][k] - (dot / nj) * grads_all[jj][k] for k in range(len(proj[ii]))]
        opt.zero_grad()
        for k, p in enumerate(model.p.values()):
            p.grad = proj[0][k] + proj[1][k] + proj[2][k]
        opt.step()
        loss = (lb + lt + lf) / 3
    elif args.arm == 'stagedistill' and phase == 2 and teacher is not None:
        rows_f = []; items_f = []; rows_t = []; items_t = []
        for _ in range(12):
            pr, tg = item_four(3, 3, False)
            r, t, wts, st = build_row(pr, tg); rows_f.append(r); items_f.append((t, wts, st))
        for _ in range(4):
            pr, tg = item_ternary(False)
            r, t, wts, st = build_row(pr, tg); rows_t.append(r); items_t.append((t, wts, st))
        def ce_parts(xx, items_x, tlogits=None):
            lg_all = model.forward(xx)
            out_parts = []
            for i, (t, wts, st) in enumerate(items_x):
                tgt = torch.tensor(t, dtype=torch.long)
                lg = lg_all[i, st - 1:st - 1 + len(t)]
                ce = Fn.cross_entropy(lg, tgt, reduction='none') * torch.tensor(wts, dtype=torch.float32)
                if tlogits is not None:
                    tl = tlogits[i, st - 1:st - 1 + len(t)]
                    kl = Fn.kl_div(Fn.log_softmax(lg, dim=-1), Fn.softmax(tl, dim=-1), reduction='none').sum(-1) * torch.tensor(wts, dtype=torch.float32)
                    out_parts.append(ce + args.distill_alpha * kl)
                else:
                    out_parts.append(ce)
            return out_parts
        parts = ce_parts(torch.tensor(rows_f, dtype=torch.long), items_f)
        with torch.no_grad():
            tlogits = teacher.forward(torch.tensor(rows_t, dtype=torch.long))
        parts = parts + ce_parts(torch.tensor(rows_t, dtype=torch.long), items_t, tlogits=tlogits)
        loss = torch.cat(parts).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    else:
        rows = []; items = []
        for _ in range(args.bs):
            pr, tg = draw_item(phase)
            r, t, wts, st = build_row(pr, tg); rows.append(r); items.append((t, wts, st))
        x = torch.tensor(rows, dtype=torch.long)
        logits = model.forward(x)
        losses = []
        for i, (t, wts, st) in enumerate(items):
            tgt = torch.tensor(t, dtype=torch.long)
            lg = logits[i, st - 1:st - 1 + len(t)]
            losses.append(Fn.cross_entropy(lg, tgt, reduction='none') * torch.tensor(wts, dtype=torch.float32))
        loss = torch.cat(losses).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    if step == 0: first_loss = float(loss.item())
    if (step + 1) % 100 == 0:
        losses_seen.append(round(float(loss.item()), 4))
        print(f'step {step+1}/{args.steps} loss {float(loss.item()):.4f}', flush=True)
train_sec = round(time.time() - t0, 1)

def eval_gen(prompts_golds, gen_len):
    ps = [p for p, g, gl in prompts_golds]
    outs = greedy(model, ps, gen_len)
    ex = sum(1 for (p, g, gl), o in zip(prompts_golds, outs) if o == g)
    return ex, outs

erng = np.random.default_rng(616000 + args.seed % 1000)
ev = {}
cells = [(3, 3, 3), (2, 2, 2), (3, 1, 1), (1, 3, 2), (3, 3, 1)]
res = {}
for (la, lb, lc) in cells:
    triples = [(sample_with_len(erng, la), sample_with_len(erng, lb), sample_with_len(erng, lc)) for _ in range(args.eval_n)]
    pg = [(prompt_ter(a, b, c), target_ter(a, b, c), 9) for a, b, c in triples]
    ex, outs = eval_gen(pg, 9)
    fin = sum(1 for (a, b, c), o in zip(triples, outs) if o.split('\n')[-1] == rev_lsd(a + b + c, 4))
    res[f'{la}x{lb}x{lc}'] = {'exact': ex, 'n': len(triples), 'acc': round(ex / len(triples), 4), 'finalAcc': round(fin / len(triples), 4)}
ev['ternaryTrained'] = res
res = {}
for lens in [(2, 2, 2, 2), (1, 2, 1, 2), (2, 1, 2, 1)]:
    quads = [tuple(sample_with_len(erng, ln) for ln in lens) for _ in range(args.eval_n)]
    pg = [(prompt_4term(*q), target_4term(*q), 11) for q in quads]
    ex, outs = eval_gen(pg, 11)
    fin = sum(1 for q, o in zip(quads, outs) if o.split('\n')[-1] == rev_lsd(sum(q), 3))
    res['x'.join(map(str, lens))] = {'exact': ex, 'n': len(quads), 'acc': round(ex / len(quads), 4), 'finalAcc': round(fin / len(quads), 4)}
ev['fourTermFrozen'] = res
res = {}
for (la, lb) in [(5, 5), (5, 1), (1, 5), (5, 3)]:
    pairs = [(sample_with_len(erng, la), sample_with_len(erng, lb)) for _ in range(args.eval_n)]
    pg = [(prompt_bin_W(a, b, 5), answer_bin_W(a, b, 5), 6) for a, b in pairs]
    ex, outs = eval_gen(pg, 6)
    res[f'{la}x{lb}'] = {'exact': ex, 'n': len(pairs), 'acc': round(ex / len(pairs), 4)}
ev['width5Frozen'] = res
res = {}
for (la, lb) in [(4, 4), (2, 2), (1, 4), (4, 1)]:
    pairs = [(sample_with_len(erng, la), sample_with_len(erng, lb)) for _ in range(args.eval_n)]
    pg = [(prompt_bin(a, b), answer_bin(a, b), 5) for a, b in pairs]
    ex, outs = eval_gen(pg, 5)
    res[f'{la}x{lb}'] = {'exact': ex, 'n': len(pairs), 'acc': round(ex / len(pairs), 4)}
ev['binaryPad4'] = res
for _W in ([2, 3] if args.arm in ('mixu', 'mixb') else [3, 4]):
    res = {}
    for lens in [(_W, _W, _W, _W), (_W, _W, 1, 1), (1, _W, 1, _W)]:
        quads = [tuple(sample_with_len(erng, ln) for ln in lens) for _ in range(args.eval_n)]
        pg = [(prompt_4term_W(*q, _W), target_4term_W(*q, _W), 3 * (_W + 1) + 2) for q in quads]
        ex, outs = eval_gen(pg, 3 * (_W + 1) + 2)
        fin = sum(1 for q, o in zip(quads, outs) if o.split('\n')[-1] == rev_lsd(sum(q), _W + 1))
        res['x'.join(map(str, lens))] = {'exact': ex, 'n': len(quads), 'acc': round(ex / len(quads), 4), 'finalAcc': round(fin / len(quads), 4)}
    ev[f'fourTermW{_W}'] = res
receipt = {'seed': args.seed, 'arm': args.arm, 'steps': args.steps, 'lr': args.lr, 'draws': int(args.steps * args.bs),
           'lossFirst': round(first_loss, 4) if first_loss is not None else None, 'lossTrace100': losses_seen,
           'trainSec': train_sec, 'eval': ev,
           'phase1Eval': phase1_eval, 'replayTernaryShare': args.replay_ternary_share, 'distillAlpha': args.distill_alpha, 'teacherFrozenParams': (100032 if args.arm == 'stagedistill' else 0), 'lossTraceEvery': 100,
            'ledger': {'trainableParams': int(n_params), 'runtimeKVBytesFp32': int(2 * 2 * L * 64 * 4),
                      'optimiserBytesFp32_2slots': int(n_params * 2 * 4)}}
if args.bin_out:
    flat = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest(); receipt['binFloats'] = int(flat.size)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps({'seed': args.seed, 'arm': args.arm, 'evalAcc': {k: {c: v['acc'] for c, v in tier.items()} for k, tier in ev.items()}}, indent=1))
print('WROTE', args.out)

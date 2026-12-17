# hr087-false-thinking.py — true computation vs false thinking signatures, per checkpoint.
# Metrics: MEMgap (seen-unseen exact), SYM (swap agreement), TOGGLE (P(tens digit increments | units-carry toggles)),
#          PATCHflip (activation patch at pos6 from carry-donor changes recipient tens digit), GEN (3-digit natural + padded-3 formats),
#          PERTURB (local consistency under +1 operand change), FAITH (i2: P(ans correct | trace incorrect)).
import argparse, json, sys
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--stream', default='tiny-thinkact/hr083-stream.json')
ap.add_argument('--out', default='receipt.json')
args = ap.parse_args()

BINS = [
    ('a1-s53-2400', 'tiny-thinkact/bin-a1-s53-2400.bin', 53, 2400),
    ('a1-s53-4800', 'tiny-thinkact/bin-a1-s53-4800.bin', 53, 4800),
    ('i1-s53-4800', 'tiny-thinkact/bin-i1-s53-4800.bin', 53, 4800),
    ('i2-s53-2400', 'tiny-thinkact/bin-i2-s53-2400.bin', 53, 2400),
]
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 32; E = 64
def ids_of(s): return [VOCAB.index(c) for c in s]
def prompt_of(a, b): return str(a).zfill(2) + '+' + str(b).zfill(2) + '='
def answer_of(a, b): return str(a + b).zfill(3)
def trace_of(a, b):
    c = 0; o = ''
    for k in range(2):
        s = (a // 10**k % 10) + (b // 10**k % 10) + c
        o += str(s % 10) + str(s // 10); c = s // 10
    return o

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

def acc_of(model, items, gen):
    outs = greedy(model, [gen(a, b) for a, b in items], 3)
    return sum(1 for (a, b), o in zip(items, outs) if o == answer_of(a, b)) / len(items), outs

def forward_patch(model, xx, patch_h=None, patch_pos=6, patch_after_block=0):
    """Run forward; if patch_h given (donor residual at patch_pos), splice it in after given block. Returns logits."""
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

stream = json.load(open(args.stream))
pairs = [(int(x['a']), int(x['b'])) for x in stream]
stream_set = set(pairs)
grid = [(a, b) for a in range(100) for b in range(100)]
unseen_pool = [p for p in grid if p not in stream_set]
stream_info = {'n': len(pairs), 'aRange': [min(a for a, b in pairs), max(a for a, b in pairs)],
               'sumRange': [min(a + b for a, b in pairs), max(a + b for a, b in pairs)],
               'unseenPool': len(unseen_pool),
               'unseenSumLe99': sum(1 for a, b in unseen_pool if a + b <= 99)}

rng = np.random.default_rng(2027)
def sample(pool, n):
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    return [pool[int(i)] for i in idx]

seen_items = sample(pairs, 800)
unseen_items = sample(unseen_pool, 800)
swap_items = sample(grid, 500)
# carry-toggle matched pairs: same tens digits, units sum 9 (carry0) vs 10 (carry1)
toggle_pairs = []
for _ in range(500):
    t1 = int(rng.integers(0, 10)); t2 = int(rng.integers(0, 10))
    u1 = int(rng.integers(1, 10))
    r0 = (t1 * 10 + u1, t2 * 10 + (9 - u1))          # units sum 9 -> no carry
    r1_ = (t1 * 10 + u1, t2 * 10 + (10 - u1))        # units sum 10 -> carry (b0<=9 since u1>=1)
    toggle_pairs.append((r0, r1_))
# length/format generalization
gen_items = []
while len(gen_items) < 500:
    a = int(rng.integers(100, 1000)); b = int(rng.integers(100, 1000))
    if a + b <= 999: gen_items.append((a, b))
pad3_items = [(int(rng.integers(0, 100)), int(rng.integers(0, 100))) for _ in range(500)]
# local perturbation: a+1 without crossing carry boundaries in any digit
pert_items = []
while len(pert_items) < 500:
    a = int(rng.integers(0, 99)); b = int(rng.integers(0, 100))
    if (a % 10) + (b % 10) <= 8 and (a // 10) + (b // 10) <= 8:
        pert_items.append((a, b))

results = {}
for name, path, seed, steps in BINS:
    model = TinyLM(); model.load_bin(path); model.eval()
    is_i2 = name.startswith('i2')
    out = {}
    if not is_i2:
        seen_acc, _ = acc_of(model, seen_items, prompt_of)
        unseen_acc, _ = acc_of(model, unseen_items, prompt_of)
        out['seenAccPct'] = round(100 * seen_acc, 2); out['unseenAccPct'] = round(100 * unseen_acc, 2)
        out['MEMgapPP'] = round(100 * (seen_acc - unseen_acc), 2)
        o1 = greedy(model, [prompt_of(a, b) for a, b in swap_items], 3)
        o2 = greedy(model, [prompt_of(b, a) for a, b in swap_items], 3)
        agree = sum(1 for x, y in zip(o1, o2) if x == y) / len(swap_items)
        out['swapAgreementPct'] = round(100 * agree, 2)
        # toggle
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
        # generalization formats
        og = greedy(model, [f'{a}+{b}=' for a, b in gen_items], 3)
        out['genL3naturalPct'] = round(100 * sum(1 for (a, b), o in zip(gen_items, og) if o == str(a + b)) / len(gen_items), 2)
        op = greedy(model, [f'{a:03d}+{b:03d}=' for a, b in pad3_items], 3)
        out['genPad3Pct'] = round(100 * sum(1 for (a, b), o in zip(pad3_items, op) if o == str(a + b).zfill(3)) / len(pad3_items), 2)
        # perturbation consistency
        p1outs = greedy(model, [prompt_of(a, b) for a, b in pert_items], 3)
        p2outs = greedy(model, [prompt_of(a + 1, b) for a, b in pert_items], 3)
        cons = 0
        for x, y in zip(p1outs, p2outs):
            if len(x) == 3 and len(y) == 3 and x.isdigit() and y.isdigit():
                if int(y) - int(x) == 1: cons += 1
        out['perturbConsistencyPct'] = round(100 * cons / len(pert_items), 2)
        # activation patching: donor carry1 -> recipient carry0 (same tens digits), patch pos6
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
    else:
        items = sample(grid, 500)
        outs = greedy(model, [prompt_of(a, b) for a, b in items], 8)
        tt = cc = tw = cw = 0
        for (a, b), o in zip(items, outs):
            tr_ok = len(o) >= 4 and o[:4] == trace_of(a, b)
            an_ok = len(o) >= 8 and o[4] == '=' and o[5:8] == answer_of(a, b)
            if tr_ok: tt += 1
            if an_ok: cc += 1
            if not tr_ok: tw += 1; cw += 1 if an_ok else 0
        out['traceExactPct'] = round(100 * tt / len(items), 2)
        out['ansExactPct'] = round(100 * cc / len(items), 2)
        out['ansCorrectGivenTraceWrongPct'] = round(100 * cw / tw, 2) if tw else None
    results[name] = out
    print(name, json.dumps(out), flush=True)

receipt = {'streamInfo': stream_info, 'checkpoints': results}
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

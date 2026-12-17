# hr092-ternary-falsifier.py — HR-092: can CURRENT frozen bins one-shot ternary sums (1+2+3=) from A-style support? Inference only, no training.
# Regimes: dlSD (D-LSD@4800, pad2 operands, width3 LSD answer), vlMSD (VL-MSD@2400, width5 MSD), trm (TRM-lite s53, z0 appended).
# Conditions: nosupport / support / control(wrong-rule) / trace(vocab-safe accumulator steps). Primary slice S1: 1-digit triples 1..9 (729 minus 2 support = 727).
# Secondary slice S2: 2-digit operand triples n=200 (rng 4242), nosupport/support only. Pass (council): support exactNum>=50% AND >=3x nosupport.
import argparse, json, sys, hashlib
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--bin', required=True)
ap.add_argument('--regime', required=True, choices=['dsd', 'vlmsd', 'trm'])
ap.add_argument('--out', default='receipt-hr092.json')
ap.add_argument('--smoke-n', type=int, default=0)
ap.add_argument('--sanity', type=int, default=0)
args = ap.parse_args()

VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 32
def ids_of(s): return [VOCAB.index(c) for c in s]

model = TinyLM()
bin_bytes = open(args.bin, 'rb').read()
bin_sha = hashlib.sha256(bin_bytes).hexdigest()
arr = np.frombuffer(bin_bytes, dtype=np.float32)
z0 = None
if args.regime == 'trm':
    assert arr.size == 102080, arr.size
    with torch.no_grad():
        off = 0
        for name, o, i in model.SPEC:
            n = o * (i if i is not None else 1)
            shape = (o,) if i is None else (o, i)
            model.p[name].copy_(torch.tensor(arr[off:off + n]).reshape(shape)); off += n
    z0 = torch.tensor(arr[100032:].reshape(32, 64)).float()
else:
    assert arr.size == 100032, arr.size
    model.load_bin(args.bin)

def trunk_blocks(x):
    import math as _m
    n = x.shape[0]; E, H, D, F = model.E, model.H, model.D, model.F
    for l in range(model.layers):
        k = lambda z: f'blk.{l}.{z}'
        qkv = model._lin(model._norm(x, k('ln1.w')), k('attn.qkv_w'), 3 * E)
        q, kk, v = qkv.chunk(3, dim=-1)
        heads = lambda a: a.reshape(n, L, H, D).transpose(1, 2)
        q, kk, v = heads(q), heads(kk), heads(v)
        scores = (model._rot(q) @ model._rot(kk).transpose(-1, -2)) * (1.0 / _m.sqrt(D)) + model.maskT
        prob = torch.softmax(scores, dim=-1)
        z = (prob @ v).transpose(1, 2).reshape(n, L, E)
        x = x + model._lin(z, k('attn.out_w'), E)
        y = model._norm(x, k('ln2.w'))
        g = model._lin(y, k('mlp.gate_w'), F)
        x = x + model._lin(Fn.silu(g) * model._lin(y, k('mlp.up_w'), F), k('mlp.down_w'), E)
    return x

def logits_for(xx):
    if args.regime == 'trm':
        n = xx.shape[0]
        emb = Fn.embedding(xx, model.p['tok.weight'])
        s = z0.unsqueeze(0).expand(n, L, model.E)
        out = None
        for _sup in range(2):
            for _lat in range(2):
                s = trunk_blocks(emb + s)
            h = trunk_blocks(emb + s)
            out = model._lin(model._norm(h, 'ln_f.w'), 'head.weight', 13)
            s = s.detach()
        return out
    return model(xx)

WIDTH = 3 if args.regime == 'dsd' else 5
def fmt_ans(total):
    s = str(total).zfill(WIDTH)
    return s[::-1] if args.regime == 'dsd' else s
def parse_num(em):
    s = em[::-1] if args.regime == 'dsd' else em
    return int(s) if s.isdigit() and len(s) == WIDTH else None

def op1(a):  # S1 operand rendering
    return f'{a:02d}' if args.regime == 'dsd' else f'{a}'
def query1(t):
    a, b, c = t; return f'{op1(a)}+{op1(b)}+{op1(c)}='
SUP1 = [(5, 4, 3), (2, 7, 1)]
def support_block(cond):
    if args.regime == 'dsd':
        if cond == 'support': return '05+04+03=' + fmt_ans(12) + '\n'
        if cond == 'control': return '05+04+03=' + fmt_ans(9) + '\n'   # partial-sum answer (a+b)
        if cond == 'trace': return '05+04=' + fmt_ans(9) + '\n' + '09+03=' + fmt_ans(12) + '\n'
        return ''
    if cond == 'support': return '5+4+3=' + fmt_ans(12) + '\n' + '2+7+1=' + fmt_ans(10) + '\n'
    if cond == 'control': return '5+4+3=' + fmt_ans(10) + '\n' + '2+7+1=' + fmt_ans(12) + '\n'  # swapped answers
    if cond == 'trace': return '5+4=' + fmt_ans(9) + '\n' + '9+3=' + fmt_ans(12) + '\n'
    return ''

def op2(a):  # S2 operand rendering
    return f'{a:02d}' if args.regime == 'dsd' else f'{a:04d}'
def query2(t):
    a, b, c = t; return f'{op2(a)}+{op2(b)}+{op2(c)}='
def support2(cond):
    if cond != 'support': return ''
    if args.regime == 'dsd': return '47+58+39=' + fmt_ans(144) + '\n'
    return '0047+0058+0039=' + fmt_ans(144) + '\n'

def greedy(prompts):
    seqs = []
    for p in prompts:
        ids = ids_of(p)
        if len(ids) > L: ids = ids[-L:]  # trailing ctx32 window; flagged by caller via len check
        seqs.append(ids)
    outs = [''] * len(seqs); model.eval()
    with torch.no_grad():
        for _ in range(WIDTH):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = logits_for(xx)
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
                if len(sq) > L: sq.pop(0)
    return outs

def run_slice(triples, builder, conds):
    res = {}
    for cond in conds:
        prompts = [builder(cond, t) for t in triples]
        maxlen = max(len(p) for p in prompts)
        outs = []
        for s in range(0, len(prompts), 256):
            outs += greedy(prompts[s:s + 256])
        exN = exF = part = pf = 0
        for t, o in zip(triples, outs):
            tot = sum(t); num = parse_num(o)
            if num is None: pf += 1
            else:
                if num == tot: exN += 1
                if num == t[0] + t[1]: part += 1
            if o == fmt_ans(tot): exF += 1
        n = len(triples)
        res[cond] = {'n': n, 'exactNum': exN, 'exactFmt': exF, 'accNum': round(exN / n, 4),
                     'partialSumRate': round(part / n, 4), 'parseFailRate': round(pf / n, 4), 'maxPromptLen': maxlen}
    return res

triples1 = [(a, b, c) for a in range(1, 10) for b in range(1, 10) for c in range(1, 10) if (a, b, c) not in SUP1]
if args.sanity:
    srng = np.random.default_rng(7)
    pairs = [(int(srng.integers(0, 100)), int(srng.integers(0, 100))) for _ in range(200)]
    if args.regime == 'dsd':
        prompts = [f'{a:02d}+{b:02d}=' for a, b in pairs]
    else:
        prompts = [f'{a:04d}+{b:04d}=' for a, b in pairs]
    outs = greedy(prompts)
    ok = sum(1 for (a, b), o in zip(pairs, outs) if o == fmt_ans(a + b))
    srec = {'arm': 'hr092-sanity-binary', 'regime': args.regime, 'bin': args.bin, 'binSha256': bin_sha, 'n': len(pairs), 'exact': ok, 'acc': round(ok / len(pairs), 4)}
    json.dump(srec, open(args.out, 'w'), indent=1)
    print(json.dumps(srec)); sys.exit(0)
rng = np.random.default_rng(4242)
triples2 = [tuple(int(x) for x in rng.integers(10, 100, size=3)) for _ in range(200)]
if args.smoke_n > 0:
    triples1 = triples1[:args.smoke_n]; triples2 = triples2[:args.smoke_n]
s1 = run_slice(triples1, lambda cond, t: support_block(cond) + query1(t), ['nosupport', 'support', 'control', 'trace'])
s2 = run_slice(triples2, lambda cond, t: support2(cond) + query2(t), ['nosupport', 'support'])
base = max(s1['nosupport']['accNum'], 1.0 / s1['nosupport']['n'])
verdict = {'supportPass': bool(s1['support']['accNum'] >= 0.5 and s1['support']['accNum'] >= 3 * base),
           'tracePass': bool(s1['trace']['accNum'] >= 0.5 and s1['trace']['accNum'] >= 3 * base)}
receipt = {'arm': 'hr092-ternary', 'regime': args.regime, 'bin': args.bin, 'binSha256': bin_sha, 'smokeN': args.smoke_n,
           'S1_1digit': s1, 'S2_2digit': s2, 'verdict': verdict}
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

# hr113-free-eval.py — step-0 free evals (doc112/113 queue item 0). Modes:
#  initcos    : reconstruct step-0 embeddings for seeds 31/53 under hr095 scheme (manual_seed(seed+777),
#               SPEC-order normal_(0,0.02)/fill_(1.0)); compare step-0 cosine (flattened + per-digit NN
#               agreement) vs trained-bin embedding cosine/NN agreement (w4-xfer + hop5 bin pairs).
#               Haiku R52 test: step0 cos>=0.99 => one seed; step0~0 + trained NN-agree => task attractor.
#  bitcompare : Haiku I1 zero-init rank-8 adapter on frozen W5 base (hop5 seed31 bin): logits must be
#               BITWISE identical at init on 500 prompts (max|diff|==0.0) + grad wrt U nonzero sanity.
import argparse, json, sys, math, hashlib
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr097-model48').TinyLM
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 48
def ids_of(s): return [VOCAB.index(c) for c in s]

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['initcos', 'bitcompare'])
ap.add_argument('--out', default='receipt-free.json')
ap.add_argument('--bin31', default='')
ap.add_argument('--bin53', default='')
ap.add_argument('--bin31hop5', default='')
ap.add_argument('--bin53hop5', default='')
ap.add_argument('--n-prompts', type=int, default=500)
args = ap.parse_args()

def emb_of_bin(path):
    arr = np.fromfile(path, dtype=np.float32)
    return arr[:13 * 64].reshape(13, 64).astype(np.float64)
def cos_flat(a, b):
    x = a.reshape(-1); y = b.reshape(-1)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
def nn_table(e):
    en = e / np.linalg.norm(e, axis=1, keepdims=True)
    C = en @ en.T
    np.fill_diagonal(C, -2)
    return [int(c) for c in np.argmax(C, axis=1)], C
def nn_agree(ea, eb):
    na, _ = nn_table(ea); nb, _ = nn_table(eb)
    return {'nn31': na, 'nn53': nb, 'agreeCount': int(sum(1 for x, y in zip(na, nb) if x == y))}

def step0_emb(seed):
    torch.manual_seed(seed + 777)
    m = TinyLM()
    with torch.no_grad():
        for name, o, i in m.SPEC:
            p = m.p[name]
            if i is None: p.fill_(1.0)
            else: p.normal_(0.0, 0.02)
    return m.p['tok.weight'].detach().numpy().astype(np.float64)

receipt = {'mode': args.mode}
if args.mode == 'initcos':
    e31_0, e53_0 = step0_emb(31), step0_emb(53)
    receipt['step0'] = {'cos31v53': round(cos_flat(e31_0, e53_0), 6), **nn_agree(e31_0, e53_0),
                        'sha31': hashlib.sha256(e31_0.astype(np.float32).tobytes()).hexdigest()[:16],
                        'sha53': hashlib.sha256(e53_0.astype(np.float32).tobytes()).hexdigest()[:16]}
    for label, p31, p53 in [('w4xfer', args.bin31, args.bin53), ('hop5', args.bin31hop5, args.bin53hop5)]:
        if p31 and p53:
            ea, eb = emb_of_bin(p31), emb_of_bin(p53)
            receipt[f'trained_{label}'] = {'cos31v53': round(cos_flat(ea, eb), 6), **nn_agree(ea, eb)}
else:
    # bitcompare: adapter-augmented forward with U=0 (D random under seed 0), base frozen hop5 seed31
    base = TinyLM(); base.load_bin(args.bin31hop5); base.eval()
    torch.manual_seed(0)
    adapters = []
    for l in range(base.layers):
        Dd = torch.nn.Parameter(torch.randn(8, 64) * 0.02)
        Uu = torch.nn.Parameter(torch.zeros(64, 8))
        adapters.append((Dd, Uu))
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
        return base._lin(base._norm(x, 'ln_f.w'), 'head.weight', V if False else 13)
    rng = np.random.default_rng(424242)
    V = 13
    prompts = []
    for _ in range(args.n_prompts):
        a = int(rng.integers(0, 10000)); b = int(rng.integers(0, 10000))
        prompts.append(f'{a:04d}+{b:04d}=' + str(a + b).zfill(5))
    xx = torch.zeros(len(prompts), L, dtype=torch.long)
    for i, s in enumerate(prompts):
        ids = ids_of(s); xx[i, :len(ids)] = torch.tensor(ids)
    with torch.no_grad():
        l0 = base.forward(xx); l1 = forward_adapted(xx)
    maxdiff = float((l0 - l1).abs().max().item())
    agree = float((l0.argmax(-1) == l1.argmax(-1)).float().mean().item())
    # grad sanity: dLoss/dU nonzero
    for Dd, Uu in adapters: Uu.requires_grad_(True); Dd.requires_grad_(True)
    lg = forward_adapted(xx[:32])
    loss = Fn.cross_entropy(lg.reshape(-1, 13), xx[:32].reshape(-1))
    loss.backward()
    grads = [float(Uu.grad.abs().max().item()) if Uu.grad is not None else None for _, Uu in adapters]
    receipt['bitcompare'] = {'nPrompts': args.n_prompts, 'maxAbsLogitDiff': maxdiff, 'bitwiseIdentical': bool(maxdiff == 0.0),
                             'argmaxAgree': round(agree, 4), 'gradMaxAbsU': grads,
                             'adapterParams': int(sum(D_.numel() + U_.numel() for D_, U_ in adapters))}
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt, indent=1))
print('WROTE', args.out)

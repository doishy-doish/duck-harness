# hr093-arch-train.py — arch claims test at 100K on varlen setup (doc70).
# Base: hr090 varlen MSD (pad4 prompt, width5 answer, mixed lengths1-4, frozen cells seed999, uweight3 on units).
# Archs: control | tokenmix (multidepth sampled {1,2,4,6}, eval depth6) | trm (z-latent, Nsup4 x nlat2 deep supervision) |
# coconut (continuous thought vector injected at '=' position, 4 thoughts) | separator ('\n' between digits prompt+answer) |
# filler (4 x '\n' pause tokens after '=') | abacus (significance position ids) | nope (no RoPE rotation).
import argparse, json, sys, time, hashlib, math
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--arch', default='control', choices=['control','tokenmix','trm','coconut','separator','filler','abacus','nope'])
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--steps', type=int, default=2400)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--lr', type=float, default=0.001)
ap.add_argument('--init', default='parent', choices=['parent','fresh'])
ap.add_argument('--parent-bin', default='tiny-thinkact/parent-spec.bin')
ap.add_argument('--primary', default='tiny-thinkact/hr081-primary.json')
ap.add_argument('--uweight', type=float, default=3.0)
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
args = ap.parse_args()
ARCH = args.arch
SEP = (ARCH == 'separator')
FILLK = 4 if ARCH == 'filler' else 0

VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
V, L = 13, 32
def ids_of(s): return [VOCAB.index(c) for c in s]
def sep_join(digits): return '\n'.join(list(digits))
def prompt_of(a, b):
    pa, pb = f'{a:04d}', f'{b:04d}'
    if SEP: return sep_join(pa) + '+' + sep_join(pb) + '='
    return f'{pa}+{pb}='
def answer_str(a, b):
    s = str(a + b).zfill(5)
    if SEP: return sep_join(s)
    return s
def gold_digits(a, b): return str(a + b).zfill(5)

prim = json.load(open(args.primary))
prim_set = set((int(x[0]), int(x[1])) for x in prim if isinstance(x, list) and len(x) == 2)
assert len(prim_set) > 1000
trng = np.random.default_rng(999)
test_cells = {}; test_all = set()
for la in range(1, 5):
    for lb in range(1, 5):
        cell = set(); target = min(250, (10 ** la) * (10 ** lb))
        lo_a = 0 if la == 1 else 10 ** (la - 1); lo_b = 0 if lb == 1 else 10 ** (lb - 1)
        while len(cell) < target:
            a = int(trng.integers(lo_a, 10 ** la)); b = int(trng.integers(lo_b, 10 ** lb))
            if (a, b) in prim_set: continue
            cell.add((a, b))
        test_cells[(la, lb)] = sorted(cell); test_all |= cell
assert len(test_all) == 3850, len(test_all)
def draw_pair(rng):
    while True:
        la = int(rng.integers(1, 5)); lb = int(rng.integers(1, 5))
        a = int(rng.integers(0, 10 ** la)); b = int(rng.integers(0, 10 ** lb))
        if (a, b) in prim_set or (a, b) in test_all: continue
        return a, b

ABACUS_POS = [3,2,1,0, 4, 3,2,1,0, 5, 4,3,2,1,0] + list(range(6, 32))
POSIDS = torch.tensor(ABACUS_POS[:L], dtype=torch.long)

def build_row(a, b):
    p = prompt_of(a, b) + ('\n' * FILLK)
    s = p + answer_str(a, b)
    row = ids_of(s); row = row + [0] * (L - len(row))
    tgt = ids_of(answer_str(a, b))
    # weights: units digit (last digit token) x uweight; separator tokens weight 1
    wts = []
    dig_positions = [i for i, t in enumerate(tgt) if VOCAB[t].isdigit()]
    for i, t in enumerate(tgt):
        wts.append(args.uweight if i == dig_positions[-1] else 1.0)
    return row, tgt, wts, len(p)

def rot_override(model, a, mode):
    if mode == 'nope': return a
    n, Hh, _, D = a.shape
    r = a.reshape(n, Hh, L, D // 2, 2)
    e, o = r[..., 0], r[..., 1]
    if mode == 'abacus':
        pos = POSIDS.to(a.device)
        cos = model.cosT[0,0][pos].view(1, 1, L, D // 2); sin = model.sinT[0,0][pos].view(1, 1, L, D // 2)
    else:
        cos, sin = model.cosT, model.sinT
    out = torch.stack([e * cos - o * sin, e * sin + o * cos], dim=-1)
    return out.reshape(n, Hh, L, D)

def trunk_blocks(model, x, mode='normal'):
    n = x.shape[0]; E, H, D, F = model.E, model.H, model.D, model.F
    for l in range(model.layers):
        k = lambda z: f'blk.{l}.{z}'
        qkv = model._lin(model._norm(x, k('ln1.w')), k('attn.qkv_w'), 3 * E)
        q, kk, v = qkv.chunk(3, dim=-1)
        def heads(a):
            return a.reshape(n, L, H, D).transpose(1, 2)
        q, kk, v = heads(q), heads(kk), heads(v)
        scores = (rot_override(model, q, mode) @ rot_override(model, kk, mode).transpose(-1, -2)) * (1.0 / math.sqrt(D)) + model.maskT
        prob = torch.softmax(scores, dim=-1)
        z = (prob @ v).transpose(1, 2).reshape(n, L, E)
        x = x + model._lin(z, k('attn.out_w'), E)
        y = model._norm(x, k('ln2.w'))
        g = model._lin(y, k('mlp.gate_w'), F)
        x = x + model._lin(Fn.silu(g) * model._lin(y, k('mlp.up_w'), F), k('mlp.down_w'), E)
    return x

def head_logits(model, h):
    return model._lin(model._norm(h, 'ln_f.w'), 'head.weight', V)

torch.manual_seed(args.seed + 777)
z0 = torch.nn.Parameter(torch.randn(L, 64) * 0.02)
thought0 = torch.nn.Parameter(torch.randn(64) * 0.02)
EQPOS = 8  # '=' index in normal prompt (4 digits + '+' + 4 digits)

def forward_all(model, t, depth=6):
    """returns list of logits tensors (deep-supervision outs) or [logits]"""
    n = t.shape[0]
    emb = Fn.embedding(t, model.p['tok.weight'])
    mode = 'abacus' if ARCH == 'abacus' else ('nope' if ARCH == 'nope' else 'normal')
    if ARCH == 'tokenmix':
        h = emb
        for _ in range(depth): h = trunk_blocks(model, h, mode)
        return [head_logits(model, h)]
    if ARCH == 'trm':
        s = z0.unsqueeze(0).expand(n, L, model.E)
        outs = []
        for sup in range(4):
            for _ in range(2): s = trunk_blocks(model, emb + s, mode)
            h = trunk_blocks(model, emb + s, mode)
            outs.append(head_logits(model, h)); s = s.detach()
        return outs
    if ARCH == 'coconut':
        v = thought0.unsqueeze(0).expand(n, model.E)
        h = None
        for i in range(5):
            x = emb.clone()
            x[:, EQPOS, :] = v
            h = trunk_blocks(model, x, mode)
            v = h[:, EQPOS, :]
        return [head_logits(model, h)]
    h = trunk_blocks(model, emb, mode)
    return [head_logits(model, h)]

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
extra_params = []
if ARCH == 'trm': extra_params = [z0]
if ARCH == 'coconut': extra_params = [thought0]
opt = torch.optim.Adam(list(model.p.values()) + extra_params, lr=args.lr)
rng = np.random.default_rng(args.seed + 31337)
depth_rng = np.random.default_rng(args.seed + 555)
passes_total = 0

t0 = time.time(); first_loss = None
for step in range(args.steps):
    rows = []; tgt_rows = []; w_rows = []; starts = None; tlen = None
    for _ in range(args.bs):
        a, b = draw_pair(rng)
        r, tg, wts, st = build_row(a, b); rows.append(r); tgt_rows.append(tg); w_rows.append(wts); starts = st; tlen = len(tg)
    x = torch.tensor(rows, dtype=torch.long)
    depth = int(depth_rng.choice([1, 2, 4, 6])) if ARCH == 'tokenmix' else 6
    passes_total += depth if ARCH == 'tokenmix' else (12 if ARCH == 'trm' else (5 if ARCH == 'coconut' else 1))
    outs = forward_all(model, x, depth=depth)
    tgt_t = torch.tensor(tgt_rows, dtype=torch.long); w_t = torch.tensor(w_rows, dtype=torch.float32)
    loss = 0
    for logits in outs:
        losses = torch.stack([Fn.cross_entropy(logits[:, starts + k - 1], tgt_t[:, k], reduction='none') for k in range(tlen)], dim=1)
        loss = loss + (losses * w_t).mean()
    loss = loss / len(outs)
    opt.zero_grad(); loss.backward(); opt.step()
    if step == 0: first_loss = float(loss.item())
    if (step + 1) % 600 == 0:
        print(f'step {step+1}/{args.steps} loss {float(loss.item()):.4f} elapsed {time.time()-t0:.1f}s', flush=True)
train_sec = time.time() - t0
passes_per_draw = passes_total / max(1, args.steps)

def greedy(prompts):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts); model.eval()
    gen_len = 9 if SEP else 5
    with torch.no_grad():
        for _ in range(gen_len):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = forward_all(model, xx, depth=6)[-1]
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
    model.train(); return outs

cells_out = {}; tot = 0; exact_n = 0
place_tot = [0] * 5; place_ok = [0] * 5
with torch.no_grad():
    for (la, lb), items in sorted(test_cells.items()):
        outs = []
        for s in range(0, len(items), 512):
            outs += greedy([prompt_of(a, b) + ('\n' * FILLK) for a, b in items[s:s+512]])
        ex = 0
        for (a, b), o in zip(items, outs):
            gold = gold_digits(a, b); odig = o.replace('\n', '')
            ok = 1 if odig == gold else 0; ex += ok; tot += 1; exact_n += ok
            for e in range(5):
                place = 4 - e
                if e < len(odig) and odig[e] == gold[e]: place_ok[place] += 1
                place_tot[place] += 1
        cells_out[f'{la}x{lb}'] = {'exact': ex, 'n': len(items), 'acc': round(ex / len(items), 4)}
by_max = {}
for kk, v in cells_out.items():
    la, lb = int(kk[0]), int(kk[2]); mx = max(la, lb)
    d = by_max.setdefault(str(mx), [0, 0]); d[0] += v['exact']; d[1] += v['n']

receipt = {'arch': ARCH, 'seed': args.seed, 'steps': args.steps, 'bs': args.bs, 'lr': args.lr,
           'init': init_label, 'parentBinSha256': parent_bin_sha, 'draws': int(args.steps * args.bs),
           'trainSec': round(train_sec, 2), 'lossFirst': round(first_loss, 4) if first_loss is not None else None,
           'passesPerDraw': round(passes_per_draw, 3),
           'testExact': exact_n, 'testN': tot, 'testAcc': round(exact_n / tot, 4) if tot else 0,
           'cells': cells_out, 'byMaxLen': {k: {'exact': v[0], 'n': v[1], 'acc': round(v[0] / v[1], 4)} for k, v in sorted(by_max.items())},
           'perPlacePct': [round(100.0 * place_ok[p] / place_tot[p], 2) if place_tot[p] else None for p in range(5)]}
if args.bin_out:
    flat = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float32)
    for ep in extra_params:
        flat = np.concatenate([flat, ep.detach().numpy().reshape(-1)]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest(); receipt['binFloats'] = int(flat.size)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

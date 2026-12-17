# hr095-bootstrap-train.py — width-bootstrap hops + abacus2 collision-fix + eval-only transfer (docs72-73).
# One script, three uses:
#  (a) eval-only: --steps 0 --init-bin <bin> --posmode (normal|abacus) --width 4  -> frozen W5/W6 transfer.
#  (b) fresh collision-fix: --posmode abacus2 --width 4 --init-bin ''              -> train W4, eval W4/W5/W6.
#  (c) bootstrap hop: --init-bin <prev-hop bin> --width W --mine-n N               -> mine correct W-format
#      pairs (greedy, self-verified), fine-tune on 50% mined + 50% random lengths1..W, eval W/W+1/W+2.
# Positions: normal=sequential; abacus=significance ids (HR-094 dynamic); abacus2=significance with
# unique operator ids ('+'=W+1, '='=W+2; no collision with answer sigs W..0).
# --- PURE HELPERS BEGIN (no torch; exercised by live-compiler smoke) ---
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 48
def ids_of(s): return [VOCAB.index(c) for c in s]
def prompt_of_W(a, b, W): return f'{a:0{W}d}+{b:0{W}d}='
def answer_of_W(a, b, W): return str(a + b).zfill(W + 1)
def posids_for(W, mode):
    if mode == 'nope': return [0] * L
    if mode == 'normal': return list(range(L))
    sigs = list(range(W - 1, -1, -1))
    ans = list(range(W, -1, -1))
    if mode == 'abacus':
        ids = sigs + [W] + sigs + [W + 1] + ans
        ids += list(range(W + 2, L))
    elif mode == 'abacus2':
        ids = sigs + [W + 1] + sigs + [W + 2] + ans
        ids += list(range(W + 3, L))
    else:
        raise ValueError(mode)
    assert len(ids) >= L, (W, mode, len(ids))
    return ids[:L]
def sample_with_len(rng, ln):
    lo = 0 if ln == 1 else 10 ** (ln - 1)
    return int(rng.integers(lo, 10 ** ln))
def carry_count(a, b):
    n = 0; c = 0
    while a or b:
        if a % 10 + b % 10 + c >= 10: n += 1; c = 1
        else: c = 0
        a //= 10; b //= 10
    return n
# --- PURE HELPERS END ---
import argparse, json, sys, math, time, hashlib
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr097-model48').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--posmode', default='abacus', choices=['normal', 'abacus', 'abacus2', 'nope'])
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--width', type=int, default=5, help='training format width W')
ap.add_argument('--init-bin', default='', help='path or empty=fresh')
ap.add_argument('--steps', type=int, default=2400)
ap.add_argument('--lr', type=float, default=0.0005)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--mine-n', type=int, default=0)
ap.add_argument('--mine-attempts-mult', type=int, default=6)
ap.add_argument('--uweight', type=float, default=3.0)
ap.add_argument('--arch', default='standard', choices=['standard', 'inject', 'looped'])
ap.add_argument('--carry-balance', type=int, default=0)
ap.add_argument('--rec-eval', type=int, default=2)
ap.add_argument('--mixture', type=int, default=0)
ap.add_argument('--eval-n', type=int, default=200)
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
args = ap.parse_args()
W = args.width

def rot(model, a, mode, pos):
    if mode == 'nope': return a
    if mode == 'normal': return model._rot(a)
    n, Hh, _, D = a.shape
    r = a.reshape(n, Hh, L, D // 2, 2)
    e, o = r[..., 0], r[..., 1]
    if pos.dim() == 2:
        cos = model.cosT[0, 0][pos].view(n, 1, L, D // 2); sin = model.sinT[0, 0][pos].view(n, 1, L, D // 2)
    else:
        cos = model.cosT[0, 0][pos].view(1, 1, L, D // 2); sin = model.sinT[0, 0][pos].view(1, 1, L, D // 2)
    out = torch.stack([e * cos - o * sin, e * sin + o * cos], dim=-1)
    return out.reshape(n, Hh, L, D)

def _block(model, x, l, mode, pos):
    n = x.shape[0]; E, H, D, F = model.E, model.H, model.D, model.F
    k = lambda z: f'blk.{l}.{z}'
    qkv = model._lin(model._norm(x, k('ln1.w')), k('attn.qkv_w'), 3 * E)
    q, kk, v = qkv.chunk(3, dim=-1)
    def heads(a): return a.reshape(n, L, H, D).transpose(1, 2)
    q, kk, v = heads(q), heads(kk), heads(v)
    scores = (rot(model, q, mode, pos) @ rot(model, kk, mode, pos).transpose(-1, -2)) * (1.0 / math.sqrt(D)) + model.maskT
    prob = torch.softmax(scores, dim=-1)
    z = (prob @ v).transpose(1, 2).reshape(n, L, E)
    x = x + model._lin(z, k('attn.out_w'), E)
    y = model._norm(x, k('ln2.w'))
    g = model._lin(y, k('mlp.gate_w'), F)
    x = x + model._lin(Fn.silu(g) * model._lin(y, k('mlp.up_w'), F), k('mlp.down_w'), E)
    return x

def forward_arch(model, t, mode, pos, arch='standard', rec=2):
    x0 = Fn.embedding(t, model.p['tok.weight'])
    x = x0
    passes = rec if arch == 'looped' else 1
    for r in range(passes):
        if arch == 'inject':
            for l in range(model.layers): x = _block(model, x + x0, l, mode, pos)
        elif arch == 'looped':
            x = x + x0
            for l in range(model.layers): x = _block(model, x, l, mode, pos)
        else:
            for l in range(model.layers): x = _block(model, x, l, mode, pos)
    return model._lin(model._norm(x, 'ln_f.w'), 'head.weight', 13)

def forward_pos(model, t, mode, pos):
    return forward_arch(model, t, mode, pos, 'standard', 1)

def greedy(model, prompts, Wfmt, mode, pos, arch='standard', rec=2):
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(prompts); model.eval()
    with torch.no_grad():
        for _ in range(Wfmt + 1):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            logits = forward_arch(model, xx, mode, pos, arch, rec)
            for i, sq in enumerate(seqs):
                k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
    model.train(); return outs

def build_row(a, b, Wfmt):
    p = prompt_of_W(a, b, Wfmt); ans = answer_of_W(a, b, Wfmt)
    row = ids_of(p + ans); row = row + [0] * (L - len(row))
    wts = [1.0] * len(ans); wts[-1] = DEFAULT_UW
    return row, ids_of(ans), wts, len(p)

DEFAULT_UW = args.uweight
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
POS = torch.tensor(posids_for(W, args.posmode), dtype=torch.long)

# --- mining (self-verified correct pairs at train format width, max-len == W) ---
mined = []; mine_stats = {'target': args.mine_n, 'got': 0, 'attempts': 0, 'yield': None}
if args.mine_n > 0:
    mrng = np.random.default_rng(args.seed + 77000 + W * 131)
    seen = set(); attempts = 0; cap = args.mine_n * args.mine_attempts_mult
    while len(mined) < args.mine_n and attempts < cap:
        batch = []
        while len(batch) < 512 and attempts < cap:
            la = int(mrng.integers(1, W + 1)); lb = int(mrng.integers(1, W + 1))
            if max(la, lb) != W: continue
            a = sample_with_len(mrng, la); b = sample_with_len(mrng, lb)
            if (a, b) in seen: continue
            seen.add((a, b)); batch.append((a, b)); attempts += 1
        if not batch: break
        outs = greedy(model, [prompt_of_W(a, b, W) for a, b in batch], W, args.posmode, POS)
        for (a, b), o in zip(batch, outs):
            if ''.join(c for c in o if c.isdigit()) == answer_of_W(a, b, W): mined.append((a, b))
    mine_stats = {'target': args.mine_n, 'got': len(mined), 'attempts': attempts,
                  'yield': round(len(mined) / max(1, attempts), 4)}
    print('MINED', mine_stats, flush=True)

# --- training ---
CB = {}
opt = torch.optim.Adam(list(model.p.values()), lr=args.lr)
rng = np.random.default_rng(args.seed + 31337)
t0 = time.time(); first_loss = None
for step in range(args.steps):
    rows = []; tgts = []; w_rows = []; posrows = []
    for _ in range(args.bs):
        Wf = W
        if mined and rng.random() < 0.5:
            a, b = mined[int(rng.integers(0, len(mined)))]
        else:
            Wf = int(rng.integers(1, 13)) if args.mixture else W
            la = int(rng.integers(1, Wf + 1)); lb = int(rng.integers(1, Wf + 1))
            a = sample_with_len(rng, la); b = sample_with_len(rng, lb)
        r, tg, wts, st = build_row(a, b, Wf); rows.append(r); tgts.append(tg); w_rows.append((wts, st)); posrows.append(posids_for(Wf, args.posmode))
    x = torch.tensor(rows, dtype=torch.long)
    st = w_rows[0][1]
    tgt_t = torch.tensor(tgts, dtype=torch.long)
    w_t = torch.tensor([w for w, _ in w_rows], dtype=torch.float32)
    POSbatch = torch.tensor(posrows, dtype=torch.long) if args.mixture else POS
    def tok_loss(lg):
        tot = 0.0
        for i2, (wts_i, st_i) in enumerate(w_rows):
            ti = torch.tensor(tgts[i2], dtype=torch.long)
            li = torch.stack([Fn.cross_entropy(lg[i2:i2 + 1, st_i + k - 1], ti[k:k + 1], reduction='none') for k in range(len(tgts[i2]))]).view(-1)
            tot = tot + (li * torch.tensor(wts_i, dtype=torch.float32)).mean()
        return tot / len(w_rows)
    if args.arch == 'looped':
        loss = 0.5 * tok_loss(forward_arch(model, x, args.posmode, POSbatch, 'looped', 1)) + 0.5 * tok_loss(forward_arch(model, x, args.posmode, POSbatch, 'looped', 2))
    else:
        loss = tok_loss(forward_arch(model, x, args.posmode, POSbatch, args.arch, 1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step == 0: first_loss = float(loss.item())
    if (step + 1) % 600 == 0: print(f'step {step+1}/{args.steps} loss {float(loss.item()):.4f} mined {len(mined)}', flush=True)
train_sec = round(time.time() - t0, 1)

# --- eval: trained width + frozen +1/+2 (ctx-capped) ---
def eval_width(wfmt, rec=2):
    pos = torch.tensor(posids_for(wfmt, args.posmode), dtype=torch.long)
    erng = np.random.default_rng(515000 + wfmt * 17 + args.seed % 1000)
    cells = []
    for c in [(wfmt, wfmt), (wfmt, wfmt - 1), (wfmt - 1, wfmt), (wfmt, 1), (1, wfmt)]:
        if c not in cells: cells.append(c)
    res = {}
    for (la, lb) in cells:
        pairs = [(sample_with_len(erng, la), sample_with_len(erng, lb)) for _ in range(args.eval_n)]
        outs = []
        for s in range(0, len(pairs), 256):
            outs += greedy(model, [prompt_of_W(a, b, wfmt) for a, b in pairs[s:s+256]], wfmt, args.posmode, pos, args.arch, rec)
        ex = 0; place = {}
        for (a, b), o in zip(pairs, outs):
            gold = answer_of_W(a, b, wfmt); odig = ''.join(c for c in o if c.isdigit())
            ex += 1 if odig == gold else 0
            for p in range(wfmt + 1):
                gch = gold[-1 - p]; och = odig[-1 - p] if p < len(odig) else None
                d = place.setdefault(p, [0, 0]); d[1] += 1; d[0] += 1 if och == gch else 0
        res[f'{la}x{lb}'] = {'exact': ex, 'n': len(pairs), 'acc': round(ex / len(pairs), 4),
                             'perPlaceBySig': {str(p): round(v[0] / v[1], 4) for p, v in sorted(place.items())}}
    tot_ex = sum(v['exact'] for v in res.values()); tot_n = sum(v['n'] for v in res.values())
    return {'cells': res, 'acc': round(tot_ex / tot_n, 4), 'exact': tot_ex, 'n': tot_n}

eval_out = {}
_evals = [4, 8, 12, 13, 14] if args.mixture else [w for w in (W, W + 1, W + 2) if 3 * w + 3 <= 48]
for wfmt in _evals:
    eval_out[f'W{wfmt}'] = eval_width(wfmt)
if args.arch == 'looped':
    for rc in (1, 2, 3, 4):
        eval_out[f'sweepW{W + 2}r{rc}'] = eval_width(W + 2, rc)
        eval_out[f'sweepW{W}r{rc}'] = eval_width(W, rc)

receipt = {'posmode': args.posmode, 'seed': args.seed, 'trainWidth': W, 'initBin': init_label,
           'steps': args.steps, 'lr': args.lr, 'draws': int(args.steps * args.bs), 'uweight': DEFAULT_UW,
           'arch': args.arch, 'carryBalance': args.carry_balance, 'recEval': args.rec_eval, 'mixture': args.mixture,
           'lossFirst': None if first_loss is None else round(first_loss, 4), 'trainSec': train_sec,
           'mined': mine_stats, 'eval': eval_out}
if args.bin_out:
    flat = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest(); receipt['binFloats'] = int(flat.size)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps({'posmode': args.posmode, 'seed': args.seed, 'trainWidth': W, 'mined': mine_stats,
                  'evalAcc': {k: v['acc'] for k, v in eval_out.items()}}, indent=1))
print('WROTE', args.out)

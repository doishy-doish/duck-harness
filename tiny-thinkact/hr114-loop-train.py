# hr114-loop-train.py (Haiku R53 I2 as repriced R54) — zero-gated loop extension, final-answer loss only.
# Forward: apply full 2-layer stack K times. Iter1 alpha1=1 init (baseline-exact at init);
# extra iterations alpha2..4 init 0 => identity => whole forward == baseline at init (lossless L1).
# Halt gate w (64+1=65 params, init 0): at eval, stop after iter>=1 when sigmoid(w.mean_pool(h))<0.5... 
#   defined: continue while gate>0.5, floor=1 application, hard cap=4. Worst-case FLOPs = 4x baseline (R54 restated).
# Ledger: +3 alphas +65 gate = +68 params over base (DECLARED waiver-L2; total reported).
# Train: always K=4 iterations (alphas learn), loss on final-iteration logits (no per-pass supervision — E3 fix).
# Falsifier (Haiku R53/R54): forced-K4 vs forced-K1(=baseline arch) at frozen widths n=8,10: confirm >=10pp both seeds
#   AND Spearman(steps_used_by_halt_rule, n) >= 0.8 AND all alpha_t>=1e-3; kill if gain <5pp or rho<0.3 or any alpha dead.
# Train widths: binary 2..5 digits plain MSD. Frozen test widths 6..10.
# --- PURE HELPERS BEGIN ---
VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 48
def ids_of(s): return [VOCAB.index(c) for c in s]
def prompt_bin_W(a, b, W): return f'{a:0{W}d}+{b:0{W}d}='
def answer_bin_W(a, b, W): return str(a + b).zfill(W + 1)
def sample_with_len(rng, ln):
    lo = 0 if ln == 1 else 10 ** (ln - 1)
    return int(rng.integers(lo, 10 ** ln))
def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
        for rank, idx in enumerate(order): r[idx] = rank
        return r
    rx, ry = ranks(xs), ranks(ys); n = len(xs)
    mx = sum(rx) / n; my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den > 0 else 0.0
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
ap.add_argument('--kmax', type=int, default=4)
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
args = ap.parse_args()

torch.manual_seed(args.seed + 777)
model = TinyLM()
with torch.no_grad():
    for name, o, i in model.SPEC:
        p = model.p[name]
        if i is None: p.fill_(1.0)
        else: p.normal_(0.0, 0.02)
# loop params: alphas[4] (alpha1 init 1.0 fixed? trainable init 1), halt gate w(64)+b
alphas = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]))
halt_w = torch.nn.Parameter(torch.zeros(64))
halt_b = torch.nn.Parameter(torch.zeros(1))
extra_params = [alphas, halt_w, halt_b]
n_base = sum(o * (i if i is not None else 1) for _, o, i in model.SPEC)
n_extra = int(sum(q.numel() for q in extra_params))

def stack_once(x):
    n = x.shape[0]; E, H, Dd2, F = model.E, model.layers, model.D, model.F
    h = x
    for l in range(model.layers):
        k = lambda z: f'blk.{l}.{z}'
        qkv = model._lin(model._norm(h, k('ln1.w')), k('attn.qkv_w'), 3 * E)
        q, kk, v = qkv.chunk(3, dim=-1)
        def heads(a): return a.reshape(n, L, H, Dd2).transpose(1, 2)
        q, kk, v = heads(q), heads(kk), heads(v)
        scores = (model._rot(q) @ model._rot(kk).transpose(-1, -2)) * (1.0 / math.sqrt(Dd2)) + model.maskT
        prob = torch.softmax(scores, dim=-1)
        z = (prob @ v).transpose(1, 2).reshape(n, L, E)
        h = h + model._lin(z, k('attn.out_w'), E)
        y = model._norm(h, k('ln2.w'))
        g = model._lin(y, k('mlp.gate_w'), F)
        h = h + model._lin(Fn.silu(g) * model._lin(y, k('mlp.up_w'), F), k('mlp.down_w'), E)
    return h

def forward_loop(t, kmax=None, halt_rule=False):
    kmax = args.kmax if kmax is None else kmax
    x = Fn.embedding(t, model.p['tok.weight'])
    steps_used = None
    for it in range(kmax):
        y = stack_once(x)
        a = alphas[it] if it < len(alphas) else torch.tensor(0.0)
        x = x + a * (y - x)
        if halt_rule and it >= 0:
            gate = torch.sigmoid((x.mean(dim=1) @ halt_w) + halt_b[0])  # [n]
            steps_used = it + 1
            # per-row halt handled in greedy via full-batch forced steps; here return gate for logging
    return model._lin(model._norm(x, 'ln_f.w'), 'head.weight', 13)

def build_row(prompt, target):
    row = ids_of(prompt + target); assert len(row) <= L, len(row)
    row = row + [0] * (L - len(row))
    wts = [1.0] * len(target); wts[-1] = args.uweight
    return row, ids_of(target), wts, len(prompt)

opt = torch.optim.Adam(list(model.p.values()) + extra_params, lr=args.lr)
rng = np.random.default_rng(args.seed + 31337)
t0 = time.time(); first_loss = None; trace = []
for step in range(args.steps):
    rows = []; items = []
    for _ in range(args.bs):
        W = int(rng.integers(2, 6))
        a = sample_with_len(rng, int(rng.integers(1, W + 1))); b = sample_with_len(rng, int(rng.integers(1, W + 1)))
        pr, tg = prompt_bin_W(a, b, W), answer_bin_W(a, b, W)
        r, t, wts, st = build_row(pr, tg); rows.append(r); items.append((t, wts, st))
    x = torch.tensor(rows, dtype=torch.long)
    logits = forward_loop(x)  # K=4 always in training, final loss only
    losses = []
    for i, (t, wts, st) in enumerate(items):
        tgt = torch.tensor(t, dtype=torch.long)
        lg = logits[i, st - 1:st - 1 + len(t)]
        losses.append(Fn.cross_entropy(lg, tgt, reduction='none') * torch.tensor(wts, dtype=torch.float32))
    loss = torch.cat(losses).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step == 0: first_loss = float(loss.item())
    if (step + 1) % 600 == 0:
        trace.append(round(float(loss.item()), 4)); print(f'step {step+1}/{args.steps} loss {float(loss.item()):.4f} alphas={[round(float(a),4) for a in alphas]}', flush=True)
train_sec = round(time.time() - t0, 1)

def greedy_width(W, kmax, halt=False):
    erng = np.random.default_rng(616000 + args.seed % 1000 + W * 17)
    pairs = [(sample_with_len(erng, int(erng.integers(1, W + 1))), sample_with_len(erng, int(erng.integers(1, W + 1)))) for _ in range(args.eval_n)]
    prompts = [prompt_bin_W(a, b, W) for a, b in pairs]
    golds = [answer_bin_W(a, b, W) for a, b in pairs]
    seqs = [ids_of(p) for p in prompts]; outs = [''] * len(seqs); model.eval()
    steps_per_row = [kmax] * len(seqs)
    with torch.no_grad():
        gen_len = W + 1
        for gi in range(gen_len):
            xx = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, sq in enumerate(seqs): xx[i, :len(sq)] = torch.tensor(sq)
            # per-row iteration count: run stack with per-row alpha scaling by halt decision from previous token step
            x = Fn.embedding(xx, model.p['tok.weight'])
            done = torch.zeros(len(seqs), dtype=torch.bool)
            used = torch.zeros(len(seqs), dtype=torch.long)
            for it in range(kmax):
                y = stack_once(x)
                a = alphas[it]
                if halt and it >= 1:
                    gate = torch.sigmoid((x.mean(dim=1) @ halt_w) + halt_b[0])
                    cont = gate > 0.5
                    a_row = torch.where(cont, a, torch.tensor(0.0))
                    x = x + a_row.view(-1, 1, 1) * (y - x)
                    used = used + cont.long()
                else:
                    x = x + a * (y - x); used = used + 1
            logits = model._lin(model._norm(x, 'ln_f.w'), 'head.weight', 13)
            for i, sq in enumerate(seqs):
                if gi == 0: steps_per_row[i] = int(used[i].item())
                k = int(torch.argmax(logits[i, len(sq) - 1]).item()); outs[i] += VOCAB[k]; sq.append(k)
    model.train()
    acc = sum(1 for o, g in zip(outs, golds) if o == g) / len(golds)
    return {'acc': round(acc, 4), 'n': len(golds), 'meanSteps': round(float(np.mean(steps_per_row)), 3)}

ev = {}
for W in [2, 3, 4, 5, 6, 8, 10]:
    ev[f'W{W}'] = {'K1': greedy_width(W, 1), 'K4': greedy_width(W, 4), 'halt': greedy_width(W, args.kmax, halt=True)}
widths = [2, 3, 4, 5, 6, 8, 10]
rho = spearman(widths, [ev[f'W{W}']['halt']['meanSteps'] for W in widths])
receipt = {'seed': args.seed, 'steps': args.steps, 'lr': args.lr, 'kmax': args.kmax,
           'lossFirst': round(first_loss, 4) if first_loss is not None else None, 'lossTrace600': trace,
           'trainSec': train_sec, 'alphas': [round(float(a), 6) for a in alphas],
           'ledger': {'baseParams': int(n_base), 'extraLoopParams': n_extra, 'totalDeclared': int(n_base + n_extra),
                      'worstCaseFlopsVsBaseline': f'{args.kmax}x (4 applications vs 1 baseline pass)'},
           'eval': ev, 'spearmanStepsVsWidth_halt': round(float(rho), 4)}
if args.bin_out:
    flat = np.concatenate([model.p[name].detach().numpy().reshape(-1) for name, o, i in model.SPEC] + [q.detach().numpy().reshape(-1) for q in extra_params]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest()
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt, indent=1)); print('WROTE', args.out)

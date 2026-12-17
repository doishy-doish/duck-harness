# hr085-magnitude.py — "thousands, no-carry" probe (user directive 2026-12-17).
# Q: given just a question (zero-shot parent), and with children's-textbook progression training,
#    what part of plain no-carry addition (by digit length) can the model get inherently?
# Modes: zero (parent zero-shot) | train (staged by digit-length +25% rehearsal, mastery gates)
#        | train-uniform (mixed lengths, same total steps) — matched-draws control.
import argparse, hashlib, json, sys, time
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, '.')
from importlib import import_module
TinyLM = import_module('hr084-torch-model').TinyLM

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['zero', 'train', 'train-uniform'])
ap.add_argument('--parent-bin', default='tiny-thinkact/parent-spec.bin')
ap.add_argument('--out', default='receipt.json')
ap.add_argument('--bin-out', default='')
args = ap.parse_args()

VOCAB = ['\n', '+', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '=']
L = 32
def ids_of(s): return [VOCAB.index(c) for c in s]

def gen_no_carry(length, rng, n):
    items = []
    for _ in range(n):
        a = 0; b = 0
        for pos in range(length):
            lo = 1 if (length > 1 and pos == 0) else 0
            ad = int(rng.integers(lo, 10))
            bd = int(rng.integers(0, 10 - ad))
            a = a * 10 + ad; b = b * 10 + bd
        items.append((a, b))
    return items

def prompt_of(a, b, native=False):
    if native: return str(a).zfill(2) + '+' + str(b).zfill(2) + '='
    return f'{a}+{b}='
def answer_of(a, b): return str(a + b)

def make_sets(seed, n=200):
    rng = np.random.default_rng(seed)
    sets = {}
    for length in (1, 2, 3, 4):
        sets[f'L{length}'] = gen_no_carry(length, rng, n)
    # native-format control: 2-digit zero-padded, digitwise no-carry
    items = []
    while len(items) < n:
        a = int(rng.integers(0, 100)); b = int(rng.integers(0, 100))
        if (a % 10) + (b % 10) <= 9 and (a // 10) + (b // 10) <= 9: items.append((a, b))
    sets['L2native'] = items
    # nativeFull: exact HR-083 training format — prompt zfill2, answer zfill3, operands 0..99 (carries allowed)
    sets['nativeFull'] = [(int(rng.integers(0, 100)), int(rng.integers(0, 100))) for _ in range(500)]
    return sets

torch.manual_seed(17)
model = TinyLM()
sha = hashlib.sha256(open(args.parent_bin, 'rb').read()).hexdigest()
assert sha == '30c89ac2e2e1d3dda9fdfa544e100a3414ffc15925359f7c2f3c4da6e649acfd', sha
model.load_bin(args.parent_bin)
opt = torch.optim.Adam(list(model.p.values()), lr=0.001)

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

def eval_set(items, width, native=False, padded=False):
    outs = []
    for s in range(0, len(items), 256):
        chunk = items[s:s+256]
        outs += greedy_outs([prompt_of(a, b, native) for a, b in chunk], width)
    exact = 0; per_digit = [0] * width
    for (a, b), o in zip(items, outs):
        gold = str(a + b).zfill(3) if padded else answer_of(a, b)
        if o == gold: exact += 1
        for d in range(width):
            if d < len(o) and d < len(gold) and o[d] == gold[d]: per_digit[d] += 1
    return {'exactPct': round(100.0 * exact / len(items), 2),
            'perDigitPctL2R': [round(100.0 * v / len(items), 2) for v in per_digit],
            'samplePreds': outs[:5], 'sampleGolds': [(str(a + b).zfill(3) if padded else answer_of(a, b)) for a, b in items[:5]]}

def train_batch(batch_items):
    rows = []; tgt = []; starts = []
    for a, b in batch_items:
        p = prompt_of(a, b); s = p + answer_of(a, b)
        row = ids_of(s); row = row + [0] * (L - len(row))
        rows.append(row); tgt.append(ids_of(answer_of(a, b))); starts.append(len(p))
    x = torch.tensor(rows, dtype=torch.long)
    logits = model(x)
    maxlen = max(len(t) for t in tgt)
    losses = []
    for j in range(maxlen):
        idx = [i for i in range(len(rows)) if len(tgt[i]) > j]
        if not idx: continue
        pos = torch.tensor([starts[i] + j - 1 for i in idx])
        sel = logits[idx, pos]
        tgt_j = torch.tensor([tgt[i][j] for i in idx], dtype=torch.long)
        losses.append(Fn.cross_entropy(sel, tgt_j))
    return torch.stack(losses).mean()

eval_sets = make_sets(4242)
receipt = {'mode': args.mode, 'parentBinSha256': sha}
stage_log = []
t0 = time.time()
if args.mode in ('train', 'train-uniform'):
    rng = np.random.default_rng(777)
    BS = 16
    if args.mode == 'train-uniform':
        total_steps = 2000
        for step in range(total_steps):
            batch = []
            for _ in range(BS):
                length = int(rng.integers(1, 5))
                batch += gen_no_carry(length, rng, 1)
            loss = train_batch(batch)
            opt.zero_grad(); loss.backward(); opt.step()
            if step == 0: receipt['lossFirst'] = round(float(loss.item()), 4)
        receipt['lossLast'] = round(float(loss.item()), 4)
        receipt['steps'] = total_steps; receipt['draws'] = total_steps * BS
    else:
        probe_rng = np.random.default_rng(999)
        probes = {length: gen_no_carry(length, probe_rng, 200) for length in (1, 2, 3, 4)}
        total_steps = 0
        for length in (1, 2, 3, 4):
            stage_start = total_steps
            base = eval_set(probes[length], length)['exactPct'] / 100.0
            advanced = False
            for step_in_stage in range(1, 401):
                batch = []
                n_main = int(round(0.75 * BS)) if length > 1 else BS
                batch += gen_no_carry(length, rng, n_main)
                while len(batch) < BS:
                    pl = int(rng.integers(1, length)) if length > 1 else length
                    batch += gen_no_carry(pl, rng, 1)
                loss = train_batch(batch)
                opt.zero_grad(); loss.backward(); opt.step()
                total_steps += 1
                if step_in_stage % 100 == 0:
                    acc = eval_set(probes[length], length)['exactPct'] / 100.0
                    if acc >= 0.90:
                        stage_log.append({'length': length, 'startStep': stage_start, 'endStep': total_steps,
                                          'probeAcc': acc, 'advancedBy': 'gate', 'probeAtStart': base})
                        advanced = True
                        break
            if not advanced:
                acc = eval_set(probes[length], length)['exactPct'] / 100.0
                stage_log.append({'length': length, 'startStep': stage_start, 'endStep': total_steps,
                                  'probeAcc': acc, 'advancedBy': 'budget', 'probeAtStart': base})
            if step_in_stage == 1 and 'lossFirst' not in receipt:
                receipt['lossFirst'] = round(float(loss.item()), 4)
        receipt['lossLast'] = round(float(loss.item()), 4)
        receipt['steps'] = total_steps; receipt['draws'] = total_steps * BS
        receipt['stages'] = stage_log
receipt['trainSec'] = round(time.time() - t0, 2)
model.eval()
results = {}
for name, items in eval_sets.items():
    if name == 'nativeFull':
        results[name] = eval_set(items, 3, native=True, padded=True)
    elif name == 'L2native':
        results[name] = eval_set(items, 3, native=True, padded=True)
    else:
        width = int(name[1])
        results[name] = eval_set(items, width, native=False)
receipt['zeroShotOrFinal'] = results
if args.bin_out:
    flat = np.concatenate([model.p[n].detach().numpy().reshape(-1) for n, o, i in model.SPEC]).astype(np.float32)
    flat.tofile(args.bin_out)
    receipt['binSha256'] = hashlib.sha256(flat.tobytes()).hexdigest()
    receipt['binFloats'] = int(flat.size)
json.dump(receipt, open(args.out, 'w'), indent=1)
print(json.dumps(receipt))

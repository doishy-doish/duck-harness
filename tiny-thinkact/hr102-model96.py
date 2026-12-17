# hr084-torch-model.py — PyTorch replica of the TF.js TinyLM forward (eval-bin.js forwardT), exact semantics.
# Weights layout: bin SPEC order, [out,in] row-major (same file the TF.js path loads). Params stored [out,in]; matmul x @ W.t().
import math
import torch
import torch.nn.functional as Fn

V, L = 13, 96

def spec(E=64, layers=2, H=2, F=170):
    S = [('tok.weight', V, E), ('ln_f.w', E, None), ('head.weight', V, E)]
    for l in range(layers):
        g = lambda n: f'blk.{l}.{n}'
        S += [(g('ln1.w'), E, None), (g('attn.qkv_w'), 3*E, E), (g('attn.out_w'), E, E),
              (g('ln2.w'), E, None), (g('mlp.gate_w'), F, E), (g('mlp.up_w'), F, E), (g('mlp.down_w'), E, F)]
    return S

class TinyLM(torch.nn.Module):
    def __init__(self, E=64, layers=2, H=2, F=170):
        super().__init__()
        self.E, self.layers, self.H, self.F = E, layers, H, F
        self.D = E // H
        self.SPEC = spec(E, layers, H, F)
        # NOTE: plain dict, NOT ParameterDict — nn.Module forbids '.' in parameter names (our SPEC names are dotted).
        # Leaves still autograd-track .grad for parity; sanitized registration comes with the trainer port.
        self.p = {}
        for name, o, i in self.SPEC:
            shape = (o,) if i is None else (o, i)
            self.p[name] = torch.nn.Parameter(torch.zeros(shape))
        # RoPE tables: freq f(t,j) = t * 10000**(-2j/D), j in [0, D/2)
        t = torch.arange(L, dtype=torch.float32)
        j = torch.arange(self.D // 2, dtype=torch.float32)
        ang = t[:, None] * (10000.0 ** (-2 * j[None, :] / self.D))  # [L, D/2]
        self.register_buffer('cosT', ang.cos().view(1, 1, L, self.D // 2))
        self.register_buffer('sinT', ang.sin().view(1, 1, L, self.D // 2))
        mask = torch.where(torch.arange(L)[None, :] > torch.arange(L)[:, None],
                           torch.tensor(-1e9), torch.tensor(0.0))
        self.register_buffer('maskT', mask.view(1, 1, L, L))

    def load_bin(self, path):
        flat = torch.from_file(path, shared=True, size=0, dtype=torch.float32) if False else None
        import numpy as np
        arr = np.fromfile(path, dtype=np.float32)
        total = sum(o * (i if i is not None else 1) for _, o, i in self.SPEC)
        assert len(arr) == total, f'bin floats {len(arr)} != spec {total}'
        off = 0
        with torch.no_grad():
            for name, o, i in self.SPEC:
                n = o * (i if i is not None else 1)
                shape = (o,) if i is None else (o, i)
                self.p[name].copy_(torch.from_numpy(arr[off:off+n].reshape(shape).copy()))
                off += n
        return self

    def _lin(self, x, name, out):
        return Fn.linear(x, self.p[name])

    def _norm(self, x, name):
        # TF.js normT: x * rsqrt(mean(x^2)+1e-6) * w  (RMSNorm, no mean subtraction, no bias)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.p[name]

    def _rot(self, a):
        # a: [n,H,L,D]; adjacent-pair rotation exactly as TF.js rot()
        n, Hh, _, D = a.shape
        r = a.reshape(n, Hh, L, D // 2, 2)
        e, o = r[..., 0], r[..., 1]
        out = torch.stack([e * self.cosT - o * self.sinT, e * self.sinT + o * self.cosT], dim=-1)
        return out.reshape(n, Hh, L, D)

    def forward(self, t):
        n = t.shape[0]
        E, H, D, F = self.E, self.H, self.D, self.F
        x = Fn.embedding(t, self.p['tok.weight'])
        for l in range(self.layers):
            k = lambda z: f'blk.{l}.{z}'
            qkv = self._lin(self._norm(x, k('ln1.w')), k('attn.qkv_w'), 3 * E)
            q, kk, v = qkv.chunk(3, dim=-1)
            def heads(a):
                return a.reshape(n, L, H, D).transpose(1, 2)
            q, kk, v = heads(q), heads(kk), heads(v)
            scores = (self._rot(q) @ self._rot(kk).transpose(-1, -2)) * (1.0 / math.sqrt(D)) + self.maskT
            prob = torch.softmax(scores, dim=-1)
            z = (prob @ v).transpose(1, 2).reshape(n, L, E)
            x = x + self._lin(z, k('attn.out_w'), E)
            y = self._norm(x, k('ln2.w'))
            g = self._lin(y, k('mlp.gate_w'), F)
            x = x + self._lin(Fn.silu(g) * self._lin(y, k('mlp.up_w'), F), k('mlp.down_w'), E)
        return self._lin(self._norm(x, 'ln_f.w'), 'head.weight', V)

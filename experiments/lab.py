"""Experiment harness for the lab-08 byte-level GPT (<=1M params, 10k updates, batch 64, ctx 256).

Usage: python experiments/lab.py --name NAME [--field value ...]   (any Cfg field)
Evaluation (language_metrics) is copied verbatim from dl-practical8.py so scores match.
"""
import argparse, dataclasses, json, math, os, sys, time
from dataclasses import dataclass, asdict
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "tinyshakespeare.txt"


@dataclass
class Cfg:
    # architecture
    width: int = 128
    heads: int = 4
    kv_heads: int = 0            # 0 -> heads; < heads -> GQA, 1 -> MQA
    head_dim: int = 0            # 0 -> width // heads
    mlp: str = "swiglu"          # swiglu | gelu
    learn_beta: bool = True      # swiglu: learnable per-channel swish beta (False -> SiLU)
    mlp_hidden: int = 0          # 0 -> 8/3*width (swiglu) or 4*width (gelu), rounded to 16
    prelude: int = 0             # unique blocks before the core
    core: int = 4                # unique blocks in the (possibly repeated) core
    repeats: int = 1             # fixed number of core repeats (weight tying across depth)
    coda: int = 0
    inject: str = "none"         # core-repeat input injection: none | add | adapter
    pattern: str = "G"           # repeating per-unique-block attention type: G global, L sliding window
    window: int = 64
    global_pos: str = "rope"     # rope | nope
    local_pos: str = "rope"
    pos_emb: bool = False        # learned absolute position embedding
    rope_base: float = 10000.0
    qk_norm: bool = True
    parallax: bool = False
    head_router: str = "none"    # none | dense | sigmoid | topk
    shared_heads: int = 0        # topk: heads always on
    topk: int = 2                # topk: routed heads kept per token
    balance: float = 0.01        # topk: load-balancing loss weight
    residual: str = "add"        # add | gdn2 | attnres
    res_heads: int = 4
    res_dk: int = 16
    res_v: str = "identity"      # identity | proj
    res_gate: str = "head"       # head | channel
    tie: bool = True
    value_embed: int = 0         # value-embedding tables (U-net paired: table j used by block j and block n-1-j)
    smear: bool = False          # gated add of previous token's embedding (1-token look-back)
    bigram: int = 0              # hashed (prev, cur) byte-pair embedding buckets, 0 disables
    unet: bool = False           # learned-scalar skips from first half of blocks to mirrored second half
    dropout: float = 0.0
    attn_dropout: float = 0.0
    layer_drop: float = 0.0      # stochastic depth per sublayer (add residual only)
    input_noise: float = 0.0     # prob. of replacing an input byte with a random byte (targets untouched)
    softcap: float = 0.0         # logit soft-cap, 0 disables
    mtp: int = 0                 # extra future bytes predicted (auxiliary)
    mtp_weight: float = 0.3
    mtp_decay: bool = True       # anneal mtp weight to 0 by end of training
    # optimisation
    opt: str = "muon"            # muon | adamw
    lr: float = 0.02             # muon lr (matrices)
    adam_lr: float = 0.004       # adam lr (embeddings, norms, scalars; all params if opt=adamw)
    wd: float = 0.0
    momentum: float = 0.95
    warmup: int = 200
    schedule: str = "wsd"        # wsd | cos | lin | const
    decay_frac: float = 0.3
    decay_shape: str = "linear"  # wsd cooldown: linear | sqrt (1 - sqrt)
    min_frac: float = 0.0
    steps: int = 10000
    batch: int = 64
    ema: float = 0.0             # 0 disables; e.g. 0.999
    seed: int = 3801
    eval_every: int = 500
    log_every: int = 10
    compile: bool = True
    compile_mode: str = "default"  # torch.compile mode for the loss fn: default | reduce-overhead | max-autotune-no-cudagraphs
    compile_opt: bool = False      # compile the Newton-Schulz orthogonalisation in Muon
    project: str = "dlprac8"


# ----------------------------------------------------------------------------- model
def rope(x, base):
    T, D = x.shape[-2], x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    f = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), inv)
    cos, sin = f.cos().to(x.dtype), f.sin().to(x.dtype)
    a, b = x[..., : D // 2], x[..., D // 2 :]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Attention(nn.Module):
    def __init__(self, c, local):
        super().__init__()
        d, H, G = c.width, c.heads, c.kv_heads or c.heads
        assert H % G == 0, "heads must be a multiple of kv_heads"
        hd = c.head_dim or d // H
        self.H, self.G, self.hd, self.c = H, G, hd, c
        self.window = c.window if local else 0
        self.rope = (c.local_pos if local else c.global_pos) == "rope"
        self.q = nn.Linear(d, H * hd, bias=False)
        self.kv = nn.Linear(d, 2 * G * hd, bias=False)
        self.o = nn.Linear(H * hd, d, bias=False)
        if c.qk_norm:
            self.qg, self.kg = nn.Parameter(torch.ones(hd)), nn.Parameter(torch.ones(hd))
        if c.parallax:
            self.r = nn.Linear(d, H * hd, bias=False)
            self.rg = nn.Parameter(torch.zeros(hd))  # zero gain -> exactly softmax attention at init
        if c.head_router != "none":
            self.router = nn.Linear(d, H - c.shared_heads if c.head_router == "topk" else H, bias=False)
            nn.init.zeros_(self.router.weight)
        self.aux = None

    def mask(self, T, device):
        i = torch.arange(T, device=device)
        m = i[None, :] <= i[:, None]
        if self.window:
            m = m & (i[:, None] - i[None, :] < self.window)
        return m

    def route(self, x):
        c, H = self.c, self.H
        logits = self.router(x).float()
        if c.head_router == "dense":
            return logits.softmax(-1) * H
        if c.head_router == "sigmoid":
            return 2 * torch.sigmoid(logits)
        # topk with optional shared heads (MoH style); routed weights renormalised over kept heads
        R = H - c.shared_heads
        p = logits.softmax(-1)
        val, idx = p.topk(c.topk, -1)
        gate = torch.zeros_like(p).scatter(-1, idx, val / val.sum(-1, keepdim=True)) * c.topk
        if self.training:
            frac = torch.zeros_like(p).scatter(-1, idx, 1.0).flatten(0, -2).mean(0) / c.topk
            self.aux = R * (frac * p.flatten(0, -2).mean(0)).sum()
        shared = torch.ones(*p.shape[:-1], c.shared_heads, device=p.device)
        return torch.cat([shared, gate], -1)

    def forward(self, x, ve=None):
        B, T, _ = x.shape
        H, G, hd = self.H, self.G, self.hd
        q = self.q(x).view(B, T, H, hd).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, G, hd).permute(2, 0, 3, 1, 4)
        if ve is not None:
            v = v + ve.view(B, T, G, hd).transpose(1, 2)
        if self.c.qk_norm:
            q, k = F.rms_norm(q, (hd,)) * self.qg, F.rms_norm(k, (hd,)) * self.kg
        if self.rope:
            q, k = rope(q, self.c.rope_base), rope(k, self.c.rope_base)
        if self.c.parallax:
            kk, vv = k.repeat_interleave(H // G, 1), v.repeat_interleave(H // G, 1)
            s = (q @ kk.transpose(-1, -2)) / math.sqrt(hd)
            s = s.masked_fill(~self.mask(T, x.device), float("-inf"))
            P = s.float().softmax(-1).to(q.dtype)
            if self.training and self.c.attn_dropout:
                P = F.dropout(P, self.c.attn_dropout)
            rho = F.rms_norm(self.r(x).view(B, T, H, hd).transpose(1, 2), (hd,)) * self.rg
            if self.rope:
                rho = rope(rho, self.c.rope_base)
            P2 = P * (rho @ kk.transpose(-1, -2))
            h = (P @ vv) * (1 + P2.sum(-1, keepdim=True)) - P2 @ vv
        elif self.window:
            h = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask(T, x.device), enable_gqa=G != H,
                                               dropout_p=self.c.attn_dropout if self.training else 0.0)
        else:
            h = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=G != H,
                                               dropout_p=self.c.attn_dropout if self.training else 0.0)
        if self.c.head_router != "none":
            h = h * self.route(x).to(h.dtype).transpose(1, 2)[..., None]
        return self.o(h.transpose(1, 2).reshape(B, T, H * hd))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, self.kind = c.width, c.mlp
        hid = c.mlp_hidden or (int(8 / 3 * d) // 16 * 16 if c.mlp == "swiglu" else 4 * d)
        if c.mlp == "swiglu":
            self.up = nn.Linear(d, 2 * hid, bias=False)
            self.beta = nn.Parameter(torch.ones(hid), requires_grad=c.learn_beta)  # x * sigmoid(beta * x)
        else:
            self.up = nn.Linear(d, hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)

    def forward(self, x):
        if self.kind == "swiglu":
            a, b = self.up(x).chunk(2, -1)
            return self.down(a * torch.sigmoid(self.beta * a) * b)
        return self.down(F.gelu(self.up(x)))


class DepthGDN2(nn.Module):
    """Gated DeltaNet-2 write/read over depth: S <- (I - k(b*k)^T) Diag(alpha) S + k (w*v)^T ; out = S^T q."""

    def __init__(self, c):
        super().__init__()
        d, H, dk = c.width, c.res_heads, c.res_dk
        self.H, self.dk, self.dv, self.c = H, dk, d // H, c
        self.qk = nn.Linear(d, 2 * H * dk, bias=False)
        self.v = nn.Linear(d, d, bias=False) if c.res_v == "proj" else None
        ch = c.res_gate == "channel"
        self.b = nn.Linear(d, H * dk if ch else H)        # erase gate
        self.w = nn.Linear(d, d if ch else H)             # write gate
        self.f = nn.Linear(d, H * dk if ch else H, bias=False)  # decay
        nn.init.zeros_(self.b.bias); nn.init.constant_(self.w.bias, 2.0)
        self.a = nn.Parameter(torch.zeros(H))
        self.delta = nn.Parameter(torch.full((H * dk if ch else H,), -3.0))

    def forward(self, S, u):
        B, T, d = u.shape
        H, dk, dv = self.H, self.dk, self.dv
        q, k = self.qk(u).view(B, T, 2, H, dk).unbind(2)
        q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
        v = (self.v(u) if self.v is not None else u).float().view(B, T, H, dv)
        b = torch.sigmoid(self.b(u).float()).view(B, T, H, -1)
        w = torch.sigmoid(self.w(u).float()).view(B, T, H, -1)
        g = -self.a.exp().repeat_interleave(self.delta.numel() // H) * F.softplus(self.f(u).float() + self.delta)
        alpha = g.exp().view(B, T, H, -1, 1)
        z = w * v
        if S is None:
            S = k[..., :, None] * z[..., None, :]
        else:
            Sb = alpha * S
            r = torch.einsum("bthkv,bthk->bthv", Sb, b * k)
            S = Sb + k[..., :, None] * (z - r)[..., None, :]
        out = torch.einsum("bthkv,bthk->bthv", S, q).reshape(B, T, d)
        return S, out.to(u.dtype)


class Block(nn.Module):
    def __init__(self, c, local):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(c.width), nn.RMSNorm(c.width)
        self.attn, self.mlp = Attention(c, local), MLP(c)
        self.drop = nn.Dropout(c.dropout)
        if c.residual == "gdn2":
            self.wa, self.wm = DepthGDN2(c), DepthGDN2(c)
        if c.residual == "attnres":
            self.qa, self.qm = nn.Parameter(torch.zeros(c.width)), nn.Parameter(torch.zeros(c.width))

    def sub_attn(self, h, ve=None):
        return self.drop(self.attn(self.n1(h), ve))

    def sub_mlp(self, h):
        return self.drop(self.mlp(self.n2(h)))


def attnres_mix(q, vals):
    V = torch.stack(vals, 0)                     # (L, B, T, d)
    w = (F.rms_norm(V, (V.size(-1),)) * q).sum(-1).float().softmax(0).to(V.dtype)
    return (w[..., None] * V).sum(0)


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        n = c.prelude + c.core + c.coda
        self.blocks = nn.ModuleList(Block(c, c.pattern[i % len(c.pattern)] == "L") for i in range(n))
        self.order = (list(range(c.prelude)) + list(range(c.prelude, c.prelude + c.core)) * c.repeats
                      + list(range(c.prelude + c.core, n)))
        self.token = nn.Embedding(256, c.width)
        self.position = nn.Embedding(256, c.width) if c.pos_emb else None
        self.norm = nn.RMSNorm(c.width)
        self.head = None if c.tie else nn.Linear(c.width, 256, bias=False)
        if c.inject == "adapter":
            self.adapter = nn.Linear(2 * c.width, c.width, bias=False)
        if c.residual == "gdn2":
            self.w0 = DepthGDN2(c)
        if c.residual == "attnres":
            self.qf = nn.Parameter(torch.zeros(c.width))
        kvd = (c.kv_heads or c.heads) * (c.head_dim or c.width // c.heads)
        self.value_embed = nn.ModuleList(nn.Embedding(256, kvd) for _ in range(c.value_embed))
        if c.smear:
            self.smear_gate = nn.Linear(c.width, 1, bias=False)
            self.smear_lambda = nn.Parameter(torch.zeros(1))
        if c.bigram:
            self.bigram_embed = nn.Embedding(c.bigram, c.width)
        if c.unet:
            self.unet_lambda = nn.Parameter(torch.zeros(len(self.order) // 2))
        self.mtp = nn.ModuleList(nn.Linear(c.width, c.width, bias=False) for _ in range(c.mtp))
        self.mtp_norm = nn.ModuleList(nn.RMSNorm(c.width) for _ in range(c.mtp))
        self.apply(self._init)
        if c.bigram:
            nn.init.zeros_(self.bigram_embed.weight)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=m.in_features ** -0.5)
            if getattr(m, "_zero", False):
                nn.init.zeros_(m.weight)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=self.c.width ** -0.5 if self.c.tie else 1.0)
        for name, sub in m.named_children():
            if name in ("o", "down"):
                nn.init.normal_(sub.weight, std=0.5 * sub.in_features ** -0.5)
            if name == "router":
                nn.init.zeros_(sub.weight)

    def logits(self, h):
        z = F.linear(h, self.token.weight) if self.head is None else self.head(h)
        if self.c.softcap:
            z = self.c.softcap * torch.tanh(z / self.c.softcap)
        return z

    def skip(self, u):
        p = self.c.layer_drop
        if not self.training or not p:
            return u
        keep = (torch.rand(u.size(0), 1, 1, device=u.device) > p).to(u.dtype)
        return u * keep / (1 - p)

    def hidden(self, tokens):
        c = self.c
        x = self.token(tokens)
        if self.position is not None:
            x = x + self.position(torch.arange(tokens.size(1), device=tokens.device))
        if c.bigram:
            prev = F.pad(tokens[:, :-1], (1, 0))
            x = x + self.bigram_embed((prev * 1031 + tokens * 7) % c.bigram)
        if c.smear:
            xp = F.pad(x[:, :-1], (0, 0, 1, 0))
            x = x + self.smear_lambda * torch.sigmoid(self.smear_gate(x)) * xp
        L = len(self.order)
        ves = [None] * L
        for j, emb in enumerate(self.value_embed):
            ve = emb(tokens)
            ves[j] = ve
            if L - 1 - j != j:
                ves[L - 1 - j] = ve
        core_start = c.prelude
        if c.residual == "add":
            h, e = x, None
            skips = []
            for i, bi in enumerate(self.order):
                if c.unet:
                    if i < L // 2:
                        skips.append(h)
                    elif i >= L - L // 2:
                        h = h + self.unet_lambda[L - 1 - i] * skips[L - 1 - i]
                if bi == core_start and i >= c.prelude and c.repeats > 1 and c.inject != "none":
                    if e is None:
                        e = h
                    elif c.inject == "add":
                        h = h + e
                    else:
                        h = self.adapter(torch.cat([h, e], -1))
                blk = self.blocks[bi]
                h = h + self.skip(blk.sub_attn(h, ves[i]))
                h = h + self.skip(blk.sub_mlp(h))
        elif c.residual == "gdn2":
            S, h = self.w0(None, x)
            for i, bi in enumerate(self.order):
                blk = self.blocks[bi]
                S, h = blk.wa(S, blk.sub_attn(h, ves[i]))
                S, h = blk.wm(S, blk.sub_mlp(h))
        else:  # attnres
            vals = [x]
            for i, bi in enumerate(self.order):
                blk = self.blocks[bi]
                vals.append(blk.sub_attn(attnres_mix(blk.qa, vals), ves[i]))
                vals.append(blk.sub_mlp(attnres_mix(blk.qm, vals)))
            h = attnres_mix(self.qf, vals)
        return self.norm(h)

    def forward(self, tokens):
        return self.logits(self.hidden(tokens))

    def aux_loss(self):
        a = [m.attn.aux for m in self.blocks if m.attn.aux is not None]
        return sum(a) if a else 0.0


def build_model(c):
    return Model(c)


# ----------------------------------------------------------------------------- muon
@torch.no_grad()
def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tr = G.size(0) > G.size(1)
    if tr:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tr else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, wd=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.setdefault("buf", torch.zeros_like(p))
                buf.lerp_(p.grad, 1 - g["momentum"])
                u = newton_schulz(p.grad.lerp(buf, g["momentum"]))
                p.mul_(1 - g["lr"] * g["wd"])
                p.add_(u, alpha=-g["lr"] * max(1, p.size(0) / p.size(1)) ** 0.5)


def optimisers(model, c):
    mat, other = [], []
    for n, p in model.named_parameters():
        emb = any(k in n for k in ("token", "position", "embed", "smear"))
        (mat if p.ndim == 2 and not emb and n != "head.weight" else other).append(p)
    if c.opt == "adamw":
        decay = [p for p in mat]
        return [torch.optim.AdamW([dict(params=decay, weight_decay=c.wd), dict(params=other, weight_decay=0.0)],
                                  lr=c.adam_lr, betas=(0.9, 0.95), fused=True)]
    return [Muon(mat, lr=c.lr, momentum=c.momentum, wd=c.wd),
            torch.optim.AdamW(other, lr=c.adam_lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)]


def lr_mult(step, c):
    if step < c.warmup:
        return (step + 1) / c.warmup
    t = (step - c.warmup) / max(1, c.steps - c.warmup)
    lo = c.min_frac
    if c.schedule == "cos":
        return lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * t))
    if c.schedule == "lin":
        return lo + (1 - lo) * (1 - t)
    if c.schedule == "wsd":
        s = 1 - c.decay_frac
        if t < s:
            return 1.0
        f = (t - s) / c.decay_frac
        return lo + (1 - lo) * (1 - (math.sqrt(f) if c.decay_shape == "sqrt" else f))
    return 1.0


# ----------------------------------------------------------------------------- data / eval (eval copied verbatim)
def text_data(split="train"):
    data = DATA.read_bytes()
    a, b = int(.8*len(data)), int(.9*len(data))
    parts = {"train": data[:a], "validation": data[a:b], "test": data[b:]}
    return torch.tensor(list(parts[split]), dtype=torch.long)


@torch.no_grad()
def language_metrics(model, tokens, device='cpu', batch=32, context=256):
    """Evaluate next-byte loss in non-overlapping windows, counting each target once."""
    model.eval()
    x_windows, y_windows = [], []
    total, count = 0.0, 0
    for start in range(0, len(tokens)-1, context):
        end = min(start+context, len(tokens)-1)
        x_windows.append(tokens[start:end])
        y_windows.append(tokens[start+1:end+1])
        # Group windows by length so the shorter final window is included in the score.
        if len(x_windows) == batch or end == len(tokens)-1:
            groups = {}
            for x, y in zip(x_windows, y_windows):
                groups.setdefault(len(x), []).append((x, y))
            for length, group in groups.items():
                x = torch.stack([p[0] for p in group]).to(device)
                y = torch.stack([p[1] for p in group]).to(device)
                logits = model(x)
                total += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='sum'))
                count += y.numel()
            x_windows, y_windows = [], []
    if not count:
        raise ValueError('at least two tokens required')
    nll = total/count
    return {'nll_nats_per_byte': nll, 'bits_per_byte': nll/math.log(2),
            'perplexity': math.exp(nll), 'target_bytes': count, 'context': context}


def model_size(model):
    p = sum(x.numel() for x in model.parameters())
    b = sum(x.numel() for x in model.buffers())
    return p, b


# ----------------------------------------------------------------------------- train
def train(c, name):
    import wandb
    torch.manual_seed(c.seed)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build_model(c).to(device)
    params, buffers = model_size(model)
    print(f"{name}: params {params} buffers {buffers}", flush=True)
    if params + buffers > 1_000_000:
        raise SystemExit(f"over budget: {params + buffers}")
    run = wandb.init(project=c.project, name=name, config=dict(asdict(c), params=params, buffers=buffers),
                     reinit=True)
    tokens = text_data("train").to(device)
    val = text_data("validation")
    opts = optimisers(model, c)
    base = [[g["lr"] for g in o.param_groups] for o in opts]
    ema = [p.detach().clone() for p in model.parameters()] if c.ema else None
    span = 256 + 1 + c.mtp

    def loss_fn(x, ys, mtp_w):
        h = model.hidden(x)
        loss = F.cross_entropy(model.logits(h).flatten(0, 1), ys[0].flatten())
        total = loss
        for k, (proj, nrm) in enumerate(zip(model.mtp, model.mtp_norm)):
            lk = F.cross_entropy(model.logits(nrm(proj(h))).flatten(0, 1).float(), ys[k + 1].flatten())
            total = total + mtp_w * lk
        if c.head_router == "topk":
            total = total + c.balance * model.aux_loss()
        return total, loss

    step_fn = torch.compile(loss_fn, mode=c.compile_mode) if c.compile else loss_fn
    if c.compile_opt:
        global newton_schulz
        newton_schulz = torch.compile(newton_schulz, dynamic=False)
    gen = torch.Generator(device=device).manual_seed(c.seed)
    best, t0 = None, time.time()
    for step in range(c.steps):
        m = lr_mult(step, c)
        for o, bl in zip(opts, base):
            for g, b in zip(o.param_groups, bl):
                g["lr"] = b * m
        starts = torch.randint(len(tokens) - span, (c.batch,), device=device, generator=gen)
        win = tokens[starts[:, None] + torch.arange(span, device=device)]
        x = win[:, :256]
        if c.input_noise:
            noise = torch.rand(x.shape, device=device, generator=gen) < c.input_noise
            x = torch.where(noise, torch.randint(0, 256, x.shape, device=device, generator=gen), x)
        ys = [win[:, 1 + k: 257 + k] for k in range(c.mtp + 1)]
        mtp_w = c.mtp_weight * ((1 - step / c.steps) if c.mtp_decay else 1.0)
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total, loss = step_fn(x, ys, torch.tensor(mtp_w, device=device))
        for o in opts:
            o.zero_grad(set_to_none=True)
        total.backward()
        gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for p in model.parameters()], 1 - c.ema)
        if step % c.log_every == 0 or step == c.steps - 1:
            wandb.log(dict(train_loss=loss.item(), total_loss=total.item(), grad_norm=gn.item(), lr_mult=m,
                           elapsed=time.time() - t0), step=step + 1)
        if (step + 1) % c.eval_every == 0 or step == c.steps - 1:
            nll = language_metrics(model, val, device)["nll_nats_per_byte"]
            log = dict(val_nll=nll)
            if ema is not None:
                raw = [p.detach().clone() for p in model.parameters()]
                with torch.no_grad():
                    for p, e in zip(model.parameters(), ema):
                        p.copy_(e)
                log["val_nll_ema"] = language_metrics(model, val, device)["nll_nats_per_byte"]
                with torch.no_grad():
                    for p, r in zip(model.parameters(), raw):
                        p.copy_(r)
            wandb.log(log, step=step + 1)
            print(f"{name} {step + 1}: loss {loss.item():.4f} " + " ".join(f"{k} {v:.4f}" for k, v in log.items())
                  + f" ({time.time() - t0:.0f}s)", flush=True)
    final = log.get("val_nll_ema", log["val_nll"]) if ema is not None else log["val_nll"]
    res = dict(name=name, params=params, buffers=buffers, val_nll=log["val_nll"], final=final,
               seconds=time.time() - t0, cfg=asdict(c))
    run.summary.update(dict(final_val_nll=final))
    run.finish()
    out = ROOT / "experiments" / "results"
    out.mkdir(exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    return res


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--count", action="store_true", help="print parameter count and exit")
    for f in dataclasses.fields(Cfg):
        t = f.type if not isinstance(f.type, str) else eval(f.type)
        if t is bool:
            ap.add_argument("--" + f.name, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            ap.add_argument("--" + f.name, type=t, default=f.default)
    a = ap.parse_args()
    c = Cfg(**{f.name: getattr(a, f.name) for f in dataclasses.fields(Cfg)})
    return a, c


if __name__ == "__main__":
    a, c = parse()
    if a.count:
        print(sum(model_size(build_model(c))))
        sys.exit()
    train(c, a.name)

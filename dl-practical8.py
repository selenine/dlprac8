# Frozen best configuration (experiments/RESULTS.md, sweep HERO): val NLL 1.3438 mean over 8 seeds (sd .004).
# Set STUDENT_ID, then run this file or paste it into one notebook cell.
import ast
import hashlib
import json
import math
import random
import re
import zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STUDENT_ID = "studentID"
DATA_DIR = Path("data")

# %% Model and training settings
# Recurrent-depth GPT: prelude block -> shared core blocks repeated (input re-added each pass) -> coda block.
# Trained with random core depth (gradient through the last 3 passes), evaluated at depth 4.
CONFIG = dict(task="gpt", steps=10000, batch_size=64,
              width=144, heads=4, kv_heads=2, mlp_hidden=384,
              prelude=1, core=2, coda=1, rand_repeats=2.5, max_repeats=6, bptt=3, eval_repeats=4,
              dropout=0.15, mtp=2, mtp_weight=0.3,
              muon_lr=0.02, muon_momentum=0.95, weight_decay=0.6, adam_lr=0.004,
              warmup=200, decay_frac=0.3, rope_base=10000.0, compile=True)


def rope(x, base):
    T, D = x.shape[-2], x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    f = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), inv)
    cos, sin = f.cos().to(x.dtype), f.sin().to(x.dtype)
    a, b = x[..., :D//2], x[..., D//2:]
    return torch.cat([a*cos - b*sin, a*sin + b*cos], -1)


class Attention(nn.Module):
    """Causal GQA attention with QK RMS-norm and RoPE."""
    def __init__(self, width, heads, kv_heads):
        super().__init__()
        self.H, self.G, self.hd = heads, kv_heads, width // heads
        self.q = nn.Linear(width, heads*self.hd, bias=False)
        self.kv = nn.Linear(width, 2*kv_heads*self.hd, bias=False)
        self.o = nn.Linear(heads*self.hd, width, bias=False)
        self.qg, self.kg = nn.Parameter(torch.ones(self.hd)), nn.Parameter(torch.ones(self.hd))

    def forward(self, x):
        B, T, _ = x.shape
        H, G, hd = self.H, self.G, self.hd
        q = self.q(x).view(B, T, H, hd).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, G, hd).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (hd,))*self.qg, F.rms_norm(k, (hd,))*self.kg
        q, k = rope(q, CONFIG["rope_base"]), rope(k, CONFIG["rope_base"])
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=G != H)
        return self.o(h.transpose(1, 2).reshape(B, T, H*hd))


class MLP(nn.Module):
    """SwiGLU with a learnable per-channel swish beta."""
    def __init__(self, width, hidden):
        super().__init__()
        self.up = nn.Linear(width, 2*hidden, bias=False)
        self.beta = nn.Parameter(torch.ones(hidden))
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        a, b = self.up(x).chunk(2, -1)
        return self.down(a*torch.sigmoid(self.beta*a)*b)


class Block(nn.Module):
    def __init__(self, width, heads, kv_heads, hidden, dropout):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(width), nn.RMSNorm(width)
        self.attn, self.mlp = Attention(width, heads, kv_heads), MLP(width, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        h = h + self.drop(self.attn(self.n1(h)))
        return h + self.drop(self.mlp(self.n2(h)))


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        n = c["prelude"] + c["core"] + c["coda"]
        self.blocks = nn.ModuleList(Block(c["width"], c["heads"], c["kv_heads"], c["mlp_hidden"], c["dropout"])
                                    for _ in range(n))
        self.token = nn.Embedding(256, c["width"])   # tied with the output head
        self.norm = nn.RMSNorm(c["width"])
        # multi-byte prediction heads (training-only auxiliary loss for bytes t+2, t+3)
        self.mtp = nn.ModuleList(nn.Linear(c["width"], c["width"], bias=False) for _ in range(c["mtp"]))
        self.mtp_norm = nn.ModuleList(nn.RMSNorm(c["width"]) for _ in range(c["mtp"]))
        self.train_repeats = c["eval_repeats"]
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=m.in_features**-0.5)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=self.c["width"]**-0.5)
        for name, sub in m.named_children():
            if name in ("o", "down"):
                nn.init.normal_(sub.weight, std=0.5*sub.in_features**-0.5)

    def hidden(self, tokens):
        c = self.c
        P, C = c["prelude"], c["core"]
        r = self.train_repeats if self.training else c["eval_repeats"]
        order = list(range(P)) + list(range(P, P+C))*r + list(range(P+C, len(self.blocks)))
        # truncated backprop through depth: only the last `bptt` core passes get gradients
        no_grad_end = P + C*(r - c["bptt"]) if self.training and r > c["bptt"] else -1
        grad = torch.is_grad_enabled()
        h, e = self.token(tokens), None
        for i, b in enumerate(order):
            if b == P and i >= P:            # start of a core pass
                if e is None:
                    e = h                    # remember the prelude output ...
                else:
                    h = h + e                # ... and re-inject it before every later pass
            with torch.set_grad_enabled(grad and not P <= i < no_grad_end):
                h = self.blocks[b](h)
        return self.norm(h)

    def logits(self, h):
        return F.linear(h, self.token.weight)

    def forward(self, tokens):
        return self.logits(self.hidden(tokens))


def build_model():
    return Model(CONFIG)

MAX_PARAMETERS, MAX_STEPS, MAX_BATCH = (1000000, 10000, 64)

# %% Data, evaluation and submission
def program_source():
    if "__file__" in globals():
        source = Path(__file__).read_text()
    else:
        source = get_ipython().history_manager.input_hist_raw[-1].rstrip() + "\n"
    tree = ast.parse(source)
    names = {getattr(node, "name", "") for node in tree.body}
    if not {"build_model", "run", "save_submission"} <= names:
        raise ValueError("Paste the complete program into one notebook cell and run that cell.")
    return source


def model_size(model):
    parameters = sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters())
    buffers = sum(b.numel()*(2 if b.is_complex() else 1) for b in model.buffers())
    if parameters + buffers > MAX_PARAMETERS:
        raise ValueError(f"Model has {parameters + buffers} values; limit is {MAX_PARAMETERS}.")
    return parameters, buffers


def save_submission(folder, source, history, metrics, size, seed, split):
    stem = "lab-08"
    code = folder / (stem + "-code.py")
    code.write_text(source)
    names = [f"batch-{i:02d}.txt" for i in range(1, 11)]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    updates = {"model": CONFIG["steps"]}
    result = dict(format=6, lab=8, seed=seed, config=dict(CONFIG),
                  parameters=size[0], buffer_elements=size[1], updates=updates,
                  protocol="comp3801-gpt-context256-v1-" + split, code_sha256=digest(code),
                  metrics=metrics, loss=history,
                  samples_sha256={name: digest(folder/"samples"/name) for name in names})
    record = folder / (stem + "-results.json")
    record.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    archive = folder.with_name(folder.name + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as pack:
        for path in [code, record] + [folder/"samples"/name for name in names]:
            pack.write(path, path.relative_to(folder))
    print(json.dumps(metrics, indent=2))
    print("Submission:", archive.resolve())
    return result


def show_results(history, folder):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 2.5))
    curves = np.array(history)
    plt.plot(curves[:, 0], curves[:, 1])
    plt.xlabel("Update"); plt.ylabel("Loss"); plt.tight_layout(); plt.show()
    print((folder/"samples/batch-01.txt").read_text(encoding="utf-8", errors="replace"))


def download(url, path, expected):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        from urllib.request import urlretrieve
        temporary = path.with_suffix(".download")
        try:
            urlretrieve(url, temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                raise ValueError("Download checksum differs: " + str(path))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Cached file checksum differs: " + str(path))
    return path

def text_data(split="train"):
    path = download("https://raw.githubusercontent.com/cwkx/research-data/main/datasets/shakespeare.txt",
                    DATA_DIR/"tinyshakespeare.txt",
                    "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed")
    data = path.read_bytes()
    a, b = int(.8*len(data)), int(.9*len(data))
    parts = {"train": data[:a], "validation": data[a:b], "test": data[b:]}
    return torch.tensor(list(parts[split]), dtype=torch.long)

def text_batch(tokens, batch, context=256, generator=None):
    if len(tokens) <= context:
        raise ValueError('text split is too short')
    starts = torch.randint(len(tokens)-context, (batch,), device=tokens.device, generator=generator)
    positions = torch.arange(context+1, device=tokens.device)
    windows = tokens[starts[:, None] + positions]
    return windows[:, :-1], windows[:, 1:]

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

# %% Training
@torch.no_grad()
def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tall = G.size(0) > G.size(1)
    if tall:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a*X + (b*A + c*A @ A) @ X
    return (X.T if tall else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Momentum-orthogonalised updates for weight matrices, with decoupled weight decay."""
    def __init__(self, params, lr, momentum, wd, orth):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))
        self.orth = orth

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.lerp_(p.grad, 1 - g["momentum"])
                u = self.orth(p.grad.lerp(buf, g["momentum"]))
                p.mul_(1 - g["lr"]*g["wd"])
                p.add_(u, alpha=-g["lr"]*max(1, p.size(0)/p.size(1))**0.5)


def lr_mult(step):
    """Linear warmup, constant, then linear cooldown to 0 over the last decay_frac (WSD)."""
    if step < CONFIG["warmup"]:
        return (step + 1) / CONFIG["warmup"]
    t = (step - CONFIG["warmup"]) / max(1, CONFIG["steps"] - CONFIG["warmup"])
    s = 1 - CONFIG["decay_frac"]
    return 1.0 if t < s else 1 - (t - s)/CONFIG["decay_frac"]


def sample_depth(rng):
    """Random core depth: log-normal Poisson with mean rand_repeats (Huginn-style), clipped."""
    sigma = 0.5
    tau = rng.gauss(math.log(max(CONFIG["rand_repeats"] - 1, 1e-3)) - sigma**2/2, sigma)
    lim, k, p = math.exp(-math.exp(tau)), 0, 1.0
    while True:
        p *= rng.random()
        if p <= lim:
            break
        k += 1
    return max(1, min(CONFIG["max_repeats"], 1 + k))


def train(model, device):
    tokens = text_data().to(device)
    cuda = str(device).startswith("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    matrices = [p for n, p in model.named_parameters() if p.ndim == 2 and "token" not in n]
    others = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "token" not in n)]
    orth = torch.compile(newton_schulz, dynamic=False) if CONFIG["compile"] and cuda else newton_schulz
    optimisers = [Muon(matrices, CONFIG["muon_lr"], CONFIG["muon_momentum"], CONFIG["weight_decay"], orth),
                  torch.optim.AdamW(others, lr=CONFIG["adam_lr"], betas=(0.9, 0.95), weight_decay=0.0)]
    base = [[g["lr"] for g in o.param_groups] for o in optimisers]
    mtp = CONFIG["mtp"]

    def loss_fn(x, ys):
        h = model.hidden(x)
        loss = F.cross_entropy(model.logits(h).flatten(0, 1), ys[0].flatten())
        total = loss
        for k, (proj, norm) in enumerate(zip(model.mtp, model.mtp_norm)):
            z = model.logits(norm(proj(h))).flatten(0, 1).float()
            total = total + CONFIG["mtp_weight"]*F.cross_entropy(z, ys[k + 1].flatten())
        return total, loss

    torch._dynamo.config.cache_size_limit = 64    # one graph per sampled depth
    step_fn = torch.compile(loss_fn, mode="reduce-overhead") if CONFIG["compile"] and cuda else loss_fn
    depth_rng = random.Random(torch.initial_seed())
    history = []
    model.train()
    for step in range(1, CONFIG["steps"] + 1):
        m = lr_mult(step - 1)
        for o, lrs in zip(optimisers, base):
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr*m
        xs, ys = text_batch(tokens, CONFIG["batch_size"], context=256 + mtp)
        x = xs[:, :256].to(device)
        ys = [ys[:, k:256 + k].to(device) for k in range(mtp + 1)]
        model.train_repeats = sample_depth(depth_rng)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            total, loss = step_fn(x, ys)
        for o in optimisers:
            o.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in optimisers:
            o.step()
        if step == 1 or step % max(1, CONFIG["steps"]//40) == 0 or step == CONFIG["steps"]:
            history.append([step, round(loss.item(), 6)])
        if step == 1 or step % max(1, CONFIG["steps"]//10) == 0 or step == CONFIG["steps"]:
            print(f"{step} / {CONFIG['steps']}: loss {loss.item():.4f}", flush=True)
    model.eval()
    return history

@torch.no_grad()
def generate(model, tokens, length=512, temperature=.8, generator=None):
    model.eval()
    for _ in range(length-tokens.size(1)):
        logits = model(tokens[:, -256:])[:, -1] / temperature
        next_token = torch.multinomial(logits.softmax(-1), 1, generator=generator)
        tokens = torch.cat([tokens, next_token], dim=1)
    return tokens


@torch.no_grad()
def text_score(model, folder, device, split):
    model.eval()
    scores = language_metrics(model, text_data(split), device, batch=32, context=256)
    metrics = {key: scores[key] for key in ("nll_nats_per_byte", "target_bytes")}
    rng = torch.Generator(device=device).manual_seed(921)
    prefixes = [b"ROMEO:\n ", b"JULIET:\n", b"First Ci", b"KING:\n  "]*2
    for batch in range(10):
        tokens = torch.tensor([list(prefix) for prefix in prefixes], device=device)
        tokens = generate(model, tokens, length=512, temperature=.8, generator=rng)
        samples = [f"=== Sample {i+1:02d} ===\n".encode() + bytes(row.tolist())
                   for i, row in enumerate(tokens)]
        (folder/f"batch-{batch+1:02d}.txt").write_bytes(b"\n\n".join(samples) + b"\n")
    return metrics

# %% Run the experiment
def run(out=None, device=None, seed=3801, split="validation", show=True):
    source = program_source()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", STUDENT_ID):
        raise ValueError("Use letters, digits, underscore or hyphen for STUDENT_ID.")
    if CONFIG["task"] != "gpt":
        raise ValueError("Keep task='gpt' in CONFIG.")
    if not 1 <= CONFIG["steps"] <= MAX_STEPS or not 1 <= CONFIG["batch_size"] <= MAX_BATCH:
        raise ValueError("Training steps or batch size exceeds the practical limit.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    folder = Path(out or f"lab-08-{STUDENT_ID}")
    (folder/"samples").mkdir(parents=True, exist_ok=True)
    model = build_model().to(device)
    size = model_size(model)
    history = train(model, device)
    metrics = text_score(model, folder/"samples", device, split)
    result = save_submission(folder, source, history, metrics, size, seed, split)
    if show:
        show_results(history, folder)
    return result


if __name__ == "__main__":
    run()

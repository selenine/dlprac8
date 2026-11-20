# Lab 8 experiment log

Score: validation next-byte NLL (nats/byte), `language_metrics` copied verbatim. Original script: **1.783**.
All runs: 10k updates, batch 64, ctx 256, ≤1M params+buffers. wandb project `dlprac8`.
Noise: ±~0.004 per run (same config, different seeds spans ~0.008) → decisions use 2-seed means from sweep J on.

## Key finding
Overfitting dominates: 10k×64×256 ≈ 180 epochs of the 892KB train split. Unregularised runs peak ~1.50 at step 500 then
diverge (train 0.6 / val 2.4). Strong decoupled Muon weight decay + dropout + multi-byte-prediction (MTP) fixes it.
Strong-wd runs plateau mid-training and only improve in the WSD cooldown, so compare final steps only.

## Regularisation (base 128×4 SwiGLU, Muon lr .02, WSD 30%)
| sweep | finding |
|---|---|
| R | wd 2 → 1.403; dropout .2+MTP2 → 1.403; dropout alone ≤1.42; 2k steps no good |
| C | wd2+d.2+MTP2(constant) 1.388 best; input-noise, stochastic depth, EMA (with wd) all hurt |
| D | wd 1 1.364 > wd 1.5/2; MTP 3/4 or weight .5 no better; attn dropout hurts |
| E | flat basin wd .5–1 × dropout .1–.2: 1.3595–1.3645 → **wd 1, dropout .1, MTP 2 @ .3 constant** |

## Optimisation
| sweep | finding |
|---|---|
| F | Muon lr .02 optimal (.01/.03/.05 worse); Adam lr .002–.004 flat; WSD 30% > WSD 50% > lin > cos |
| G | warmup 50/500, momentum .9/.98, WSD 20%, 1−sqrt cooldown, Adam .003: none better; batch 32 worse (1.385) |
→ **Muon lr .02 mom .95, Adam .004, warmup 200, WSD 30% linear cooldown, batch 64.**

## Architecture (one decision at a time)
| step | sweep | result |
|---|---|---|
| 1 shape | H | 120×5 1.354 / 112×6 1.358 / 96×8 1.362 / 128×4 1.361±.002 / 144×4 1.364 / 128×5 1.372 / 160×3 1.374 / 192×2 1.381 → **120×5** |
| 2 MLP | I | all within noise (1.3575–1.371); bigger MLP slightly worse → keep **SwiGLU 320, learnable β** |
| 3 heads | J | 2-seed means: h4kv2+MLP352 1.3576, h4 1.3584, h6 1.3588, MQA 1.3635, h12hd16kv2 1.3643, h6kv2 1.3669 → **GQA h4 kv2, MLP 352** |
| 4 local/global | K | 2-seed means (global NoPE, local RoPE): LG w32 1.3655, LG w128 1.3674, LG w64 1.3675, GL w64 1.3781, all-NoPE 1.4456 → none beat ref; **keep all-global RoPE** |

## Autonomous sweeps L+ (plan, 2026-11-20)
Ref = J best (120×5, GQA h4 kv2, SwiGLU 352, wd 1, d .1, MTP2 const) = **1.3576**. Adopt a change only if 2-seed mean beats current best by ≥0.003.
L position (LG w32 + RoPE globals, rope_base 1k/100k, learned abs pos) → M recurrent depth (prelude/core/repeats/coda/inject) →
N head routing (dense/sigmoid/topk) → O depth residual (attnres, gdn2 shrunk to fit ≤1M) → P parallax / untied head → combine winners + web ideas.

| sweep | finding |
|---|---|
| L | 2-seed means: learned abs pos 1.3583, rope_base 100k 1.3591, rope_base 1k 1.3605, LG w32 with RoPE globals 1.3640 → none beat ref 1.3576; **keep RoPE 10k** |

### Throughput (2026-11-20)
Solo run ≈10 ms/step. 8 runs time-sliced: 63 s/1000 steps. `--compile_opt true --compile_mode reduce-overhead` (compiled Newton–Schulz + CUDA graphs): 54 s.
**CUDA MPS** (now auto-started by sweep.sh): 16 runs in 61 s/1000 steps vs 106 s without → ~1.7×. 24 runs → RAM thrash/stall, so cap at 16.
`TORCHINDUCTOR_COMPILE_THREADS=1` stops each run spawning ~13 idle compile workers (that is what was filling RAM).
From M on, every sweep re-runs the ref with the fast compile flags (numerics differ slightly from earlier sweeps).
| M | fast-compile ref 1.3624 (s1 1.3684 / s3801 1.3564 — same seeds as J gave 1.3538/1.3613: **seeds do not reproduce**, per-run noise ≈ ±0.006). unet 1.3622, ve1 1.3646, ve2 1.3666, smear+unet 1.3682, smear 1.3690, ve1+smear+unet 1.3739, **bigram512 1.3988 (clearly worse)**. Nothing clearly beats ref. |
| Z | noise calibration: ref × 8 seeds, fast-compile vs default (running) |
| Z | ref × 8 seeds: fast-compile 1.3614 (sd .0054), default 1.3616 (sd .0067) → fast flags harmless. **True ref = 1.3615 ± 0.0015**; earlier 1.3576 was a lucky 2-seed draw. Per-run sd ≈ .006, so 2-seed decisions in H–J were within noise. |

**New protocol from N on:** 4 seeds/config (11–14), ref = 1.3615. Promote anything < 1.3575 to 8 more seeds.
| N | 4-seed means: **prelude1+core3×2+coda1, inject add 1.3493 (−.012 vs ref, ~4σ)**; same no-inject 1.3541; core5×2 1.3580; inject adapter 1.3639 (+28k params). → recurrent depth with additive re-injection is the first real win. |

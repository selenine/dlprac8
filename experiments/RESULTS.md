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
| O | confirm: p1c3r2k1-add seeds 15–18 1.3595 → **pooled 8 seeds 1.3544** (N's 1.3493 was partly luck). c5r2-add 1.3534, p1c3r3k1-add 1.3555, p1c3r4k1-add 1.3575. All recurrent variants ≈ −0.007 vs ref and indistinguishable; more repeats don't help. **New base: prelude1+core3×2+coda1, inject add.** |
| P | (p1c3r2k1 base) ref 1.3575; **random depth (mean 2.5, bptt 2) 1.3578 at depth 2 but ≈1.350 at eval depth 3–4** (paired, every seed −.007…−.010; fixed-depth model collapses beyond depth 3); adapter identity-init 1.3634 (adapter itself hurts); Huginn noise s0 1.5131 (bad at fixed depth). **New base: rand_repeats 2.5, bptt 2, eval_repeats 4.** |
| S | (rand-depth base, eval depth 4; base P-rand 3 seeds 1.3497) emb wd .1 1.3504; late dropout (on at 50%) 1.3544; iteration embeddings 1.3576; per-iteration LoRA r2 1.3579 → **none help**. Iteration embeddings/LoRA likely hurt because depths ≥4 are rarely sampled in training yet used at eval. |

Note 2026-11-20: container memory limit 29.2 GB; 16 random-depth runs OOM-killed 5 runs silently (S + P-rand s23, re-run). Random-depth sweeps use 12 jobs.
| T | ref 1.3530 → **pooled with P-rand: base = 1.3519 (8 seeds)**. width144 + 4 unique blocks (p1c2k1, mlp384, 994k) 1.3506 (−.001, noise); z-loss 1e-4 1.3554 (worse). Keep base. |
| Q | head router topk(2 shared+1) 1.3544, dense 1.3553, parallax 1.3624 (+72k params) → none beat base 1.3519. |
| R2 | untied head 1.3623 (worse); attnres 1.3750 (1 seed, others GPU-OOM at depth ≤6; +.023 → dropped); gdn2 (dk8) diverged ~step 5000 (1.84 → 2.49), dropped. NB both lose inject/bptt (add-path only). |
| U1 | wd .6 1.3508 (≈ base), dropout .05 1.3583 (worse), wd 1.5 1.3635 (worse). |
| U2 | wd .6 + dropout .15 1.3503, dropout .15 1.3542, wd .4 1.3605 (worse). Flat basin wd .6–1 × dropout .1–.15 (1.350–1.352, all within noise) → regularisation already near-optimal for the recurrent model. |

### Status after L–U (2026-11-20)
**Best: 1.3519 (8 seeds)** — 120-wide, prelude 1 + core 3 + coda 1, core input re-added each pass, random training depth (mean 2.5, grad through last 2), eval depth 4; GQA h4/kv2, SwiGLU 352, Muon .02, wd 1, dropout .1, MTP 2. Ties within noise: wd .6 ± dropout .15 (1.3503–1.3508), width 144 + 4 blocks (1.3506).
Real gains this round: recurrent depth (−.007 vs 1.3615) and random-depth training + deeper eval (another ≈ −.003 to −.004 on 8-seed means).
No gain: local/global attention, position variants, value embeddings, smear, bigram, U-net, head routing, parallax, attnres, gdn2, untied head, iteration embeddings, per-iteration LoRA, embedding wd, late dropout, z-loss.

### V — random-depth tuning (4 seeds, base = current best, eval depth 4)
| config | val NLL | NLL at eval depth 1..6 |
|---|---|---|
| rand 2.5, bptt 3 | **1.3491** | 1.3742 1.3552 1.3492 1.3490 1.3522 1.3573 |
| rand 3, bptt 3 | 1.3514 | 1.3792 1.3593 1.3527 1.3514 1.3532 1.3567 |
| rand 3, bptt 2 | 1.3575 | 1.3797 1.3655 1.3588 1.3575 1.3598 1.3646 |
| rand 2, bptt 2 | 1.3581 | 1.3770 1.3610 1.3559 1.3581 1.3649 1.3749 |
| rand 3.5, bptt 2 | 1.3670 | 1.3939 1.3769 1.3695 1.3671 1.3682 1.3717 |
Gradient through 3 passes helps (~0.005 vs ref); raising the mean depth with bptt 2 hurts. Eval depth 3–4 is best in every config.

### W — 8-seed confirm of tied candidates (seeds 101–108, same batch)
| config | val NLL (8 seeds) | pooled with earlier seeds |
|---|---|---|
| wd .6, dropout .15 | **1.3497** | 1.3499 (12) |
| width 144, 4 blocks (994k) | 1.3526 | 1.3519 (12) |
| ref (wd 1, dropout .1) | 1.3557 | 1.3538 (16) |
wd .6 + dropout .15 is confirmed as ~0.004 better than ref; the width trade is not a clear win.

### HERO — stack every improvement (2026-11-27, seeds 201–208)
Combined bptt 3 (V), wd .6 + dropout .15 (W) and width 144 + 4 unique blocks (W), rand depth 2.5, eval depth 4.
| config | val NLL | NLL at eval depth 1..6 |
|---|---|---|
| **w144, p1 c2 k1, MLP 384 (994k), 8 seeds** | **1.3438** (sd .0041) | 1.3784 1.3593 1.3478 1.3438 1.3450 1.3497 |
| w120, p1 c3 k1, MLP 352 (913k), 4 seeds | 1.3463 (sd .0052) | 1.3714 1.3542 1.3472 1.3463 1.3488 1.3533 |
The gains roughly add: −0.006 vs the previous best (1.3499), ≈4 standard errors. Width 144 edges out 120 but within noise.
NB the instance was recycled before this sweep: torch 2.14.1 cu130 → cu132; wandb had to be reinstalled.
**Frozen into `dl-practical8.py`** (w144 config).

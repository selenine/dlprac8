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

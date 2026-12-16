# Quantizing looped transformers

## Seven-model evaluation

[Full results](results/seven/tables.md) · [WikiText-2 and LAMBADA](results/seven/slide24.csv) · [GSM8K](results/seven/slide27.csv) · [Sample counts and revisions](results/seven/audit.csv) · [Reproduction guide](SEVEN_MODELS.md)

The extension adds Ouro Thinking 1.4B and 2.6B, evaluates R-Llama and Huginn on GSM8K, and fills both missing LoopedMoE 4-bit cache settings. All seven models have six WikiText-2 and LAMBADA configurations and eight GSM8K configurations. Run `python experiments/verify_seven.py` to check all 140 scores offline.

## Original five-model experiments

A looped (recurrent-depth) transformer runs one shared block `T` times. The weights are stored once,
but they are read in every loop, every loop writes its own KV cache, and the same rounding error
enters in every loop. This course project asks which properties of the loop help us quantize
such a model, and checks each of them on five models.

| model | parameters | loops | state change at the last loop |
|---|---:|---:|---:|
| Ouro-1.4B | 1.4 B | 4 | 26% |
| Ouro-2.6B | 2.6 B | 4 | 21% |
| R-Llama-1.4B | 1.4 B | 32 | 0.2% |
| Huginn-3.5B | 3.5 B | 32 | 1.6% |
| LoopedMoE-8.8B | 8.8 B (mixture of experts) | 8 | 18% |

The slides are in [slides/loop_quant.pptx](slides/loop_quant.pptx).

## The problem

Plain round-to-nearest quantization (groups of 128) is costly, and the loop makes it worse:

| perplexity increase over BF16 | W4 weights | W3 weights | W4 + 3-bit cache, each loop alone | GSM8K: BF16 → W4 + 3-bit cache |
|---|---:|---:|---:|---:|
| Ouro-1.4B (T=4) | +14% | +224% | +71% | 80.0% → 25.5% |
| Ouro-2.6B (T=4) | +13% | +84% | +32% | 90.0% → 62.5% |
| R-Llama-1.4B (T=32) | +7% | +53% | +26% | – |
| Huginn-3.5B (T=32) | +4% | +25% | +8% | – |
| LoopedMoE-8.8B (T=8) | +4% | +24% | +8% | 82.5% → 67.5% |

The same weight error enters again in every loop (in Huginn the error of the state doubles from loop 1 to loop 32), and the
KV cache is stored once per loop, so it is the part we most want to compress and the part that breaks most easily.

## Method

Each step uses something that comes from looping the block. The first three techniques are published;
this repository reimplements them, runs them on the same models, and checks when each one helps. The fourth is a small change of our own.

| property of the loop | what we do with it | source |
|---|---|---|
| Every loop feeds the same weights a different input distribution | **Calibrate on all loops.** GPTQ with the input statistics of every loop, each loop given equal weight | [GPTQ](https://arxiv.org/abs/2210.17323), [trajectory calibration](https://arxiv.org/abs/2609.30820) |
| An error made in an early loop fades; an error made in the last loops stays | **Spend bits late.** One nested weight file (4 + 4 bits); early loops read 4 bits, the last loops read 8 | [RAMP](https://arxiv.org/abs/2610.13041) |
| The state converges, so neighbouring loops have similar keys and values | **Store changes.** Predict the cache of loop `t` from the rebuilt cache of loop `t-1` and quantize only the difference | [XQuant-CL](https://arxiv.org/abs/2508.10395) (across layers), [Looped Latent Attention](https://arxiv.org/abs/2607.15456) (across loops) |
| Some loops and layers react to an error much more than others | **Weight the errors, then set the bits.** Measure how far each cache error moves the output, then pick the bits of every (layer, loop, K/V) with the smallest weighted error for the same budget | our change |

The earlier idea of this project was to predict the quantization error and subtract it. It does not
work: the predicted and true errors have a cosine of about 0.25, about 97% of the error is left, and neither
perplexity nor GSM8K improves ([predict_results/](predict_results/)).

### Details

- **Calibration.** Let `H_t` be the GPTQ Hessian from the inputs of loop `t`. Summing them lets the loops
  with large activations dominate, so `bal` uses `H = Σ_t H_t / tr(H_t)`. The equal weighting is our own small change. The other variants are `first`, `last`,
  `sum`, and `skip1` (all but loop 1).
- **Schedule.** A loop reads either the 4-bit plane, or that plane plus a 4-bit plane of its residual.
  This saves weight reads, not storage: the file holds both planes.
- **Cache.** The encoder stores `Q(K_t - α K̂_{t-1})`, where `K̂_{t-1}` is the rebuilt cache of the previous loop, so the decoder
  can repeat the prediction and errors do not pile up. There is one scalar `α` per layer, loop, and K or V,
  fitted on the training split. A loop with 0 bits stores nothing and uses only the prediction.
  The reported bits include the scale factors.
- **Weighted bits (our change).** The hand-made patterns, such as 4-3-3-2, give every layer, and K and V, the same bits. We replace them in three steps
  (`kv.plan_bits`, `experiments/exp9_bits.py`):
  1. The error of any choice can be computed without running the model: `E_t = κ(b_t) (R_t + α_t² E_{t-1})`, where `R_t` is the energy
     the prediction misses and `κ(b)` is the share a `b`-bit quantizer leaves. Both are measured once on 16 training sequences.
  2. Each error gets a measured weight: disturb the K or V of one loop in a quarter of the layers and take the KL divergence of the output per unit
     of relative error. Rounding noise and "store nothing" are measured separately, because the second is a systematic error.
  3. Search all bit sequences of each chain for the smallest weighted error at the given budget (bisection on a Lagrange multiplier).

  Allocating bits by weighted error is classic in video coding. [LoopQuant](https://arxiv.org/abs/2610.16368) and RAMP already choose precision per loop. We set it per layer,
  loop, and K/V for cache differences, with weights measured at the size of the real errors. We compared against these papers by searching them for the idea, not by a full survey.

## Results

All numbers are **simulated** quantization: values are rounded to the low-bit grid and then computed in
BF16. They show accuracy at a given number of bits. There is no low-bit kernel and no speed claim.
ΔNLL is the extra negative log-likelihood per token over BF16; 0.01 is about 1% in perplexity.

### What the loops do

![Loop dynamics](results/figs/fig1_dynamics.png)

Top: how much the state, the keys, and the values change from one loop to the next. Bottom: only one loop uses
4-bit weights; light bars show the error right after it, dark bars show what is left at the output. With 32 loops an
error made in loop 1 is mostly forgotten (R-Llama keeps 3% of it, Huginn 11%). The Ouro models stop after four loops
and keep about half. An error made in the last loop always reaches the output.

LoopedMoE separates two properties that go together in the other models: its state never settles (it still changes by 18% in the last loop), but it
forgets 86% of an error made in loop 1. Forgetting errors is what makes late bits work; settling is what lets the cache stop storing.

### 1. Calibrate on all loops

![Calibration](results/figs/fig2_calibration.png)

| W4 PPL | BF16 | RTN | loop 1 | last loop | all, summed | all but loop 1 | all, equal weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro-1.4B | 9.71 | 11.09 | 11.55 | 10.78 | 10.63 | 10.75 | **10.52** |
| Ouro-2.6B | 8.63 | 9.72 | 9.51 | 9.22 | 9.27 | **9.18** | 9.18 |
| R-Llama-1.4B | 33.27 | 35.65 | 35.16 | 34.09 | 34.07 | **33.96** | 34.01 |
| Huginn-3.5B | 10.39 | 10.82 | 10.94 | 10.68 | 10.64 | **10.61** | 10.64 |
| LoopedMoE-8.8B | 11.43 | 11.93 | 11.83 | 11.85 | 11.75 | **11.72** | 11.74 |

| W3 PPL | BF16 | RTN | loop 1 | last loop | all, summed | all but loop 1 | all, equal weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro-1.4B | 9.71 | 31.49 | 41.08 | 25.04 | 16.53 | 18.15 | **15.47** |
| Ouro-2.6B | 8.63 | 15.84 | 14.45 | 13.01 | **11.91** | 12.03 | 11.99 |
| R-Llama-1.4B | 33.27 | 50.84 | 42.11 | 37.82 | 37.51 | **37.33** | 37.42 |
| Huginn-3.5B | 10.39 | 13.02 | 12.93 | 11.93 | **11.59** | 11.61 | 11.60 |
| LoopedMoE-8.8B | 11.43 | 14.20 | 13.32 | 13.68 | **12.66** | 12.67 | 12.72 |

Equal weighting removes 39–68% of the loss of uncalibrated W4 and 46–72% of the loss at W3. It is clearly the
best choice only on Ouro-1.4B; on the other models all choices that include the later loops are close.
Calibrating on loop 1 alone can be worse than not calibrating.

![Transfer between loops](results/figs/fig5_transfer.png)

Why one set of weights is enough: each cell is the output error of 4-bit layers, divided by the error of weights calibrated on that very loop (median over layers).
Weights from loop 1 fit later loops badly. Weights from all loops are within a few percent of the per-loop optimum almost everywhere, so separate weights per loop would gain almost nothing.

![Layer types](results/figs/fig10_parts.png)

Only one kind of layer at W4. Which part suffers most depends on the model; in R-Llama and Huginn it includes the small adapter that mixes the input back into the state in every loop.

### 2. Spend bits late

![Schedule](results/figs/fig3_schedule.png)

| ΔNLL, 5 bits read per loop | first quarter gets 8 b | every loop 5 b | last quarter gets 8 b | (all 4 b) |
|---|---:|---:|---:|---:|
| Ouro-1.4B (T=4) | +0.0912 | +0.0321 | +0.0712 | +0.1315 |
| Ouro-2.6B (T=4) | +0.1076 | +0.0167 | +0.0362 | +0.1194 |
| R-Llama-1.4B (T=32) | +0.0692 | +0.0211 | -0.0003 | +0.0696 |
| Huginn-3.5B (T=32) | +0.0418 | +0.0079 | +0.0007 | +0.0416 |
| LoopedMoE-8.8B (T=8) | +0.0359 | +0.0144 | +0.0181 | +0.0416 |

All three schedules read 5 bits per weight per loop. With 32 loops, extra bits in the last quarter are nearly lossless
and extra bits in the first quarter do nothing. With 4 loops the state has not converged, and plain 5-bit weights in
every loop are better than either schedule. LoopedMoE with 8 loops is in between: late bits are twice as good as early bits, and even bits are still slightly ahead.

![Same model, different loop counts](results/figs/fig8_loops.png)

The control experiment: one model, only `T` changes. In Huginn, late bits overtake even bits between 16 and 32 loops, and storing nothing in the second half of the
loops goes from unusable (T=4: +0.62) to free (T=32). Ouro-1.4B at 2 to 8 loops never gets that far.

### 3. Store changes in the cache

![Cache](results/figs/fig4_cache.png)

| ΔNLL at the given average bits | 3 bits, each loop alone | about 3 bits, differences | fewest bits below 0.05, each loop alone | fewest bits below 0.05, differences |
|---|---:|---:|---:|---:|
| Ouro-1.4B (T=4) | +0.2753 (3.19 b) | +0.0401 (3.19 b) | 4.19 | **3.19** |
| Ouro-2.6B (T=4) | +0.1247 (3.19 b) | +0.0180 (3.19 b) | 4.19 | **2.94** |
| R-Llama-1.4B (T=32) | +0.1381 (3.38 b) | -0.0001 (3.41 b) | 4.38 | **0.36** |
| Huginn-3.5B (T=32) | +0.0324 (3.25 b) | -0.0000 (3.28 b) | 3.25 | **0.91** |
| LoopedMoE-8.8B (T=8) | +0.0242 (3.38 b) | +0.0029 (3.50 b) | 3.38 | **2.38** |

With 32 loops, less than one bit per value is enough: after the first 4 to 12 loops nothing is stored, and the prediction
from the previous loop is good enough. With 4 or 8 loops, differences save about one bit. The simpler alternative, to stop updating the cache
after loop `k` (yellow in the figure), is worse at almost every size. `experiments/tables.py` prints the full sweep.

![Why the difference cache works](results/figs/fig7_cache_parts.png)

Left: the prediction must come from the rebuilt cache (closed loop). Predicting from the original values lets errors pile up and is about 5 to 260 times worse. Middle: keys gain more from differences than values.
Right: with 32 loops only the last loop's cache must be precise; with 4 loops every loop matters.

### 4. Weight the errors, then set the bits (our change)

![Weighted bits](results/figs/fig9_autobits.png)

| cache bits | hand-made, ΔNLL | equal weights | measured weights | measured − hand-made [95% CI] | LAMBADA, hand-made → measured | best on training text |
|---|---:|---:|---:|---:|---:|---|
| Ouro-1.4B, 4.19 | +0.0130 | +0.0052 | +0.0042 | -0.0088 [-0.0120, -0.0058] | 0.636 → 0.646 | measured weights |
| Ouro-1.4B, 3.44 | +0.0277 | +0.0229 | +0.0198 | -0.0080 [-0.0121, -0.0040] | 0.628 → 0.630 | measured weights |
| Ouro-1.4B, 3.19 | +0.0399 | +0.0305 | +0.0291 | -0.0108 [-0.0146, -0.0070] | 0.622 → 0.614 | measured weights |
| Ouro-1.4B, 2.94 | +0.0582 | +0.0418 | +0.0413 | -0.0168 [-0.0216, -0.0120] | 0.616 → 0.616 | measured weights |
| Ouro-1.4B, 2.69 | +0.2130 | +0.0771 | +0.0494 | -0.1636 [-0.1961, -0.1326] | 0.552 → 0.620 | measured weights |
| Ouro-2.6B, 4.19 | +0.0038 | +0.0081 | +0.0025 | -0.0012 [-0.0028, +0.0004] | 0.706 → 0.694 | hand-made |
| Ouro-2.6B, 3.44 | +0.0120 | +0.0487 | +0.0158 | +0.0038 [+0.0004, +0.0074] | 0.700 → 0.694 | hand-made |
| Ouro-2.6B, 3.19 | +0.0191 | +0.0492 | +0.0164 | -0.0027 [-0.0060, +0.0008] | 0.700 → 0.702 | hand-made |
| Ouro-2.6B, 2.94 | +0.0255 | +0.0607 | +0.0235 | -0.0020 [-0.0063, +0.0020] | 0.676 → 0.690 | hand-made |
| Ouro-2.6B, 2.69 | +0.0618 | +0.0683 | +0.0307 | -0.0311 [-0.0353, -0.0267] | 0.664 → 0.664 | measured weights |
| R-Llama-1.4B, 0.36 | +0.0318 | +0.0238 | +0.0311 | -0.0008 [-0.0042, +0.0026] | 0.362 → 0.340 | equal weights |
| R-Llama-1.4B, 0.66 | +0.0017 | +0.0014 | +0.0019 | +0.0001 [-0.0009, +0.0011] | 0.360 → 0.356 | measured weights |
| R-Llama-1.4B, 0.95 | +0.0003 | +0.0002 | +0.0000 | -0.0002 [-0.0008, +0.0004] | 0.364 → 0.364 | measured weights |
| R-Llama-1.4B, 1.25 | +0.0000 | +0.0000 | -0.0000 | -0.0000 [-0.0004, +0.0004] | 0.374 → 0.366 | hand-made |
| Huginn-3.5B, 0.34 | +0.4578 | +0.1405 | +0.7942 | +0.3364 [+0.3111, +0.3615] | 0.390 → 0.306 | equal weights |
| Huginn-3.5B, 0.62 | +0.0615 | +0.0348 | +0.0134 | -0.0481 [-0.0528, -0.0435] | 0.536 → 0.560 | measured weights |
| Huginn-3.5B, 0.91 | +0.0069 | +0.0033 | +0.0170 | +0.0101 [+0.0030, +0.0198] | 0.564 → 0.536 | equal weights |
| Huginn-3.5B, 1.19 | -0.0018 | +0.0015 | +0.0010 | +0.0028 [+0.0006, +0.0052] | 0.566 → 0.532 | hand-made |
| LoopedMoE-8.8B, 1.14 | +3.6109 | +1.5345 | +2.2466 | -1.3644 [-1.4133, -1.3126] | 0.040 → 0.142 | equal weights |
| LoopedMoE-8.8B, 1.44 | +2.3389 | +1.5092 | +1.3864 | -0.9525 [-0.9926, -0.9133] | 0.138 → 0.178 | measured weights |
| LoopedMoE-8.8B, 2.03 | +1.0035 | +0.0410 | +0.0741 | -0.9294 [-0.9814, -0.8822] | 0.250 → 0.636 | equal weights |
| LoopedMoE-8.8B, 2.62 | +0.0098 | +0.0173 | +0.0255 | +0.0157 [+0.0122, +0.0191] | 0.682 → 0.682 | hand-made |
| LoopedMoE-8.8B, 3.00 | +0.0083 | +0.0106 | +0.0133 | +0.0050 [+0.0023, +0.0077] | 0.678 → 0.670 | equal weights |
| LoopedMoE-8.8B, 3.50 | +0.0020 | +0.0015 | +0.0055 | +0.0034 [+0.0016, +0.0053] | 0.670 → 0.672 | equal weights |

No single plan wins everywhere. Measured weights are best on the Ouro models, equal weights are often best on R-Llama, Huginn, and LoopedMoE, and at comfortable budgets
the hand-made pattern is hard to beat. So the last step of the method compares the three plans on 24 to 32 held-out training windows and keeps the best (last column). Over the 24 pairs
of model and budget above, the picked plan is better than the pattern on the test set in 15, is the pattern itself in 7, and is slightly worse in 2 (by at most 0.0023). These counts compare averages;
several of the differences at comfortable budgets are within noise. The gains are large only at few bits. We added this selection step after seeing that the test results were mixed; the selection uses training text only.

The first version counted every relative error the same ("equal weights" in the figure). It was better than the hand-made pattern on Ouro-1.4B and then failed on the Ouro-2.6B test
(for example +0.049 against +0.012 at 3.44 bits), because it removed the bits of the last loop's keys. The measured weights were designed after that failure, on held-out training windows of the two Ouro models,
and then tested once on all models. So the Ouro-2.6B test is not completely blind.

**Weighting by the loss gradient did not help.** It is cheaper (one backward pass through all loops), but the more it counts, the worse the cache bits get, probably because a gradient describes very small errors.
Scaling the GPTQ samples by their gradients, as [GuidedQuant](https://arxiv.org/abs/2505.07004) does, lowers perplexity a little on the Ouro models, but LAMBADA does not follow.

| cache bits (Ouro-1.4B, training text) | hand-made | automatic | automatic, power 0.25 | automatic, power 0.5 | automatic, power 1 |
|---|---:|---:|---:|---:|---:|
| 3.44 | +0.0274 | +0.0194 | +0.0200 | +0.0685 | +0.0907 |
| 3.19 | +0.0394 | +0.0248 | +0.0275 | +0.0866 | +0.1317 |
| 2.94 | +0.0533 | +0.0378 | +0.0926 | +0.1020 | +0.1728 |
| 2.69 | +0.2085 | +0.0704 | +0.0975 | +0.1329 | +0.5218 |

| calibration | equal loop weights, ΔNLL | gradient weights, ΔNLL | difference [95% CI] | LAMBADA |
|---|---:|---:|---:|---:|
| Ouro-1.4B, W4 | +0.0787 | +0.0720 | -0.0068 [-0.0090, -0.0045] | 0.623 → 0.612 |
| Ouro-1.4B, W3 | +0.4531 | +0.4339 | -0.0192 [-0.0258, -0.0135] | 0.436 → 0.379 |
| Ouro-2.6B, W4 | +0.0618 | +0.0494 | -0.0124 [-0.0143, -0.0104] | 0.682 → 0.671 |
| Ouro-2.6B, W3 | +0.3011 | +0.2873 | -0.0139 [-0.0178, -0.0099] | 0.573 → 0.564 |
| R-Llama-1.4B, W4 | +0.0210 | +0.0214 | +0.0005 [-0.0018, +0.0026] | 0.361 → 0.365 |
| R-Llama-1.4B, W3 | +0.1169 | +0.1147 | -0.0022 [-0.0074, +0.0029] | 0.292 → 0.317 |
| Huginn-3.5B, W4 | +0.0224 | +0.0278 | +0.0053 [+0.0023, +0.0083] | 0.542 → 0.550 |
| Huginn-3.5B, W3 | +0.1128 | +0.1427 | +0.0300 [+0.0235, +0.0363] | 0.478 → 0.476 |

### Everything together

"Full" is all-loop W4 calibration plus the difference cache, plus 8-bit reads in the last four loops for the 32-loop
models, and in the last two for LoopedMoE. "Weighted bits" uses the plan of section 4 at the same budget. W4 + late bits is also shown for Ouro, where 5-bit weights in every loop are the better way to spend the same reads.

| | config | PPL | ΔNLL [95% CI] | LAMBADA | cache bits |
|---|---|---:|---:|---:|---:|
| Ouro-1.4B | BF16 | 9.79 | +0.0000 [+0.0000, +0.0000] | 0.647 | 16.00 |
| Ouro-1.4B | W4 RTN | 11.16 | +0.1315 [+0.1231, +0.1407] | 0.611 | 16.00 |
| Ouro-1.4B | W4 loop-cal | 10.59 | +0.0788 [+0.0725, +0.0854] | 0.616 | 16.00 |
| Ouro-1.4B | W4 loop-cal + late hi | 10.22 | +0.0428 [+0.0383, +0.0475] | 0.636 | 16.00 |
| Ouro-1.4B | W4 RTN + KV3 direct | 16.78 | +0.5388 [+0.5080, +0.5725] | 0.432 | 3.19 |
| Ouro-1.4B | full | 11.18 | +0.1333 [+0.1234, +0.1435] | 0.605 | 3.19 |
| Ouro-1.4B | full, weighted bits | 10.94 | +0.1115 [+0.1025, +0.1213] | 0.600 | 3.19 |
| Ouro-2.6B | BF16 | 8.77 | +0.0000 [+0.0000, +0.0000] | 0.698 | 16.00 |
| Ouro-2.6B | W4 RTN | 9.89 | +0.1198 [+0.1115, +0.1282] | 0.654 | 16.00 |
| Ouro-2.6B | W4 loop-cal | 9.35 | +0.0642 [+0.0586, +0.0700] | 0.668 | 16.00 |
| Ouro-2.6B | W4 loop-cal + late hi | 8.94 | +0.0195 [+0.0159, +0.0229] | 0.684 | 16.00 |
| Ouro-2.6B | W4 RTN + KV3 direct | 11.54 | +0.2747 [+0.2606, +0.2895] | 0.560 | 3.19 |
| Ouro-2.6B | full | 9.62 | +0.0922 [+0.0855, +0.0992] | 0.650 | 3.19 |
| Ouro-2.6B | full, weighted bits | 9.53 | +0.0828 [+0.0763, +0.0897] | 0.660 | 3.19 |
| R-Llama-1.4B | BF16 | 32.43 | +0.0000 [+0.0000, +0.0000] | 0.366 | 16.00 |
| R-Llama-1.4B | W4 RTN | 34.77 | +0.0696 [+0.0650, +0.0743] | 0.328 | 16.00 |
| R-Llama-1.4B | W4 loop-cal | 33.13 | +0.0213 [+0.0186, +0.0239] | 0.354 | 16.00 |
| R-Llama-1.4B | W4 loop-cal + late hi | 32.60 | +0.0052 [+0.0040, +0.0065] | 0.362 | 16.00 |
| R-Llama-1.4B | W4 RTN + KV3 direct | 40.70 | +0.2272 [+0.2181, +0.2367] | 0.244 | 3.38 |
| R-Llama-1.4B | full | 32.87 | +0.0136 [+0.0115, +0.0157] | 0.356 | 0.66 |
| R-Llama-1.4B | full, weighted bits | 32.90 | +0.0145 [+0.0125, +0.0167] | 0.354 | 0.65 |
| Huginn-3.5B | BF16 | 10.39 | +0.0000 [+0.0000, +0.0000] | 0.556 | 16.00 |
| Huginn-3.5B | W4 RTN | 10.83 | +0.0416 [+0.0377, +0.0453] | 0.536 | 16.00 |
| Huginn-3.5B | W4 loop-cal | 10.63 | +0.0233 [+0.0208, +0.0260] | 0.550 | 16.00 |
| Huginn-3.5B | W4 loop-cal + late hi | 10.45 | +0.0058 [+0.0041, +0.0075] | 0.546 | 16.00 |
| Huginn-3.5B | W4 RTN + KV3 direct | 11.25 | +0.0796 [+0.0747, +0.0845] | 0.546 | 3.25 |
| Huginn-3.5B | full | 10.49 | +0.0103 [+0.0064, +0.0144] | 0.554 | 1.19 |
| Huginn-3.5B | full, weighted bits | 10.51 | +0.0122 [+0.0094, +0.0153] | 0.554 | 1.18 |
| LoopedMoE-8.8B | BF16 | 10.83 | +0.0000 [+0.0000, +0.0000] | 0.676 | 16.00 |
| LoopedMoE-8.8B | W4 RTN | 11.29 | +0.0416 [+0.0368, +0.0461] | 0.672 | 16.00 |
| LoopedMoE-8.8B | W4 loop-cal | 11.10 | +0.0245 [+0.0216, +0.0275] | 0.688 | 16.00 |
| LoopedMoE-8.8B | W4 loop-cal + late hi | 10.96 | +0.0122 [+0.0098, +0.0147] | 0.668 | 16.00 |
| LoopedMoE-8.8B | W4 RTN + KV3 direct | 11.67 | +0.0752 [+0.0705, +0.0800] | 0.664 | 3.38 |
| LoopedMoE-8.8B | full | 11.08 | +0.0234 [+0.0210, +0.0260] | 0.658 | 3.00 |
| LoopedMoE-8.8B | full, weighted bits | 11.14 | +0.0282 [+0.0253, +0.0312] | 0.646 | 2.99 |

With 32 loops the full method is better than plain W4 with a BF16 cache, at about one cache bit per value
(its late 8-bit reads need the nested 8-bit weight file). With 4 loops it
matches or slightly beats plain W4 while the cache shrinks from 16 to 3.2 bits. LAMBADA uses 1000 examples for
Ouro-1.4B and 500 for the others, so differences of one or two points are noise.

![Error over the loops](results/figs/fig6_trajectory.png)

The error of the hidden state after every loop. In Huginn the 8-bit reads in the last four loops pull the error of the full method down; in the Ouro models four loops are too few to recover.

Leaving one part out (late bits are not part of the full method with 4 loops):

| ΔNLL vs BF16 | Ouro-1.4B | Ouro-2.6B | R-Llama-1.4B | Huginn-3.5B |
|---|---:|---:|---:|---:|
| full method | +0.1333 | +0.0922 | +0.0136 | +0.0097 |
| without calibration | +0.1922 | +0.1474 | +0.0454 | +0.0186 |
| without differences (3 bits, each loop alone) | +0.4393 | +0.2062 | +0.1416 | +0.0354 |
| without cache quantization | +0.0788 | +0.0642 | +0.0052 | +0.0056 |
| without weight quantization | +0.0401 | +0.0180 | +0.0018 | -0.0023 |
| with late bits added | +0.0938 | +0.0421 | – | – |
| without late bits | – | – | +0.0225 | +0.0229 |

| GSM8K | config | correct | accuracy | paired difference to BF16 [95% CI] |
|---|---|---:|---:|---:|
| Ouro-1.4B | BF16 | 160/200 | 80.0% | +0.0 [+0.0, +0.0] pt |
| Ouro-1.4B | W4 RTN | 150/200 | 75.0% | -5.0 [-10.0, +0.0] pt |
| Ouro-1.4B | W4 loop-cal | 145/200 | 72.5% | -7.5 [-12.5, -2.5] pt |
| Ouro-1.4B | W4 RTN + KV3 direct | 51/200 | 25.5% | -54.5 [-62.0, -47.0] pt |
| Ouro-1.4B | full | 130/200 | 65.0% | -15.0 [-21.5, -8.5] pt |
| Ouro-1.4B | full, 4-bit cache | 150/200 | 75.0% | -5.0 [-11.0, +1.0] pt |
| Ouro-1.4B | full, weighted bits | 140/200 | 70.0% | -10.0 [-15.5, -4.5] pt |
| Ouro-1.4B | full, weighted bits, 4-bit cache | 141/200 | 70.5% | -9.5 [-15.5, -3.5] pt |
| Ouro-2.6B | BF16 | 180/200 | 90.0% | +0.0 [+0.0, +0.0] pt |
| Ouro-2.6B | W4 RTN | 166/200 | 83.0% | -7.0 [-12.5, -2.0] pt |
| Ouro-2.6B | W4 loop-cal | 175/200 | 87.5% | -2.5 [-7.0, +2.0] pt |
| Ouro-2.6B | W4 RTN + KV3 direct | 125/200 | 62.5% | -27.5 [-35.0, -20.5] pt |
| Ouro-2.6B | full | 167/200 | 83.5% | -6.5 [-11.0, -2.0] pt |
| Ouro-2.6B | full, 4-bit cache | 173/200 | 86.5% | -3.5 [-8.0, +1.0] pt |
| Ouro-2.6B | full, weighted bits | 163/200 | 81.5% | -8.5 [-14.0, -3.0] pt |
| Ouro-2.6B | full, weighted bits, 4-bit cache | 172/200 | 86.0% | -4.0 [-8.5, +0.0] pt |
| LoopedMoE-8.8B | BF16 | 165/200 | 82.5% | +0.0 [+0.0, +0.0] pt |
| LoopedMoE-8.8B | W4 RTN | 156/200 | 78.0% | -4.5 [-10.0, +1.0] pt |
| LoopedMoE-8.8B | full | 167/200 | 83.5% | +1.0 [-3.5, +6.0] pt |
| LoopedMoE-8.8B | full, weighted bits | 160/200 | 80.0% | -2.5 [-8.0, +2.5] pt |
| LoopedMoE-8.8B | W4 RTN + KV3 direct | 135/200 | 67.5% | -15.0 [-21.0, -9.0] pt |
| LoopedMoE-8.8B | W4 loop-cal | 159/200 | 79.5% | -3.0 [-8.0, +2.0] pt |

"4-bit cache" is 4.2 bits with the scale factors; the others use 3.2 bits (LoopedMoE: 3.0, or 3.4 with each loop alone). Coding each loop alone collapses (25.5%, 62.5%, and 67.5%). Differences at the same
size bring back most of it (65.0%, 83.5%, and 83.5%), and LoopedMoE with the full method is on the level of BF16. On Ouro-1.4B 3.2 bits still cost 15 points, although perplexity was no worse than plain W4;
4.2 bits match W4 with an unquantized cache, so that is the setting to use there. Two things have no clear effect on GSM8K at 200 problems: our measured weights (+5, -4.5, -2, -0.5, and -3.5 points)
and all-loop calibration (-2.5 points on Ouro-1.4B, +4.5 on Ouro-2.6B, +1.5 on LoopedMoE).

## Limits

- Calibration and the perplexity test both use WikiText-2 (training and test splits), which favours the calibrated
  rows. LAMBADA and GSM8K are outside that domain.
- The cache settings of the combined run were chosen on the same WikiText test windows that report its perplexity.
- The difference cache has to keep the rebuilt cache of the previous loop as working memory while a token is processed.
- In R-Llama, Huginn, and LoopedMoE only the looped block is quantized, for both weights and cache.
- GSM8K covers 200 problems per model, so differences of a few points are within noise.
- LoopedMoE runs in our own PyTorch implementation ([loopquant/loopedlm.py](loopquant/loopedlm.py)). In BF16 it solves 82.5% of 200 GSM8K problems; the authors report 83.62% on the full set. It works only at T=8.
- `run_w_quant.py` and `run_cross_loop_predict.py`, from the earlier study, take their calibration windows and their evaluation
  windows from the WikiText **test** split. The windows do not overlap, but they share articles and domain, so a fitted
  model that beats BF16 there (7.59 vs 8.34) is adapting to the domain and not repairing quantization.

## Run it

```bash
python experiments/exp1_dynamics.py    ouro1.4b   # state change, single-loop errors
python experiments/exp2_calibration.py ouro1.4b   # GPTQ variants, W4 and W3 (writes the weights used by exp5)
python experiments/exp3_schedule.py    ouro1.4b   # 4/8-bit schedules and uniform 5/6/8 bits
python experiments/exp4_kv.py          ouro1.4b   # cache coding
python experiments/exp5_combined.py    ouro1.4b   # combined; GSM8K: --gsm 200 --only 0,1,2,4,5,6,7,8
python experiments/exp6_analysis.py    ouro1.4b   # transfer between loops, error per loop, layer types, cache design, leave one out
python experiments/exp7_weighted.py    ouro1.4b --methods bal,gradtok --test -1   # gradient-weighted calibration
python experiments/exp8_loops.py       ouro1.4b --loops 2,3,4,6,8                 # same model, other loop counts
python experiments/exp9_bits.py        ouro1.4b --test 64                         # weighted cache bits (run before exp5 --only 7,8)
python experiments/figures.py                     # results/figs/*.png
python experiments/tables.py                      # the tables above
bash   slides/build.sh                            # slides, from the same JSON files
```

Models: `ouro1.4b`, `ouro2.6b`, `rllama1.4b`, `huginn3.5b`, `loopedmoe8.8b`. `LOOPQUANT_MEM_GB` caps the GPU memory and
`LOOPQUANT_RESUME=1` continues an interrupted run. The paths of the model weights and data are set in
[loopquant/models.py](loopquant/models.py).

## Files

| path | content |
|---|---|
| `loopquant/` | model wrapper that runs the loops explicitly, quantizers, cache codecs, data, metrics |
| `experiments/` | the experiments above, figures, tables, and the scripts that queue runs on a shared GPU |
| `results/` | one JSON per model and experiment, and the figures |
| `slides/` | the deck and the code that builds it |
| `run_*.py`, `src/`, `ouro_results/`, `predict_results/`, `jt_results/`, ... | the earlier error study, described below |

---

# Earlier study: how the error behaves across loops

The rest of this file is the original write-up of the first phase (Ouro-1.4B, plain INT8 / INT4 / FP8 rounding, and
attempts to repair the error). Its `drift`, `gain`, and loop-1 findings are what led to the method above.

How weight-only quantization error behaves inside **looped / recurrent-depth**
language models, where the same quantized weight matrix is reused at every loop.

The central question: in a looped model the weight perturbation `δW` is *identical*
at every iteration, so the hidden-state error obeys a recursion

```
e_{t+1} = F(h_t + e_t; W + δW) - F(h_t; W)
        ≈ (∂F/∂h) e_t + (∂F/∂W) δW
        =  J e_t + b
```

Whether the error compounds or saturates is then decided by the spectral radius of
`J`: if `ρ(J) < 1` the error converges to the fixed point `e* = (I - J)^-1 b`
(a plateau); if `ρ(J) ≥ 1` it grows with depth.

## Main subject: Ouro-1.4B

[Ouro](https://ouro-llm.github.io/) (`ByteDance/Ouro-1.4B`) is a pre-trained Looped
Language Model: one shared stack of 24 decoder layers applied `R` times in latent
space (trained at `R = 4`, extrapolates to 8).

Because the loop is purely sequential, a single forward with `total_ut_steps = T`
yields the hidden state at *every* intermediate loop count, so one pass covers
`T = 1..8`.

### Quantization

Weight-only, applied to the **shared looped core** only — the `q/k/v/o/gate/up/down`
projections of all 24 decoder layers (168 Linear layers, 1.23B params). Embeddings,
RMSNorm scales, `lm_head` and the exit gate stay in full precision, so the measured
error comes purely from the looped weights.

| config | scheme |
|---|---|
| INT8 | asymmetric per-group RTN, group 128 |
| INT4 | asymmetric per-group RTN, group 128 |
| FP8  | E4M3, per-group `amax -> 448` scaling, group 128 |

Baseline is **FP32**. This is *fake quant*: weights are dequantized back to floating
point and a normal matmul is used. **No low-bit kernel is involved and no speedup is
claimed** — the study is about numerical error, not throughput.

## Results

### Error across loops (`ouro_results/`)

WikiText-2 raw test, 48 sequences x 1024 tokens. Error at the 8th loop versus FP32:

| quant | err RMS | relative error | cos vs FP | PPL (quant) | PPL (FP32) |
|---|---:|---:|---:|---:|---:|
| INT8 | 0.054 | 0.032 | 0.998 | 10.69 | 10.68 |
| FP8  | 0.137 | 0.094 | 0.990 | 10.92 | 10.68 |
| INT4 | 0.371 | 0.357 | 0.927 | 12.48 | 10.68 |

- `err_rms` is the elementwise RMS of `h_q - h_fp`; `rel_err` is the mean per-token
  `||h_q - h_fp|| / ||h_fp||`.
- INT8 is effectively lossless on perplexity. FP8 (E4M3) costs 0.24 PPL. INT4 costs
  1.8 PPL.
- Error grows with depth for all three but **does not diverge**. INT4 saturates after
  loop 2 at ~0.35-0.37, while INT8 and FP8 are still slowly accumulating at loop 8.
- INT4's weight error is 17x INT8's (matching the expected `2^4`), yet its
  hidden-state error is only ~6.9x — strongly sublinear, i.e. the large INT4
  perturbation sits in a regime where the loop map contracts it more aggressively.

### Error decomposition (`--decompose`)

Each loop's error is split *exactly* (residual ~1e-7) into

```
e_{t+1} = p_t + q_t
p_t = F(h_q_t; Wq) - F(h_fp_t; Wq)   propagation of the previous error  (~ J e_t)
q_t = F(h_fp_t; Wq) - F(h_fp_t; W)   fresh injection by this loop        (~ b)
```

Measured at loop 8 (16 sequences x 1024 tokens), with
`gain = ||p_t|| / ||e_{t-1}||` as the empirical contraction factor:

| quant | \|e\| | \|q\| | gain | predicted `e*` | measured \|e\| |
|---|---:|---:|---:|---:|---:|
| INT8 | 0.057 | 0.013 | 1.06 | no fixed point | still rising |
| FP8  | 0.103 | 0.046 | 0.91 | 0.109 | 0.103 |
| INT4 | 0.377 | 0.217 | 0.81 | 0.370 | 0.377 |

Two findings:

1. **The gain depends on the perturbation size** (1.06 for INT8 down to 0.81 for
   INT4): the loop map contracts large errors more aggressively. So INT4 reaches its
   fixed point by loop 2 while INT8, sitting at gain ~1, keeps accumulating out to
   loop 8. The linear recursion is right in form, but `J` is *not* a constant.
2. **`p` and `q` are near-orthogonal** (`cos(p,q) ~ 0.1`), so their magnitudes add in
   quadrature. The plateau is therefore

   ```
   e* = ||q|| / sqrt(1 - gain^2)        not   ||q|| / (1 - gain)
   ```

   which matches all three configs to three decimals.

### Is the error dynamics really loop-invariant? (`--jacobian`)

A shared `e_{t+1} = J e_t + b` model assumes `J_t ~ J` and `B_t ~ B`. Norm stability
alone cannot establish that, so this mode probes the operator directly: the **same**
probe vector `v` is pushed through every loop by finite differences,
`J_t v ~= F(h_t + v; Wq) - F(h_t; Wq)`, and `q_t` (which *is* `B_t dW`) is compared
across loops in both norm and direction.

Cross-loop off-diagonal means (8 sequences x 512 tokens, 4 probes, INT4):

| quantity | mean cos | min cos | verdict |
|---|---:|---:|---|
| `cos(h_t, h_t')` — the stated premise | 0.937 | 0.847 | holds |
| `cos(q_t, q_t')` — i.e. `B_t dW` | 0.79 | 0.55 | partly holds |
| `cos(J_t v, J_t' v)` — i.e. `J_t` | **0.61** | **0.34** | **does not hold** |

The operator gain `||J_t v|| / ||v||` exposes loop 1 as a clear outlier:

| loop | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| probe gain | **10.5** | 1.97 | 1.52 | 1.39 | 1.24 | 1.34 | 1.27 | 1.31 |

Loop 1 is ~8x the later loops, and the hidden-state drift
`||h_t - h_{t-1}|| / ||h_{t-1}||` falls from 1.08 to 0.086 — the state is still moving
violently for the first two loops and only then enters the regime where consecutive
hidden states are close.

**Conclusion:** loop invariance is approximate only for loops >= 3 (probe gain within
~6%). A shared lightweight predictor is defensible for the *injection* term, but the
*propagation* term cannot be shared globally — loop 1 (and arguably loop 2) needs its
own model, and even among loops >= 3 a shared `J` leaves ~30% directional residual.
This matches the earlier small-LM study, where loop-aware low-rank compensation beat
the shared variant.

### GSM8K accuracy (`run_ouro_gsm8k.py`)

200 problems, 8-shot CoT, greedy, bf16 compute:

| quant | T=2 | T=4 | T=8 |
|---|---:|---:|---:|
| FP   | 70.0% | 79.0% | 78.5% |
| INT8 | 68.0% | 78.0% | 76.5% |
| FP8  | 70.0% | 80.5% | 72.5% |
| INT4 | 56.0% | 73.0% | 60.0% |

T=4 (the trained depth) is best, and FP at T=4 reproduces the published 78.9%.
The informative column is T=8: extrapolating past the trained depth costs FP almost
nothing (-0.5 pt) but amplifies quantization damage sharply — INT4 drops 13 points and
FP8 drops 8, while INT8 holds. At 200 problems a ~6-point difference is within
sampling noise, so FP8 edging out FP at T=4 should not be read as a real gain; the
INT4 collapse at T=8 is far outside it.

### Quantizer validation

`verify_quant.py` reads real Ouro weight matrices from the safetensors file and
checks the quantizers are genuinely low-bit:

| quant | relative weight error | distinct levels per group (max) |
|---|---:|---:|
| INT8 | 0.0063 | 85-93 (256) |
| FP8  | 0.0256 | 64-69 |
| INT4 | 0.1046 | 12-16 (16) |

INT4/INT8 weight-error ratio is 17.0, matching the expected `2^4 = 16`.

## Layout

```
run_ouro_error.py       error-vs-loop and error decomposition on Ouro-1.4B
run_ouro_gsm8k.py       GSM8K accuracy under each quantization (8-shot CoT, greedy)
verify_quant.py         proves the quantizers emit real low-bit weights
src/quantize.py         per-group RTN; FP8 E4M3 lives in run_ouro_error.py
src/compensate.py       inference-time error compensators (mean / low-rank / dynamics)
run_compensation.py     compensation study on a small from-scratch looped LM
run_arc_poc.py          the same error study on the ARC Prize Tiny Recursive Model
submit_*.sbatch         SLURM launchers (NYU Greene, L40S)
ouro_results/           Ouro CSVs, plots, report
comp_results/           compensation study output
arc_results/            ARC TRM output
```

## Environment

Ouro's remote code targets `transformers==4.55.0`; newer releases break it
(`ROPE_INIT_FUNCTIONS['default']`, read-only `Cache.key_cache`, the rewritten mask
utilities). The drivers run inside a venv pinned to 4.55 that inherits torch from the
host environment:

```bash
python -m venv --system-site-packages /path/to/ouro_tf455
source /path/to/ouro_tf455/bin/activate
pip install "transformers==4.55.0" "huggingface_hub<1.0" "tokenizers<0.22"
```

## Running

```bash
# error vs loop, INT8 / INT4 / FP8 against FP32
python run_ouro_error.py --configs INT8 INT4 FP8 --loops 8 --eval-seqs 48

# exact propagation / injection split per loop
python run_ouro_error.py --decompose --configs INT8 INT4 FP8 --loops 8

# GSM8K accuracy
python run_ouro_gsm8k.py --configs FP INT8 INT4 FP8 --loops 4 --n-problems 200
```

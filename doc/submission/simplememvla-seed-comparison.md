# RoboMME: SimpleMemVLA vs ZoeInside-MemVLA vs GR-SAC

_Generated 2026-12-10 04:44:44_

- **Split:** RoboMME `test` — 16 tasks x 50 episodes = **800 episodes per run**
- **Model seeds:** 1000–1009 (10 per arm), fixed before any results were seen
- **Total:** 24,000 episodes across 30 runs
- **Episode set:** identical and frozen across all arms (`--episode-selection first`, IDs 0–49 per task)
- **Control:** `pd_joint_pos`, `max_steps=1300`, group size 10, one worker per run
- **Harness:** one evaluator for all three arms; the arms differ only in weights (and, for GR-SAC, an active residual controller)

## 1. Overall results

| model | macro success rate | variance | min | max | seeds |
|---|---:|---:|---:|---:|---:|
| SimpleMemVLA | **87.80% ± 0.63** | 0.400 | 86.75% | 88.75% | 10 |
| ZoeInside | **88.11% ± 0.51** | 0.262 | 87.00% | 88.88% | 10 |
| GR-SAC | **87.94% ± 0.46** | 0.213 | 87.00% | 88.50% | 10 |

Mean ± standard deviation over model seeds. The largest gap between any two arm means is 0.31 pp; the typical seed-to-seed spread within a single arm is ±0.54 pp.

## 2. Paired t-test

The weights of each arm are fixed — one trained checkpoint — and the 800 test episodes are frozen and exhaustive. The only quantity resampled between runs is the model seed, so the seed is the unit of analysis and each challenger is compared with SimpleMemVLA using a **paired t-test on the per-seed macro rates** (α = 0.05).

Each submission claims an improvement over SimpleMemVLA, so the comparison is run as a **one-sided superiority test**: H₀: Δ ≤ 0 against H₁: Δ > 0, where Δ = challenger − SimpleMemVLA. Two-sided p-values are given underneath for reference.

| comparison | n | mean Δ | one-sided 95% CI | t | one-sided p | one-sided exact p |
|---|---:|---:|---:|---:|---:|---:|
| ZoeInside vs. SimpleMemVLA | 10 | +0.312 | [+0.020, +∞) | +1.959 | 0.041 | 0.0547 |
| GR-SAC vs. SimpleMemVLA | 10 | +0.138 | [-0.236, +∞) | +0.675 | 0.258 | 0.2754 |

Δ in percentage points. The lower bound is the quantity the data supports: a bound of +0.02 pp corresponds to 0.16 episodes out of 800.

`one-sided exact p` is a paired randomization test over all 2ⁿ sign flips, which makes no normality assumption. For ZoeInside − SimpleMemVLA the t-test gives 0.041 and the exact test gives 0.0547; the two straddle α = 0.05, so whether that difference is called significant rests on the distributional assumption rather than on the data alone.

Two-sided p for the same comparisons: ZoeInside − SimpleMemVLA p = 0.082, GR-SAC − SimpleMemVLA p = 0.517.

These are two pre-specified claims from two separate submissions rather than a search over one hypothesis, so no multiplicity correction is applied across them. Correcting for 2 comparisons would put the threshold at p < 0.025.

At n = 10 and the observed seed spread, the design detects a difference of 0.57 pp at 80% power (two-sided, α = 0.05).

Equivalence (TOST) against a margin of ±1 pp, stated in advance. One percentage point is 8 episodes out of 800.

| comparison | mean Δ | TOST p at ±1 pp |
|---|---:|---:|
| ZoeInside vs. SimpleMemVLA | +0.312 | 0.0010 |
| GR-SAC vs. SimpleMemVLA | +0.138 | 0.0011 |

At a ±0.5 pp margin the same test returns p = 0.135 for ZoeInside − SimpleMemVLA, p = 0.054 for GR-SAC − SimpleMemVLA.

## 3. Per-task results

Mean ± std over each arm's seeds. Δ columns are relative to SimpleMemVLA. `p` is an exact paired permutation test against SimpleMemVLA. Bonferroni threshold across the 16 tasks is p < 0.0031; values below it are bolded.

These per-task tests are **two-sided**, unlike the macro comparison in §2. Per-task differences occur in both directions — ZoeInside is ahead on 7 tasks and behind on 6 — so the direction is not fixed in advance at this level, and a one-sided test would not register a regression.

| task | SimpleMemVLA | ZoeInside | GR-SAC | Δ Zoe | p Zoe | Δ GR-SAC | p GR-SAC |
|---|---:|---:|---:|---:|---:|---:|---:|
| PickXtimes | 98.40 ± 0.84 | 99.20 ± 1.40 | 99.00 ± 1.05 | +0.8 | 0.289 | +0.6 | 0.250 |
| StopCube | 89.80 ± 1.75 | 89.40 ± 2.32 | 91.20 ± 1.69 | -0.4 | 0.836 | +1.4 | 0.203 |
| SwingXtimes | 98.60 ± 0.97 | 98.60 ± 1.35 | 98.60 ± 0.97 | +0.0 | 1.000 | +0.0 | 1.000 |
| BinFill | 71.20 ± 4.24 | 73.40 ± 3.66 | 72.20 ± 5.53 | +2.2 | 0.062 | +1.0 | 0.695 |
| VideoUnmaskSwap | 90.60 ± 0.97 | 91.40 ± 0.97 | 91.20 ± 1.03 | +0.8 | 0.219 | +0.6 | 0.453 |
| VideoUnmask | 99.80 ± 0.63 | 100.00 ± 0.00 | 99.60 ± 0.84 | +0.2 | 1.000 | -0.2 | 1.000 |
| ButtonUnmaskSwap | 94.80 ± 1.03 | 91.60 ± 1.26 | 95.00 ± 1.05 | **-3.2** | **0.0020** | +0.2 | 1.000 |
| ButtonUnmask | 97.40 ± 1.35 | 96.40 ± 0.84 | 97.80 ± 0.63 | -1.0 | 0.125 | +0.4 | 0.625 |
| VideoRepick | 63.00 ± 1.70 | 71.60 ± 2.07 | 61.80 ± 2.20 | **+8.6** | **0.0020** | -1.2 | 0.246 |
| VideoPlaceButton | 86.00 ± 0.00 | 82.40 ± 0.84 | 86.00 ± 0.00 | **-3.6** | **0.0020** | +0.0 | 1.000 |
| VideoPlaceOrder | 88.20 ± 0.63 | 88.20 ± 1.14 | 88.20 ± 0.63 | +0.0 | 1.000 | +0.0 | 1.000 |
| PickHighlight | 91.60 ± 2.07 | 89.40 ± 2.50 | 92.20 ± 1.99 | -2.2 | 0.016 | +0.6 | 0.672 |
| InsertPeg | 48.00 ± 3.27 | 49.00 ± 4.74 | 48.00 ± 4.22 | +1.0 | 0.691 | +0.0 | 1.000 |
| MoveCube | 95.00 ± 2.16 | 94.40 ± 2.46 | 94.40 ± 2.07 | -0.6 | 0.617 | -0.6 | 0.656 |
| PatternLock | 94.40 ± 1.26 | 96.80 ± 2.53 | 93.80 ± 0.63 | +2.4 | 0.039 | -0.6 | 0.375 |
| RouteStick | 98.00 ± 0.00 | 98.00 ± 0.00 | 98.00 ± 0.00 | +0.0 | 1.000 | +0.0 | 1.000 |
| **Overall (macro)** | **87.80 ± 0.63** | **88.11 ± 0.51** | **87.94 ± 0.46** | **+0.31** | 0.109 | **+0.14** | 0.551 |

ZoeInside vs SimpleMemVLA, below the corrected threshold: `ButtonUnmaskSwap` (-3.2 pp), `VideoRepick` (+8.6 pp), `VideoPlaceButton` (-3.6 pp).

GR-SAC vs SimpleMemVLA: no task below the corrected threshold. Largest difference is `StopCube` at +1.4 pp.

Per-task p-values are from the exact permutation test rather than the t-test. Per-task rates are quantised in 2 pp steps (k/50), so the per-seed differences take only a few distinct values and Shapiro-Wilk rejects normality on 9 of 16 tasks; the t-test returns p-values down to ~1e−07 on those. The exact test floors at 2/2¹⁰ = 0.00195.

Pooled episode-level McNemar tests are not reported. With 10 seeds over the same 800 episodes, pooling treats each episode as 10 independent observations where it is one episode measured 10 times.

## 4. Detailed results — every model, every seed, every task

Each cell is successes out of 50 episodes.

### SimpleMemVLA

| task | s1000 | s1001 | s1002 | s1003 | s1004 | s1005 | s1006 | s1007 | s1008 | s1009 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PickXtimes | 49 | 49 | 49 | 49 | 49 | 50 | 49 | 50 | 49 | 49 | 98.4% |
| StopCube | 46 | 46 | 45 | 44 | 44 | 44 | 46 | 45 | 44 | 45 | 89.8% |
| SwingXtimes | 49 | 49 | 50 | 50 | 49 | 50 | 49 | 49 | 49 | 49 | 98.6% |
| BinFill | 39 | 36 | 37 | 37 | 35 | 34 | 33 | 33 | 34 | 38 | 71.2% |
| VideoUnmaskSwap | 45 | 46 | 45 | 46 | 45 | 45 | 45 | 45 | 46 | 45 | 90.6% |
| VideoUnmask | 50 | 50 | 50 | 50 | 49 | 50 | 50 | 50 | 50 | 50 | 99.8% |
| ButtonUnmaskSwap | 48 | 48 | 48 | 47 | 47 | 48 | 47 | 47 | 47 | 47 | 94.8% |
| ButtonUnmask | 48 | 49 | 49 | 49 | 48 | 49 | 50 | 48 | 49 | 48 | 97.4% |
| VideoRepick | 32 | 31 | 31 | 32 | 32 | 31 | 30 | 31 | 32 | 33 | 63.0% |
| VideoPlaceButton | 43 | 43 | 43 | 43 | 43 | 43 | 43 | 43 | 43 | 43 | 86.0% |
| VideoPlaceOrder | 44 | 44 | 44 | 44 | 44 | 45 | 44 | 44 | 44 | 44 | 88.2% |
| PickHighlight | 46 | 47 | 46 | 47 | 45 | 47 | 46 | 44 | 45 | 45 | 91.6% |
| InsertPeg | 26 | 23 | 24 | 23 | 23 | 24 | 24 | 21 | 26 | 26 | 48.0% |
| MoveCube | 49 | 46 | 49 | 47 | 47 | 48 | 47 | 48 | 46 | 48 | 95.0% |
| PatternLock | 47 | 47 | 47 | 48 | 47 | 47 | 48 | 47 | 46 | 48 | 94.4% |
| RouteStick | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 98.0% |
| **macro** | **88.75%** | **87.88%** | **88.25%** | **88.12%** | **87.00%** | **88.00%** | **87.50%** | **86.75%** | **87.38%** | **88.38%** | **87.80%** |
| successes/800 | 710 | 703 | 706 | 705 | 696 | 704 | 700 | 694 | 699 | 707 | |

### ZoeInside

| task | s1000 | s1001 | s1002 | s1003 | s1004 | s1005 | s1006 | s1007 | s1008 | s1009 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PickXtimes | 50 | 48 | 50 | 49 | 50 | 50 | 50 | 49 | 50 | 50 | 99.2% |
| StopCube | 45 | 44 | 46 | 45 | 43 | 45 | 43 | 46 | 44 | 46 | 89.4% |
| SwingXtimes | 49 | 49 | 49 | 49 | 50 | 48 | 49 | 50 | 50 | 50 | 98.6% |
| BinFill | 39 | 36 | 36 | 38 | 36 | 34 | 37 | 35 | 36 | 40 | 73.4% |
| VideoUnmaskSwap | 46 | 46 | 46 | 46 | 45 | 45 | 46 | 46 | 45 | 46 | 91.4% |
| VideoUnmask | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 100.0% |
| ButtonUnmaskSwap | 46 | 45 | 45 | 45 | 46 | 47 | 46 | 46 | 46 | 46 | 91.6% |
| ButtonUnmask | 48 | 48 | 49 | 49 | 48 | 48 | 48 | 48 | 48 | 48 | 96.4% |
| VideoRepick | 35 | 34 | 35 | 37 | 36 | 37 | 35 | 36 | 37 | 36 | 71.6% |
| VideoPlaceButton | 41 | 42 | 41 | 42 | 41 | 41 | 41 | 41 | 41 | 41 | 82.4% |
| VideoPlaceOrder | 44 | 44 | 45 | 44 | 44 | 44 | 44 | 44 | 43 | 45 | 88.2% |
| PickHighlight | 46 | 47 | 44 | 45 | 43 | 45 | 45 | 43 | 44 | 45 | 89.4% |
| InsertPeg | 21 | 26 | 25 | 28 | 23 | 23 | 25 | 24 | 28 | 22 | 49.0% |
| MoveCube | 47 | 46 | 48 | 46 | 46 | 50 | 48 | 47 | 47 | 47 | 94.4% |
| PatternLock | 50 | 50 | 47 | 49 | 46 | 48 | 48 | 49 | 48 | 49 | 96.8% |
| RouteStick | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 98.0% |
| **macro** | **88.25%** | **88.00%** | **88.12%** | **88.88%** | **87.00%** | **88.00%** | **88.00%** | **87.88%** | **88.25%** | **88.75%** | **88.11%** |
| successes/800 | 706 | 704 | 705 | 711 | 696 | 704 | 704 | 703 | 706 | 710 | |

### GR-SAC

| task | s1000 | s1001 | s1002 | s1003 | s1004 | s1005 | s1006 | s1007 | s1008 | s1009 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PickXtimes | 49 | 50 | 49 | 49 | 49 | 50 | 50 | 50 | 49 | 50 | 99.0% |
| StopCube | 46 | 45 | 45 | 47 | 46 | 45 | 46 | 44 | 46 | 46 | 91.2% |
| SwingXtimes | 49 | 49 | 50 | 50 | 49 | 49 | 50 | 49 | 49 | 49 | 98.6% |
| BinFill | 34 | 40 | 35 | 35 | 38 | 39 | 34 | 31 | 37 | 38 | 72.2% |
| VideoUnmaskSwap | 46 | 45 | 45 | 46 | 46 | 46 | 46 | 46 | 45 | 45 | 91.2% |
| VideoUnmask | 50 | 50 | 49 | 50 | 50 | 50 | 50 | 49 | 50 | 50 | 99.6% |
| ButtonUnmaskSwap | 48 | 48 | 47 | 47 | 47 | 47 | 48 | 47 | 48 | 48 | 95.0% |
| ButtonUnmask | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 48 | 49 | 49 | 97.8% |
| VideoRepick | 31 | 30 | 30 | 33 | 30 | 30 | 32 | 31 | 30 | 32 | 61.8% |
| VideoPlaceButton | 43 | 43 | 43 | 43 | 43 | 43 | 43 | 43 | 43 | 43 | 86.0% |
| VideoPlaceOrder | 44 | 44 | 44 | 44 | 45 | 44 | 44 | 44 | 44 | 44 | 88.2% |
| PickHighlight | 45 | 46 | 45 | 46 | 45 | 48 | 46 | 47 | 47 | 46 | 92.2% |
| InsertPeg | 22 | 22 | 28 | 24 | 22 | 24 | 26 | 24 | 26 | 22 | 48.0% |
| MoveCube | 48 | 49 | 47 | 46 | 46 | 48 | 47 | 47 | 46 | 48 | 94.4% |
| PatternLock | 47 | 46 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 93.8% |
| RouteStick | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 98.0% |
| **macro** | **87.50%** | **88.12%** | **87.75%** | **88.12%** | **87.62%** | **88.50%** | **88.38%** | **87.00%** | **88.12%** | **88.25%** | **87.94%** |
| successes/800 | 700 | 705 | 702 | 705 | 701 | 708 | 707 | 696 | 705 | 706 | |

## 5. Notes and caveats

**One training run per arm.** Every arm is a single released checkpoint. The results describe these weights on this test split. They do not separate an architectural effect from the outcome of one particular training run; that would require several independent training runs per configuration.

**GR-SAC's measured residual.** Its frozen base weights are bitwise identical to SimpleMemVLA's (`model.safetensors` sha256 matches). Across 2,286 episodes the applied joint offset averaged 0.000047 rad (0.0027°), with a maximum of 0.002869 rad (0.164°), and never reached 95% of its ±0.02 rad bound. In the SimpleMemVLA and ZoeInside arms the residual was held at exactly zero, verified on all 5,012 episodes checked.

**Checkpoint distances.** SimpleMemVLA ↔ ZoeInside: 1.59% relative Frobenius change, cosine similarity 0.99987, 116 of 906 tensors bitwise identical, with the change concentrated in the action head (6.73%) versus the vision tower (0.20%). SimpleMemVLA ↔ GR-SAC base: bitwise identical plus a 232,110-parameter actor (0.004% of the VLA).

**Zero-variance cells.** `RouteStick` returns 49/50 on every seed of every arm, and `VideoPlaceButton` returns 43/50 on every seed of SimpleMemVLA and GR-SAC. These are measured values, not missing data.

**Seed spread by task.** The largest per-task standard deviations are `BinFill` (±3.7 to ±5.8) and `InsertPeg` (±3.3 to ±4.7); these are also the two lowest-scoring tasks. Nine of the 16 tasks have a spread below ±1.5 pp in all three arms.

**GR-SAC seed 1008 was assembled from shards.** Tasks 1–10 come from the sequential run; tasks 11–16 were re-run as per-task single-GPU shards to finish sooner. A shard reproduces the sweep layout exactly (one worker, rank 0, seed 1008, all 50 episodes), but the base flow sampler's RNG is one running stream seeded per process, so a shard starts that stream fresh rather than 500 episodes in. The noise draw therefore differs: an unbiased alternative draw, same weights and same episodes, but not reproducible by a sequential re-run. Nine of GR-SAC's ten seeds are single-stream; this one is not.

As a check, seed 1008 scored 88.12%, against 87.00–88.50% for the nine single-stream seeds — inside their range.

**Evaluator.** Upstream `robomme_sim/eval_success.py` hardcodes `torch.manual_seed(0)` with no override, so it cannot produce multiple model seeds. A seed-capable evaluator was used for the sweep and cross-validated against the patched upstream evaluator on a shared subset: both returned 139/150 successes, macro 92.667%, identical. No privileged information is used; normalisation comes from each checkpoint's own `stats.json`.

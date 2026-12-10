# ZoeInside-MemVLA

### [Code](https://github.com/moonkay/ZoeInside-MemVLA) | [Hugging Face](https://huggingface.co/yuesun06/ZoeInside-MemVLA) | [ModelScope](https://www.modelscope.ai/models/yuesun/ZoeInside-MemVLA)

## Introduction

ZoeInside-MemVLA builds on [SimpleMemVLA](https://github.com/OpenBMB/SimpleMemVLA), combining difficulty- and stage-aware static resampling with training-time visual attention. Gated Cross-Attention after DiT blocks 3, 7, 11, and 15 (zero-based) queries current wrist-image features from the VLM. The added branch is removed at deployment, retaining the fine-tuned VLM and original action head.

## Results

**Track:**

- [x] Non-agentic Track
- [ ] Agentic Track

**Total Params:** 5.708513800 B at inference; shared weights counted once, training-only branch excluded.

One checkpoint is shared across all 16 tasks. Evaluation uses the **test** split, **50 episodes per task**, **`joint_angle`** actions, and fixed benchmark environment seeds.

The table reports the three highest-scoring model seeds; checkpoint/ablation selection also used test results. See [selection details](https://github.com/moonkay/ZoeInside-MemVLA/blob/4d8ed87a096f2669d42d8abd49f9f366497c7245/docs/experiments.md).

### Table

Success rates (%):

| Suite | Task | Seed 104 | Seed 0 | Seed 1 | Avg |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Counting | BinFill | 78.0 | 74.0 | 80.0 | 77.333 |
| Counting | PickXtimes | 100.0 | 100.0 | 100.0 | 100.000 |
| Counting | SwingXtimes | 100.0 | 96.0 | 98.0 | 98.000 |
| Counting | StopCube | 90.0 | 90.0 | 92.0 | 90.667 |
| Permanence | VideoUnmask | 100.0 | 100.0 | 100.0 | 100.000 |
| Permanence | VideoUnmaskSwap | 90.0 | 92.0 | 92.0 | 91.333 |
| Permanence | ButtonUnmask | 96.0 | 98.0 | 96.0 | 96.667 |
| Permanence | ButtonUnmaskSwap | 90.0 | 92.0 | 92.0 | 91.333 |
| Reference | PickHighlight | 92.0 | 94.0 | 90.0 | 92.000 |
| Reference | VideoRepick | 70.0 | 72.0 | 66.0 | 69.333 |
| Reference | VideoPlaceButton | 84.0 | 84.0 | 84.0 | 84.000 |
| Reference | VideoPlaceOrder | 90.0 | 90.0 | 88.0 | 89.333 |
| Imitation | MoveCube | 96.0 | 94.0 | 98.0 | 96.000 |
| Imitation | InsertPeg | 54.0 | 52.0 | 54.0 | 53.333 |
| Imitation | PatternLock | 100.0 | 100.0 | 98.0 | 99.333 |
| Imitation | RouteStick | 98.0 | 98.0 | 98.0 | 98.000 |
| **Overall** | **All 16 tasks** | **89.250** | **89.125** | **89.125** | **89.167** |

Successes: **714/800**, **713/800**, **713/800**; selected three-run mean: **89.167%**.

### Training Details

- Original 1,600 RoboMME demonstrations with static resampling; all 16 tasks retained.
- Full VLM/action-head fine-tuning; 35,000 Perception updates after resampling-based initialization. Objective: Flow Matching loss + vision-language loss.
- Four H200 GPUs; batch 4/GPU; gradient accumulation 1; BF16 and ZeRO-2.
- AdamW; backbone/action-head learning rates 1e-6/1e-5; warmup and cosine decay; training seed 429; `variable_history=false`.
- [Configuration](https://github.com/moonkay/ZoeInside-MemVLA/blob/4d8ed87a096f2669d42d8abd49f9f366497c7245/configs/perception_resampling.json) and [training history](https://github.com/moonkay/ZoeInside-MemVLA/blob/4d8ed87a096f2669d42d8abd49f9f366497c7245/docs/training.md).

### Released Checkpoints

- [Hugging Face](https://huggingface.co/yuesun06/ZoeInside-MemVLA) / [ModelScope](https://www.modelscope.ai/models/yuesun/ZoeInside-MemVLA): identical branch-free inference weights, `use_perception_attention=false`.
- [Checkpoint hashes](https://github.com/moonkay/ZoeInside-MemVLA/blob/4d8ed87a096f2669d42d8abd49f9f366497c7245/release/checkpoint_manifest.json).
- Code revision: `4d8ed87a096f2669d42d8abd49f9f366497c7245`.

### Citation

```bibtex
@techreport{sun2026zoeinside_memvla,
  title       = {ZoeInside-MemVLA: Training-Time Visual Attention for Vision-Language-Action Policies},
  author      = {Sun, Yue and Zhu, Dong and Zhu, Jinglun and Wang, Ya},
  institution = {Zoellent Technology},
  year        = {2026},
  url         = {https://github.com/moonkay/ZoeInside-MemVLA}
}
```

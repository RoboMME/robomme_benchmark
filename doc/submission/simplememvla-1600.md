# SimpleMemVLA (1,600 official demos)

### [Paper](https://arxiv.org/abs/2609.05533) | [Code](https://github.com/OpenBMB/SimpleMemVLA) | [Checkpoint](https://huggingface.co/yinchenghust/simplememvla_robomme_1600)

## Introduction
SimpleMemVLA passes sampled visual history to its vision-language backbone (Qwen3.5-4B) as native timestamped video. Self-attention is the only memory interface. At each decision the model first generates a sub-task, and the hidden states of that sub-task condition a flow-matching DiT action head that predicts joint-angle action chunks.

This entry is a SimpleMemVLA checkpoint trained **only on the official RoboMME training set: 1,600 demonstrations, 100 per task**. The RoboMME result in the SimpleMemVLA paper (88.3%) uses a different released checkpoint, [yinchenghust/simplememvla_robomme](https://huggingface.co/yinchenghust/simplememvla_robomme). Its normalization statistics (`stats.json`) cover 3,200 training episodes, twice the official set. This entry reports SimpleMemVLA under the standard training data.

## Results

**Track (select one):**

- [x] Non-agentic Track: fine-tuned robot policies (e.g., VLAs, WAMs) that directly predict actions.
- [ ] Agentic Track: systems using pretrained foundation models for planning, action, or coding.

**Total Params — Standard Track:** 5.71 B parameters (5,708,513,800), covering the Qwen3.5-4B backbone with its vision encoder and the DiT action head. The tied input embedding and LM head are counted once.

> We evaluate in a multi-task setting with a **single checkpoint** for all 16 tasks, on the **test** split, with the **`joint_angle`** action space and `max_steps=1300`. Numbers are per-task success rates (%) over 50 episodes per task. We report three runs with model seeds 7, 42 and 0 (`torch.manual_seed`). The benchmark seed is fixed internally, so run-to-run variance comes from sub-task sampling and flow-matching noise.

### Table

<table>
<tr>
  <th rowspan="2">Suite</th>
  <th rowspan="2">Task</th>
</tr>
<tr>
  <th>Seed 7</th><th>Seed 42</th><th>Seed 0</th><th><b>Avg</b></th>
</tr>
<tr>
  <td rowspan="4">Counting</td>
  <td>BinFill</td><td>70.0</td><td>72.0</td><td>66.0</td><td><b>69.3</b></td>
</tr>
<tr><td>PickXtimes</td><td>100.0</td><td>98.0</td><td>100.0</td><td><b>99.3</b></td></tr>
<tr><td>SwingXtimes</td><td>96.0</td><td>96.0</td><td>96.0</td><td><b>96.0</b></td></tr>
<tr><td>StopCube</td><td>86.0</td><td>84.0</td><td>86.0</td><td><b>85.3</b></td></tr>
<tr>
  <td rowspan="4">Permanence</td>
  <td>VideoUnmask</td><td>100.0</td><td>98.0</td><td>98.0</td><td><b>98.7</b></td>
</tr>
<tr><td>VideoUnmaskSwap</td><td>34.0</td><td>36.0</td><td>38.0</td><td><b>36.0</b></td></tr>
<tr><td>ButtonUnmask</td><td>94.0</td><td>96.0</td><td>96.0</td><td><b>95.3</b></td></tr>
<tr><td>ButtonUnmaskSwap</td><td>40.0</td><td>40.0</td><td>38.0</td><td><b>39.3</b></td></tr>
<tr>
  <td rowspan="4">Reference</td>
  <td>PickHighlight</td><td>94.0</td><td>96.0</td><td>90.0</td><td><b>93.3</b></td>
</tr>
<tr><td>VideoRepick</td><td>50.0</td><td>50.0</td><td>50.0</td><td><b>50.0</b></td></tr>
<tr><td>VideoPlaceButton</td><td>86.0</td><td>86.0</td><td>84.0</td><td><b>85.3</b></td></tr>
<tr><td>VideoPlaceOrder</td><td>90.0</td><td>90.0</td><td>90.0</td><td><b>90.0</b></td></tr>
<tr>
  <td rowspan="4">Imitation</td>
  <td>MoveCube</td><td>94.0</td><td>92.0</td><td>92.0</td><td><b>92.7</b></td>
</tr>
<tr><td>InsertPeg</td><td>54.0</td><td>52.0</td><td>46.0</td><td><b>50.7</b></td></tr>
<tr><td>PatternLock</td><td>98.0</td><td>98.0</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr><td>RouteStick</td><td>98.0</td><td>98.0</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr>
  <td colspan="2"><b>Overall</b></td><td><b>80.25</b></td><td><b>80.13</b></td><td><b>79.13</b></td><td><b>79.83</b></td>
</tr>
</table>

Overall successes: 642/800 (seed 7), 641/800 (seed 42) and 633/800 (seed 0). The mean is **79.83%**, with a standard deviation of 0.62 pp across seeds.

| Suite | Seed 7 | Seed 42 | Seed 0 | Avg |
|---|---:|---:|---:|---:|
| Counting | 88.0 | 87.5 | 87.0 | 87.5 |
| Permanence | 67.0 | 67.5 | 67.5 | 67.3 |
| Reference | 80.0 | 80.5 | 78.5 | 79.7 |
| Imitation | 86.0 | 85.0 | 83.5 | 84.8 |

### Training Disclosure

1. **Does the model use extra training data?** No. Training uses only the official RoboMME training set: 1,600 demonstrations (100 per task, 768,897 frames at 20 Hz), converted to LeRobot v3 as [`yinchenghust/robomme_lerobot`](https://huggingface.co/datasets/yinchenghust/robomme_lerobot). The per-frame sub-task text in that dataset is used as language supervision. The only other pre-trained component is the public Qwen3.5-4B backbone.
2. **Does the model use simulator rollouts?** No. The model is trained by supervised fine-tuning on the demonstrations only. Training uses no RL, DAgger, self-generated rollouts or tuning against benchmark episodes.
3. **Does the model build on a previous RoboMME checkpoint?** No. The model is initialized from the base [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) backbone (`backbone_model_name_or_path` in the checkpoint config). It is not initialized from, distilled from or built on the released 3,200-episode `simplememvla_robomme` checkpoint or any other RoboMME policy.

### Training Details
- **Backbone:** Qwen3.5-4B, fully fine-tuned (`freeze_backbone=False`), bf16.
- **Inputs:** front-camera history sampled at 2 fps over the last 60 s and passed as timestamped video; current front and wrist images; 8-D proprioception.
- **Action head:** flow-matching DiT (depth 16, hidden size 2048, 16 heads) predicting 30-step chunks of 8-D joint-angle actions (`pd_joint_pos`, 20 Hz). The sub-task (`subtask_online_index`) and action losses are weighted 1:1.
- **Inference:** 10 denoising steps, sub-task sampling temperature 1.0, at most 64 sub-task tokens, 16 actions executed per chunk. Runs in bf16 with SDPA attention and 17 episodes batched per GPU.

### Reproduction
Use [`scripts/eval_robomme.sh`](https://github.com/OpenBMB/SimpleMemVLA/blob/main/scripts/eval_robomme.sh) from the SimpleMemVLA repository with the checkpoint below (test split, 50 episodes per task, `max_steps=1300`):

```bash
huggingface-cli download yinchenghust/simplememvla_robomme_1600 --local-dir checkpoints/simplememvla_robomme_1600
CHECKPOINT=checkpoints/simplememvla_robomme_1600 ATTN_IMPLEMENTATION=sdpa GPU=0 bash scripts/eval_robomme.sh
```

The public script fixes `torch.manual_seed(0)`, which reproduces the seed-0 run. The seed-7 and seed-42 runs set `torch.manual_seed` to 7 and 42, with all other settings identical.

### Released Checkpoints
- Checkpoint for this entry (1,600 official demos): https://huggingface.co/yinchenghust/simplememvla_robomme_1600
- Training and evaluation code: https://github.com/OpenBMB/SimpleMemVLA

Evaluated by the RoboMME team.

### Citations
```bibtex
@misc{yin2026simplememvlasimpleeffectivenativevideo,
      title={SimpleMemVLA: A Simple but Effective Native-Video Memory for Vision-Language-Action Models},
      author={Cheng Yin and Wang Xu and Junpeng Yang and Sikyuen Tam and Hanyu Liu and Yuan Yao and Xiangrui Zeng and Junbo Cui and Yequan Wang and Zhouping Yin and Yankai Lin},
      year={2026},
      eprint={2609.05533},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2609.05533},
}
```

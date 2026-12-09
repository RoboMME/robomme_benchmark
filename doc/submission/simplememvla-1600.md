# SimpleMemVLA (1600-demo checkpoint, evaluated by RoboMME team)

### [Paper](https://arxiv.org/abs/2609.05533) | [Code](https://github.com/OpenBMB/SimpleMemVLA) | [Checkpoint](https://huggingface.co/yinchenghust/simplememvla_robomme_1600)

## Introduction
The RoboMME team evaluated the public SimpleMemVLA checkpoint [`yinchenghust/simplememvla_robomme_1600`](https://huggingface.co/yinchenghust/simplememvla_robomme_1600). The SimpleMemVLA authors did not submit this entry. See the paper for method details.

## Results

**Track (select one):**

- [x] Non-agentic Track: fine-tuned robot policies (e.g., VLAs, WAMs) that directly predict actions.
- [ ] Agentic Track: systems using pretrained foundation models for planning, action, or coding.

**Total Params — Standard Track:** 5.71 B (shared weights counted once).

> We use a single checkpoint for all 16 tasks, on the test split, with the `joint_angle` action space, `max_steps=1300` and 50 episodes per task. We report three model seeds (`torch.manual_seed`).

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

### Training Disclosure

Unknown, because the authors have not disclosed it. The only thing we can check is that the checkpoint's `stats.json` covers 1,600 episodes, the size of the official training set.

1. **Extra training data:** Unknown.
2. **Simulator rollouts:** Unknown.
3. **Builds on a previous RoboMME checkpoint:** Unknown.

### Evaluation Details
We used the SimpleMemVLA repo's [`scripts/eval_robomme.sh`](https://github.com/OpenBMB/SimpleMemVLA/blob/main/scripts/eval_robomme.sh) with its default settings and SDPA attention. The model seed was set to 0, 7 or 42.

### Released Checkpoints
- https://huggingface.co/yinchenghust/simplememvla_robomme_1600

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

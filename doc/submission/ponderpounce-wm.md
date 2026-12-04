# PonderPounce-WM

### [Paper](https://arxiv.org/abs/2611.26996) | [Code](https://github.com/worv-ai/PonderPounce) | [Checkpoint](https://huggingface.co/worv-ai/PonderPounce-WM-9B-RoboMME)

## Introduction
PonderPounce-WM is [PonderPounce](ponderpounce.md) trained with an auxiliary world-model objective on Ponder. The two systems and the interface are unchanged: **Ponder** (System 2, Qwen3.5-9B) keeps the episode in its native causal context and emits one continuous cognition token at sparse queries, and **Pounce** (System 1, Pi0.5) acts at 20 Hz from the current observation and the newest cognition token. The addition is in Ponder's carrier block: the cognition token is followed by three **future slots**, and during training a linear head on each slot regresses how the third-person view will change 0.5 s, 1 s and 2 s ahead, as the difference of pooled features from Pounce's own image encoder. No pixels are generated, and Pounce still receives only the cognition token, so the action path at inference is the one of PonderPounce.

This entry uses the same architecture scale and the same training data as the [PonderPounce entry](ponderpounce.md) (60.8%); the future-observation objective is the only change.

## Results

**Track:**

- [x] Standard Track
- [ ] Agentic Track

**Total Params — Standard Track:** 13.641 B parameters in the released checkpoint (Ponder 9.410 B, Pounce 4.143 B, interface 0.013 B, future-prediction head 0.076 B), shared weights counted once. The future-prediction head is used only for the training objective.

> We evaluate in a multi-task setting, using a **single model checkpoint** for all 16 tasks, on the **test** split with the **`joint_angle`** action space and `max_steps=1300`. Numbers are per-task success rate (%) over 50 episodes/task. We report **three independent runs**; the benchmark (env) seed is fixed internally, so run-to-run variance comes from the System-1 flow-matching sampling noise.

### Table

<table>
<tr>
  <th rowspan="2">Suite</th>
  <th rowspan="2">Task</th>
</tr>
<tr>
  <th>Run 1</th><th>Run 2</th><th>Run 3</th><th><b>Avg</b></th>
</tr>
<tr>
  <td rowspan="4">Counting</td>
  <td>BinFill</td><td>62.0</td><td>62.0</td><td>62.0</td><td><b>62.0</b></td>
</tr>
<tr><td>PickXtimes</td><td>98.0</td><td>98.0</td><td>100.0</td><td><b>98.7</b></td></tr>
<tr><td>SwingXtimes</td><td>90.0</td><td>92.0</td><td>90.0</td><td><b>90.7</b></td></tr>
<tr><td>StopCube</td><td>92.0</td><td>82.0</td><td>90.0</td><td><b>88.0</b></td></tr>
<tr>
  <td rowspan="4">Permanence</td>
  <td>VideoUnmask</td><td>94.0</td><td>92.0</td><td>92.0</td><td><b>92.7</b></td>
</tr>
<tr><td>VideoUnmaskSwap</td><td>50.0</td><td>50.0</td><td>52.0</td><td><b>50.7</b></td></tr>
<tr><td>ButtonUnmask</td><td>96.0</td><td>92.0</td><td>92.0</td><td><b>93.3</b></td></tr>
<tr><td>ButtonUnmaskSwap</td><td>40.0</td><td>38.0</td><td>38.0</td><td><b>38.7</b></td></tr>
<tr>
  <td rowspan="4">Reference</td>
  <td>PickHighlight</td><td>76.0</td><td>76.0</td><td>76.0</td><td><b>76.0</b></td>
</tr>
<tr><td>VideoRepick</td><td>50.0</td><td>48.0</td><td>54.0</td><td><b>50.7</b></td></tr>
<tr><td>VideoPlaceButton</td><td>82.0</td><td>84.0</td><td>86.0</td><td><b>84.0</b></td></tr>
<tr><td>VideoPlaceOrder</td><td>76.0</td><td>78.0</td><td>78.0</td><td><b>77.3</b></td></tr>
<tr>
  <td rowspan="4">Imitation</td>
  <td>MoveCube</td><td>76.0</td><td>70.0</td><td>68.0</td><td><b>71.3</b></td>
</tr>
<tr><td>InsertPeg</td><td>20.0</td><td>12.0</td><td>8.0</td><td><b>13.3</b></td></tr>
<tr><td>PatternLock</td><td>20.0</td><td>16.0</td><td>16.0</td><td><b>17.3</b></td></tr>
<tr><td>RouteStick</td><td>78.0</td><td>70.0</td><td>74.0</td><td><b>74.0</b></td></tr>
<tr>
  <td colspan="2"><b>Overall</b></td><td><b>68.8</b></td><td><b>66.2</b></td><td><b>67.2</b></td><td><b>67.4</b></td>
</tr>
</table>

### Training Details
- **Pounce (System 1):** Pi0.5 flow-matching action expert; inputs = current observation + instruction + proprioception + the newest cognition token and its age; joint-angle action chunks played back at 20 Hz.
- **Ponder (System 2):** Qwen3.5-9B MLLM; carrier block of four tokens per query, the cognition token first and three future slots after it.
- **Future objective:** each future slot is regressed by a linear head onto the change of the third-person view at 0.5 s, 1 s and 2 s, measured as the difference of 4×4-pooled SigLIP features of Pounce's image encoder; loss weight 5, added to the PonderPounce training losses.
- **Training data:** RoboMME base-scale (1×), the same data and schedule as the PonderPounce entry.
- Full details: see the [paper](https://arxiv.org/abs/2611.26996).

### Reproduction
The released inference code and checkpoint reproduce this entry on the public benchmark. Using [`scripts/eval_robomme.sh`](https://github.com/worv-ai/PonderPounce/blob/main/scripts/eval_robomme.sh) (one sequential policy server per GPU, RoboMME simulators in the official Docker image, `joint_angle`, `max_steps=1300`, 50 episodes per task) with the Hugging Face checkpoint, the full 16-task run scores **66.50%** overall (BinFill 62, PickXtimes 96, SwingXtimes 86, StopCube 96, VideoUnmask 92, VideoUnmaskSwap 50, ButtonUnmask 86, ButtonUnmaskSwap 36, PickHighlight 72, VideoRepick 52, VideoPlaceButton 86, VideoPlaceOrder 80, MoveCube 72, InsertPeg 8, PatternLock 18, RouteStick 72), within run-to-run variance of the three runs above.

```bash
git clone https://github.com/worv-ai/PonderPounce && cd PonderPounce && uv sync
scripts/eval_robomme.sh --ckpt worv-ai/PonderPounce-WM-9B-RoboMME --gpus 0,1,2,3 --sims-per-gpu 8
```

### Released Checkpoints
- Inference code (model server + RoboMME evaluation scripts): https://github.com/worv-ai/PonderPounce
- Checkpoint (this entry, 9B Ponder + Pi0.5 Pounce, RoboMME 1x): https://huggingface.co/worv-ai/PonderPounce-WM-9B-RoboMME

### Citations
```bibtex
@article{jung2026ponderpounce,
  title={PonderPounce-WM: When Does Predicting the Future Help Context-Dependent Robot Control?},
  author={Jung, Jaeyoon and Choi, Suhwan and Lee, Yunsung and Yu, Youngjae},
  journal={arXiv preprint arXiv:2611.26996},
  year={2026}
}
```

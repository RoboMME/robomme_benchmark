# WoRV-0

### [Website](https://worv-ai.github.io/worv-0/) | [Paper](https://arxiv.org/abs/2612.47164) | [Code](https://github.com/worv-ai/WoRV-0)

**Submitter:** MAUM.AI (WoRV), Seoul National University, KAIST, ETH Zurich

## Introduction

WoRV-0 is a fully fine-tuned Qwen3.5-9B policy that retains each episode as a multi-turn conversation. It generates Adaptive Keypose commands in text, which a fixed executor converts into `joint_angle` actions.

## Results

**Track (select one):**

- [x] Non-agentic Track
- [ ] Agentic Track

**Total Params — Non-agentic Track:** 9.410 B parameters at inference.

> We evaluated a single checkpoint on all 16 tasks using the `test` split, `joint_angle` actions and 50 episodes per task. The table reports success rates (%) across three runs. The benchmark fixes environment seeds, and greedy decoding uses no model sampling seed.

### Table

<table>
<tr><th>Suite</th><th>Task</th><th>Run 1</th><th>Run 2</th><th>Run 3</th><th>Avg</th></tr>
<tr>
  <td rowspan="4">Counting</td>
  <td>BinFill</td><td>88.0</td><td>92.0</td><td>90.0</td><td><b>90.0</b></td>
</tr>
<tr><td>PickXtimes</td><td>100.0</td><td>100.0</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>SwingXtimes</td><td>100.0</td><td>100.0</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>StopCube</td><td>100.0</td><td>100.0</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr>
  <td rowspan="4">Permanence</td>
  <td>VideoUnmask</td><td>100.0</td><td>100.0</td><td>100.0</td><td><b>100.0</b></td>
</tr>
<tr><td>VideoUnmaskSwap</td><td>98.0</td><td>98.0</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr><td>ButtonUnmask</td><td>100.0</td><td>100.0</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>ButtonUnmaskSwap</td><td>58.0</td><td>54.0</td><td>56.0</td><td><b>56.0</b></td></tr>
<tr>
  <td rowspan="4">Reference</td>
  <td>PickHighlight</td><td>94.0</td><td>98.0</td><td>96.0</td><td><b>96.0</b></td>
</tr>
<tr><td>VideoRepick</td><td>98.0</td><td>98.0</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr><td>VideoPlaceButton</td><td>96.0</td><td>96.0</td><td>96.0</td><td><b>96.0</b></td></tr>
<tr><td>VideoPlaceOrder</td><td>98.0</td><td>98.0</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr>
  <td rowspan="4">Imitation</td>
  <td>MoveCube</td><td>94.0</td><td>94.0</td><td>96.0</td><td><b>94.7</b></td>
</tr>
<tr><td>InsertPeg</td><td>66.0</td><td>64.0</td><td>58.0</td><td><b>62.7</b></td></tr>
<tr><td>PatternLock</td><td>100.0</td><td>100.0</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>RouteStick</td><td>100.0</td><td>100.0</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr>
  <td colspan="2"><b>Overall</b></td><td>93.125</td><td>93.250</td><td>92.875</td><td><b>93.08</b></td>
</tr>
</table>

### Training Disclosure

1. **Extra training data** (beyond the official 1,600 demos)? Yes. We used scripted experts to generate 15,939 RoboMME demonstrations (approximately 10× the official 1,600), 8,963 LIBERO demonstrations and 1,492 Mind2Act World demonstrations. We did not use the official RoboMME demonstration trajectories. Embodied visual question answering accounted for 8% of joint training tokens. WoRV-0-Base was trained on 1.1B embodied-reasoning tokens.
2. **Simulator rollouts** (e.g., RL, DAgger, self-generated demos)? Yes. Our scripted expert ran 15,987 RoboMME rollouts, including 1,587 with official training seeds and 14,400 with new seeds outside all official train, validation and test splits. We retained 15,939 successful demonstrations. We evaluated checkpoints on the test split during development and used no test data or results for training, tuning or model selection.
3. **Builds on a previous RoboMME checkpoint?** No.

### Training Details

We fine-tuned all parameters for 5,698 updates with peak learning rates of 2e-5 for the language model and 4e-6 for the vision tower.

### Released Checkpoints

- [WoRV-0-9B](https://huggingface.co/worv-ai/WoRV-0-9B)
- [WoRV-0-9B-Base](https://huggingface.co/worv-ai/WoRV-0-9B-Base)

### Citations
```bibtex
@article{choi2026worv,
  title={WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations},
  author={Choi, Suhwan and Jung, Jaeyoon and Jeon, Seonghu and Cheong, Woojin and Kim, MinSeo and Kim, Tongmin and Kim, Jin Hyeon and Kim, Junsu and Jang, Kyochul and Choi, Junhyeok and Lee, Hyunkoo and Kim, Seungryong and Yu, Youngjae and Hong, Sunghwan and Lee, Yunsung},
  journal={arXiv preprint arXiv:2612.47164},
  year={2026}
}
```

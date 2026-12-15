# GPS-VLA

### [Website](https://kumarmanas.github.io/GPS-VLA/) | [Paper](https://arxiv.org/abs/2612.14078) | [Code](https://github.com/kumarmanas/GPS-VLA) | [Checkpoints](https://huggingface.co/manasmishra/GPS-VLA)

**Submitter:** PEARL Lab, TU Darmstadt

## Introduction
GPS-VLA is a π0.5 policy with two memories built from the same observations. The **perceptual memory** keeps
128 past frames as 4 learned tokens each, stamped with absolute time and recency, and modulates the action
expert. The **symbolic memory** is a set of up to 64 records (goals, beliefs, events, groundings) that a
rule-based writer updates from the observations; a small transformer, the Reader, turns each record into one
token of the VLM prefix. A training-only **goal-cell loss** on the action expert predicts the image patch of
the current goal record.

This entry is trained on the **1,600 official training demonstrations only** (1×). The entry trained with
additional generated data is [GPS-VLA (extra data)](gps-vla-extra-data.md).

## Results

**Track (select one):**

- [x] Non-agentic Track: fine-tuned robot policies (e.g., VLAs, WAMs) that directly predict actions.
- [ ] Agentic Track: systems using pretrained foundation models for planning, action, or coding.

**Total Params — Standard Track:** 3.454 B parameters at inference (3,453,529,104), shared weights counted
once: π0.5 with its SigLIP encoder and action expert 3,438,423,824; perceptual memory encoder 7,409,920;
symbolic Reader 2,168,832; frame compressor (encoder part) 5,526,528. The symbolic writer has no parameters. The goal-cell head (262,400) and the compressor's decoder are used only
in training and are not counted.

> We use a single checkpoint for all 16 tasks, on the **test** split, with the `joint_angle` action space,
> `max_steps=1300` and 50 episodes per task. The policy predicts 20 actions and executes 16 per query. We
> report three runs of the same checkpoint with policy seeds 7, 17 and 27 (the seed of the flow-matching
> sampling noise); the model was trained once, with training seed 42.

### Table

<table>
<tr>
  <th rowspan="2">Suite</th>
  <th rowspan="2">Task</th>
</tr>
<tr>
  <th>Seed 7</th><th>Seed 17</th><th>Seed 27</th><th><b>Avg</b></th>
</tr>
<tr>
  <td rowspan="4">Counting</td>
  <td>BinFill</td><td>84.0</td><td>78.0</td><td>74.0</td><td><b>78.7</b></td>
</tr>
<tr><td>PickXtimes</td><td>98.0</td><td>100.0</td><td>100.0</td><td><b>99.3</b></td></tr>
<tr><td>SwingXtimes</td><td>98.0</td><td>94.0</td><td>92.0</td><td><b>94.7</b></td></tr>
<tr><td>StopCube</td><td>70.0</td><td>64.0</td><td>72.0</td><td><b>68.7</b></td></tr>
<tr>
  <td rowspan="4">Permanence</td>
  <td>VideoUnmask</td><td>96.0</td><td>94.0</td><td>98.0</td><td><b>96.0</b></td>
</tr>
<tr><td>VideoUnmaskSwap</td><td>86.0</td><td>90.0</td><td>90.0</td><td><b>88.7</b></td></tr>
<tr><td>ButtonUnmask</td><td>94.0</td><td>96.0</td><td>96.0</td><td><b>95.3</b></td></tr>
<tr><td>ButtonUnmaskSwap</td><td>84.0</td><td>88.0</td><td>92.0</td><td><b>88.0</b></td></tr>
<tr>
  <td rowspan="4">Reference</td>
  <td>PickHighlight</td><td>76.0</td><td>76.0</td><td>80.0</td><td><b>77.3</b></td>
</tr>
<tr><td>VideoRepick</td><td>82.0</td><td>84.0</td><td>78.0</td><td><b>81.3</b></td></tr>
<tr><td>VideoPlaceButton</td><td>84.0</td><td>82.0</td><td>82.0</td><td><b>82.7</b></td></tr>
<tr><td>VideoPlaceOrder</td><td>84.0</td><td>86.0</td><td>86.0</td><td><b>85.3</b></td></tr>
<tr>
  <td rowspan="4">Imitation</td>
  <td>MoveCube</td><td>82.0</td><td>86.0</td><td>82.0</td><td><b>83.3</b></td>
</tr>
<tr><td>InsertPeg</td><td>14.0</td><td>14.0</td><td>14.0</td><td><b>14.0</b></td></tr>
<tr><td>PatternLock</td><td>58.0</td><td>60.0</td><td>62.0</td><td><b>60.0</b></td></tr>
<tr><td>RouteStick</td><td>52.0</td><td>48.0</td><td>50.0</td><td><b>50.0</b></td></tr>
<tr>
  <td colspan="2"><b>Overall</b></td><td><b>77.62</b></td><td><b>77.50</b></td><td><b>78.00</b></td><td><b>77.71</b></td>
</tr>
</table>

### Evaluation Details
- Checkpoint `gps_vla_1x/119999` of config `gps_vla_1x`, evaluated with `scripts/eval.sh` of the released code, which runs
  the RoboMME benchmark (revision `856bc3a`) as the simulator client.
- **Observations used.** The policy receives the front and wrist RGB images, the robot state and the
  instruction. The symbolic writer runs online on the same stream and reads the front RGB image, the
  end-effector pose, the gripper opening and the front camera's extrinsic calibration. It uses no depth, no
  simulator segmentation and no ground-truth object state.
- **Use of the test split during development.** We evaluated several checkpoints of this training run on the test split, and we report the checkpoint at step 119999. For reference, with policy seed 7 the
  checkpoint at step 109999 scores 76.88 and the one at step 119999 scores 77.62.

### Training Disclosure

1. **Extra training data** (beyond the official 1,600 demos)? No.
2. **Simulator rollouts** (e.g., RL, DAgger, self-generated demos)? No rollouts were used for training. Test
   episodes were used for the evaluations described under "Use of the test split during development" above.
3. **Builds on a previous RoboMME checkpoint?** No. The model starts from the π0.5 base weights.

### Training Details
- π0.5 base weights; SigLIP encoder and frame compressor frozen; 4 GPUs with 80 GB, global batch 64; one
  cosine schedule over 130k steps (warmup 6.5k, 5e-5 to 1e-6); EMA weights.
- The frame compressor (4 tokens per frame) was pretrained on frames of the official training demonstrations.
- Training data: the 1,600 official training demonstrations.
- Full details: see the [paper](https://arxiv.org/abs/2612.14078) and the
  [README](https://github.com/kumarmanas/GPS-VLA).

### Reproduction
```bash
git clone https://github.com/kumarmanas/GPS-VLA && cd GPS-VLA    # setup: see the README
huggingface-cli download manasmishra/GPS-VLA --exclude "generated_data/*" --local-dir runs/hf
mkdir -p runs/token_compressor && cp runs/hf/token_compressor/latest.pt runs/token_compressor/
CKPT=runs/hf/checkpoints/gps_vla_1x/119999 CONFIG=gps_vla_1x NAME=gps_vla_1x-s7 SEED=7 scripts/eval.sh
```

### Released Checkpoints
- Code (training, evaluation, data pipeline): https://github.com/kumarmanas/GPS-VLA
- Checkpoint of this entry: https://huggingface.co/manasmishra/GPS-VLA/tree/main/checkpoints/gps_vla_1x/119999
- Frame compressor and symbolic records: https://huggingface.co/manasmishra/GPS-VLA

### Citations
```bibtex
@article{manas2026gpsvla,
  title   = {{GPS-VLA}: Grounded Perceptual and Symbolic Memory for Vision-Language-Action Models},
  author  = {Manas, Kumar and Haresh, Sanjay and Vanjani, Pankhuri and Li, Zhuoyue and Lioutikov, Rudolf and Chalvatzaki, Georgia},
  journal = {arXiv preprint arXiv:2612.14078},
  year    = {2026}
}
```

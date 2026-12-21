# Your Cool Model Name

### [Website]() | [Paper]() | [Code]()

**Submitter:** [Name of the submitting institution or organization]

## Introduction
My cool model leverages a novel representation of historical keyframes and maintains a memory cache integrated with a diffusion policy.

## Results 

**Track (select one):**

- [ ] Non-agentic Track: fine-tuned robot policies (e.g., VLAs, WAMs) that directly predict actions.
- [ ] Agentic Track: systems using pretrained foundation models for planning, action, or coding.

**Total Params — Non-agentic Track:** ___ B parameters across all models used at
inference, including frozen parameters; count shared weights once.

**Backbones and API Cost — Agentic Track:**

| Stage | Agent / framework | Backbone model and version | API cost (US$) |
| --- | --- | --- | --- |
| Development | [e.g. Claude Code / N/A] | [e.g. `Claude Opus 5.5` / N/A] | ___ total / N/A |
| Inference (testing) | [e.g. Embodied Astra / N/A] | [e.g. `gpt-6-astra` / None] | ___ total; ___ per episode / N/A |

**Pricing date:** ____ · **Cost is:** [exact / estimated / incomplete]

> We evaluate in a multi-task setting, using a shared model checkpoint or agent configuration for all tasks, and require at least three runs with different random seeds to reduce performance variance.
> The benchmark seed is fixed internally.

> For the action space, only `joint_angle`, `ee_pose`, and `waypoint` are allowed. `multi_choice` is disallowed because it leverages ground-truth information and is mainly designed for Video-QA.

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
  <td>BinFill</td><td></td><td></td><td></td><td></td>
</tr>
<tr><td>PickXtimes</td><td></td><td></td><td></td><td></td></tr>
<tr><td>SwingXtimes</td><td></td><td></td><td></td><td></td></tr>
<tr><td>StopCube</td><td></td><td></td><td></td><td></td></tr>
<tr>
  <td rowspan="4">Permanence</td>
  <td>VideoUnmask</td><td></td><td></td><td></td><td></td>
</tr>
<tr><td>VideoUnmaskSwap</td><td></td><td></td><td></td><td></td></tr>
<tr><td>ButtonUnmask</td><td></td><td></td><td></td><td></td></tr>
<tr><td>ButtonUnmaskSwap</td><td></td><td></td><td></td><td></td></tr>
<tr>
  <td rowspan="4">Reference</td>
  <td>PickHighlight</td><td></td><td></td><td></td><td></td>
</tr>
<tr><td>VideoRepick</td><td></td><td></td><td></td><td></td></tr>
<tr><td>VideoPlaceButton</td><td></td><td></td><td></td><td></td></tr>
<tr><td>VideoPlaceOrder</td><td></td><td></td><td></td><td></td></tr>
<tr>
  <td rowspan="4">Imitation</td>
  <td>MoveCube</td><td></td><td></td><td></td><td></td>
</tr>
<tr><td>InsertPeg</td><td></td><td></td><td></td><td></td></tr>
<tr><td>PatternLock</td><td></td><td></td><td></td><td></td></tr>
<tr><td>RouteStick</td><td></td><td></td><td></td><td></td></tr>
<tr>
  <td colspan="2"><b>Overall</b></td><td></td><td></td><td></td><td></td>
</tr>
</table>


### Training Disclosure

1. **Extra training data** (beyond the official 1,600 demos)? Yes / No. If yes, give the source and size.
2. **Simulator rollouts** (e.g., RL, DAgger, self-generated demos)? Yes / No. If yes, give the splits, seeds and rollout count. `test` episodes are not allowed.
3. **Builds on a previous RoboMME checkpoint?** Yes / No. If yes, name it, report it under the same protocol, and show where the gain comes from.

### Training Details

Share any hyperparameters you would like to include.

### Released Checkpoints

List released checkpoints, or identify the API model(s) used.

> We highly encourage authors to fully release their training/eval code and checkpoints to help the community accelerate memory-augmented manipulation.

### Citations
```
```

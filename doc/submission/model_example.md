# Your Cool Model Name

### [Website]() | [Paper]() | [Code]()

## Introduction
My cool model leverages a novel representation of historical keyframes and maintains a memory cache integrated with a diffusion policy.

## Results 

**Track (select one):**

- [ ] Non-agentic Track: fine-tuned robot policies (e.g., VLAs, WAMs) that directly predict actions.
- [ ] Agentic Track: systems using pretrained foundation models for planning, action, or coding.

**Total Params — Standard Track:** ___ B parameters across all models used at
inference, including frozen parameters; count shared weights once.

**API Cost — Agentic Track:** US$ ___ total; US$ ___ per episode on average for
the reported evaluation, including failed episodes. List API models and the pricing
date, and label estimated or incomplete costs.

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

Answer all three questions. Pre-training data of public foundation models (for example, the VLM backbone) does not count as extra training data, but name the base model.

1. **Does the model use extra training data?** Yes / No.
   The official training set is 1,600 demonstrations (100 per task). If you used anything beyond it, disclose the source and size (episodes, frames or hours) and how the data was collected. Examples include extra demonstrations generated with RoboMME environments, other robot datasets and human teleoperation.
2. **Does the model use simulator rollouts?** Yes / No.
   This includes RL, DAgger, rejection-sampled self-generated demonstrations and any tuning against simulator results. If yes, disclose the rollout details: which splits and seeds were used (rollouts must not use `test` episodes), the number of rollouts and environment steps, and how the rollouts were used in training.
3. **Does the model build on a previous RoboMME checkpoint?** Yes / No.
   This includes initializing from, distilling from, or adding modules on top of a policy already trained on RoboMME (for example, a released leaderboard checkpoint used as a frozen base, initialization or teacher). If yes, name the checkpoint and include significant analysis: report the base checkpoint under the same protocol, and show where the gain comes from (for example, per-task deltas and ablations with and without your new component).

### Training Details

Share any hyperparameters you would like to include.

### Released Checkpoints

List released checkpoints, or identify the API model(s) used.

> We highly encourage authors to fully release their training/eval code and checkpoints to help the community accelerate memory-augmented manipulation.

### Citations
```
```

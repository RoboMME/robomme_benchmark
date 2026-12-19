# COMPASS2-v3 (`val`-tuned, `joint_angle`)

### [Website](https://compass-field.github.io/) | [Paper](https://arxiv.org/abs/2611.37941) | [Code](https://github.com/compass-field/compass2-robomme-plus/tree/928c0ef8543c45eed2494b63bd8a707366d2b92c) | [Manifest](https://github.com/compass-field/compass2-robomme-plus/blob/928c0ef8543c45eed2494b63bd8a707366d2b92c/MANIFEST.json) | [Meta Skill](https://github.com/compass-field/compass2-robomme-plus/blob/928c0ef8543c45eed2494b63bd8a707366d2b92c/meta/SKILL.md)

**Submitter:** Shanghai Jiao Tong University, Xiaomi Robotics

## Introduction
COMPASS2-v3 extends COMPASS (*COMpiled Potentials for Action Selection and Steering*) to RoboMME Original using the frugal `v3` task-agnostic meta skill (`meta/SKILL.md`) and `dataset="val"`-locked base framework (`meta/base_code/`). For each of the 16 tasks, a coding agent inspects 25 official training demonstrations (`Yinpei/robomme-25-demos`) and iterates strictly on the official `val` split (`dataset="val"`, episodes 0–49) with a hard compliance guardrail blocking any `dataset="test"` access. At inference, the frozen 3D task field maintains explicit episode-scoped memory and steers the frozen $\pi_{0.5}$ base policy (`Yinpei/pi05_baseline`, step 79999) in `joint_angle` space with frugal VLM fallbacks (0 VLM calls triggered across all 800 `test` episodes).

## Results

**Track (select one):**

- [ ] Non-agentic Track: fine-tuned robot policies (e.g., VLAs, WAMs) that directly predict actions.
- [x] Agentic Track: systems using pretrained foundation models for planning, action, or coding.

**Requested leaderboard placement:** RoboMME Original, Agentic / Extra Data (development used official `val` simulator rollouts; `test` split strictly held out until after freezing).

**Total Params (Base Policy):** ~3.3B (frozen `Yinpei/pi05_baseline` step 79999; no weights trained or fine-tuned).

**API Cost — Agentic Track:** **US$0 total; US$0 per episode** for the reported 800-episode evaluation (0 runtime VLM API calls completed across all 800 `test` episodes; all failed/timeout episodes included in the denominator).

> Evaluated on the official **`test`** split with the **`joint_angle`** action space and `max_steps=1300` (50 episodes per task, 800 episodes total; evaluated December 18–19, 2026). We report a single run with policy seed 7 (`pi05_baseline` server default); the benchmark seed is fixed internally. Every frozen task program is verified against `MANIFEST.json` before evaluation, runs in a fresh isolated process per episode, and all 800 episodes remain in the denominator (`0` infrastructure errors/exceptions). Self-evaluated; RoboMME team verification is pending.

### Table

<table>
<tr>
  <th rowspan="2">Suite</th>
  <th rowspan="2">Task</th>
</tr>
<tr>
  <th>Run 1</th><th><b>Avg</b></th>
</tr>
<tr>
  <td rowspan="4">Counting</td>
  <td>BinFill</td><td>100.0</td><td><b>100.0</b></td>
</tr>
<tr><td>PickXtimes</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>SwingXtimes</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>StopCube</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr>
  <td rowspan="4">Permanence</td>
  <td>VideoUnmask</td><td>100.0</td><td><b>100.0</b></td>
</tr>
<tr><td>VideoUnmaskSwap</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr><td>ButtonUnmask</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr><td>ButtonUnmaskSwap</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr>
  <td rowspan="4">Reference</td>
  <td>PickHighlight</td><td>100.0</td><td><b>100.0</b></td>
</tr>
<tr><td>VideoRepick</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>VideoPlaceButton</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>VideoPlaceOrder</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr>
  <td rowspan="4">Imitation</td>
  <td>MoveCube</td><td>100.0</td><td><b>100.0</b></td>
</tr>
<tr><td>InsertPeg</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>PatternLock</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>RouteStick</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr>
  <td colspan="2"><b>Overall</b></td><td><b>99.62</b></td><td><b>99.62</b></td>
</tr>
</table>

**Overall:** **797/800 (99.62%)** — 797 successes, 1 task failures, 2 timeouts, 0 exceptions (13/16 tasks at 50/50 = 100.0%). Non-100% tasks: VideoUnmaskSwap: 49/50 (1 fail, 0 timeout); ButtonUnmask: 49/50 (0 fail, 1 timeout); ButtonUnmaskSwap: 49/50 (0 fail, 1 timeout).

### Training Disclosure

1. **Extra training data** (beyond the official 1,600 demos)? **No.** Only 25 official RoboMME training demonstrations per task from [`Yinpei/robomme-25-demos`](https://huggingface.co/datasets/Yinpei/robomme-25-demos) (400/1,600 official train demos) were used.
2. **Simulator rollouts?** **Yes (`val` split only).** Development used closed-loop simulator rollouts strictly on the official `val` split (`dataset="val"`, episodes 0–49, `max_steps=1300`) via a `val`-locked base framework and submission guardrail that rejects any commit referencing `dataset="test"`. **`test` episodes were strictly held out until after all 16 task programs were frozen.** We disclose `val`-split iteration so the RoboMME team can place this entry under Agentic / Extra Data.
3. **Builds on a previous RoboMME checkpoint?** **Yes.** Uses the official frozen [`Yinpei/pi05_baseline`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a) checkpoint (`pi05_baseline/79999.zip`, revision `80caa59a`, ~3.3B parameters, no fine-tuning). Under the same `joint_angle` / `max_steps=1300` protocol on RoboMME Original, bare `pi05_baseline` achieves ~18.5% (148/800); the gain (+81.12 pp) comes entirely from the compiled 3D task fields and explicit episode-scoped program memory steering the frozen base policy.

### Training Details

- **Development:** Coding agent (Gemini 4 Neon) starting from a single task-agnostic frugal meta skill (`meta/SKILL.md`) and `val`-locked base framework (`meta/base_code/`), using 25 official train demos/task (`Yinpei/robomme-25-demos`) and `dataset="val"` rollouts.
- **Runtime inputs:** Strictly public observations (front/wrist RGB-D, camera intrinsics/extrinsics, joint/EEF/gripper state) and `task_goal`. No simulator ground truth and no `multi_choice` options.
- **Action space:** `joint_angle` (`max_steps=1300`), steering frozen `pi05_baseline` step 79999 inside task-field workspaces $W_k$ with non-target bumps.

### Released Checkpoints & Code

- **Base policy checkpoint:** Official [`Yinpei/pi05_baseline@80caa59a`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a) (`pi05_baseline/79999.zip`, frozen, no custom weights).
- **Frozen task programs & harness:** [`compass-field/compass2-robomme-plus`](https://github.com/compass-field/compass2-robomme-plus/tree/928c0ef8543c45eed2494b63bd8a707366d2b92c) (branch `robomme-std-t2-v3-val`, tag `robomme-std-t2-v1`, commit `928c0ef854`), with all 16 task trees hash-pinned in [`MANIFEST.json`](https://github.com/compass-field/compass2-robomme-plus/blob/928c0ef8543c45eed2494b63bd8a707366d2b92c/MANIFEST.json) and verified via `python3 tools/verify_programs.py`.
- **Evaluation instructions:** See [`README.md`](https://github.com/compass-field/compass2-robomme-plus/blob/928c0ef8543c45eed2494b63bd8a707366d2b92c/README.md#evaluate-on-official-robomme-test-split).

```bash
python3 tools/verify_programs.py
python -m compass2_plus.eval_plus --backend robomme --tasks all --episodes 0-49 \
  --max-steps 1300 --out runs/robomme_test --sim-python $EVAL_PY --policy-python $EVAL_PY
```

### Citations
```bibtex
@article{compass2026,
  title={COMPASS: Compiled Potentials for Action Selection and Steering},
  year={2026},
  eprint={2611.37941},
  archivePrefix={arXiv}
}
@article{dai2026robomme,
  title={RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies},
  author={Dai, Yinpei and Fu, Hongze and Lee, Jayjun and Liu, Yuejiang and Zhang, Haoran and Yang, Jianing and Finn, Chelsea and Fazeli, Nima and Chai, Joyce},
  journal={arXiv preprint arXiv:2603.04639},
  year={2026}
}
```

# COMPASS2 Demo-Only (25 demos, `joint_angle`)

### [Website](https://compass-field.github.io/) | [Paper](https://arxiv.org/abs/2611.37941) | [Code](https://github.com/compass-field/compass2-robomme-plus/tree/20eb60b4f913d963a5f51d66c029668fae535d59) | [Manifest](https://github.com/compass-field/compass2-robomme-plus/blob/20eb60b4f913d963a5f51d66c029668fae535d59/MANIFEST.json) | [Meta Skill](https://github.com/compass-field/compass2-robomme-plus/blob/20eb60b4f913d963a5f51d66c029668fae535d59/meta/SKILL.md)

**Submitter:** Shanghai Jiao Tong University, Xiaomi Robotics

## Introduction
COMPASS2 Demo-Only applies COMPASS (*COMpiled Potentials for Action Selection and Steering*) to RoboMME Original with **zero simulator rollouts during development**. Starting from a single task-agnostic meta skill (`meta/SKILL.md`) and clean base framework (`meta/base_code/`), a coding agent inspects only 25 official training demonstrations per task (`Yinpei/robomme-25-demos`) offline to write a frozen Python task field for each of the 16 tasks. At inference, the compiled 3D task field maintains explicit episode-scoped memory (counts, tracked identities, order, or demonstrated trajectories) and steers the frozen $\pi_{0.5}$ base policy (`Yinpei/pi05_baseline`, step 79999) in `joint_angle` space for contact-rich manipulation. Each episode runs in a fresh process with no state persisted across episodes and zero runtime VLM calls.

## Results

**Track (select one):**

- [ ] Non-agentic Track: fine-tuned robot policies (e.g., VLAs, WAMs) that directly predict actions.
- [x] Agentic Track: systems using pretrained foundation models for planning, action, or coding.

**Requested leaderboard placement:** RoboMME Original, Agentic Track (standard demos only, 0 simulator rollouts).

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
  <td>BinFill</td><td>94.0</td><td><b>94.0</b></td>
</tr>
<tr><td>PickXtimes</td><td>70.0</td><td><b>70.0</b></td></tr>
<tr><td>SwingXtimes</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr><td>StopCube</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr>
  <td rowspan="4">Permanence</td>
  <td>VideoUnmask</td><td>100.0</td><td><b>100.0</b></td>
</tr>
<tr><td>VideoUnmaskSwap</td><td>88.0</td><td><b>88.0</b></td></tr>
<tr><td>ButtonUnmask</td><td>98.0</td><td><b>98.0</b></td></tr>
<tr><td>ButtonUnmaskSwap</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr>
  <td rowspan="4">Reference</td>
  <td>PickHighlight</td><td>94.0</td><td><b>94.0</b></td>
</tr>
<tr><td>VideoRepick</td><td>96.0</td><td><b>96.0</b></td></tr>
<tr><td>VideoPlaceButton</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>VideoPlaceOrder</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr>
  <td rowspan="4">Imitation</td>
  <td>MoveCube</td><td>100.0</td><td><b>100.0</b></td>
</tr>
<tr><td>InsertPeg</td><td>66.0</td><td><b>66.0</b></td></tr>
<tr><td>PatternLock</td><td>100.0</td><td><b>100.0</b></td></tr>
<tr><td>RouteStick</td><td>96.0</td><td><b>96.0</b></td></tr>
<tr>
  <td colspan="2"><b>Overall</b></td><td><b>93.62</b></td><td><b>93.62</b></td>
</tr>
</table>

**Overall:** **749/800 (93.62%)** — 749 successes, 9 task failures, 42 timeouts, 0 exceptions (6/16 tasks at 50/50 = 100.0%). Non-100% tasks: BinFill: 47/50 (3 fail, 0 timeout); PickXtimes: 35/50 (0 fail, 15 timeout); SwingXtimes: 49/50 (1 fail, 0 timeout); StopCube: 49/50 (1 fail, 0 timeout); VideoUnmaskSwap: 44/50 (1 fail, 5 timeout); ButtonUnmask: 49/50 (0 fail, 1 timeout); PickHighlight: 47/50 (0 fail, 3 timeout); VideoRepick: 48/50 (2 fail, 0 timeout); InsertPeg: 33/50 (0 fail, 17 timeout); RouteStick: 48/50 (1 fail, 1 timeout).

### Training Disclosure

1. **Extra training data** (beyond the official 1,600 demos)? **No.** Only 25 official RoboMME training demonstrations per task from [`Yinpei/robomme-25-demos`](https://huggingface.co/datasets/Yinpei/robomme-25-demos) (400/1,600 official train demos) were used.
2. **Simulator rollouts?** **No (0 rollouts).** All 16 task programs were developed strictly offline from the 25 official training demonstrations per task (`Yinpei/robomme-25-demos`) and verified only with offline H5 replay and unit tests. Neither `val` nor `test` episodes were run during development.
3. **Builds on a previous RoboMME checkpoint?** **Yes.** Uses the official frozen [`Yinpei/pi05_baseline`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a) checkpoint (`pi05_baseline/79999.zip`, revision `80caa59a`, ~3.3B parameters, no fine-tuning). Under the same `joint_angle` / `max_steps=1300` protocol on RoboMME Original, bare `pi05_baseline` achieves ~18.5% (148/800); the gain (+75.12 pp) comes entirely from the compiled 3D task fields and explicit episode-scoped program memory steering the frozen base policy.

### Training Details

- **Development:** Coding agent (Gemini 4 Neon) starting from a single task-agnostic Demo-Only meta skill (`meta/SKILL.md`) and base framework (`meta/base_code/`), inspecting only `Yinpei/robomme-25-demos` (25 official train demos per task, 400/1,600 total) offline.
- **Runtime inputs:** Strictly public observations (front/wrist RGB-D, camera intrinsics/extrinsics, joint/EEF/gripper state) and `task_goal`. No simulator ground truth and no `multi_choice` options.
- **Action space:** `joint_angle` (`max_steps=1300`), steering frozen `pi05_baseline` step 79999 inside task-field workspaces $W_k$ with non-target bumps.

### Released Checkpoints & Code

- **Base policy checkpoint:** Official [`Yinpei/pi05_baseline@80caa59a`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a) (`pi05_baseline/79999.zip`, frozen, no custom weights).
- **Frozen task programs & harness:** [`compass-field/compass2-robomme-plus`](https://github.com/compass-field/compass2-robomme-plus/tree/20eb60b4f913d963a5f51d66c029668fae535d59) (branch `robomme-std-t1-demo-only`, tag `robomme-std-t1-v1`, commit `20eb60b4f9`), with all 16 task trees hash-pinned in [`MANIFEST.json`](https://github.com/compass-field/compass2-robomme-plus/blob/20eb60b4f913d963a5f51d66c029668fae535d59/MANIFEST.json) and verified via `python3 tools/verify_programs.py`.
- **Evaluation instructions:** See [`README.md`](https://github.com/compass-field/compass2-robomme-plus/blob/20eb60b4f913d963a5f51d66c029668fae535d59/README.md#evaluate-on-official-robomme-test-split).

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

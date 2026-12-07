# PoliAct CA1

**XinSu-QJRobots** · [Code and results repository](https://github.com/XinSu-QJRobots/PoliAct-CA1) · [Submission code](https://github.com/XinSu-QJRobots/PoliAct-CA1/tree/16b366afe65e79a8451642bfcc5cfbc98f3e972d) · [Results](https://github.com/XinSu-QJRobots/PoliAct-CA1/tree/cec8e78)

The previous PoliAct1 Preview result in this document has been superseded by the final PoliAct CA1 evaluation package. The results below are self-evaluated by XinSu-QJRobots and have not yet been re-run by the RoboMME team.

## Introduction

PoliAct CA1 is a shared robot runtime that binds a natural-language instruction and public RGB-D evidence to a small declarative skill program, executes it through one joint-servo controller, and keeps identity, event and location memory inside a single episode. One runtime serves all 16 tasks; each task contributes only a configuration and, where needed, a task program.

## Results

**Track:** Agentic Track.

**Evaluated by:** XinSu-QJRobots. **Results snapshot:** 2026-12-08.

**Setting:** Hybrid, stored as `demo&interaction` in the frozen evaluation manifest. The development process used task-specific prompt/memory and executable skill adaptation; no model-weight checkpoint was produced.

**Model:** `gpt-6-astra` for model-backed TEST tasks. Development policy calls used `qwen3.8-max` and a Codex coding agent. The frozen policies were not re-developed after the model switch.

RoboMME-Plus TEST comprises **16 tasks × 50 episodes = 800 episodes**. Only the native simulator terminal signal counts as success. Failures, timeouts, initialization/runtime errors and episodes without a native outcome remain in the denominator.

**Overall native success rate: 394/800 (49.25%).** There are 406 unsuccessful episodes. The evaluation produced 780 videos; 20 episodes have no video (15 from `VideoPlaceOrder` and 5 from `MoveCube`), with reasons recorded in [`missing_videos.csv`](https://github.com/XinSu-QJRobots/PoliAct-CA1/blob/main/results/missing_videos.csv).

| Task | Successes | Success (%) |
| --- | ---: | ---: |
| VideoUnmask | 33/50 | 66.00 |
| ButtonUnmask | 36/50 | 72.00 |
| StopCube | 28/50 | 56.00 |
| VideoPlaceOrder | 24/50 | 48.00 |
| VideoPlaceButton | 27/50 | 54.00 |
| VideoRepick | 31/50 | 62.00 |
| PickXtimes | 32/50 | 64.00 |
| SwingXtimes | 33/50 | 66.00 |
| BinFill | 35/50 | 70.00 |
| PickHighlight | 28/50 | 56.00 |
| ButtonUnmaskSwap | 5/50 | 10.00 |
| PatternLock | 22/50 | 44.00 |
| VideoUnmaskSwap | 30/50 | 60.00 |
| InsertPeg | 20/50 | 40.00 |
| RouteStick | 10/50 | 20.00 |
| MoveCube | 0/50 | 0.00 |
| **Overall** | **394/800** | **49.25** |

### Method and training details

- **Action space:** `joint_angle` with native `joint_servo` control for every task.
- **Demonstrations:** conditioning video frames are read from public reset observations. The frozen catalog records task-specific frame budgets: 512 frames for 12 tasks, 4096 for `VideoRepick`, `VideoPlaceButton` and `VideoUnmaskSwap`, and 16384 for `VideoPlaceOrder`.
- **Development:** a Codex coding agent developed task programs under prompt version `prompt_v_ca1_042`. The registered study contains 145 development starts across 16 tasks, with at most 10 starts per task. Candidate selection used TRAIN native successes; TEST feedback was not used for selection.
- **Inference:** each TEST episode runs with the frozen entry point, code, prompt, tools and weights. There is no cross-episode learning state and no TEST-time optimization.
- **TEST usage:** 3,033 `gpt-6-astra` calls over 800 episodes, totaling 23,181,864 prompt tokens and 345,277 completion tokens. API costs were not converted to USD; local compute is excluded.

### Reproduce

- **Code and results:** [XinSu-QJRobots/PoliAct-CA1](https://github.com/XinSu-QJRobots/PoliAct-CA1).
- **Submission code revision:** [`16b366a`](https://github.com/XinSu-QJRobots/PoliAct-CA1/tree/16b366afe65e79a8451642bfcc5cfbc98f3e972d).
- **Results revision:** [`cec8e78`](https://github.com/XinSu-QJRobots/PoliAct-CA1/tree/cec8e78).
- **Run instructions:** [`submission/README.md`](https://github.com/XinSu-QJRobots/PoliAct-CA1/blob/main/submission/README.md).
- **Result summary:** [`results/summary.md`](https://github.com/XinSu-QJRobots/PoliAct-CA1/blob/main/results/summary.md).
- **Per-episode results:** [`results/episodes.csv`](https://github.com/XinSu-QJRobots/PoliAct-CA1/blob/main/results/episodes.csv) and [`results/episodes.json`](https://github.com/XinSu-QJRobots/PoliAct-CA1/blob/main/results/episodes.json).
- **Videos and result browser:** [`results/videos/`](https://github.com/XinSu-QJRobots/PoliAct-CA1/tree/main/results/videos) and [`results/index.html`](https://github.com/XinSu-QJRobots/PoliAct-CA1/blob/main/results/index.html).
- **Evaluation score:** [`results/score.json`](https://github.com/XinSu-QJRobots/PoliAct-CA1/blob/main/results/score.json).

The submission package can be verified with `python -B policy.py verify` from the `submission/` directory. Reviewers should provide their own compatible API endpoint and credentials; no credentials are distributed.

### Audit record

The locally preserved submission package, development study and frozen evaluation records were audited against the three protocol checks. The audit conclusion is **PASS WITHIN AUDITED SCOPE**:

- no forbidden information access was observed;
- no task exceeded the 10-start development budget; and
- no test-time optimization after the freeze was observed.

The audit report is available at [`doc/AUDIT_RESULT.md`](https://github.com/XinSu-QJRobots/PoliAct-CA1/blob/main/doc/AUDIT_RESULT.md). This conclusion is limited to the files, logs, ledgers and hashes listed in that report and does not extend to records outside the audited scope.

### Released artifacts

The repository includes frozen task strategies, the submission catalog, per-episode native outcomes, checksums, summary files and available videos. No learned checkpoint is produced; the model is accessed through the API model identified above.

### Citations

- [RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies](https://arxiv.org/abs/2603.04639).
- [RoboMME benchmark and RoboMME-Plus submission template](https://github.com/RoboMME/robomme_benchmark/blob/main/doc/submission/model_example_plus.md).
- [PoliAct CA1 code and results](https://github.com/XinSu-QJRobots/PoliAct-CA1).

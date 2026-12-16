# GigaEvo-Robotics on RoboMME Original

[Website](https://gigaevo-robotics.com/) · [Paper](https://arxiv.org/abs/2612.02290) · [Code](https://github.com/CognitiveAISystems/GigaEvo-Robotics/tree/a17e222944011e20b37cdd7582ddb680a3fd27e1)

**Submitter:** Egor Cherepanov, GigaEvo-Robotics (Cognitive AI Systems Lab and collaborators).

## Introduction

GigaEvo-Robotics uses a coding agent to develop Python robot controllers. The controllers maintain explicit episode state, including counts, object identities under moving covers, references to previously seen objects, and trajectories from the conditioning demonstration. They combine visual tracking and robot proprioception with motion primitives that output absolute joint targets. One frozen configuration selects a controller by task. Each episode starts with fresh state.

## Results

- [ ] Non-agentic track
- [x] Agentic track

**Requested leaderboard placement:** RoboMME Original, Agentic / Extra Data. Development used simulator rollouts. The split and selection details are disclosed below for organizer review.

**Evaluation API cost:** USD $0 total and $0 per episode for all 2,400 executions. The frozen controllers use no model API and have zero learned parameters at inference. Codex CLI 0.170.0, medium reasoning effort, was used during development. A complete development API cost and the underlying provider version are pending verification.

We evaluated the official `test` split at benchmark revision [`582ab30`](https://github.com/RoboMME/robomme_benchmark/tree/582ab30fa95ce5503261e03dbc7d4f37937dc39e) with `joint_angle` and `max_steps=1300`. Policy seeds 7, 42, and 0 each ran on the same 800 fixed layouts (50 per task). The numbers below are team-evaluated. RoboMME team verification is pending.

### Per-task success

| Suite | Task | Seed 7 | Seed 42 | Seed 0 | Average |
| --- | --- | ---: | ---: | ---: | ---: |
| Counting | BinFill | 100.00% | 100.00% | 100.00% | 100.00% |
| Counting | PickXtimes | 100.00% | 100.00% | 100.00% | 100.00% |
| Counting | SwingXtimes | 98.00% | 98.00% | 98.00% | 98.00% |
| Counting | StopCube | 100.00% | 100.00% | 100.00% | 100.00% |
| Permanence | VideoUnmask | 100.00% | 100.00% | 100.00% | 100.00% |
| Permanence | VideoUnmaskSwap | 100.00% | 100.00% | 100.00% | 100.00% |
| Permanence | ButtonUnmask | 100.00% | 100.00% | 100.00% | 100.00% |
| Permanence | ButtonUnmaskSwap | 100.00% | 100.00% | 100.00% | 100.00% |
| Reference | PickHighlight | 100.00% | 100.00% | 100.00% | 100.00% |
| Reference | VideoRepick | 100.00% | 100.00% | 100.00% | 100.00% |
| Reference | VideoPlaceButton | 98.00% | 98.00% | 98.00% | 98.00% |
| Reference | VideoPlaceOrder | 100.00% | 100.00% | 100.00% | 100.00% |
| Imitation | MoveCube | 100.00% | 100.00% | 100.00% | 100.00% |
| Imitation | InsertPeg | 98.00% | 98.00% | 98.00% | 98.00% |
| Imitation | PatternLock | 100.00% | 100.00% | 100.00% | 100.00% |
| Imitation | RouteStick | 100.00% | 100.00% | 100.00% | 100.00% |
| **Overall** | **All tasks** | **99.63%** | **99.63%** | **99.63%** | **99.63%** |

**Overall:** 797/800 successes at each seed, or **2,391/2,400 (99.625%)** across all executions. The same three layouts failed at all three seeds. SwingXtimes (index 19) and InsertPeg (index 20) timed out, and VideoPlaceButton (index 43) terminated with a task failure. The evaluation records contain zero infrastructure attempts.

### Training disclosure

1. **Extra demonstrations:** The campaign documents five published RoboMME Original training demonstrations per task (80 in total). Simulator-generated experience is disclosed separately below.
2. **Simulator rollouts:** Yes. The recorded selected-controller panel contains 80 official train layouts per task (indices 0–79), plus nine additional official train layouts for MoveCube. This establishes a lower bound of 80 train executions for each of the other 15 tasks and 89 for MoveCube, or 1,289 total. Earlier candidates, probes and repeats are additional. A complete count of attempted train rollouts is pending. The separate official validation split (indices 0–49) was used to select from pinned candidates. The final selected validation panel contains 800/800 successes. We disclose the use of validation for selection so the RoboMME team can confirm eligibility. The test split was held out until after freezing.
3. **Previous RoboMME checkpoint:** No learned RoboMME checkpoint was used. The runtime consists of source-code controller packages.

### Training details

Development used the released demonstrations, offline analysis of RoboMME Original task code, and closed-loop training episodes. Candidate edits were evaluated on the train split and pinned candidates were compared on the separate validation split. The test configuration fixed all 16 controllers before evaluation. The controllers used RGB, robot state, fixed camera calibration and the benchmark-provided conditioning sequence.

### Released controllers and reproduction

The [frozen controller index](https://github.com/CognitiveAISystems/GigaEvo-Robotics/blob/a17e222944011e20b37cdd7582ddb680a3fd27e1/experience/robomme/RELEASE.json) maps all 16 tasks to their public package paths and SHA-256 digests. The 16 packages at the public revision pass the framework's package check and match the digests. The [campaign and evaluator guide](https://github.com/CognitiveAISystems/GigaEvo-Robotics/blob/a17e222944011e20b37cdd7582ddb680a3fd27e1/experience/robomme/CAMPAIGN.md) and [evaluation driver](https://github.com/CognitiveAISystems/GigaEvo-Robotics/blob/a17e222944011e20b37cdd7582ddb680a3fd27e1/scripts/robomme/final_eval.py) describe the evaluation flow. The archived full-test evaluator snapshot and admission receipts used in the original run are pending public links. The original evaluated GigaEvo source revision was `7cd43991f2d23e8b7f5bf4f647be5fd15a6f67bf`.

### Citations

- [GigaEvo-Robotics](https://arxiv.org/abs/2612.02290)
- [RoboMME](https://arxiv.org/abs/2603.04639)

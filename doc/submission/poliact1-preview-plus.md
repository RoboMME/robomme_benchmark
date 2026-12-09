# PoliAct CA1 on RoboMME-Plus (self-evaluated by XinSu-QJRobots)

PoliAct CA1 is a shared robot runtime that binds a natural-language instruction and public RGB-D evidence to a small declarative skill program ("recipe"), executes it through one joint-servo controller, and keeps identity, event and location memory inside a single episode. One runtime serves all 16 tasks; each task contributes only a configuration and, where needed, a task program. 

- **Track:** Agentic.
- **Code:** [XinSu-QJRobots/PoliAct-CA1](https://github.com/XinSu-QJRobots/PoliAct-CA1) at [`16b366a`](https://github.com/XinSu-QJRobots/PoliAct-CA1/tree/16b366afe65e79a8451642bfcc5cfbc98f3e972d) (submission code) and [`cec8e78`](https://github.com/XinSu-QJRobots/PoliAct-CA1/tree/cec8e78) (results) · [Run instructions](https://github.com/XinSu-QJRobots/PoliAct-CA1/blob/main/submission/README.md).
- **Final evaluation solutions:** [`submission/strategies/`](https://github.com/XinSu-QJRobots/PoliAct-CA1/tree/main/submission/strategies) (frozen package revision `18b7091c203dae4dc5a181d4a8b7bd7dc89f39a02e47634a2a43b70028f6ec40`).
- **Development logs:** PENDING (not yet published; see the audit record below for what exists locally).
- **Paper / website / blog:** PENDING.
- **Model / checkpoint:** `gpt-6-astra` (API model) for the model-backed tasks; no learned checkpoint. Development used `qwen3.8-max` for policy calls and a Codex coding agent.
- **Parameters:** N/A (API model).
- **Evaluated by:** XinSu-QJRobots (self-evaluation on the submitting machine; not yet re-run by the RoboMME team).

## Results

### Overall results

| Setting  | Max Rollouts per task | Success           | Total development rollouts | Development API cost | Evaluation API cost |
| ---      | ---:                   | ---:              | ---:                       | ---:                 | ---:                 |
| `Hybrid` | 10                     | 394/800 (49.25%)  | 145                        | $873                  | $250                 |



### Per-task success

| Suite       | Task             | `Hybrid`             |
| ----------- | ---------------- | --------------------:|
| Counting    | BinFill          | 35/50 (70.00%)       |
| Counting    | PickXtimes       | 32/50 (64.00%)       |
| Counting    | SwingXtimes      | 33/50 (66.00%)       |
| Counting    | StopCube         | 28/50 (56.00%)       |
| Permanence  | VideoUnmask      | 33/50 (66.00%)       |
| Permanence  | VideoUnmaskSwap  | 30/50 (60.00%)       |
| Permanence  | ButtonUnmask     | 36/50 (72.00%)       |
| Permanence  | ButtonUnmaskSwap | 5/50 (10.00%)        |
| Reference   | PickHighlight    | 28/50 (56.00%)       |
| Reference   | VideoRepick      | 31/50 (62.00%)       |
| Reference   | VideoPlaceButton | 27/50 (54.00%)       |
| Reference   | VideoPlaceOrder  | 24/50 (48.00%)       |
| Imitation   | MoveCube         | 0/50 (0.00%)         |
| Imitation   | InsertPeg        | 20/50 (40.00%)       |
| Imitation   | PatternLock      | 22/50 (44.00%)       |
| Imitation   | RouteStick       | 10/50 (20.00%)       |
| **Overall** | **All tasks**    | **394/800 (49.25%)** |

Suite averages: Counting 128/200 (64.00%), Permanence 104/200 (52.00%), Reference 110/200 (55.00%), Imitation 52/200 (26.00%).

## Agentic development audit record

<details>
<summary><code>Hybrid</code> · formal-ver1 / 145 development starts — PASS WITHIN AUDITED SCOPE</summary>

### Full audit: PoliAct CA1 / Hybrid

Auditor: CodeBuddy AI assistant (GLM-5.4), audit date 2026-12-08 (Asia/Shanghai). This is the submitting side's protocol audit, written from locally saved records; every number comes from files and a read-only database that were actually read. The unified TEST run finished at 2026-12-08 02:58:49, and the audit was completed at 03:27. All counts below were recomputed read-only on 2026-12-08 from the ledgers, rollout files, frozen manifest and per-episode usage files.

#### Scope and conclusion

- **Conclusion: PASS WITHIN AUDITED SCOPE.** Within the submission package, development study, frozen evaluation directory and the verified logs, ledgers and hash records listed below, all three protocol checks pass: no forbidden information reads, no TRAIN launch above the per-task budget, and no test-time optimization after the freeze.
- This conclusion applies only to the audited scope and does not extend to other sessions, directories, caches, agent processes or external records that were not provided, saved or independently verified.
- Method: `poliact-train-formal-ver1` (`config.method` in `frozen_evaluation.json` and `study.json`).
- Setting: `Hybrid` in `training_plan.json`; `demo&interaction` in `study.json` and the frozen manifest.
- Budget: at most 10 Plus starts per task (`budget: 10` in `study.json`).
- Tasks: 16, matching `catalog.json`.
- Run identifier: submission revision `18b7091c203dae4dc5a181d4a8b7bd7dc89f39a02e47634a2a43b70028f6ec40`; the archive `PoliAct_CA1_unified_20261207.tar.gz` has SHA256 `72d11d31ffc40858cd372e752b1b0e6c7faec70c591dbff89583619c93b1fdf9`, matching the `.sha256` file.
- Agent documents: `operator_instructions.md`; the allowed-document whitelist (task definition catalog, task scene assets, system prompt, tool specification docs); prompt version `prompt_v_ca1_042` with sha256 `814ac20e32f409247197011ad2726547412ed4182712958001768408c4522021`; the per-round `roundN_config.json` files and all `agent_record/` files — 30 files in total with aggregate sha256 `6e78b870fc0725286055a50d95e31863335b37f5bbd35c9d6677b0abacd4a5c1`, exported from Codex session `01a234ed-ee56-7691-95c8-b37593793dcb`. These are the documents and prompt version actually received at agent run time, not only the files in the final release package.

#### Audit summary

| Setting                       | Budget per task | Starts in the registered study | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion                    |
| ----------------------------- | ---------------:| ------------------------------:| --------------------------- | ----------------- | ---------------------------- | ----------------------------- |
| `Hybrid` (`demo&interaction`) | 10              | 145 (16 tasks)                 | PASS                        | PASS              | PASS                         | **PASS WITHIN AUDITED SCOPE** |

#### Check 1: no forbidden information

- The development agent was effectively isolated from the Plus implementation/scoring code, hidden state, TEST metadata/feedback and other methods' Plus solutions; the main/sub/resume session logs are complete and the input documents match the whitelist.
- `agent_record/visible_commands_and_responses.jsonl` holds 1,373 records and was keyword-scanned; no record reads TEST metadata file contents or another method's solution. The submission source contains no local absolute paths and no references to other experiment directories, and no code reads hidden state.
- The agent documents are `prompt_v_ca1_042` (sha256 `814ac20e32f409247197011ad2726547412ed4182712958001768408c4522021`), the per-round `roundN_config.json` files and the `agent_record/` files — 30 files in total with aggregate sha256 `6e78b870fc0725286055a50d95e31863335b37f5bbd35c9d6677b0abacd4a5c1`, exported from Codex session `01a234ed-ee56-7691-95c8-b37593793dcb`.
- The agent logs of all 16 tasks were keyword-scanned; no unauthorized access was found.

### Check 2: rollout budget

The frozen manifest points to one development study, `runs/formal_train_ver1_20261202/study`, whose `attempts.sqlite3` holds 145 `development` starts. Every seed is within the training seeds registered in `study.json`, and the 145 ledger rows match the 145 `rollouts/<Task>/<start>/attempt.json` and 145 `outcome.json` files one to one. No start is unfinished.

| Task             | Budget  | Study starts | Unfinished | Ledger / second track (rows / attempt.json / outcome.json) | TRAIN seed | Conclusion |
| ---------------- | -------:| ------------:| ----------:| ---------------------------------------------------------- | ---------- | ---------- |
| VideoUnmask      | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| ButtonUnmask     | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| StopCube         | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| VideoPlaceOrder  | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| VideoPlaceButton | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| VideoRepick      | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| PickXtimes       | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| SwingXtimes      | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| BinFill          | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| PickHighlight    | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| ButtonUnmaskSwap | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| PatternLock      | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| VideoUnmaskSwap  | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| InsertPeg        | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| MoveCube         | 10      | 10           | 0          | 10/10/10                                                   | Legal      | PASS       |
| RouteStick       | 10      | 9            | 0          | 9/9/9                                                      | Legal      | PASS       |
| **Total**        | **160** | **145**      | **0**      | **145/145/145**                                            |            | **PASS**   |

All 145 starts are fully booked (including failures, previews, retries and physical replays); no task exceeds 10, every seed is legal, and there are no dangling sessions.

### Check 3: no test-time optimization

- The policy was fixed before TEST and was not selected using TEST results; each task's 50 episodes run the same frozen code, prompt, tools and weights, with no cross-episode learning state and no TEST feedback flowing back to development.
- The frozen manifest's 184 file hashes match the export directory and the frozen `evaluation/policy/` directory at audit time. There is no TRAIN launch after the freeze, and the development study still holds 145 starts, matching the manifest.
- Every TEST launch verifies the frozen state, and each (task, episode) can be registered only once. The seeds of all 800 TEST episodes are legal.
- `frozen_evaluation.json` records `test_feedback_to_agent: false`; `training_plan.json` records `test_feedback_used_for_selection: false`, and model selection is based on TRAIN success counts.

### Statistics

- The registered study holds 145 starts across 16 tasks, all within budget.
- The unified TEST registered 800 episodes; 772 have an official outcome and 394 are successes.
- All 16 tasks PASS and all 48 checks PASS (Check 1, Check 2 and Check 3, 16 each), with no evidence gaps.

### Notes

- PASS means the three protocol audit conditions are met; it does not imply a high success rate and does not guarantee that every TEST episode succeeds. No success rate is fabricated.
- The unified TEST freeze mechanism is effective: the export directory, frozen directory and frozen manifest have consistent hashes at audit time.
- Other training and TEST sessions under `runs/` and `experiments/` were not destroyed; their records remain complete and available, but they lie outside the audited scope.
- `runs/` and `experiments/` were not modified; all ledgers were opened read-only.

</details>

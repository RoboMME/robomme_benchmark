# RoboMME-Plus submission templates

Follow the [evaluation protocol](../../../src/robomme_plus/README.md#evaluation-protocol).
Copy the [template](#template) into a new Markdown file, keep only the rows and
columns for the settings you report, and fill in the bracketed placeholders.
Either track may use any setting. Each result covers all **800 test episodes
(16 tasks × 50)**. The leaderboard uses 10 rollouts per task in the interaction
settings; results with other budgets are optional.

Report success rates as percentages with two decimal places. Only a simulator
success counts; failures, timeouts, early stops by the model and errors stay in
the denominator. Estimate API costs in USD; a rough estimate is enough, for
example rounded to the nearest $10 and without local compute. Write N/A when no
paid API is used, and PENDING for scores and costs the RoboMME team has not yet
verified.

## What to submit

Open a pull request containing this Markdown. Public code, method-specific
checkpoints and at least one paper, blog post or project website are required for
PR acceptance. Agentic development also requires public release of the complete
development logs and the final solutions used for evaluation. Link released
artifacts at fixed revisions.

**Keep this Markdown self-contained.** Put the results, costs and the full audit
report in this file. Link only to external artifacts: code, checkpoints, final
solutions and development logs.

| Item | Required for | Contents |
| --- | --- | --- |
| Code and checkpoints | Every submission | Public runnable code and all method-specific checkpoints at fixed revisions, including prompts, tools, dependencies and installation/evaluation commands; methods without learned weights provide their final programs and prompts |
| Method description | Every submission | At least one public paper, blog post or project website explaining the method |
| Final evaluation solutions | Agentic development | Public final task programs, prompts, skills and tools, with their dependency versions and evaluation commands |
| Development harness | Agentic development | Public runnable development setup: agent configuration, instructions, tools, prompts and commands, so the RoboMME team can re-run development |
| Usage log | Simulator rollouts without agentic development (for example RL fine-tuning in `Interaction-only`) | Per-task simulator starts for each budget; agentic development records these in its development logs instead |
| Development logs | Agentic development | Public complete prompts, visible responses, commands/tool calls and text outputs, plus every code/prompt revision, including failed and interrupted work, and every simulator start; see [Develop and keep the record](../agentic_development.md#step-5-develop-and-keep-the-record) |
| Audit record | Agentic development | The development audit, filled in at the [bottom of this file](#agentic-development-audit-record) |

Agentic development covers agent-written task solutions, task-specific prompts
learned from rollouts, and self-improving agents. Standard fine-tuning and direct
control with a general prompt (such as Embodied Astra) mark the agentic-only items N/A.

Raw action and state trajectories, images and rollout videos are optional; if you
leave them out, keep their file names or hashes in the records. Everything else in
the table must be published, including failed and interrupted work.

**Evaluation access.** If development or testing needs a closed API or gated
model, email [robomme2026@gmail.com](mailto:robomme2026@gmail.com) with the PR link
after opening it. Send dedicated API keys privately for the development and testing
backbones, with enough quota, per submitted setting, for **development on all 16
tasks** (agentic development only) plus **one full 800-episode evaluation**. Use
your reported development and inference costs to size the quota. Never put keys in
the PR.

**Verification.** The RoboMME team re-runs the submitted final code on all 800
tests and uses that run for the leaderboard. For agentic development, the RoboMME
team also re-runs development with the released development harness on selected
or all tasks, within the same setting and rollout budget, and tests the programs
it produces. The audit must conclude **PASS** first and state whether it is a
self-review; other methods mark it N/A.

### Tracks and settings

| Track | Meaning |
| --- | --- |
| Non-Agentic | Fine-tuned robot policies (e.g., VLAs, WAMs) that directly predict actions |
| Agentic | Systems using pretrained foundation models for planning, action or coding |

| Setting | Adapts with | Rollouts per task |
| --- | --- | ---: |
| `Zero-shot` | Nothing from Plus: test directly, or develop only on original RoboMME | 0 |
| `Demo-only` | Released offline demonstrations, without Plus simulator interactions | 0 |
| `Interaction-only` | Training-seed interactions, without released demonstrations | 10 |
| `Hybrid` | Released demonstrations and training-seed interactions | 10 |

### Smaller rollout budgets

Results with fewer than 10 rollouts per task are optional and do not enter the
leaderboard; the ASPIRE and RAX references use 1, 3 and 5. For a budget of R,
either run a separate development capped at R starts per task, or take each task's
code as saved before its (R+1)th start in a 10-start run, and say which. Each budget
is evaluated on all 800 tests and needs its own audit. Do not use test results to
choose which version to report.

### Audit record

Agentic development pastes one full report per setting and budget under **Full
audit reports**, using the prompt in [Step 7: audit](../agentic_development.md#step-7-audit).
Methods without agentic development replace the section's content with "Not
applicable: no agentic development."

## Template

# [METHOD] on RoboMME-Plus

[One paragraph: the model or agentic framework and its memory mechanism.]

- **Submitter:** [Name of the submitting institution or organization]
- **Track:** [Agentic / Non-Agentic].
- **Code:** [Code](CODE_URL) · [Run instructions](RUN_INSTRUCTIONS_URL).
- **Final evaluation solutions:** [Final solutions](SOLUTION_URL) / N/A (no agentic development).
- **Development logs:** [Public archive](DEVELOPMENT_LOGS_URL) / N/A (no agentic development).
- **Paper / website / blog:** [Paper](PAPER_URL) · [Website](WEBSITE_URL) · [Blog](BLOG_URL)
- **Model / checkpoint:** [CHECKPOINT AT A FIXED REVISION] / N/A (API models only)
- **Development harness:** [Harness](DEV_HARNESS_URL) / N/A (no agentic development)
- **Parameters:** [SIZE IN B, INCLUDING FROZEN PARAMETERS; SHARED WEIGHTS COUNTED ONCE] / N/A (API model)
- **Evaluated by:** [TEAM]

### Backbones (Agentic track)

| Stage | Agent / framework | Backbone model and version |
| --- | --- | --- |
| Development | [e.g. Claude Code / N/A] | [e.g. `Claude Opus 5.5` / N/A] |
| Inference (testing) | [e.g. Embodied Astra / N/A] | [e.g. `gpt-6-astra` / None] |

## Results

### Overall results

| Setting | Max Rollouts per task | Success | Total development rollouts | Development API cost | Inference API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Zero-shot` | 0 | ___/800 (___%) | 0 | [COST / N/A] | [COST / N/A] |
| `Demo-only` | 0 | ___/800 (___%) | 0 | [COST / N/A] | [COST / N/A] |
| `Interaction-only` | 10 | ___/800 (___%) | [STARTS] | [COST / N/A] | [COST / N/A] |
| `Hybrid` | 10 | ___/800 (___%) | [STARTS] | [COST / N/A] | [COST / N/A] |

Outcomes: [SUCCESSES, FAILURES AND TIMEOUTS, PER SETTING].

### Per-task success

| Suite | Task | `Zero-shot` | `Demo-only` | `Interaction-only` | `Hybrid` |
| --- | --- | ---: | ---: | ---: | ---: |
| Counting | BinFill | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Counting | PickXtimes | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Counting | SwingXtimes | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Counting | StopCube | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Permanence | VideoUnmask | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Permanence | VideoUnmaskSwap | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Permanence | ButtonUnmask | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Permanence | ButtonUnmaskSwap | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Reference | PickHighlight | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Reference | VideoRepick | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Reference | VideoPlaceButton | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Reference | VideoPlaceOrder | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Imitation | MoveCube | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Imitation | InsertPeg | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Imitation | PatternLock | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| Imitation | RouteStick | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) | ___/50 (___%) |
| **Overall** | **All tasks** | **___/800 (___%)** | **___/800 (___%)** | **___/800 (___%)** | **___/800 (___%)** |

### Reference results with fewer rollouts

| Setting | [N] rollouts | [N] rollouts | [N] rollouts |
| --- | ---: | ---: | ---: |
| `Interaction-only` | ___/800 (___%) | ___/800 (___%) | ___/800 (___%) |
| `Hybrid` | ___/800 (___%) | ___/800 (___%) | ___/800 (___%) |

**Budget construction:** [SEPARATE DEVELOPMENT RUNS / CODE SAVED BEFORE EACH TASK'S (R+1)TH START]

<details>
<summary>Per-task success with [N] rollouts</summary>

| Suite | Task | `Interaction-only` | `Hybrid` |
| --- | --- | ---: | ---: |
| Counting | BinFill | ___/50 (___%) | ___/50 (___%) |
| Counting | PickXtimes | ___/50 (___%) | ___/50 (___%) |
| Counting | SwingXtimes | ___/50 (___%) | ___/50 (___%) |
| Counting | StopCube | ___/50 (___%) | ___/50 (___%) |
| Permanence | VideoUnmask | ___/50 (___%) | ___/50 (___%) |
| Permanence | VideoUnmaskSwap | ___/50 (___%) | ___/50 (___%) |
| Permanence | ButtonUnmask | ___/50 (___%) | ___/50 (___%) |
| Permanence | ButtonUnmaskSwap | ___/50 (___%) | ___/50 (___%) |
| Reference | PickHighlight | ___/50 (___%) | ___/50 (___%) |
| Reference | VideoRepick | ___/50 (___%) | ___/50 (___%) |
| Reference | VideoPlaceButton | ___/50 (___%) | ___/50 (___%) |
| Reference | VideoPlaceOrder | ___/50 (___%) | ___/50 (___%) |
| Imitation | MoveCube | ___/50 (___%) | ___/50 (___%) |
| Imitation | InsertPeg | ___/50 (___%) | ___/50 (___%) |
| Imitation | PatternLock | ___/50 (___%) | ___/50 (___%) |
| Imitation | RouteStick | ___/50 (___%) | ___/50 (___%) |
| **Overall** | **All tasks** | **___/800 (___%)** | **___/800 (___%)** |

</details>

## Method details

- **Action space:** [`joint_angle` / `ee_pose` / `waypoint`].
- **Demo use:** [DEMONSTRATIONS AND MODALITIES USED, PER SETTING / NONE].
- **Training and adaptation:** [WHAT WAS TRAINED, PROMPTED OR DEVELOPED ON PLUS / NONE].
- **Inference:** [SAMPLING, CHUNKING, CONTEXT AND OTHER TEST-TIME SETTINGS].
- **Rollout usage:** [LINK TO PER-TASK SIMULATOR STARTS; ONLY FOR NON-AGENTIC METHODS THAT USE PLUS ROLLOUTS]

## Agentic development audit record

Auditor: [ASSISTANT MODEL AND VERSION], [DATE] ([SELF-REVIEW / INDEPENDENT]).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Demo-only` | 0 | 0 | [PASS / FAIL] | [PASS / FAIL] | [PASS / FAIL] | **[PASS / FAIL]** |
| `Interaction-only` | 10 | [STARTS] | [PASS / FAIL] | [PASS / FAIL] | [PASS / FAIL] | **[PASS / FAIL]** |
| `Hybrid` | 10 | [STARTS] | [PASS / FAIL] | [PASS / FAIL] | [PASS / FAIL] | **[PASS / FAIL]** |

### Development starts per task

| Suite | Task | `Demo-only` starts | `Interaction-only` starts | `Hybrid` starts |
| --- | --- | ---: | ---: | ---: |
| Counting | BinFill | [STARTS] | [STARTS] | [STARTS] |
| Counting | PickXtimes | [STARTS] | [STARTS] | [STARTS] |
| Counting | SwingXtimes | [STARTS] | [STARTS] | [STARTS] |
| Counting | StopCube | [STARTS] | [STARTS] | [STARTS] |
| Permanence | VideoUnmask | [STARTS] | [STARTS] | [STARTS] |
| Permanence | VideoUnmaskSwap | [STARTS] | [STARTS] | [STARTS] |
| Permanence | ButtonUnmask | [STARTS] | [STARTS] | [STARTS] |
| Permanence | ButtonUnmaskSwap | [STARTS] | [STARTS] | [STARTS] |
| Reference | PickHighlight | [STARTS] | [STARTS] | [STARTS] |
| Reference | VideoRepick | [STARTS] | [STARTS] | [STARTS] |
| Reference | VideoPlaceButton | [STARTS] | [STARTS] | [STARTS] |
| Reference | VideoPlaceOrder | [STARTS] | [STARTS] | [STARTS] |
| Imitation | MoveCube | [STARTS] | [STARTS] | [STARTS] |
| Imitation | InsertPeg | [STARTS] | [STARTS] | [STARTS] |
| Imitation | PatternLock | [STARTS] | [STARTS] | [STARTS] |
| Imitation | RouteStick | [STARTS] | [STARTS] | [STARTS] |
| **Total** | **All tasks** | **[TOTAL]** | **[TOTAL]** | **[TOTAL]** |

### Full audit reports

<details>
<summary><code>[SETTING]</code> · [BUDGET] — [PASS / FAIL]</summary>

[PASTE THE FULL AUDIT REPORT FOR THIS SETTING AND BUDGET]

</details>

## Citations

- [CITATIONS]

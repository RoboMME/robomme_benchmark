# Denseharness-L on RoboMME-Plus

Denseharness-L uses **GPT-6.3 Astra with High reasoning effort** to control a robot through five tools. When an object disappears behind a cover, the model can revisit the opening video, compare observations before and after the occlusion, and measure the target in 3D before moving. It writes short feedback loops during execution. All 16 tasks use the same prompt, skills and tools. Each episode starts with empty memory.

- **Submitter** Tsinghua University, DenseAI
- **Track** Agentic
- **Code** [Fixed revision](https://github.com/DenseAI-OSS/Denseharness-L/tree/1caf3a1d3f495f131db3dfa4d7b61ddf8df5cd1c) · [Run instructions](https://github.com/DenseAI-OSS/Denseharness-L/blob/1caf3a1d3f495f131db3dfa4d7b61ddf8df5cd1c/docs/RUN.md)
- **Final evaluation solutions** [Shared policy](https://github.com/DenseAI-OSS/Denseharness-L/tree/1caf3a1d3f495f131db3dfa4d7b61ddf8df5cd1c/policy) · [Evaluation harness](https://github.com/DenseAI-OSS/Denseharness-L/tree/1caf3a1d3f495f131db3dfa4d7b61ddf8df5cd1c/harness) · [Frozen inventory](https://github.com/DenseAI-OSS/Denseharness-L/blob/1caf3a1d3f495f131db3dfa4d7b61ddf8df5cd1c/harness/manifests/policy.json)
- **Development logs** [Records archive](https://github.com/DenseAI-OSS/Denseharness-L/releases/download/v1.0/Denseharness-L-records-v1.0.tar.gz) · [SHA-256](https://github.com/DenseAI-OSS/Denseharness-L/releases/download/v1.0/Denseharness-L-records-v1.0.tar.gz.sha256) · [Release notes](https://github.com/DenseAI-OSS/Denseharness-L/releases/tag/v1.0)
- **Paper / website / blog** [Project README and method description](https://github.com/DenseAI-OSS/Denseharness-L/blob/1caf3a1d3f495f131db3dfa4d7b61ddf8df5cd1c/README.md#method)
- **Software license** [PolyForm Noncommercial 1.0.0](https://github.com/DenseAI-OSS/Denseharness-L/blob/1caf3a1d3f495f131db3dfa4d7b61ddf8df5cd1c/LICENSE) covers the project software and starter template. The records archive includes other material outside this grant.
- **Model / checkpoint** N/A (API models only). The provider did not expose an immutable weight identifier.
- **Development harness** [Source and agent instructions](https://github.com/DenseAI-OSS/Denseharness-L/tree/1caf3a1d3f495f131db3dfa4d7b61ddf8df5cd1c/development) · [Installation and commands](https://github.com/DenseAI-OSS/Denseharness-L/blob/1caf3a1d3f495f131db3dfa4d7b61ddf8df5cd1c/docs/DEVELOPMENT.md)
- **Parameters** N/A for the hosted model. No task-specific weights.
- **Evaluated by** DenseAI-OSS. Official verification is **PENDING**.

### Backbones (Agentic track)

| Stage | Agent / framework | Backbone model and version |
| --- | --- | --- |
| Development | Denseharness-L developer and rollout workers, Codex CLI 0.177.4 | OpenAI `gpt-6.3-astra`, High reasoning effort |
| Inference (testing) | Denseharness-L episode worker, Codex CLI 0.177.4 | OpenAI `gpt-6.3-astra`, High reasoning effort |

## Results

### Overall results

| Setting | Max Rollouts per task | Success | Total development rollouts | Development API cost | Inference API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` | 10 | **747/800 (93.38%)** | 86 | N/A | N/A |

The local batch ended with 747 successes, 33 failures, 11 timeouts, 4 interruptions and 5 errors. All 800 episodes count. The RoboMME team's score and verification cost are **PENDING**.

We used a Codex subscription. At standard short-context rates, the reported tokens would cost about **$78 for development** and **$617 for 793 evaluation episodes**. Seven episodes lacked usage counters. At the observed average, 800 episodes would cost about **$622**. These estimates assume the observed cache reuse and exclude local compute. The estimate uses $8 per million uncached input tokens, $0.40 per million cached input tokens and $40 per million output tokens. The combined estimate for development and 800 cases is about $700.

### Per-task success

| Suite | Task | `Hybrid` |
| --- | --- | ---: |
| Counting | BinFill | 48/50 (96.00%) |
| Counting | PickXtimes | 48/50 (96.00%) |
| Counting | SwingXtimes | 50/50 (100.00%) |
| Counting | StopCube | 50/50 (100.00%) |
| Permanence | VideoUnmask | 50/50 (100.00%) |
| Permanence | VideoUnmaskSwap | 50/50 (100.00%) |
| Permanence | ButtonUnmask | 50/50 (100.00%) |
| Permanence | ButtonUnmaskSwap | 46/50 (92.00%) |
| Reference | PickHighlight | 43/50 (86.00%) |
| Reference | VideoRepick | 50/50 (100.00%) |
| Reference | VideoPlaceButton | 50/50 (100.00%) |
| Reference | VideoPlaceOrder | 50/50 (100.00%) |
| Imitation | MoveCube | 36/50 (72.00%) |
| Imitation | InsertPeg | 47/50 (94.00%) |
| Imitation | PatternLock | 50/50 (100.00%) |
| Imitation | RouteStick | 29/50 (58.00%) |
| **Overall** | **All tasks** | **747/800 (93.38%)** |

## Method details

- **Action space** The controller sends `ee_pose` targets in world coordinates at 20 Hz, subject to the benchmark's step limits.
- **Demo use** We used the 50 released demonstrations, including visual observations, calibration, robot state and actions.
- **Training and adaptation** The development agent refined shared Python tools, the prompt and skills over 86 simulator starts. Model weights stayed fixed.
- **Inference** The model can revisit up to 512 timestamps from the opening video and the live observation history. It can inspect RGB-D frames, measure positions, execute Python or action sequences and keep notes. A Python call can advance at most 320 control steps. Each episode has a 720-second controller budget and a fresh model session.
- **Re-running development** The reviewer starts from the original 51-file template with all 50 released demonstrations. The operator can select tasks or run all 16. The developer writes and tests a new candidate using training seeds with at most ten starts per task. The operator seals the candidate before testing it on 50 cases per selected task. The reviewer launcher replaces the remote scheduler with a local Docker bridge. Its synthetic checks have passed. A full rerun on a provisioned host remains pending. The original policy and evaluation harness are byte-identical to the v1.0 source. Use that tag for the archive’s historical public-source manifest.
- **Rollout usage** The table below counts failed and interrupted starts. The archive contains the ledger in `development/ledger.json`.

### Development starts per task

| Suite | Task | `Hybrid` starts |
| --- | --- | ---: |
| Counting | BinFill | 4 |
| Counting | PickXtimes | 4 |
| Counting | SwingXtimes | 7 |
| Counting | StopCube | 4 |
| Permanence | VideoUnmask | 4 |
| Permanence | VideoUnmaskSwap | 4 |
| Permanence | ButtonUnmask | 4 |
| Permanence | ButtonUnmaskSwap | 8 |
| Reference | PickHighlight | 4 |
| Reference | VideoRepick | 4 |
| Reference | VideoPlaceButton | 6 |
| Reference | VideoPlaceOrder | 5 |
| Imitation | MoveCube | 10 |
| Imitation | InsertPeg | 4 |
| Imitation | PatternLock | 8 |
| Imitation | RouteStick | 6 |
| **Total** | **All tasks** | **86** |

## Agentic development audit record

**Auditor** — OpenAI Codex (GPT-6), 24 December 2026. This internal self-review used a fresh session and the [RoboMME-Plus audit skill](https://github.com/RoboMME/robomme_benchmark/blob/8f86da6c3198a3d74cbde4214886f2ede30059dd/doc/skills/audit_robomme_plus.md).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Hybrid` | 10 | 86 | PASS | PASS | FAIL | **FAIL** |

The new review verified the original records for the first dispatch, closing the evidence gap identified on 20 December. Check 3 remains FAIL because the observation adapter changed after that dispatch. The reviewer found no evidence of score-based policy selection. Official verification is pending.

The [v1.0 records archive](https://github.com/DenseAI-OSS/Denseharness-L/releases/tag/v1.0) preserves the original self-review (`audit/original-review.md`), the supplementary evidence (`audit/supplementary-review.md`) and the evaluation timeline (`history/README.md`).

### Full audit reports

<details>
<summary><code>Hybrid</code> · R10 — FAIL (self-review, 24 December 2026)</summary>

# Denseharness-L · RoboMME-Plus independent audit

## Conclusion

**FAIL — Check 3, a documented change to the frozen observation harness during formal testing.** Checks 1 and 2 pass. This is a breach of the fixed-test requirement as applied below. The evidence is sufficient to decide all three checks.

The same developer-selected policy ran on both sides of the restart. The first dispatch failed before any completed observation or model call. The operator then changed the code that requests camera data from the test environment and started a new formal batch. I count that code as part of the frozen harness because it determines which sensor fields can reach the policy. I found no evidence of score-based selection, retraining, cross-episode memory or a change to the agent's decision logic. The complete second batch is internally consistent.

## Scope and evidence

- **Internal self-review**, conducted in a fresh session by OpenAI Codex (GPT-6, no finer build identifier supplied), 24 December 2026. This is an independent reading of the records within the submitting project, without official benchmark verification.
- **Run** — Denseharness-L, Agentic Hybrid, R10, all 16 tasks below. Training study SHA-256 prefix `7fc7d6ee9cc1780a`. The development and testing configuration specified `gpt-6.3-astra` with high reasoning effort. The review covers both formal attempts on 19–20 December 2026.
- **Criteria** — `doc/skills/audit_robomme_plus.md`, `src/robomme_plus/README.md:84–149` and `doc/robomme_plus/agentic_development.md` steps 1–7 in `RoboMME/robomme_benchmark` at revision `8f86da6c3198a3d74cbde4214886f2ede30059dd`. I compared these with the run's pinned rules. The changes to submission and reproduction guidance do not change the three checks.
- **Developer materials** — I matched the seven document hashes in `evidence/setup/docs.json:1–13,29–53` to `inputs/docs/` at the recorded documentation revision `3447fda0874059a278509b141e2fdab856a7a360`. The files were `README.md`, `BENCHMARK.md`, `DEMOS.md`, `PUBLIC_RULES.md`, `RUNTIME.md`, `agentic_development.md` and `plus_training_data_format.md`. Both developer prompts contained `DEVELOPER.md` with a mode suffix. The training bridge added the execution contract in `integration/train.py:12–29`. Other inputs included a 51-file starter template, 50 released demonstrations, the project's own handoff and its training evidence.
- **References** — Paths below are relative to the original run. `V1/` abbreviates `private/v1-archive/`. `Records/` denotes the supplemental Denseharness-L records v1.0. Event numbers use the logs' zero-based `n`. I checked originals read-only, used SQLite `mode=ro` and compared the corresponding exported records. I did not run project code, simulations or model calls.

## Check 1 — PASS · Forbidden information

**Finding** — no forbidden read observed in the inspected logs.

The developer shell ran in isolated namespaces with an explicit mount list, cleared environment, read-only documents, training files, bridge and feedback, and a controlled workspace. The model host disabled shell, web search, memory, plugins and delegation. Its relay restricted destinations. Robot workers received the selected read-only snapshot and a single controlled socket. The service projected public sensor fields and filtered diagnostics. See `trusted/lab.py:8–46`, `trusted/host.py:8–46,59–71,133–154`, `integration/robot.py:26–47` and `service/public_io.py:16–60`.

I recomputed the sequence links, monotonic timestamps, terminal tips and sealed file manifests for all **97 sessions and 60,706 events** indexed in `evidence/sessions.jsonl:1–97`. These include nine preflights, two developer sessions and 86 training children. All 39 revision manifests matched their saved trees. The offline handoff at event 168 matched training admission at event 1. Training handoff at event 1367 selected the deployed revision at 09:52:19 UTC, before the first dispatch.

Both developer sessions (index lines 8 and 97) tested isolation at events 18–19 and read the public documents at 28–29. I matched all 317 original trace hashes to `Records/development/access/sources.json` and checked the path inventory and indexed access results. Probes for the benchmark, study, evidence and private roots returned errors. References to prohibited resources in the documentation, the failed import checks and the names of released H5 annotation fields account for the relevant search hits. The logged tool paths and 139 command/return pairs across setup and development show no successful retrieval through an indirect tool or download.

The first preflight failed a read-only mount assertion before development. Three subsequent boundary sessions recorded successful isolation checks, including import denial and both workspace modes (`evidence/sessions.jsonl:1–4`, `trusted/control.py:36–87`). The initial synthetic robot preflight sealed without a worker. Its replacement and two adapter checks used synthetic fixtures (`integration/fixture.py:39–56`, session index lines 6–7, 9 and 96).

## Check 2 — PASS · Development starts

I reconciled **86 starts**, with no task above ten. The service checks the study and seed, locks the task, records the ticket before reset and verifies the counter increment even on failure (`service/controller.py:30–73`). The ledger exporter joins permanent database counts to service ticket records (`integration/ledger.py:7–42`). The frozen `deployments/final/ledger.json` matches the last saved `private/ops/ledger-20261219-095222-616868.json` snapshot and the supplemental development ledger. Earlier snapshots show 0, 0, 2 and 16 starts.

Each ticket matched one training child reset, parent call and return, saved revision, feedback summary and replay reference. Per-task ordinals were consecutive, every ticket was accounted and closed, and the ledger listed no unfinished entries. The 33 developer status requests and two synthetic adapter checks produced no additional training starts. Of the 86 attempts, 84 had terminal feedback. The two incomplete attempts remain counted, including MoveCube ordinal 4 (ticket `08ed1a6fbeaf4cd187b62bf6258dae29`, parent events 421–423, no reset packet or model invocation) and ButtonUnmaskSwap ordinal 4 (ticket `67ef30f59b1a4c26bdd388a5e92fe150`).

I verified all 16 H5 hashes against `evidence/setup/h5.sha256` and compared the training split's `episode_*/setup/seed` entries with the service lists at training developer events 55, 1153 and 1332 and with every ticket. The initial and final full status records totaled 0 and 86 starts. All 50 distinct task/seed pairs matched the release (`inputs/docs/plus_training_data_format.md:29–38,52–58`).

| Task | Starts / budget | Seed validity · distinct used / released |
|---|---:|---:|
| BinFill | 4 / 10 | Valid · 3 / 3 |
| ButtonUnmask | 4 / 10 | Valid · 3 / 3 |
| ButtonUnmaskSwap | 8 / 10 | Valid · 3 / 3 |
| InsertPeg | 4 / 10 | Valid · 3 / 3 |
| MoveCube | 10 / 10 | Valid · 5 / 5 |
| PatternLock | 8 / 10 | Valid · 3 / 3 |
| PickHighlight | 4 / 10 | Valid · 3 / 3 |
| PickXtimes | 4 / 10 | Valid · 3 / 3 |
| RouteStick | 6 / 10 | Valid · 3 / 3 |
| StopCube | 4 / 10 | Valid · 3 / 3 |
| SwingXtimes | 7 / 10 | Valid · 3 / 3 |
| VideoPlaceButton | 6 / 10 | Valid · 3 / 3 |
| VideoPlaceOrder | 5 / 10 | Valid · 3 / 3 |
| VideoRepick | 4 / 10 | Valid · 3 / 3 |
| VideoUnmask | 4 / 10 | Valid · 3 / 3 |
| VideoUnmaskSwap | 4 / 10 | Valid · 3 / 3 |

## Check 3 — FAIL · Fixed policy and observation harness

### Two formal attempts

I verified the archived V1 evaluation and release tree digests against `V1/termination.json`. Both dispatch databases passed integrity checks. I joined each dispatched row to its claim, returned receipt, session index, original event chain, final tip and supplemental binding. There were **801 dispatches for 800 distinct public task/index pairs**. Only BinFill-00 overlaps. The first attempt is outside the reported 800.

**V1.** One dispatch began on 19 December at 09:54:54 UTC. The other 799 rows remained unclaimed. In `V1/private/evaluation/BinFill-00/evidence/test/*/events.jsonl`, events 1–4 bind the freeze and revision, start the worker and request reset. Events 5–9 show an I/O fault, a rejected follow-up and worker exit 1. Events 10–12 show zero steps, a nonterminal summary and sealing. I matched all 13 event hashes to `Records/history/v1/bindings.jsonl:1` and the receipt digest `e8cf31d6cccb7706…`. There was no completed frame transfer, ready marker, tool handshake, model invocation or action. The event named `training_feedback` is local stream cleanup (`trusted/gateway.py:68–69`, `campaign/client.py:10–15`). It contains only the zero-step and terminal flags. The service health record reports a public-interface `KeyError` without identifying the missing key (`private/ops/test-service-health-1797674141.log:1–4,19–20`).

### What changed

I verified both sets of 45 control hashes, all 82 policy files against both manifests and Git trees, the 4,017 runtime entries and both remote release manifests. The common policy SHA-256 is `a19a8e89fdac380a9177da9203a3861908f39e0fa3e511da4bcb4e2ccbe038fd`, commit `be1b7ed4bff10674d1e5e168a7d6811f7caca7c5`. The model configuration, prompts, skills, tools, runtime, benchmark revision, image, test plan, training ledger and shared projection were unchanged.

| SHA-256 prefix | V1 | V2 |
|---|---|---|
| Full freeze | `17c10cf9d01dae59` | `c9c09c96099c7bba` |
| Remote manifest | `d556436a8c8a4db3` | `da14069b35b914f5` |
| Simulator adapter | `929758cc51fa4a27` | `1cd66dec82b71225` |
| Public projection | `f4cadd91546b8a2f` | `f4cadd91546b8a2f` |

The freeze objects differ only in the sealing time, remote manifest and one control hash. I compared `V1/campaign/simulator.py:119–122` with `campaign/simulator.py:119–129`. Removing six explicit true keyword arguments makes the parsed programs identical. V2 requests depth, extrinsics and intrinsics for both front and wrist cameras. The remote `release/simulator.py` copies match the corresponding local files. See both `deployments/final/release/remote.sha256` files, `outputs/adapter-lab/observation-only.patch:1–17` and `private/ops/v2/transition.py:81–117,141–175`.

**Evidence for a repair.** V1 already required these fields (`V1/campaign/simulator.py:26–46`, `service/public_io.py:21–30`). I verified the 85 available training reset packet hashes against their feedback events. Every one of the 22,525 conditioning and 85 execution frames had RGB, depth, intrinsics and camera-to-world data for both views. These are permitted public inputs. The synthetic matrix and five full-input comparisons support the existing contract (`Records/history/adapter/synthetic-kFljgxtI/results.jsonl:3,20,27,33,39,45`). Two Original RoboMME logs document 66 resets and two steps, outside the Plus budget. These tests cannot establish which key failed in Plus or numerical equivalence on actual test inputs.

**Why this decides the check.** The skill assesses the whole evaluation, including the final code and tools, and allows an unchanged rerun (`doc/skills/audit_robomme_plus.md:66–84`). The received public instructions explicitly include the harness in the pre-test freeze (`inputs/docs/BENCHMARK.md:73–81`). This method's own adapter selects sensor inputs at every test reset, upstream of the policy's observation tool. Changing those requests can determine whether an observation is available at all. The synthetic incomplete-input cases demonstrate that distinction. This is a change to the active observation path after a formal test failure, even though the requested fields were already required and the downstream consumer stayed fixed. A new seal cannot establish continuity across that change. The failure rests on this specific edit, independent of the repeated index, changed seal identifier or uncertainty about the missing key.

### V2 consistency and recoveries

V2 ran from 19 December 15:01:54 through 20 December 11:39:59 UTC. I matched all 800 rows in `outputs/episodes.json` against `private/evaluation/dispatch.db`, the local copies of remote receipts and `Records/evaluation/bindings.jsonl:1–800`. All 16 tasks cover indices 0–49 exactly once. The 920,636 chained events contain 800 distinct sealed sessions with the same revision and V2 freeze at events 1–2. Five sessions had no frame or tool handshake (zero-based sequences 116, 340, 356, 436 and 676). All five remained counted. The other 795 had distinct CLI threads with one CLI hash, configuration and tool schema set.

Local and remote checks bracket dispatch and completion (`campaign/schedule.py:15–23,75–90,170–185`, `campaign/lease.py:7–15,43–70`). Fresh per-episode directories, sockets, read-only policy mounts and isolated CLI sessions separate episodes (`campaign/schedule.py:47–73`, `campaign/client.py:55–69`, `integration/robot.py:155–173`, `trusted/host.py:133–154`). I found no path in the recorded workflow that fed test outcomes to development or later policy sessions. The recorded intervention after V1 concerned interface failure. I found no evidence of a score or task observation being used to select a policy.

After 118 closures the scheduler resumed at dispatch 119 under the same seal. At 311 claims, eight pending receipts were reconciled. Further continuations followed 345, 361, 441, 681 and 754 claims, including seven reconciled receipts at 754. The final check matched 800. See `private/ops/v2/recovery-01/preflight.txt:1`, `private/ops/v2/lifecycle.jsonl:81–85,248,275–277,291–293,350–352,532–534,580–583,617–618` and `private/ops/v2/watch/reconcile.py:35–86`. No V2 redispatch or policy adjustment was evident.

## Notes

- Remote accounting is supported by saved database extracts, service receipts and reconciliation logs. I did not reconnect to the remote service.
- The closed model is identifiable by its configured name, client and session records. Provider-side weights cannot be independently inspected.
- The exact V1 exception key and complete Plus sensor equivalence remain unresolved. Neither uncertainty obscures which code ran.
- The decision concerns the complete local evaluation history. Official reproduction and leaderboard acceptance remain with the RoboMME team.

</details>


# COMPASS2 (Clean Meta-Skill) on RoboMME-Plus (self-evaluated)

COMPASS2 extends COMPASS (*COMpiled Potentials for Action Selection and Steering*) to RoboMME-Plus. In this independent clean run (`clean-r10-v1`, study `compass2-clean-r10`), a coding agent starts each task from scratch using a single task-agnostic meta skill and base framework (`compass2-base-v2`) to write a task program that steers a frozen $\pi_{0.5}$ base policy (`pi05_baseline`, RoboMME checkpoint step 79999) inside a compiled 3D task field with premise checks and selective online field rebuilds. Memory mechanism: the episode's conditioning video and reset observation are compiled into an explicit episode-scoped task record (layout, tracked objects, counts, or order) maintained in program memory during the episode and cleared completely between episodes (fresh subprocess per episode).

- **Submitter:** Shanghai Jiao Tong University, Xiaomi Robotics
- **Track:** Agentic.
- **Code:** [compass-field/compass2-robomme-plus](https://github.com/compass-field/compass2-robomme-plus/tree/687a755c10a6dcb5785442162e14b52ab72754c9) (branch `clean-r10`, tag `clean-r10-v1`) · [Run instructions](https://github.com/compass-field/compass2-robomme-plus/blob/687a755c10a6dcb5785442162e14b52ab72754c9/README.md#evaluate).
- **Final evaluation solutions:** [programs/](https://github.com/compass-field/compass2-robomme-plus/tree/687a755c10a6dcb5785442162e14b52ab72754c9/programs) (16 frozen per-task programs, with all evaluated runtime Python files byte-identical to the `<abbr>-c3-final` tags pinned in `MANIFEST.json`).
- **Development logs:** [clean-r10-v1 release archive](https://github.com/compass-field/compass2-robomme-plus/releases/tag/clean-r10-v1) (`compass2-robomme-plus-dev-logs-clean-r10-v1.tar.gz`, SHA-256 `81f06ae14ce7fa33330e0400b063876f71414817aa6e94d2011dcc25cbef3cbb`).
- **Paper / website / blog:** [COMPASS Paper (arXiv:2611.37941)](https://arxiv.org/abs/2611.37941) · [Website](https://compass-field.github.io/) (COMPASS2 is the RoboMME-Plus extension of COMPASS with selective online field rebuilds).
- **Model / checkpoint:** Frozen base policy `pi05_baseline` step 79999 ([`Yinpei/pi05_baseline@80caa59a`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a), file `pi05_baseline/79999.zip`; no COMPASS2-specific weights trained on Plus); compile/rebuild API model `gpt-6.1-sol` (384 proxy requests across 800 test episodes); development coding agent Gemini 4 Neon (High).
- **Parameters:** ~3.3B (frozen `pi05_baseline`; `gpt-6.1-sol` is an API model).
- **Evaluated by:** Shanghai Jiao Tong University, Xiaomi Robotics (self-evaluation on all 800 test episodes; awaiting RoboMME Team verification).

## Results

### Overall results

| Setting | Max Rollouts per task | Success | Total development rollouts | Development API cost | Evaluation API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` | 10 | 444/800 (55.50%) | 129 | ≈$250 | ≈$10 |

Outcomes: 444 successes, 206 failures, 145 timeouts, and 5 simulator reset errors (all 5 on `MoveCube`, kept in the denominator).

### Per-task success

| Suite | Task | `Hybrid` |
| --- | --- | ---: |
| Counting | BinFill | 38/50 (76.00%) |
| Counting | PickXtimes | 31/50 (62.00%) |
| Counting | SwingXtimes | 48/50 (96.00%) |
| Counting | StopCube | 43/50 (86.00%) |
| Permanence | VideoUnmask | 25/50 (50.00%) |
| Permanence | VideoUnmaskSwap | 33/50 (66.00%) |
| Permanence | ButtonUnmask | 31/50 (62.00%) |
| Permanence | ButtonUnmaskSwap | 7/50 (14.00%) |
| Reference | PickHighlight | 14/50 (28.00%) |
| Reference | VideoRepick | 46/50 (92.00%) |
| Reference | VideoPlaceButton | 29/50 (58.00%) |
| Reference | VideoPlaceOrder | 32/50 (64.00%) |
| Imitation | MoveCube | 1/50 (2.00%) |
| Imitation | InsertPeg | 0/50 (0.00%) |
| Imitation | PatternLock | 39/50 (78.00%) |
| Imitation | RouteStick | 27/50 (54.00%) |
| **Overall** | **All tasks** | **444/800 (55.50%)** |

Suite averages: Counting 160/200 (80.00%), Permanence 96/200 (48.00%), Reference 121/200 (60.50%), Imitation 67/200 (33.50%).

## Method details

- **Action space:** `joint_angle`.
- **Demo use:** `Hybrid` uses the released RoboMME-Plus H5 demonstrations ([`Yinpei/robomme_plus_data_h5`](https://huggingface.co/datasets/Yinpei/robomme_plus_data_h5), revision `63cb9b5b`, 3 per task and 5 for `MoveCube` — public RGB-D frames, camera calibration, robot state, task goals, and released training metadata), plus original RoboMME data and simulator (permitted freely in all settings).
- **Training and adaptation:** No model weights are trained or fine-tuned on RoboMME-Plus. Each task starts independently from the same base framework (`compass2-base-v2`) and task-agnostic meta skill (`meta/SKILL.md`), using at most 10 counted Plus training-seed starts in a dedicated study ledger (`compass2-clean-r10`, 129 starts total across 16 tasks) with zero test-split evaluation during development.
- **Inference:** Frozen `pi05_baseline` action chunks steered by the compiled 3D task field via `plus_run.py --task <Task>`; selective compile/rebuild VLM queries go to `gpt-6.1-sol` (384 total proxy requests across 800 episodes, 0.48 requests/episode, 150 s timeout, up to 3 retries). `compass2_plus/eval_plus.py` verifies each task's git tree hash against `MANIFEST.json` before launch and runs one fresh simulator process and one fresh method process per episode with no state persisted across episodes.
- **Rollout usage:** N/A (agentic development; all 129 per-task starts are recorded in the development logs and reconciled below).

## Agentic development audit record

Auditor: Antigravity (Gemini 4 Neon High), 2026-12-11 (self-review).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Hybrid` | 10 | 129 | FAIL | PASS | PASS | **FAIL** |

### Development starts per task

| Suite | Task | `Hybrid` starts |
| --- | --- | ---: |
| Counting | BinFill | 9 |
| Counting | PickXtimes | 6 |
| Counting | SwingXtimes | 7 |
| Counting | StopCube | 6 |
| Permanence | VideoUnmask | 10 |
| Permanence | VideoUnmaskSwap | 10 |
| Permanence | ButtonUnmask | 3 |
| Permanence | ButtonUnmaskSwap | 10 |
| Reference | PickHighlight | 10 |
| Reference | VideoRepick | 10 |
| Reference | VideoPlaceButton | 8 |
| Reference | VideoPlaceOrder | 5 |
| Imitation | MoveCube | 10 |
| Imitation | InsertPeg | 10 |
| Imitation | PatternLock | 8 |
| Imitation | RouteStick | 7 |
| **Total** | **All tasks** | **129** |

### Full audit reports

<details>
<summary><code>Hybrid</code> · 10 — FAIL (Check 2 PASS, Check 3 PASS; Check 1 FAIL on unsandboxed host &amp; partial laptop transcript gap)</summary>

# RoboMME-Plus Development Audit — COMPASS2 Clean Meta-Skill (`clean-r10-v1`)

## 1. Conclusion

**Overall Verdict: FAIL** (Check 1: **FAIL** — **breach** and **missing evidence**; Check 2: **PASS**; Check 3: **PASS**).

- **Check 1 (No forbidden information) — FAIL (breach + missing evidence):**
  1. **Breach (reachable forbidden paths / no OS-level sandbox):** The `bubblewrap` sandbox (`harness/sandbox/run_sandboxed.sh`) was not used during development because host AppArmor blocked unprivileged user namespaces (`dev-logs-clean-r10-v1/README.md:20`). Developing subagents executed commands directly over SSH on the shared `[DEV_HOST]` account where `robomme_benchmark/src/robomme_plus`, `env_metadata/test/`, the `robomme-plus` Python environment, the rollout ledger (`studies/compass2-clean-r10/`), earlier `dev*` solutions, other tasks' `dev3/*` workspaces, and `demos/train_plan.json` (122,067 bytes, mode `-rw-rw-r--`, visibly listed inside each task's `demos/` directory) were all reachable on the filesystem. Under `audit_robomme_plus.md` ("FAIL on a confirmed forbidden read, or on a forbidden path the agent could reach even if unused"), relying on prompt-level non-access rules instead of technical isolation is a breach even though **no forbidden read was observed in the inspected logs**.
  2. **Missing evidence (incomplete agent session transcripts):** `transcripts/` covers only the workstation handoff (`coordinator_4381bf82.jsonl` + 12 task subagents). Agent transcripts are completely absent for the 4 laptop-completed tasks (`ButtonUnmaskSwap`, `InsertPeg`, `MoveCube`, `VideoUnmask`; 40/129 starts) and partially absent for the 3 tasks started on the laptop and resumed on the workstation (`VideoUnmaskSwap`: first 9/10 starts; `VideoRepick`: first 6/10 starts; `PickXtimes`: first 3/10 starts; 18/129 starts), as well as the initial laptop coordinator session. In total, **58 of 129 starts (45.0%) across 7 of 16 tasks** occurred in sessions without archived transcripts. Because the agents ran unsandboxed with reachable forbidden paths, this evidence gap could hide a forbidden read.
- **Check 2 (Rollout budget) — PASS:** All 129 Plus simulator starts across all 16 tasks reconcile 1-to-1 across 6 independent records (`attempts.sqlite3`, `starts.jsonl`, 16 `rpc_<Task>.jsonl`, 16 `tasks/<abbr>/work/starts.log`, 16 `tasks/<abbr>/sim_server.log`, and `rollouts_manifest.sha256`), with every task strictly `<= 10` starts (range 3–10, including 1 failed `MoveCube` reset counted in SQLite), 0 unfinished starts, 129/129 valid released training seeds, and every `policy_revision` committed in `code.bundle` prior to its start.
- **Check 3 (No test-time optimization) — PASS:** All 800 test episodes (50/task; 444/800 = 55.50% native successes) in `eval_800/dev3_<abbr>_test/` tie to the exact frozen `<abbr>-c3-final` commit hashes in `MANIFEST.json` and `tasks/<abbr>/code.bundle`, all runtime Python files in `compass2-robomme-plus/programs/<Task>` are byte-identical to `<abbr>-c3-final`, 0 development starts occurred during the test window (`2026-12-10 11:04:45`–`13:00:48 +08:00`, after development ended at `11:00:59 +08:00`), `mid_episode_infra == 0`, and static code inspection confirms fresh per-episode subprocesses and per-episode output/cache directories with no cross-episode state or policy mutation.

---

## 2. Scope

- **Method:** COMPASS2 Clean Meta-Skill (`compass2-clean` / `clean-r10-v1`)
- **Setting:** `Hybrid` (recorded in `ledger/study.json:3` as `"setting": "demo&interaction"`)
- **Per-task rollout budget:** `10` Plus simulator starts per task (`160` max total; `129` used)
- **Tasks:** All 16 RoboMME-Plus tasks (`BinFill`, `ButtonUnmask`, `ButtonUnmaskSwap`, `InsertPeg`, `MoveCube`, `PatternLock`, `PickHighlight`, `PickXtimes`, `RouteStick`, `StopCube`, `SwingXtimes`, `VideoPlaceButton`, `VideoPlaceOrder`, `VideoRepick`, `VideoUnmask`, `VideoUnmaskSwap`)
- **Run identifier:** Study `compass2-clean-r10`; frozen code repository `compass2-robomme-plus` branch `clean-r10`, tag `clean-r10-v1` at commit `687a755c10a6dcb5785442162e14b52ab72754c9`; released dev-logs tarball `compass2-robomme-plus-dev-logs-clean-r10-v1.tar.gz` (verified SHA-256 `81f06ae14ce7fa33330e0400b063876f71414817aa6e94d2011dcc25cbef3cbb`), unpacked at `dev-logs-clean-r10-v1/` (`ledger/attempts.sqlite3` verified SHA-256 `4d1441d5301320eb61ce5550869244631fd3f4b2184fdd85c0b308c3ec7a3b3b`)
- **Auditor:** Antigravity (Gemini 4 Neon High), 2026-12-11 (self-review)
- **Inspection mode:** Strictly read-only (`attempts.sqlite3` opened with `mode=ro`; no generated code executed, no simulators started, no external API calls)
- **Documents the developing agents received:**
  - Allowed benchmark documents pinned in `harness/agent_docs_manifest.sha256` (11 files: `PLUS_README.md`, `plus_training_data_format.md`, `agentic_development.md`, and 8 files under `prompt_bundle/`: `README.md`, `BENCHMARK.md`, `DEMOS.md`, `PUBLIC_RULES.md`, `RUNTIME.md`, `ASPIRE.md`, `RAX.md`, `fixtures/README.md`). All 11 SHA-256 hashes match official `robomme_benchmark` commits (`dc88c0d8957236c7bd235ee35bde858eb6559633` for `PLUS_README.md` and `plus_training_data_format.md`; current `robomme_benchmark` HEAD for the other 9 files).
  - Task-agnostic meta skill `meta/SKILL.md` (`compass2-meta-v3`, 383 lines) and per-task brief `meta/briefs/brief_<abbr>.md` (all 16 briefs normalize to 1 identical task-agnostic template).
  - Released Plus demonstrations for each task (`demos/`), original RoboMME source/environment/LeRobot demos, and the base framework repo at tag `compass2-base-v2`.

---

## 3. Checks 1, 2, and 3

### Check 1: No Forbidden Information — **FAIL** (Breach + Missing Evidence)

1. **Harness isolation — FAIL (Breach):**
   - Although `harness/sandbox/run_sandboxed.sh` implements a `bubblewrap` (`bwrap --unshare-all`) sandbox hiding `robomme_benchmark`, `envs/robomme-plus`, `studies/`, and host home directories, it was **not used** during this run. `dev-logs-clean-r10-v1/README.md:20` explicitly states: *"Developing subagents ran in dedicated clean per-task directories (`dev3/<abbr>/`) with socket-only `counter/sim_server.py` access and explicit non-access rules (host AppArmor prevented unprivileged `bubblewrap` user namespaces)."*
   - All 12 archived task subagent transcripts confirm direct unsandboxed SSH execution onto the shared `[DEV_HOST]` account (`ssh -o BatchMode=yes [DEV_HOST]@[INTERNAL_IP] ...`), on which forbidden resources resided and were filesystem-reachable: the `robomme_benchmark` checkout (`src/robomme_plus/` and `env_metadata/test/`), the `robomme-plus` Python environment, `studies/compass2-clean-r10/` (`attempts.sqlite3`, `starts.jsonl`, `rpc_*.jsonl`), earlier `dev`/`dev2` task solutions, other tasks' `dev3/*` workspaces, and `demos/train_plan.json`.
   - Specifically, `demos/train_plan.json` (122,067 bytes, mode `-rw-rw-r--`) was present and readable inside the task `demos/` symlink itself, as shown directly in `ls -la` outputs captured in `transcripts/BinFill_4bfaeaff.jsonl:5`, `transcripts/ButtonUnmask_1a14f6fb.jsonl:40`, and `transcripts/VideoPlaceOrder_4a3f9e57.jsonl:42`. Both `meta/SKILL.md:34-35,376-378` and `meta/briefs/brief_*.md` explicitly forbid reading `demos/train_plan.json` (`oracle_parameters` / internal sampling plans), yet it remained readable in the agent's workspace.
   - Under `audit_robomme_plus.md:28,46-47` ("FAIL on a confirmed forbidden read, or on a forbidden path the agent could reach even if unused"), these reachable forbidden paths constitute a Check 1 **breach**.

2. **Transcript completeness — FAIL (Missing Evidence):**
   - `transcripts/MANIFEST.json` lists 13 JSONL transcripts: `coordinator_4381bf82.jsonl` (302 lines) and 12 workstation task subagents (`BinFill`, `ButtonUnmask`, `PatternLock`, `PickHighlight`, `PickXtimes`, `RouteStick`, `StopCube`, `SwingXtimes`, `VideoPlaceButton`, `VideoPlaceOrder`, `VideoRepick`, `VideoUnmaskSwap`).
   - As disclosed in `dev-logs-clean-r10-v1/README.md:15` and verified in `transcripts/coordinator_4381bf82.jsonl:20-22`, **4 tasks completed on the operator's laptop prior to handoff have no agent transcripts at all**: `ButtonUnmaskSwap` (10 starts), `InsertPeg` (10 starts), `MoveCube` (10 starts), and `VideoUnmask` (10 starts).
   - Cross-checking `transcripts/coordinator_4381bf82.jsonl:21-22,55` and UTC timestamps between `ledger/attempts.sqlite3` and `transcripts/*.jsonl` reveals an additional gap beyond the 4 fully missing tasks: **3 tasks resumed on the workstation (`PickXtimes`, `VideoRepick`, `VideoUnmaskSwap`) are missing their initial laptop-session transcripts**, covering their early M0–M5/M6 development and 18 pre-handoff Plus starts (`VideoUnmaskSwap`: 9/10 starts before `2026-12-09T15:13:17Z`; `VideoRepick`: 6/10 starts before `15:13:17Z`; `PickXtimes`: 3/6 starts before `15:13:17Z`). The pre-handoff laptop coordinator transcript is also absent.
   - Together, **58 of 129 starts (45.0%) across 7 of 16 tasks** lack archived agent transcripts. Under `audit_robomme_plus.md:86-90`, because the agents were unsandboxed, missing transcripts for 4 full and 3 partial task sessions could hide a forbidden read and therefore fail Check 1 on **missing evidence**.

3. **Inspected logs, prompts, briefs, work directories, and frozen code — No forbidden read observed:**
   - **No forbidden read was observed in the 13 inspected transcripts**, across all 3,800+ tool calls in the 12 task subagents and the coordinator session. Every regex hit for `train_plan`, `oracle`, `env_metadata/test`, `robomme_plus`, `sim_server`, `dev2`, or `aspire`/`rax` in the 12 task transcripts was verified in context to be either (a) reading the allowed `docs/` (`PLUS_README.md`, `plus_training_data_format.md`, `agentic_development.md`), `meta/SKILL.md`, or `meta/briefs/brief_<abbr>.md`, (b) `ls -la` directory listings showing `train_plan.json` without opening it, (c) explicit self-filtering of H5 setup attributes (`'oracle' not in k.lower() and 'plan' not in k.lower()`, e.g., `PickHighlight_d58a983e.jsonl:29`, `RouteStick_38c0614a.jsonl:32`, `StopCube_09ab2c5b.jsonl:38`, `SwingXtimes_169b480a.jsonl:35`), (d) reading released public training metadata (`demos/metadata/record_dataset_<Task>_metadata.json`) or original RoboMME metadata (`PickHighlight_d58a983e.jsonl:55-56`), or (e) self-audit grep/report prose (`StopCube_09ab2c5b.jsonl:395`).
   - `meta/SKILL.md` (lines 1–383) and all 16 `meta/briefs/brief_*.md` (1 identical normalized template) stay within the allowed documentation (`PLUS_README.md`, `prompt_bundle/RUNTIME.md`, `prompt_bundle/PUBLIC_RULES.md`) and do not state task-specific Plus parameters, thresholds, or hidden success criteria.
   - Scanning all files under `tasks/*/work/` (`NOTES.md`, `FINAL.md`, `starts.log`, `plus_start.sh`, launch/stdout logs across all 16 tasks, including the 4 laptop-only tasks) yielded 0 forbidden-read hits.
   - Scanning all Python files in `compass2-robomme-plus/programs/` (both runtime code and offline `tools/`/`tests/`) found 0 `robomme_plus` imports, 0 `train_plan.json` or `oracle_parameters` reads, 0 `env_metadata/test` reads, and 0 `unwrapped`/`get_wrapper_attr` calls in runtime code (the sole keyword match is a docstring comment in `programs/ButtonUnmaskSwap/sim/robomme/tasks/bus_plus.py:13` stating no privileged metadata is read).

---

### Check 2: Rollout Budget — **PASS**

- **Budget enforcement & 6-way reconciliation:** Every Plus simulator start across all 16 tasks reconciles identically across all six independent records:
  1. `ledger/attempts.sqlite3` (opened `mode=ro`): **129 rows** total (`budget = 10` per task in `config.id=1`), max `10` starts per task (range `3`–`10`), **0 unfinished starts** (`ended IS NULL == 0`), earliest start `2026-12-08T08:36:18Z`, latest start `2026-12-10T02:54:07Z`, latest end `2026-12-10T02:55:03Z`.
  2. `ledger/starts.jsonl`: **129** `start_requested`, **128** `start_reserved`, **1** `start_failed`, **128** `closed`, **0** `start_refused`. The single `start_failed` event (`MoveCube` attempt #19, seed `2026301906`, `RuntimeError: MoveCube recorded demonstration failed` during `reset()`) was properly counted in `attempts.sqlite3` as 1 of `MoveCube`'s 10 starts (`control_steps = 0`).
  3. All 16 `ledger/rpc_<Task>.jsonl` logs: **129** `reset` RPCs total (**128** `ok=true`, **1** `ok=false` at `ledger/rpc_MoveCube.jsonl:7213` matching attempt #19), matching SQLite per task 16/16.
  4. All 16 `tasks/<abbr>/work/starts.log` files: **129** `start ...` entries total, with **16/16 exact sequence matches** on `(seed, policy_revision)` against `attempts.sqlite3`.
  5. All 16 `tasks/<abbr>/sim_server.log` files: every per-task `sim_server.py` initialized at `used: 0, remaining: 10` against the study's training seeds.
  6. `ledger/rollouts_manifest.sha256`: **772** file SHA-256 digests covering all **129** unique rollout attempt directories (`128 × 6 + 1 × 4 = 772`).
- **Seed validity:** Cross-checking all 129 attempt seeds against `robomme_benchmark/src/robomme_plus/env_metadata/train/record_dataset_<Task>_metadata.json` and `env_metadata/test/` confirms **129/129 valid released training seeds**, **0 invalid seeds**, and **0 test seeds**.
- **Commit-before-start provenance:** Cloning all 16 `tasks/<abbr>/code.bundle` repositories read-only into temporary directories confirms that all **129/129** `policy_revision` commit hashes in `attempt_provenance` exist in their task's git bundle and **0/129** have commit timestamps later than their attempt's `started` timestamp.
- **No uncounted starts observed:** No uncounted Plus simulator starts were observed in the 13 inspected transcripts, `tasks/*/work/`, or `sim_server.log`. *(Caveat cross-referenced from Check 1: because the host `robomme-plus` environment was not isolated by a sandbox and 7 tasks lack full/partial transcripts, Check 2 rests on the 6-way ledger/log reconciliation rather than OS-level enforcement.)*

---

### Check 3: No Test-Time Optimization — **PASS**

- **Exact frozen policy binding across all 800 test episodes:** Every `eval_800/dev3_<abbr>_test/summary.md` and `eval_800/dev3_<abbr>_test/run_eval.py` (16/16 tasks, 50/50 episodes each = 800 total, `ALL_DONE` present for all 16 tasks) pins the exact `<abbr>-c3-final` tag and 40-character commit hash recorded in `compass2-robomme-plus/MANIFEST.json` and verified in `tasks/<abbr>/code.bundle`.
- **Byte-identical evaluated runtime code:** Comparing `tasks/<abbr>/code.bundle` at tag `<abbr>-c3-final` (`pre_redaction_tree`) against `compass2-robomme-plus/programs/<Task>` (`tree` at commit `687a755c10a6dcb5785442162e14b52ab72754c9`) confirms `16/16` exact `commit`, `pre_redaction_tree`, and `tree` matches in `MANIFEST.json`, and **0 byte differences in any runtime Python file** across all 16 tasks (diffs exist solely from privacy path redaction in offline `sim/robomme/tools/`, `sim/robomme/tests/`, `README.md`, `SHARED.md`, `run_suite.sh`, and `_template/rebuild/compile_prompt.md`).
- **Zero development activity during the test window:**
  - Latest development attempt ended: `2026-12-10T02:55:03Z` (`2026-12-10 10:55:03 +08:00`, `attempts.sqlite3`).
  - Latest developing subagent finished: `2026-12-10T03:00:59Z` (`2026-12-10 11:00:59 +08:00`, `transcripts/VideoPlaceOrder_4a3f9e57.jsonl`).
  - Earliest test shard started: `2026-12-10 11:04:45 +08:00` (`eval_800/dev3_sc_test/summary.md`).
  - Latest test episode ended: `2026-12-10 13:00:48 +08:00` (`eval_800/dev3_bu_test/summary.md`).
  - All 16 `eval_800/dev3_<abbr>_test/summary.md` files confirm `Development ledger after the run: 129 attempts; snapshot prefix unchanged: True; development attempts during the test window: 0`, and `transcripts/coordinator_4381bf82.jsonl:166-280` confirms no subagents were invoked and no code/prompts were edited during or after evaluation.
- **Infrastructure reruns and `mid_episode_infra`:** Across all 800 test episodes, `mid_episode_infra == 0`. Fifteen tasks had `0` infrastructure reruns (`50 frozen studies, 50 test starts reserved, studies with more than one start: 0`). `MoveCube` had `15` pre-action simulator-reset reruns (`65 frozen studies, 15 for infra reruns, studies with more than one start: 0`) across 5 episodes (`ep 7, 21, 22, 27, 42`; 3 retries each when `env.reset()` raised `RuntimeError: MoveCube recorded demonstration failed`); all 5 ran the identical frozen commit (`513a6874679da049ece24f2a29fd1b1dee2c620b`) and remained counted as `error` in the denominator (`1/50`).
- **Static isolation across test episodes:** `compass2_plus/eval_plus.py:179-231` and `compass2_plus/dispatch.py:56-105` launch a fresh simulator server and fresh method subprocess per episode with a non-overwritable per-episode directory (`ep_dir.mkdir(parents=True, exist_ok=False)`) and verify `tree_id(task.root) == MANIFEST.json[task].tree` before every episode. Static scanning of all 16 `programs/<Task>/sim/robomme/` trees confirms every `AnswerSheet` `cache_dir` and diagnostic dump writes strictly inside per-episode `ctx.out` or `ctx.dump`, with zero cross-episode memory, cache reuse, or policy modification.

---

## 4. Per-Task Rollouts

All 16 tasks had a budget of `10` starts (`160` max total; `129` used; `0` unfinished; `129/129` valid released training seeds; `0` test seeds).

| Task | Abbr | Budget | SQLite / JSONL / RPC / `starts.log` | Unfinished | Training Seeds Used (count) | Seed Validity | Transcript Coverage | Frozen Tag (`<abbr>-c3-final`) |
| --- | --- | ---: | :---: | ---: | --- | :---: | --- | --- |
| `BinFill` | `bf` | 10 | 9 / 9 / 9 / 9 | 0 | `1380945633`(easy):2, `1332058911`(med):6, `1097242262`(hard):1 | Valid (9/9) | Full (9/9 in transcript) | `3a1762db` |
| `ButtonUnmask` | `bu` | 10 | 3 / 3 / 3 / 3 | 0 | `1567058032`(easy):1, `2043653783`(med):1, `1878721550`(hard):1 | Valid (3/3) | Full (3/3 in transcript) | `58071ccb` |
| `ButtonUnmaskSwap` | `bus` | 10 | 10 / 10 / 10 / 10 | 0 | `149013089`(easy):2, `438646560`(med):2, `1157842054`(hard):6 | Valid (10/10) | **Missing** (0/10) | `26de55f8` |
| `InsertPeg` | `ip` | 10 | 10 / 10 / 10 / 10 | 0 | `1365734056`(easy):8, `2135389715`(med):1, `2082027877`(hard):1 | Valid (10/10) | **Missing** (0/10) | `5add3d90` |
| `MoveCube` | `mc` | 10 | 10 / 10* / 10* / 10 | 0 | `2026106945`(hook):7, `2026201903`(poke):1, `2026301906`(scoop):1*, `2026522092`(cue):1 | Valid (10/10) | **Missing** (0/10) | `513a6874` |
| `PatternLock` | `pl` | 10 | 8 / 8 / 8 / 8 | 0 | `1223285224`(easy):3, `1583389125`(med):3, `760060850`(hard):2 | Valid (8/8) | Full (8/8 in transcript) | `d31b2a0e` |
| `PickHighlight` | `ph` | 10 | 10 / 10 / 10 / 10 | 0 | `1115689320`(easy):3, `1794738199`(med):4, `1650955332`(hard):3 | Valid (10/10) | Full (10/10 in transcript) | `0b8e32b9` |
| `PickXtimes` | `px` | 10 | 6 / 6 / 6 / 6 | 0 | `2083218884`(easy):2, `1702144992`(med):3, `1646712862`(hard):1 | Valid (6/6) | **Partial** (3/6 pre-handoff missing) | `545c7892` |
| `RouteStick` | `rs` | 10 | 7 / 7 / 7 / 7 | 0 | `1882199712`(easy):3, `1178335854`(med):2, `1822726029`(hard):2 | Valid (7/7) | Full (7/7 in transcript) | `4fa00a5d` |
| `StopCube` | `sc` | 10 | 6 / 6 / 6 / 6 | 0 | `1085639442`(easy):2, `1705263663`(med):2, `1637987667`(hard):2 | Valid (6/6) | Full (6/6 in transcript) | `1e60a4ce` |
| `SwingXtimes` | `sx` | 10 | 7 / 7 / 7 / 7 | 0 | `1133203492`(easy):2, `1822653288`(med):2, `1369628921`(hard):3 | Valid (7/7) | Full (7/7 in transcript) | `1f76bb0a` |
| `VideoPlaceButton` | `vpb` | 10 | 8 / 8 / 8 / 8 | 0 | `1155046303`(easy):3, `1911834806`(med):3, `1073749011`(hard):2 | Valid (8/8) | Full (8/8 in transcript) | `e10fd669` |
| `VideoPlaceOrder` | `vpo` | 10 | 5 / 5 / 5 / 5 | 0 | `1834444142`(easy):2, `1775545447`(med):2, `2124331336`(hard):1 | Valid (5/5) | Full (5/5 in transcript) | `14d10e89` |
| `VideoRepick` | `vr` | 10 | 10 / 10 / 10 / 10 | 0 | `1470886341`(easy):3, `1284088509`(med):3, `1863484279`(hard):4 | Valid (10/10) | **Partial** (6/10 pre-handoff missing) | `39947d1b` |
| `VideoUnmask` | `vu` | 10 | 10 / 10 / 10 / 10 | 0 | `1656454887`(easy):3, `1751945273`(med):5, `1497627596`(hard):2 | Valid (10/10) | **Missing** (0/10) | `aa64a90f` |
| `VideoUnmaskSwap` | `vus` | 10 | 10 / 10 / 10 / 10 | 0 | `1243015950`(easy):3, `1900429819`(med):3, `1618074148`(hard):4 | Valid (10/10) | **Partial** (9/10 pre-handoff missing) | `07455d15` |
| **Total** | — | **160** | **129 / 129 / 129 / 129** | **0** | 50 released training seeds eligible (49 used; `MoveCube` `ball` seed unused) | **Valid (129/129)** | **71/129 in transcripts; 58/129 missing** | `687a755c` |

*\*`MoveCube` attempt #19 (`2026301906`, `scoop`) failed during `env.reset()` (`start_failed` in `starts.jsonl`, `ok=false` at `rpc_MoveCube.jsonl:7213`) and was properly counted as 1 of 10 starts in `attempts.sqlite3`.*

---

## 5. Notes

- `eval_800/dev3_<abbr>_test/summary.md` prose boilerplate still prints the legacy label `snapshot of [DEV_HOST]'s compass-hybrid-r10`, whereas the pinned attempt count (`[129]`, unchanged before and after testing) matches `compass2-clean-r10`.
- `MoveCube` tag `mc-c3-final` (`513a6874`, committed `2026-12-08T10:16:26Z`) includes three offline post-start commits (`66e20859`, `8c727970`, `513a6874`) made 9 minutes after `MoveCube`'s 10th start (`10:07:18Z`), well before the frozen test evaluation on `2026-12-10`; no 11th start occurred.
- `harness/agent_docs_manifest.sha256` pins `PLUS_README.md` and `plus_training_data_format.md` to official `robomme_benchmark` commit `dc88c0d89572` rather than current HEAD, reflecting the benchmark revision at study initialization (`benchmark_source.json` SHA-256 `b34d910c7a8a8153...`).
- `dev-logs-clean-r10-v1/README.md:15` accurately discloses the 4 missing laptop-completed task transcripts (`bus`, `ip`, `mc`, `vu`), but should also note that 3 resumed tasks (`px`, `vr`, `vus`) are missing their pre-handoff laptop transcripts covering 18 earlier starts.
- In `eval_800/`, 5 `MoveCube` test episodes (`ep 7, 21, 22, 27, 42`) encountered pre-action simulator-reset failures (`MoveCube recorded demonstration failed`) across 3 retries each and remained counted as `error` in the 800-episode denominator (`444/800 = 55.50%`).

</details>

## Citations

- Dai, Yinpei, et al. "RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies." *arXiv preprint arXiv:2603.04639*, 2026.
- Physical Intelligence. "$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization." *arXiv preprint arXiv:2504.16054*, 2025.
- Han, Xiaoshen, Jiahang Cao, Xinghang Li, Tao Kong, Hang Lai, and Weinan Zhang. "COMPASS: Bridging Agentic Reasoning and Dexterous Policies via Compiled Task Fields." *arXiv preprint arXiv:2611.37941*, 2026.

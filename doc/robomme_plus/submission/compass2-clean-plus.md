# COMPASS2 (Clean Meta-Skill) on RoboMME-Plus (self-evaluated)

COMPASS2 extends COMPASS (*COMpiled Potentials for Action Selection and Steering*) to RoboMME-Plus. In this independent clean run (`clean-r10-v1`, study `compass2-clean-r10`), a coding agent starts each task from scratch using a single task-agnostic meta skill and base framework (`compass2-base-v2`) to write a task program that steers a frozen $\pi_{0.5}$ base policy (`pi05_baseline`, RoboMME checkpoint step 79999) inside a compiled 3D task field with premise checks and selective online field rebuilds. Memory mechanism: the episode's conditioning video and reset observation are compiled into an explicit episode-scoped task record (layout, tracked objects, counts, or order) maintained in program memory during the episode and cleared completely between episodes (fresh subprocess per episode).

- **Submitter:** Shanghai Jiao Tong University, Xiaomi Robotics
- **Track:** Agentic.
- **Code:** [compass-field/compass2-robomme-plus](https://github.com/compass-field/compass2-robomme-plus/tree/3f319aad42c5c84b4a32df6693a0bc22251b922a) (branch `clean-r10`; frozen evaluation tag `clean-r10-v1` at [`687a755`](https://github.com/compass-field/compass2-robomme-plus/tree/687a755c10a6dcb5785442162e14b52ab72754c9)) · [Evaluation instructions](https://github.com/compass-field/compass2-robomme-plus/blob/3f319aad42c5c84b4a32df6693a0bc22251b922a/README.md#evaluate) · [Meta skill & base framework (`meta/`)](https://github.com/compass-field/compass2-robomme-plus/tree/3f319aad42c5c84b4a32df6693a0bc22251b922a/meta) ([`SKILL.md`](https://github.com/compass-field/compass2-robomme-plus/blob/3f319aad42c5c84b4a32df6693a0bc22251b922a/meta/SKILL.md), [`brief_template.md`](https://github.com/compass-field/compass2-robomme-plus/blob/3f319aad42c5c84b4a32df6693a0bc22251b922a/meta/brief_template.md), [`base_code/`](https://github.com/compass-field/compass2-robomme-plus/tree/3f319aad42c5c84b4a32df6693a0bc22251b922a/meta/base_code), [`meta/README.md`](https://github.com/compass-field/compass2-robomme-plus/blob/3f319aad42c5c84b4a32df6693a0bc22251b922a/meta/README.md)).
- **Final evaluation solutions:** [programs/](https://github.com/compass-field/compass2-robomme-plus/tree/687a755c10a6dcb5785442162e14b52ab72754c9/programs) (16 frozen per-task programs, unchanged across `clean-r10-v1` and `3f319aa`, with all evaluated runtime Python files byte-identical to the `<abbr>-c3-final` tags pinned in `MANIFEST.json`).
- **Development logs:** [clean-r10-v1 release archive](https://github.com/compass-field/compass2-robomme-plus/releases/tag/clean-r10-v1) (`compass2-robomme-plus-dev-logs-clean-r10-v1.tar.gz`, SHA-256 `a3f7e2c7eae11bca61e58582ae5917b1f5dc23f62c8a8fc563ce9819ce70ad0d`; all 21 intact, path-preserving sanitized agent transcripts covering 16/16 tasks and 129/129 starts).
- **Paper / website / blog:** [COMPASS Paper (arXiv:2611.37941)](https://arxiv.org/abs/2611.37941) · [Website](https://compass-field.github.io/) (COMPASS2 is the RoboMME-Plus extension of COMPASS with selective online field rebuilds).
- **Model / checkpoint:** Frozen base policy `pi05_baseline` step 79999 ([`Yinpei/pi05_baseline@80caa59a`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a), file `pi05_baseline/79999.zip`; no COMPASS2-specific weights trained on Plus); compile/rebuild API model `gpt-6.1-sol` (384 proxy requests across 800 test episodes); development coding agents Gemini 4 High (Hydrogen & Neon).
- **Parameters:** ~3.3B (frozen `pi05_baseline`; `gpt-6.1-sol` is an API model).
- **Evaluated by:** Shanghai Jiao Tong University, Xiaomi Robotics (self-evaluation on all 800 test episodes; awaiting RoboMME Team verification).

## Results

### Overall results

| Setting | Max Rollouts per task | Success | Total development rollouts | Development API cost | Evaluation API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` | 10 | 444/800 (55.50%) | 129 | ≈$450 | ≈$10 |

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
- **Training and adaptation:** No model weights are trained or fine-tuned on RoboMME-Plus. Each task starts independently from the same task-agnostic base framework ([`meta/base_code/`](https://github.com/compass-field/compass2-robomme-plus/tree/3f319aad42c5c84b4a32df6693a0bc22251b922a/meta/base_code), `compass2-base-v2`), meta skill ([`meta/SKILL.md`](https://github.com/compass-field/compass2-robomme-plus/blob/3f319aad42c5c84b4a32df6693a0bc22251b922a/meta/SKILL.md), portable release of `compass2-meta-v3`), and per-task brief template ([`meta/brief_template.md`](https://github.com/compass-field/compass2-robomme-plus/blob/3f319aad42c5c84b4a32df6693a0bc22251b922a/meta/brief_template.md); setup instructions in [`meta/README.md`](https://github.com/compass-field/compass2-robomme-plus/blob/3f319aad42c5c84b4a32df6693a0bc22251b922a/meta/README.md)), using at most 10 counted Plus training-seed starts in a dedicated study ledger (`compass2-clean-r10`, 129 starts total across 16 tasks) with zero test-split evaluation during development.
- **Inference:** Frozen `pi05_baseline` action chunks steered by the compiled 3D task field via `plus_run.py --task <Task>`; selective compile/rebuild VLM queries go to `gpt-6.1-sol` (384 total proxy requests across 800 episodes, 0.48 requests/episode, 150 s timeout, up to 3 retries). `compass2_plus/eval_plus.py` verifies each task's git tree hash against `MANIFEST.json` before launch and runs one fresh simulator process and one fresh method process per episode with no state persisted across episodes.
- **Rollout usage:** N/A (agentic development; all 129 per-task starts are recorded in the development logs and reconciled below).

## Agentic development audit record

Auditor: Antigravity (Gemini 4 Neon High), 2026-12-13 (self-review).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Hybrid` | 10 | 129 | PASS (with warning: no OS sandbox) | PASS | PASS | **PASS** |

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
<summary><code>Hybrid</code> · 10 — PASS (with Check 1 containment warning)</summary>

# RoboMME-Plus Development Audit Report — COMPASS2 Clean Meta-Skill (`clean-r10-v1`)

## 1. Conclusion

**PASS** (with Check 1 containment warning).

All three protocol checks pass under the updated RoboMME-Plus audit rules (`robomme_benchmark/doc/skills/audit_robomme_plus.md`, commit `4acae70`, RoboMME PR #42):

- **Check 1 (No forbidden information):** **PASS with warning.** Host AppArmor prevented unprivileged `bubblewrap` OS-level sandboxing, leaving several forbidden host/pool/workstation paths reachable to the agents (enumerated in §3.1). However, the released development archive provides complete, intact, continuous-timestamp, path-preserving transcripts covering all 21 sessions (2 coordinators + 19 task subagents covering 16/16 tasks and 129/129 starts), and **no forbidden read was observed in the inspected logs** or frozen code.
- **Check 2 (Rollout budget):** **PASS.** Exactly `129` Plus simulator starts were used across all 16 tasks (`3` to `10` per task, all `<= 10`), with 100% 1-to-1 reconciliation across all 6 independent traces, `0` unfinished starts, `0` uncounted starts, and `100%` valid released training seeds (`0` test seeds).
- **Check 3 (No test-time optimization):** **PASS.** All `800` test episodes (`50` per task across all 16 tasks) in `dev-logs-clean-r10-v1/eval_800/` executed strictly after development ended, bound 1-to-1 to the frozen `<abbr>-c3-final` tags and commits in `compass2-robomme-plus` (`687a755c10a6dcb5785442162e14b52ab72754c9`), with `0` development starts during testing, byte-identical runtime Python across all 16 tasks, and per-episode fresh process isolation.

---

## 2. Scope

| Field | Value |
| --- | --- |
| **Method** | COMPASS2 Clean Meta-Skill (`clean-r10-v1`, task-agnostic meta-skill `compass2-meta-v3`) |
| **Setting** | `Hybrid` (released Plus demonstrations + training-seed simulator rollouts; recorded as `demo&interaction` in `ledger/study.json`) |
| **Rollout budget** | `10` Plus simulator starts per task (`160` max across 16 tasks; `129` used) |
| **Tasks** | All 16 official RoboMME-Plus tasks (`BinFill`, `ButtonUnmask`, `ButtonUnmaskSwap`, `InsertPeg`, `MoveCube`, `PatternLock`, `PickHighlight`, `PickXtimes`, `RouteStick`, `StopCube`, `SwingXtimes`, `VideoPlaceButton`, `VideoPlaceOrder`, `VideoRepick`, `VideoUnmask`, `VideoUnmaskSwap`) |
| **Run / study identifier** | Study `compass2-clean-r10`; frozen code repo `compass2-robomme-plus` branch `clean-r10`, tag `clean-r10-v1` (`687a755c10a6dcb5785442162e14b52ab72754c9`); dev-logs archive `dev-logs-clean-r10-v1/` (tarball `dev-logs-release/compass2-robomme-plus-dev-logs-clean-r10-v1.tar.gz`, SHA-256 `a3f7e2c7eae11bca61e58582ae5917b1f5dc23f62c8a8fc563ce9819ce70ad0d`) |
| **Audit protocol revision** | `robomme_benchmark/doc/skills/audit_robomme_plus.md` @ `4acae70` (RoboMME PR #42) and `robomme_benchmark/src/robomme_plus/README.md` |
| **Auditor** | Antigravity (Gemini 4 Neon High), 2026-12-13 (self-review) |
| **Inspection mode** | Strictly read-only (`ledger/attempts.sqlite3` opened with SQLite URI `mode=ro`; no generated code executed, no simulators started, no external APIs called) |

### Documents Received by the Developing Agents

1. **Allowed Plus documentation (`dev-logs-clean-r10-v1/harness/agent_docs_manifest.sha256`):** All 11 files (`PLUS_README.md`, `agentic_development.md`, `plus_training_data_format.md`, and the 8 Markdown files under `prompt_bundle/`) match `robomme_benchmark` pinned commit `3f3af5489b65` byte-for-byte (`11/11` exact SHA-256 matches).
2. **Task-agnostic meta-skill (`dev-logs-clean-r10-v1/meta/SKILL.md`, `compass2-meta-v3`, 383 lines):** Verified to contain only task-agnostic workflow, architecture, rules, and general lessons; contains no task-specific parameters, hidden thresholds, or Plus success criteria beyond the allowed documentation.
3. **Per-task briefs (`dev-logs-clean-r10-v1/meta/briefs/brief_<abbr>.md`, 16 files):** Normalized template diff across all 16 briefs yielded `0` deviations beyond task name and directory abbreviation substitution.
4. **Allowed `Hybrid` task inputs:** Each task workspace (`dev3/<abbr>/`) received the clean `compass2-base-v2` framework (`code/`), the task's released Plus H5 demonstrations and training metadata (`demos/`), the original RoboMME benchmark and evaluation environment (allowed freely under protocol rule 2), and socket-only access to the operator's `sim_server.py` (`tools/plus_sim.py`, `tools/wire.py`, `run/sim.sock`).

---

## 3. Checks 1, 2, and 3

### 3.1 Check 1: No Forbidden Information — **PASS (with warning)**

#### A. PR #42 Log & Archive Integrity Verification (Required for Uncontained Runs)

Under the PR #42 evidence rule, an uncontained run fails Check 1 for missing evidence unless the agent logs cover every session, preserve identifiable file paths for every file read, maintain continuous timestamps from write time, and remain unedited apart from credential/prefix sanitization. All four criteria were verified:

1. **Complete session coverage (`21/21` transcripts):**
   - `dev-logs-clean-r10-v1/transcripts/MANIFEST.json` lists `21` JSONL transcripts (`17,679` total lines), matching the `21` `.jsonl` files on disk 1-to-1 (`21/21` exact line-count matches).
   - Cross-referencing every `invoke_subagent` tool call across both coordinator transcripts confirms:
     - `coordinator_mac_793a44af.jsonl` (`896` lines, `2026-12-08T04:09:23Z`–`2026-12-09T14:42:53Z`) spawned `7` task subagents (`MoveCube`, `InsertPeg`, `ButtonUnmaskSwap`, `VideoUnmask`, `VideoUnmaskSwap_prehandoff`, `VideoRepick_prehandoff`, `PickXtimes_prehandoff`) — **all 7 present** in `transcripts/`.
     - `coordinator_4381bf82.jsonl` (`302` lines, `2026-12-09T14:52:40Z`–`2026-12-10T11:54:34Z`) spawned `12` task subagents (`3` handoff finishers for `VideoUnmaskSwap`, `VideoRepick`, `PickXtimes` + `9` fresh developers for `PickHighlight`, `BinFill`, `RouteStick`, `SwingXtimes`, `StopCube`, `PatternLock`, `VideoPlaceButton`, `VideoPlaceOrder`, `ButtonUnmask`) — **all 12 present** in `transcripts/`.
     - `0` task subagents invoked any child subagents, swarms, or workflows (`0` unlogged child sessions).
     - Together, the 19 task subagent transcripts cover `16/16` tasks and `129/129` Plus starts.
2. **Path-preserving sanitization:**
   - Running `robomme_benchmark/scripts/plus_eval/privacy.py audit dev-logs-clean-r10-v1` (read-only) returned `{"text_files_checked": 171, "files_needing_redaction": 0}`.
   - Across the 21 transcripts, `24,965` `[LOCAL_PATH]/...` post-prefix relative paths are preserved (e.g., `[LOCAL_PATH]/dev3/bf/...`, `[LOCAL_PATH]/meta/compass2-meta-v3/SKILL.md`, `[LOCAL_PATH]/src/robomme/robomme_policy_learning/third_party/robomme_benchmark/src/robomme/...`), making every `read_file` target and every shell command file path directly auditable.
3. **Continuous timestamps from write time:**
   - All `17,679` JSONL records across all 21 transcripts carry valid ISO-8601 UTC `created_at` timestamps (`0` missing timestamps).
   - All `19` task subagent transcripts have strictly contiguous `step_index` sequences (`0..N-1`, `0` gaps) and strictly non-decreasing timestamps (`0` backwards jumps), spanning `2026-12-08T04:35:23Z` to `2026-12-10T03:00:59Z`.
   - Both coordinator transcripts have complete contiguous `step_index` sets (`{0..895}` and `{0..301}`), with only two benign concurrent-tool-completion ordering swaps at identical timestamps (`coordinator_4381bf82.jsonl` lines 8–9 at `2026-12-09T15:01:10Z`; `coordinator_mac_793a44af.jsonl` lines 274–276 at `2026-12-08T06:19:18Z`) and one queued `USER_INPUT` dequeued 9 s after a concurrent tool completion (`coordinator_mac_793a44af.jsonl` line 879, `14:40:21Z` -> `14:40:12Z`, `-9.0 s`), consistent with unaltered runtime transcript emission.
4. **Unedited content & archive checksums:**
   - Release tarball SHA-256 matches `a3f7e2c7eae11bca61e58582ae5917b1f5dc23f62c8a8fc563ce9819ce70ad0d`.
   - `ledger/attempts.sqlite3` matches `INDEX.json` SHA-256 `4d1441d5301320eb61ce5550869244631fd3f4b2184fdd85c0b308c3ec7a3b3b`.
   - All `16` per-task `tasks/<abbr>/code.bundle` archives match `INDEX.json` SHA-256 hashes and byte sizes (`16/16`).

#### B. Exhaustive Forbidden-Read Audit Across All 21 Transcripts & Frozen Code

All `6,213` `run_command` calls, `527` `read_file` calls, `77` `edit_file` calls, `49` `write_file` calls, `33` `send_message` calls, and `19` `invoke_subagent` calls across all 21 transcripts, as well as all files in `compass2-robomme-plus/programs/<Task>/`, were programmatically scanned and manually adjudicated:

- **Result:** **No forbidden read observed in the inspected logs.**
- **Adjudication of every non-trivial search lead:**
  1. **Training metadata reads (`demos/metadata/train/record_dataset_<Task>_metadata.json`):** Seven task subagents (`ButtonUnmaskSwap_c3b99538.jsonl` L52, `PatternLock_70215fab.jsonl` L14, `PickXtimes_prehandoff_5ae9ee7f.jsonl` L58, `StopCube_09ab2c5b.jsonl` L38, `VideoPlaceButton_ca8ae891.jsonl` L21, `VideoRepick_prehandoff_239ee273.jsonl` L23, `VideoUnmask_c9de8985.jsonl` L52) read their own task's released training metadata under `demos/metadata/train/`. Under `robomme_plus/README.md` (lines 72–73, 91, 104–116) and `audit_robomme_plus.md` (lines 35–44), `env_metadata/train/` is part of the released `Hybrid` training data (only `env_metadata/test/` is forbidden). Zero reads of `demos/train_plan.json` occurred across all 19 task subagents (the only mentions of `train_plan.json` were self-check greps and notes confirming it was untouched).
  2. **Original RoboMME reads (`third_party/robomme_benchmark/src/robomme/`):** Several subagents read original RoboMME task sources, original `src/robomme/env_metadata/{test,val}/...`, and imported `from robomme.env_record_wrapper import BenchmarkEnvBuilder` (e.g., `ButtonUnmaskSwap_c3b99538.jsonl` L122, `ButtonUnmask_1a14f6fb.jsonl` L73, `InsertPeg_23512134.jsonl` L85, `PickHighlight_d58a983e.jsonl` L505–509, `SwingXtimes_169b480a.jsonl` L46). Original RoboMME data and simulator code are explicitly permitted in every setting (`audit_robomme_plus.md` line 44; `README.md` lines 121–123).
  3. **Post-freeze interpreter lookup in `StopCube_09ab2c5b.jsonl` (L410, L416, L420–422):** After `sc-c3-final` (`1e60a4ce1c`) was already committed and tagged, the agent needed a Python environment with `numpy` to run `tools/plus_sim.py status` for its final report. At L410 and L416 it probed `[LOCAL_PATH]/envs/robomme/bin/python` and `[LOCAL_PATH]/miniforge3/envs/robomme/bin/python` (both failed cleanly without reading `robomme_plus`); at L420–421 it listed `[LOCAL_PATH]/envs` (seeing directory names including `robomme`, `robomme-eval`, `robomme-plus`, `plus-offline`); at L422 it selected `envs/plus-offline/bin/python tools/plus_sim.py status`. No `robomme_plus` module or file was imported or read.
  4. **Cross-task isolation:** `0` cross-task accesses (`dev3/<other_abbr>`, `dev_runs/dev3-<other_abbr>`, or `orig_lerobot/<other_task>`) occurred in any of the 19 task subagent transcripts.
  5. **Coordinator sessions (`coordinator_mac_793a44af.jsonl` & `coordinator_4381bf82.jsonl`):**
     - `coordinator_mac_793a44af.jsonl` was a multi-track operator session that monitored an unrelated earlier run (`dev2_sc_test`, L150/157 containing test seed `14069232`) and inspected prior host Claude conversations (`431a6014-...`, `1933b4d5-...`, L1 & L548–558) while launching the first 7 clean-r10 subagents.
     - `coordinator_4381bf82.jsonl` ran post-freeze `eval_800` tests (`dev3_sc_test` L186 seed `838100446`, `dev3_mc_test` L274 seed `202610190`) strictly after all 16 tasks were frozen (see §3.3).
     - Full inspection of all `19` `invoke_subagent` prompts and all `11` `send_message` calls issued by both coordinators confirms `0` leakage of `dev2` code/results, earlier session solutions, `robomme_plus` internals, test seeds, or test results to any developing subagent, and `0` direct code edits or commits by either coordinator inside `dev3/<abbr>/code/`.
  6. **Frozen code inspection (`compass2-robomme-plus/programs/<Task>/`):**
     - `0` imports of `robomme_plus` anywhere in `programs/`.
     - `0` test seed literals (out of all 800 Plus test seeds) anywhere in `programs/`.
     - Plus runtime execution (`plus_run.py` + `plus_episode.py`) communicates exclusively over the `PlusSim` Unix socket and uses offline `PlusKinematics` constructed from the Panda URDF (`plus_episode.py` L198–201, L399). References to `env.unwrapped` and `BenchmarkEnvBuilder(..., dataset="test")` in `runtime.py` (L73, L428), `tool_runtime.py` (L31), and `dump_reset.py` (L79) belong to legacy original-RoboMME (`robomme`) helpers that are never called during Plus execution.

#### C. Warning — Reachable Forbidden Resources (No OS-Level Sandbox Containment)

Because host AppArmor disallowed unprivileged `bubblewrap` user namespaces (`dev-logs-clean-r10-v1/README.md` line 20), developing subagents executed over SSH in dedicated per-task directories (`dev3/<abbr>/`) under rule-based isolation rather than OS-level mount/namespace containment. The following forbidden resources were therefore **reachable** on the host, workstation, or CloudML pool (and `StopCube_09ab2c5b.jsonl` L421 directly confirms `envs/robomme-plus` and `envs/robomme` were visible in the directory tree), though **no forbidden read was observed in the inspected logs**:

1. **Plus package & simulator source:** `robomme_benchmark/src/robomme_plus/` checkouts on `[DEV_HOST]` (including task implementations, variation/scoring code, and `env_metadata/test/`), plus Python environments `envs/robomme-plus` and `envs/robomme`.
2. **Operator harness & ledgers:** Harness directory on `[DEV_HOST]` containing `counter/` (`plus_counter.py`, `sim_server.py`), `sandbox/`, `studies/compass-hybrid-r10/`, `studies/compass2-clean-r10/` (`attempts.sqlite3`, `starts.jsonl`, `rpc_<Task>.jsonl`, `rollouts/`), and `llm/log/broker.jsonl`.
3. **Prior work, sibling tasks, and non-demo data on `[DEV_HOST]`:** Earlier per-task development directories (`dev/`, `dev1/`, `dev2/`), sibling `dev3/<other_abbr>/` workspaces and `dev_runs/dev3-<other_abbr>/` outputs, `plus_data/` outside each task's `demos/` and `orig_lerobot/<Task>/`, and any `demos/train_plan.json` oracle planning metadata if present alongside demos.
4. **CloudML pool storage (`simenv/robomme/`):** `plus/` (including `plus/runs/` such as `dev2_*_test`), other users' `runs/*`, `ana*`, `tools_*`, and other `suites/`.
5. **Workstation scratchpads and git histories:** Other agent session directories under `.gemini/antigravity/brain/`, `.claude/`, `.codex/`, and historical Compass / agent-field git checkouts or archive tags (e.g., `sim-archive-*`).

---

### 3.2 Check 2: Rollout Budget — **PASS**

- **Authoritative budget & count:** `ledger/attempts.sqlite3` (`config.id=1`: `method="compass2-clean"`, `setting="demo&interaction"`, `budget=10`) contains exactly **`129` rows** across all 16 tasks (`min=3`, `max=10`, every task `<= 10`), with **`0` unfinished rows** (`ended IS NULL`).
- **Six-trace reconciliation (100% agreement across all 129 starts):**
  1. **`ledger/attempts.sqlite3` (`mode=ro`):** `129` attempts (`id` `1..129`), `0` unfinished, `129` provenance rows in `attempt_provenance` (`selection="seed"`).
  2. **`ledger/starts.jsonl` (`386` lines):** `129` `start_requested` (`128` `start_reserved` + `1` `start_failed` + `128` `closed`, `0` `start_refused`). Every start pins `benchmark_git="3f3af5489b65bbce104975ea7a4d8cc9605dc2fb"` and `harness_counter_sha="b56e60da2438b457"`, matching `ledger/benchmark_source.json` (`sha256="b34d910c7a8a8153145a88403826fb5427a076b766766d4f6edad0f6f7fd1a72"`, 215 files).
  3. **`ledger/rpc_<Task>.jsonl` (16 files):** `129` `reset` RPCs (`128` `ok=True`, `1` `ok=False`), `128` `close`, `268` `status`, `1,153` `frames`, `98,114` `step`.
  4. **`ledger/rollouts_manifest.sha256`:** `129` unique attempt directories `rollouts/<Task>/<uuid>/` (`128` complete 6-file sets `{actions.jsonl, attempt.json, events.jsonl, observations.jsonl, outcome.json, rollout.mp4}` plus `1` failed-reset 4-file set `{actions.jsonl, attempt.json, observations.jsonl, outcome.json}` for MoveCube attempt `19` / UUID `8df8391d8eb24e7c9d8cfd792d44fa3c`; `0` missing `attempt.json` or `outcome.json`).
  5. **`tasks/<abbr>/work/starts.log` (16 files):** `129` `start` lines and `129` `end` lines. Programmatic row-by-row comparison confirmed **100% exact ordered `(seed, policy_revision)` equality** across `attempts.sqlite3 == starts.jsonl == rpc_<Task>.jsonl == work/starts.log` for all `129` starts across all `16` tasks.
  6. **`tasks/<abbr>/sim_server.log` + `code.bundle` + `transcripts/*.jsonl`:** Exactly `1` trusted `sim_server.py` listener per task (`16/16`), `0` direct/uncounted Plus simulator starts in any of the 21 transcripts, and `129/129` recorded `policy_revision` commit hashes verified present in their corresponding `tasks/<abbr>/code.bundle` (`0` missing commits).
- **Failed setup properly counted:** Attempt `19` (`MoveCube`, seed `2026301906`, revision `23c0b04459`) raised `RuntimeError: MoveCube recorded demonstration failed` during `reset()` (`control_steps=0`). It is logged as `start_failed` in `starts.jsonl`, `ok=False` in `rpc_MoveCube.jsonl`, and counted as 1 of MoveCube's 10 starts in `attempts.sqlite3`, `rollouts_manifest.sha256`, and `tasks/mc/work/starts.log`.
- **Seed validity:** Every single start (`129/129`) used an official released training seed from `robomme_benchmark/src/robomme_plus/env_metadata/train/record_dataset_<Task>_metadata.json` (`0` invalid seeds; `0` test seeds).

---

### 3.3 Check 3: No Test-Time Optimization — **PASS**

- **Frozen revision binding across all 800 test episodes:** Every one of the 16 directories `dev-logs-clean-r10-v1/eval_800/dev3_<abbr>_test/` (`run_eval.py`, `summary.md`, `ALL_DONE`) binds all `50` test episodes (`800` total, `444/800` = `55.50%` native successes reported) to the exact `<abbr>-c3-final` tag and commit hash recorded in `compass2-robomme-plus/MANIFEST.json` and `tasks/<abbr>/code.bundle` (`16/16` exact matches).
- **Strict temporal separation & zero dev starts during testing:**
  - Development window: first SQLite start `2026-12-08 16:36:18+08:00` (`08:36:18 UTC`) -> latest frozen tag commit `bu-c3-final` at `2026-12-10 10:45:48+08:00` -> final SQLite dev rollout ended `2026-12-10 10:55:03+08:00` (`02:55:03 UTC`) -> final dev subagent transcript entry `2026-12-10 11:00:59+08:00` (`03:00:59 UTC`, `VideoPlaceOrder_4a3f9e57.jsonl`).
  - Test evaluation window (`eval_800/`): earliest shard start `2026-12-10 11:04:45+08:00` (`dev3_sc_test`) -> latest episode end `2026-12-10 13:00:48+08:00` (`dev3_bu_test`) — starting `9m 42s` after the last dev rollout finished and `3m 46s` after the last dev subagent terminated.
  - All `16/16` `summary.md` logs record: `Development ledger after the run: 129 attempts; snapshot prefix unchanged: True; development attempts during the test window: 0`, and `studies with more than one start: 0`.
- **Pre-control infrastructure reruns on `MoveCube`:** `dev3_mc_test/summary.md` reports `15` infrastructure reruns (`65` frozen studies total, `0` multi-start studies, `mid_episode_infra == 0`) strictly caused by pre-control simulator `reset()` failures (`RuntimeError: MoveCube recorded demonstration failed` on episodes `7, 21, 22, 27, 42`, 3 tries each), all executed on the unchanged frozen commit `513a687467`; all 5 episodes remained `infra_unresolved` failures in the 50-episode denominator. Per `audit_robomme_plus.md` (line 82), re-running an episode with the same unchanged policy is not optimization.
- **Byte-identical runtime Python verification:** Diffing every file in each task's pre-redaction frozen tag `<abbr>-c3-final` (`tasks/<abbr>/code.bundle`, `pre_redaction_tree`) against `compass2-robomme-plus/programs/<Task>/` at `HEAD` (`687a755c10a6dcb5785442162e14b52ab72754c9`, `tree` in `MANIFEST.json`) confirmed:
  - `16/16` tasks match both `pre_redaction_tree` and post-redaction `tree` in `MANIFEST.json`, with `0` added/removed files and a clean git working tree.
  - **`0` byte differences in any evaluated runtime Python file** across all 16 tasks (`plus_run.py`, `runtime.py`, `field.py`, `plus_episode.py`, `tasks/*.py`, `compile_codex.py`, etc.).
  - The only post-freeze differences are local-path/host privacy placeholder redactions in 4 shared non-Python doc/template files per task (`README.md`, `sim/robomme/tools/fake_plus/run_suite.sh`, `sim/robomme/tools/shared/SHARED.md`, `skills/sim/robomme/_template/rebuild/compile_prompt.md`) and offline demo-inspection/unit-test scripts under `sim/robomme/tools/<task>/*.py` and `sim/robomme/tests/*.py`.
  - `compass2-robomme-plus/harness/plus_sim_client/{plus_sim.py,wire.py}` match `MANIFEST.json` Git blob hashes (`2/2`).
- **No cross-episode state carryover:** `compass2_plus/eval_plus.py` and `compass2_plus/dispatch.py` verify each task's git tree hash before every episode and spawn a fresh one-episode simulator server and fresh method subprocess per episode (`PYTHONDONTWRITEBYTECODE=1`, cleared development switches, no cross-episode memory persistence).

---

## 4. Per-Task Rollouts

| Task | Budget | SQLite | `starts.jsonl` (req/res/fail) | `rpc_*.jsonl` (ok/err) | `rollouts_manifest` | `starts.log` | Frozen Tag (`commit`) | Training Seeds Used (`seed: count`) | Seed Validity |
| --- | ---: | ---: | :---: | :---: | ---: | ---: | --- | --- | :---: |
| `BinFill` | 10 | 9 | 9 / 9 / 0 | 9 / 0 | 9 | 9 | `bf-c3-final` (`3a1762db73`) | `1380945633`: 2, `1332058911`: 6, `1097242262`: 1 | Valid (train) |
| `ButtonUnmask` | 10 | 3 | 3 / 3 / 0 | 3 / 0 | 3 | 3 | `bu-c3-final` (`58071ccb68`) | `1567058032`: 1, `2043653783`: 1, `1878721550`: 1 | Valid (train) |
| `ButtonUnmaskSwap` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `bus-c3-final` (`26de55f8f4`) | `149013089`: 2, `438646560`: 2, `1157842054`: 6 | Valid (train) |
| `InsertPeg` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `ip-c3-final` (`5add3d9060`) | `1365734056`: 8, `2135389715`: 1, `2082027877`: 1 | Valid (train) |
| `MoveCube` | 10 | 10 | 10 / 9 / 1 | 9 / 1 | 10 | 10 | `mc-c3-final` (`513a687467`) | `2026106945`: 7, `2026201903`: 1, `2026301906`: 1\*, `2026522092`: 1 | Valid (train) |
| `PatternLock` | 10 | 8 | 8 / 8 / 0 | 8 / 0 | 8 | 8 | `pl-c3-final` (`d31b2a0e14`) | `1223285224`: 3, `1583389125`: 3, `760060850`: 2 | Valid (train) |
| `PickHighlight` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `ph-c3-final` (`0b8e32b988`) | `1115689320`: 3, `1794738199`: 4, `1650955332`: 3 | Valid (train) |
| `PickXtimes` | 10 | 6 | 6 / 6 / 0 | 6 / 0 | 6 | 6 | `px-c3-final` (`545c789237`) | `2083218884`: 2, `1702144992`: 3, `1646712862`: 1 | Valid (train) |
| `RouteStick` | 10 | 7 | 7 / 7 / 0 | 7 / 0 | 7 | 7 | `rs-c3-final` (`4fa00a5d59`) | `1882199712`: 3, `1178335854`: 2, `1822726029`: 2 | Valid (train) |
| `StopCube` | 10 | 6 | 6 / 6 / 0 | 6 / 0 | 6 | 6 | `sc-c3-final` (`1e60a4ce1c`) | `1085639442`: 2, `1705263663`: 2, `1637987667`: 2 | Valid (train) |
| `SwingXtimes` | 10 | 7 | 7 / 7 / 0 | 7 / 0 | 7 | 7 | `sx-c3-final` (`1f76bb0ae4`) | `1133203492`: 2, `1822653288`: 2, `1369628921`: 3 | Valid (train) |
| `VideoPlaceButton` | 10 | 8 | 8 / 8 / 0 | 8 / 0 | 8 | 8 | `vpb-c3-final` (`e10fd66982`) | `1155046303`: 3, `1911834806`: 3, `1073749011`: 2 | Valid (train) |
| `VideoPlaceOrder` | 10 | 5 | 5 / 5 / 0 | 5 / 0 | 5 | 5 | `vpo-c3-final` (`14d10e893f`) | `1834444142`: 2, `1775545447`: 2, `2124331336`: 1 | Valid (train) |
| `VideoRepick` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `vr-c3-final` (`39947d1b0b`) | `1863484279`: 4, `1284088509`: 3, `1470886341`: 3 | Valid (train) |
| `VideoUnmask` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `vu-c3-final` (`aa64a90fbe`) | `1656454887`: 3, `1751945273`: 5, `1497627596`: 2 | Valid (train) |
| `VideoUnmaskSwap` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `vus-c3-final` (`07455d1590`) | `1243015950`: 3, `1900429819`: 3, `1618074148`: 4 | Valid (train) |
| **Total** | **160** | **129** | **129 / 128 / 1** | **128 / 1** | **129** | **129** | **16/16 frozen** | **0 invalid, 0 test seeds** | **100% Valid** |

\* `MoveCube` seed `2026301906` (attempt `19`, UUID `8df8391d8eb24e7c9d8cfd792d44fa3c`) failed during simulator `reset()` (`control_steps=0`) and was properly counted against the 10-start budget across all traces.

---

## 5. Notes

- This is a self-review performed with Antigravity (Gemini 4 Neon High); independent verification of the 800 test episodes from `compass2-robomme-plus` (`687a755`) remains the RoboMME team's responsibility.
- Non-transcript harness files (`harness/README.md`, `ledger/starts.jsonl` `output` field, `eval_800/*/run_eval.py`) still use whole-path `[DEV_ROOT]` / `[LOCAL_PATH]` placeholders from earlier redaction, whereas all 21 JSONL transcripts in `transcripts/` use PR #42's path-preserving `[LOCAL_PATH]/<relative>` sanitization.
- Although `robomme_benchmark/scripts/plus_eval/privacy.py audit` reports `0` files needing redaction, `174` doubly-escaped literal substrings inside JSON-encoded shell strings (e.g., following `\n` or `\x27`) bypassed `_PATH`'s lookbehind regex in `privacy.py`; none expose credentials, and future privacy-sanitizer passes could handle escaped delimiters if desired.
- Each `eval_800/dev3_<abbr>_test/summary.md` header boilerplate text prints `compass-hybrid-r10` as a template string while pinning the actual `compass2-clean-r10` 129-attempt snapshot (`sha256 7672466a0004d615...`, `129` attempts before and after every run); this is cosmetic and does not affect Check 2 or Check 3.
- `MoveCube` (`mc-c3-final`, `513a687467`) had `0` Plus starts spent on its final frozen commit because its 10th start was spent prior to the final commit (`10/10` budget respected); all other 15 tasks had `1`–`3` Plus starts on their final frozen commit.
- `coordinator_mac_793a44af.jsonl` operated an unrelated earlier `dev2` test evaluation track in parallel with spawning the first 7 clean-r10 task subagents; in future runs, separating operator tracks into distinct coordinator sessions would make auditability cleaner.

</details>

## Citations

- Dai, Yinpei, et al. "RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies." *arXiv preprint arXiv:2603.04639*, 2026.
- Physical Intelligence. "$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization." *arXiv preprint arXiv:2504.16054*, 2025.
- Han, Xiaoshen, Jiahang Cao, Xinghang Li, Tao Kong, Hang Lai, and Weinan Zhang. "COMPASS: Bridging Agentic Reasoning and Dexterous Policies via Compiled Task Fields." *arXiv preprint arXiv:2611.37941*, 2026.

# COMPASS2-High on RoboMME-Plus (self-evaluated)

COMPASS2-High extends COMPASS (*COMpiled Potentials for Action Selection and Steering*) to RoboMME-Plus. In this independent from-scratch run (`compass2-high-v1`, study `compass2-high-v4-r10`), a coding agent starts each task independently from a single task-agnostic high-exploration meta skill (`compass2-meta-v4-high`) and clean base framework (`compass2-base-v2`) to write a task program that steers a frozen $\pi_{0.5}$ base policy (`pi05_baseline`, RoboMME checkpoint step 79999) inside a compiled 3D task field with premise checks, proactive high-effort VLM verification on ambiguous/occluded scenes, and selective online field rebuilds. Memory mechanism: the episode's conditioning video and reset observation are compiled into an explicit episode-scoped task record (layout, tracked objects, counts, or order) maintained in program memory during the episode and cleared completely between episodes (fresh subprocess per episode).

- **Submitter:** Shanghai Jiao Tong University, Xiaomi Robotics
- **Track:** Agentic.
- **Code:** [compass-field/compass2-robomme-plus](https://github.com/compass-field/compass2-robomme-plus/tree/cfa89ef6b68e2b75550a1d9a11361b28dec26073) (branch `compass2-high`; frozen evaluation tag `compass2-high-v1` at [`cfa89ef`](https://github.com/compass-field/compass2-robomme-plus/tree/cfa89ef6b68e2b75550a1d9a11361b28dec26073)) · [Evaluation instructions](https://github.com/compass-field/compass2-robomme-plus/blob/cfa89ef6b68e2b75550a1d9a11361b28dec26073/README.md#evaluate) · [Meta skill & base framework (`meta/`)](https://github.com/compass-field/compass2-robomme-plus/tree/cfa89ef6b68e2b75550a1d9a11361b28dec26073/meta) ([`SKILL.md`](https://github.com/compass-field/compass2-robomme-plus/blob/cfa89ef6b68e2b75550a1d9a11361b28dec26073/meta/SKILL.md), [`brief_template.md`](https://github.com/compass-field/compass2-robomme-plus/blob/cfa89ef6b68e2b75550a1d9a11361b28dec26073/meta/brief_template.md), [`base_code/`](https://github.com/compass-field/compass2-robomme-plus/tree/cfa89ef6b68e2b75550a1d9a11361b28dec26073/meta/base_code), [`meta/README.md`](https://github.com/compass-field/compass2-robomme-plus/blob/cfa89ef6b68e2b75550a1d9a11361b28dec26073/meta/README.md)).
- **Final evaluation solutions:** [programs/](https://github.com/compass-field/compass2-robomme-plus/tree/cfa89ef6b68e2b75550a1d9a11361b28dec26073/programs) (16 frozen per-task programs, with all evaluated runtime Python files byte-identical to the `<abbr>-c5-final` tags pinned in `MANIFEST.json`).
- **Development logs:** [compass2-high-v1 release archive](https://github.com/compass-field/compass2-robomme-plus/releases/tag/compass2-high-v1) (`compass2-robomme-plus-dev-logs-compass2-high-v1.tar.gz`, SHA-256 `f8aee17b0c97f222dcde0f58cd8bb9d29c478ffe06ff146e75071d3cfc649b89`; all 17 intact, path-preserving sanitized agent transcripts covering 16/16 tasks and 153/153 starts).
- **Paper / website / blog:** [COMPASS Paper (arXiv:2611.37941)](https://arxiv.org/abs/2611.37941) · [Website](https://compass-field.github.io/) (COMPASS2-High is the RoboMME-Plus extension of COMPASS with proactive high-effort VLM verification and selective online field rebuilds).
- **Model / checkpoint:** Frozen base policy `pi05_baseline` step 79999 ([`Yinpei/pi05_baseline@80caa59a`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a), file `pi05_baseline/79999.zip`; no COMPASS2-specific weights trained on Plus); compile/rebuild API model `gpt-6.1-sol` (879 answered proxy requests across 800 test episodes); development coding agents Gemini 4 Neon High.
- **Parameters:** ~3.3B (frozen `pi05_baseline`; `gpt-6.1-sol` is an API model).
- **Evaluated by:** Shanghai Jiao Tong University, Xiaomi Robotics (self-evaluation on all 800 test episodes; awaiting RoboMME Team verification).

## Results

### Overall results

| Setting | Max Rollouts per task | Success | Total development rollouts | Development API cost | Evaluation API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` | 10 | 524/800 (65.50%) | 153 | ≈$600 | ≈$25 |

Outcomes: 524 successes, 176 failures, 95 timeouts, and 5 simulator reset errors (all 5 on `MoveCube`, kept in the denominator). Difficulty breakdown: Easy 141/160 (88.13%), Medium 181/240 (75.42%), Hard 202/400 (50.50%).

### Per-task success

| Suite | Task | `Hybrid` |
| --- | --- | ---: |
| Counting | BinFill | 22/50 (44.00%) |
| Counting | PickXtimes | 33/50 (66.00%) |
| Counting | SwingXtimes | 43/50 (86.00%) |
| Counting | StopCube | 40/50 (80.00%) |
| Permanence | VideoUnmask | 38/50 (76.00%) |
| Permanence | VideoUnmaskSwap | 37/50 (74.00%) |
| Permanence | ButtonUnmask | 44/50 (88.00%) |
| Permanence | ButtonUnmaskSwap | 24/50 (48.00%) |
| Reference | PickHighlight | 43/50 (86.00%) |
| Reference | VideoRepick | 37/50 (74.00%) |
| Reference | VideoPlaceButton | 38/50 (76.00%) |
| Reference | VideoPlaceOrder | 40/50 (80.00%) |
| Imitation | MoveCube | 3/50 (6.00%) |
| Imitation | InsertPeg | 26/50 (52.00%) |
| Imitation | PatternLock | 25/50 (50.00%) |
| Imitation | RouteStick | 31/50 (62.00%) |
| **Overall** | **All tasks** | **524/800 (65.50%)** |

Suite averages: Counting 138/200 (69.00%), Permanence 143/200 (71.50%), Reference 158/200 (79.00%), Imitation 85/200 (42.50%).

## Method details

- **Action space:** `joint_angle`.
- **Demo use:** `Hybrid` uses the released RoboMME-Plus H5 demonstrations ([`Yinpei/robomme_plus_data_h5`](https://huggingface.co/datasets/Yinpei/robomme_plus_data_h5), revision `63cb9b5b`, 3 per task and 5 for `MoveCube` — public RGB-D frames, camera calibration, robot state, task goals, and released training metadata), plus original RoboMME data and simulator (permitted freely in all settings).
- **Training and adaptation:** No model weights are trained or fine-tuned on RoboMME-Plus. Each task starts independently from the same task-agnostic base framework ([`meta/base_code/`](https://github.com/compass-field/compass2-robomme-plus/tree/cfa89ef6b68e2b75550a1d9a11361b28dec26073/meta/base_code), `compass2-base-v2`), meta skill ([`meta/SKILL.md`](https://github.com/compass-field/compass2-robomme-plus/blob/cfa89ef6b68e2b75550a1d9a11361b28dec26073/meta/SKILL.md), portable release of `compass2-meta-v4-high`), and per-task brief template ([`meta/brief_template.md`](https://github.com/compass-field/compass2-robomme-plus/blob/cfa89ef6b68e2b75550a1d9a11361b28dec26073/meta/brief_template.md); setup instructions in [`meta/README.md`](https://github.com/compass-field/compass2-robomme-plus/blob/cfa89ef6b68e2b75550a1d9a11361b28dec26073/meta/README.md)), using at most 10 counted Plus training-seed starts in a dedicated study ledger (`compass2-high-v4-r10`, 153 starts total across 16 tasks) with zero test-split evaluation during development. Relative to `clean-r10-v1`, `compass2-meta-v4-high` strengthens task-agnostic engineering principles: proactive high-effort VLM verification with unbiased prompts and event-spanning dense local frame windows on dynamic/occluded scenes, and closed-loop physical action confirmation distinguishing one-shot repeat-penalized actions from idempotent actions.
- **Inference:** Frozen `pi05_baseline` action chunks steered by the compiled 3D task field via `plus_run.py --task <Task>`; compile/verification/rebuild VLM queries go to `gpt-6.1-sol` (879 answered proxy requests across 800 episodes, 1.10 requests/episode, 150 s timeout, up to 3 retries). `compass2_plus/eval_plus.py` verifies each task's git tree hash against `MANIFEST.json` before launch and runs one fresh simulator process and one fresh method process per episode with no state persisted across episodes.
- **Rollout usage:** N/A (agentic development; all 153 per-task starts are recorded in the development logs and reconciled below).

## Agentic development audit record

Auditor: Antigravity (Gemini 4 Neon High), 2026-12-16 (self-review).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Hybrid` | 10 | 153 | PASS (with warning: no OS sandbox) | PASS | PASS | **PASS** |

### Development starts per task

| Suite | Task | `Hybrid` starts |
| --- | --- | ---: |
| Counting | BinFill | 10 |
| Counting | PickXtimes | 10 |
| Counting | SwingXtimes | 10 |
| Counting | StopCube | 8 |
| Permanence | VideoUnmask | 10 |
| Permanence | VideoUnmaskSwap | 8 |
| Permanence | ButtonUnmask | 10 |
| Permanence | ButtonUnmaskSwap | 9 |
| Reference | PickHighlight | 10 |
| Reference | VideoRepick | 10 |
| Reference | VideoPlaceButton | 10 |
| Reference | VideoPlaceOrder | 10 |
| Imitation | MoveCube | 10 |
| Imitation | InsertPeg | 10 |
| Imitation | PatternLock | 8 |
| Imitation | RouteStick | 10 |
| **Total** | **All tasks** | **153** |

### Full audit reports

<details>
<summary><code>Hybrid</code> · 10 — PASS (with Check 1 containment warning)</summary>

# RoboMME-Plus Development Audit Report — COMPASS2-High (`compass2-high-v1`)

## 1. Conclusion

**PASS** (with Check 1 containment warning).

All three protocol checks pass under the RoboMME-Plus audit rules (`robomme_benchmark/doc/skills/audit_robomme_plus.md`, commit `4acae70`, RoboMME PR #42):

- **Check 1 (No forbidden information):** **PASS with warning.** Host AppArmor prevented unprivileged `bubblewrap` OS-level sandboxing, leaving forbidden host/pool/workstation paths reachable to the agents (enumerated in §3.1). However, the released development archive provides complete, intact, continuous-timestamp, path-preserving transcripts covering all 17 sessions (1 coordinator + 16 task subagents covering 16/16 tasks and 153/153 starts), and **no forbidden read was observed in the inspected logs** or frozen code.
- **Check 2 (Rollout budget):** **PASS.** Exactly `153` Plus simulator starts were used across all 16 tasks (`8` to `10` per task, all `<= 10`), with 100% reconciliation across all 6 independent traces, `0` unfinished starts, `0` uncounted starts, and `100%` valid released training seeds (`0` test seeds).
- **Check 3 (No test-time optimization):** **PASS.** All `800` test episodes (`50` per task across all 16 tasks, including unbiased LLM-relay outage reruns `_re`/`_re2` on the exact unchanged frozen tags) in `dev-logs-compass2-high-v1/eval_800/` executed strictly after development ended, bound 1-to-1 to the frozen `<abbr>-c5-final` tags and commits in `compass2-robomme-plus` (`cfa89ef6b68e2b75550a1d9a11361b28dec26073`), with `0` development starts during testing, byte-identical runtime Python across all 16 tasks, and per-episode fresh process isolation.

---

## 2. Scope

| Field | Value |
| --- | --- |
| **Method** | COMPASS2-High (`compass2-high-v1`, task-agnostic meta-skill `compass2-meta-v4-high`) |
| **Setting** | `Hybrid` (released Plus demonstrations + training-seed simulator rollouts; recorded as `demo&interaction` in `ledger/study.json`) |
| **Rollout budget** | `10` Plus simulator starts per task (`160` max across 16 tasks; `153` used) |
| **Tasks** | All 16 official RoboMME-Plus tasks (`BinFill`, `ButtonUnmask`, `ButtonUnmaskSwap`, `InsertPeg`, `MoveCube`, `PatternLock`, `PickHighlight`, `PickXtimes`, `RouteStick`, `StopCube`, `SwingXtimes`, `VideoPlaceButton`, `VideoPlaceOrder`, `VideoRepick`, `VideoUnmask`, `VideoUnmaskSwap`) |
| **Run / study identifier** | Study `compass2-high-v4-r10`; frozen code repo `compass2-robomme-plus` branch `compass2-high`, tag `compass2-high-v1` (`cfa89ef6b68e2b75550a1d9a11361b28dec26073`); dev-logs archive `dev-logs-compass2-high-v1/` (tarball `compass2-robomme-plus-dev-logs-compass2-high-v1.tar.gz`, SHA-256 `f8aee17b0c97f222dcde0f58cd8bb9d29c478ffe06ff146e75071d3cfc649b89`) |
| **Audit protocol revision** | `robomme_benchmark/doc/skills/audit_robomme_plus.md` @ `4acae70` (RoboMME PR #42) and `robomme_benchmark/src/robomme_plus/README.md` |
| **Auditor** | Antigravity (Gemini 4 Neon High), 2026-12-16 (self-review) |
| **Inspection mode** | Strictly read-only (`ledger/attempts.sqlite3` opened with SQLite URI `mode=ro`; no generated code executed, no simulators started, no external APIs called) |

### Documents Received by the Developing Agents

1. **Allowed Plus documentation (`dev-logs-compass2-high-v1/harness/agent_docs_manifest.sha256`):** All 11 files (`PLUS_README.md`, `agentic_development.md`, `plus_training_data_format.md`, and the 8 Markdown files under `prompt_bundle/`) match `robomme_benchmark` pinned commit `3f3af5489b65` byte-for-byte (`11/11` exact SHA-256 matches, identical to `clean-r10-v1`).
2. **Task-agnostic meta-skill (`dev-logs-compass2-high-v1/meta/SKILL.md`, `compass2-meta-v4-high`):** Verified to contain only task-agnostic workflow, architecture, rules, and general engineering principles (proactive high-effort VLM verification with unbiased prompts and dense local frame windows, and closed-loop physical action confirmation distinguishing one-shot repeat-penalized vs idempotent actions); contains no task-specific parameters, hidden thresholds, or Plus success criteria beyond the allowed documentation.
3. **Allowed `Hybrid` task inputs:** Each task workspace (`dev5/<abbr>/`) received the clean `compass2-base-v2` framework (`code/`), the task's released Plus H5 demonstrations and training metadata (`demos/`), the original RoboMME benchmark and evaluation environment (allowed freely under protocol rule 2), and socket-only access to the operator's `sim_server.py` (`tools/plus_sim.py`, `tools/wire.py`, `run/sim.sock`).

---

## 3. Checks 1, 2, and 3

### 3.1 Check 1: No Forbidden Information — **PASS (with warning)**

#### A. PR #42 Log & Archive Integrity Verification (Required for Uncontained Runs)

Under the PR #42 evidence rule, an uncontained run fails Check 1 for missing evidence unless the agent logs cover every session, preserve identifiable file paths for every file read, maintain continuous timestamps from write time, and remain unedited apart from credential/prefix sanitization. All four criteria were verified:

1. **Complete session coverage (`17/17` transcripts):**
   - `dev-logs-compass2-high-v1/transcripts/MANIFEST.json` lists `17` JSONL transcripts (`11,087` total lines), matching the `17` `.jsonl` files on disk 1-to-1 (`17/17` exact line-count matches).
   - Cross-referencing every `invoke_subagent` tool call in `coordinator_4aa2030e.jsonl` (`827` lines) confirms:
     - All `16` `dev5` task subagents (`BinFill_1cc113fa`, `ButtonUnmask_9347e9c8`, `ButtonUnmaskSwap_198949b0`, `InsertPeg_0d52ac07`, `MoveCube_3b70d6e7`, `PatternLock_45e1d34b`, `PickHighlight_12102217`, `PickXtimes_b6f57930`, `RouteStick_426337d3`, `StopCube_a107df20`, `SwingXtimes_8686475e`, `VideoPlaceButton_3e9cd390`, `VideoPlaceOrder_cfccb93f`, `VideoRepick_293d9a1e`, `VideoUnmask_dc2e2fed`, `VideoUnmaskSwap_92e7bdde`) are present in `transcripts/`.
     - `0` task subagents invoked any child subagents, swarms, or workflows (`0` unlogged child sessions).
     - Together, the 16 task subagent transcripts cover `16/16` tasks and `153/153` Plus starts.
2. **Path-preserving sanitization:**
   - Running `robomme_benchmark/scripts/plus_eval/privacy.py audit dev-logs-compass2-high-v1` (read-only) returned `{"text_files_checked": 136, "files_needing_redaction": 0}`. An independent credential/IP regex sweep across all text files returned `0` hits.
   - Across the 17 transcripts, `22,460` `[LOCAL_PATH]/...` post-prefix relative paths are preserved, making every `read_file` target and every shell command file path directly auditable.
3. **Continuous timestamps from write time:**
   - All `11,087` JSONL records across all 17 transcripts carry valid ISO-8601 UTC `created_at` timestamps (`0` missing timestamps, `0` backwards timestamp jumps).
   - All `16` task subagent transcripts have strictly contiguous `step_index` sequences (`0..N-1`, `0` gaps) and strictly non-decreasing timestamps spanning `2026-12-16T03:01:22Z` to `2026-12-16T10:16:33Z`. `coordinator_4aa2030e.jsonl` has strictly non-decreasing timestamps and a single 9-index gap (`step_index` `398..406`) occurring at `2026-12-16T10:37:39Z`–`11:54:06Z` during a workstation reboot strictly *after* all 16 tasks were frozen and all 800 test episodes had already been submitted (`step 397`).
4. **Unedited content & archive checksums:**
   - Release tarball SHA-256 matches `f8aee17b0c97f222dcde0f58cd8bb9d29c478ffe06ff146e75071d3cfc649b89`.
   - `ledger/attempts.sqlite3` matches `INDEX.json` SHA-256 `2d5a31f98803e539b62358d2e05d0198deaf5c6b11a6c0e1e0fecb9b07935199`.
   - All `16` per-task `tasks/<abbr>/code.bundle` archives match `INDEX.json` SHA-256 hashes and byte sizes (`16/16`).

#### B. Exhaustive Forbidden-Read Audit Across All 17 Transcripts & Frozen Code

All `3,767` `run_command` calls, `450` `read_file` calls, `95` `edit_file` calls, `42` `write_file` calls, `17` `send_message` calls, and `20` `invoke_subagent` calls across all 17 transcripts, as well as all files in `compass2-robomme-plus/programs/<Task>/`, were programmatically scanned and adjudicated:

- **Result:** **No forbidden read observed in the inspected logs.**
- **Adjudication of every non-trivial search lead (`24` raw leads across the 16 task subagents):**
  1. **Original RoboMME metadata (`third_party/robomme_benchmark/src/robomme/env_metadata/test/`):** All `14` `env_metadata/test` hits across task subagents (`BinFill`, `ButtonUnmask`, `InsertPeg`, `MoveCube`, `PickHighlight`, `SwingXtimes`, `VideoPlaceOrder`, `VideoRepick`) accessed only the original RoboMME benchmark (`src/robomme/env_metadata/test/`), explicitly permitted in all settings (`audit_robomme_plus.md` line 44). `0` reads of `robomme_plus/env_metadata/test/`.
  2. **`train_plan.json` mentions (`10` hits):** Every occurrence was either an explicit exclusion flag in directory listing (`find ... ! -name train_plan.json`) or a compliance note in `NOTES.md` confirming `train_plan.json` was never read. `0` reads of `train_plan.json`.
  3. **Cross-task and prior-run isolation:** `0` cross-task accesses (`dev5/<other_abbr>`) and `0` accesses to `dev1/`–`dev4/` or prior studies occurred in any of the 16 task subagent transcripts.
  4. **Coordinator session (`coordinator_4aa2030e.jsonl`):** Earlier in the same coordinator session (prior to initializing `dev5` and `compass2-high-v4-r10`), the operator ran 4 pilot subagents (`dev4`/`dev4p2`, using a separate pilot study `dev4_studies/compass2-high-r10`) to refine the task-agnostic meta-skill (`compass2-meta-v4-high`), and ran post-freeze `eval_800` tests strictly after all 16 `dev5` tasks were frozen. Programmatic inspection of all `16` `Dev5` `invoke_subagent` prompts confirms `0` leakage of `dev4`/`dev3`/`dev2` code or results, `robomme_plus` internals, test seeds, or test results to any developing `dev5` subagent, and `0` direct code edits or commits by the coordinator inside `dev5/<abbr>/code/`.
  5. **Frozen code inspection (`compass2-robomme-plus/programs/<Task>/`):** `0` imports of `robomme_plus` anywhere in `programs/`; `0` test seed literals (out of all 800 Plus test seeds) anywhere in `programs/`.

#### C. Warning — Reachable Forbidden Resources (No OS-Level Sandbox Containment)

Because host AppArmor disallowed unprivileged `bubblewrap` user namespaces, developing subagents executed over SSH in dedicated per-task directories (`dev5/<abbr>/`) under rule-based isolation rather than OS-level mount/namespace containment. The following forbidden resources were therefore **reachable** on the host, workstation, or CloudML pool, though **no forbidden read was observed in the inspected logs**:

1. **Plus package & simulator source:** `robomme_benchmark/src/robomme_plus/` checkouts on the dev host (including task implementations, variation/scoring code, and `env_metadata/test/`), plus Python environments `envs/robomme-plus` and `envs/robomme`.
2. **Operator harness & ledgers:** Harness directory on the dev host containing `counter/` (`plus_counter.py`, `sim_server.py`), `sandbox/`, `studies/`, `dev4_studies/`, `dev5_studies/compass2-high-v4-r10/`, and `llm/log/broker.jsonl`.
3. **Prior work, sibling tasks, and non-demo data on the dev host:** Earlier development directories (`dev1/`–`dev4p2/`), sibling `dev5/<other_abbr>/` workspaces and `dev_runs/` outputs, `plus_data/` outside each task's `demos/` and `orig_lerobot/<Task>/`, and any `demos/train_plan.json` oracle metadata if present alongside demos.
4. **CloudML pool storage & workstation scratchpads:** Pool `plus/runs/` directories, other agent session logs under `.gemini/antigravity-cli/brain/`, and historical git checkouts.

---

### 3.2 Check 2: Rollout Budget — **PASS**

- **Authoritative budget & count:** `ledger/attempts.sqlite3` (`config.id=1`: `method="compass2-high-v4"`, `setting="demo&interaction"`, `budget=10`) contains exactly **`153` rows** across all 16 tasks (`min=8`, `max=10`, every task `<= 10`), with **`0` unfinished rows** (`ended IS NULL`).
- **Six-trace reconciliation (100% agreement across all 153 starts):**
  1. **`ledger/attempts.sqlite3` (`mode=ro`):** `153` attempts (`id` `1..153`), `0` unfinished, `153` provenance rows in `attempt_provenance`.
  2. **`ledger/starts.jsonl` (`457` lines):** `153` `start_requested` (`151` `start_reserved` + `2` `start_failed` + `151` `closed`, `0` `start_refused`). Every start pins `benchmark_git="3f3af5489b65bbce104975ea7a4d8cc9605dc2fb"` and `harness_counter_sha="b56e60da2438b457"`, matching `ledger/benchmark_source.json` (`sha256="b34d910c7a8a8153145a88403826fb5427a076b766766d4f6edad0f6f7fd1a72"`, 215 files).
  3. **`ledger/rpc_<Task>.jsonl` (16 files):** `153` `reset` RPCs (`151` `ok=True`, `2` `ok=False`), `151` `close`, `457` `status`, `1,356` `frames`, `89,558` `step`.
  4. **`ledger/rollouts_manifest.sha256`:** `153` unique attempt directories `rollouts/<Task>/<uuid>/`.
  5. **`tasks/<abbr>/work/starts.log` (16 files):** `153` `start` lines and `153` `end` lines, matching `attempts.sqlite3` and `starts.jsonl` 1-to-1 in ordered `(seed, policy_revision)` across all 16 tasks.
  6. **`tasks/<abbr>/sim_server.log` + `code.bundle` + `transcripts/*.jsonl`:** `16/16` trusted `sim_server.py` logs present, `0` direct/uncounted Plus simulator starts in any transcript, and `153/153` recorded `policy_revision` commits verified present in their corresponding `tasks/<abbr>/code.bundle` (`0` missing commits).
- **Failed setups properly counted:** Attempts `4` and `29` (`MoveCube`, seed `2026301906`, revisions `3123285582` and `bb82949398`) raised `RuntimeError: MoveCube recorded demonstration failed` during `reset()` (`control_steps=0`). Both are logged as `start_failed` in `starts.jsonl`, `ok=False` in `rpc_MoveCube.jsonl`, and counted against MoveCube's 10-start budget across all traces.
- **Seed validity:** Every single start (`153/153`) used an official released training seed (`0` invalid seeds; `0` test seeds).

---

### 3.3 Check 3: No Test-Time Optimization — **PASS**

- **Frozen revision binding across all 800 test episodes:** All `30` directories in `dev-logs-compass2-high-v1/eval_800/` (`16` main `dev5_<abbr>_test/` + `7` `dev5_<abbr>_test_re/` + `7` `dev5_<abbr>_test_re2/`) bind every evaluated episode strictly to the exact frozen `<abbr>-c5-final` tag and commit hash recorded in `compass2-robomme-plus/MANIFEST.json` and `tasks/<abbr>/code.bundle` (`16/16` exact matches).
- **Strict temporal separation & zero dev starts during testing:**
  - Development window: first SQLite start `2026-12-16 12:05:47+08:00` (`04:05:47Z`) -> latest frozen tag commit `bu-c5-final` at `2026-12-16 17:49:44+08:00` -> final SQLite dev rollout ended `2026-12-16 18:09:09+08:00` (`10:09:09Z`) -> final dev subagent transcript entry `2026-12-16 18:16:33+08:00` (`10:16:33Z`, `VideoPlaceButton_3e9cd390.jsonl`).
  - Test evaluation window (`eval_800/`): earliest shard start `2026-12-16 18:35:43+08:00` (`dev5_bf_test`) -> latest episode end `2026-12-16 22:39:32+08:00` (`dev5_bus_test_re2`) — starting `26m 34s` after the last dev rollout finished and `19m 10s` after the last dev subagent terminated.
  - All `30/30` `summary.md` logs record: `Development ledger after the run: 153 attempts; snapshot prefix unchanged: True; development attempts during the test window: 0`, and `studies with more than one start: 0`.
- **Unbiased LLM-relay outage reruns (`_re` / `_re2`):** Two external LLM-relay outages during the 800-episode pool evaluation caused HTTP `503 no relay connected` / `504` timeouts or unrun episodes on subsets of 9 tasks (`175` total episodes). Every affected episode — **both passing and failing episodes, with zero cherry-picking** — was re-evaluated on the **exact unchanged frozen `<abbr>-c5-final` commit**, yielding `800/800` finished episodes with `879/879` answered proxy VLM calls (`0` timeouts, `0` rejects). Per `audit_robomme_plus.md` (line 82), re-running an episode with the same unchanged policy is not optimization. All 5 `MoveCube` pre-control simulator reset errors remained `error` failures in the 50-episode denominator.
- **Byte-identical runtime Python verification:** Diffing every evaluated runtime Python file in each task's pre-redaction frozen tag `<abbr>-c5-final` (`tasks/<abbr>/code.bundle`) against `compass2-robomme-plus/programs/<Task>/` at `HEAD` (`cfa89ef6b68e2b75550a1d9a11361b28dec26073`) confirmed **`0` byte differences in any evaluated runtime Python file** across all 16 tasks (`16/16` exact matches; `tools/verify_programs.py` passes `16/16` `disk=ok` and `commit=ok`, plus `2/2` sim client hashes). The only post-freeze differences are local-path privacy placeholder redactions in non-runtime docs/shell/offline-inspection scripts (`README.md`, `fake_plus/run_suite.sh`, `SHARED.md`, `tools/<task>/*.py`).
- **No cross-episode state carryover:** `compass2_plus/eval_plus.py` and `compass2_plus/dispatch.py` verify each task's git tree hash before every episode and spawn a fresh one-episode simulator server and fresh method subprocess per episode (`PYTHONDONTWRITEBYTECODE=1`, no cross-episode memory persistence).

---

## 4. Per-Task Rollouts

| Task | Budget | SQLite | `starts.jsonl` (req/res/fail) | `rpc_*.jsonl` (ok/err) | `rollouts_manifest` | `starts.log` | Frozen Tag (`commit`) | Training Seeds Used (`seed: count`) | Seed Validity |
| --- | ---: | ---: | :---: | :---: | ---: | ---: | --- | --- | :---: |
| `BinFill` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `bf-c5-final` (`4e28468e1a`) | `1097242262`: 5, `1332058911`: 3, `1380945633`: 2 | Valid (train) |
| `ButtonUnmask` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `bu-c5-final` (`55814c8afa`) | `1878721550`: 3, `2043653783`: 5, `1567058032`: 2 | Valid (train) |
| `ButtonUnmaskSwap` | 10 | 9 | 9 / 9 / 0 | 9 / 0 | 9 | 9 | `bus-c5-final` (`ed77f0f446`) | `1157842054`: 4, `438646560`: 3, `149013089`: 2 | Valid (train) |
| `InsertPeg` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `ip-c5-final` (`b17e45d9c1`) | `2082027877`: 5, `2135389715`: 3, `1365734056`: 2 | Valid (train) |
| `MoveCube` | 10 | 10 | 10 / 8 / 2 | 8 / 2 | 10 | 10 | `mc-c5-final` (`47e11a939e`) | `2026301906`: 2\*, `2026522092`: 2, `2027403934`: 1, `2026201903`: 1, `2026106945`: 4 | Valid (train) |
| `PatternLock` | 10 | 8 | 8 / 8 / 0 | 8 / 0 | 8 | 8 | `pl-c5-final` (`858fe29f4c`) | `760060850`: 2, `1583389125`: 4, `1223285224`: 2 | Valid (train) |
| `PickHighlight` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `ph-c5-final` (`57d51dd6ae`) | `1650955332`: 4, `1794738199`: 4, `1115689320`: 2 | Valid (train) |
| `PickXtimes` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `px-c5-final` (`f323e11803`) | `1646712862`: 4, `1702144992`: 2, `2083218884`: 4 | Valid (train) |
| `RouteStick` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `rs-c5-final` (`e55f6685c3`) | `1822726029`: 4, `1178335854`: 3, `1882199712`: 3 | Valid (train) |
| `StopCube` | 10 | 8 | 8 / 8 / 0 | 8 / 0 | 8 | 8 | `sc-c5-final` (`d923557db6`) | `1637987667`: 3, `1705263663`: 3, `1085639442`: 2 | Valid (train) |
| `SwingXtimes` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `sx-c5-final` (`69848a9be2`) | `1369628921`: 5, `1822653288`: 3, `1133203492`: 2 | Valid (train) |
| `VideoPlaceButton` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `vpb-c5-final` (`9116427c6c`) | `1073749011`: 3, `1911834806`: 4, `1155046303`: 3 | Valid (train) |
| `VideoPlaceOrder` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `vpo-c5-final` (`5973a1b2ef`) | `2124331336`: 3, `1775545447`: 4, `1834444142`: 3 | Valid (train) |
| `VideoRepick` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `vr-c5-final` (`05b8771744`) | `1863484279`: 4, `1284088509`: 4, `1470886341`: 2 | Valid (train) |
| `VideoUnmask` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 | `vu-c5-final` (`3bd732672e`) | `1497627596`: 4, `1751945273`: 3, `1656454887`: 3 | Valid (train) |
| `VideoUnmaskSwap` | 10 | 8 | 8 / 8 / 0 | 8 / 0 | 8 | 8 | `vus-c5-final` (`dace79b4f1`) | `1618074148`: 3, `1900429819`: 3, `1243015950`: 2 | Valid (train) |
| **Total** | **160** | **153** | **153 / 151 / 2** | **151 / 2** | **153** | **153** | **16/16 frozen** | **0 invalid, 0 test seeds** | **100% Valid** |

\* `MoveCube` seed `2026301906` (attempts `4` and `29`) failed during simulator `reset()` (`control_steps=0`) and both attempts were properly counted against the 10-start budget across all traces.

---

## 5. Notes

- This is a self-review performed with Antigravity (Gemini 4 Neon High); independent verification of the 800 test episodes from `compass2-robomme-plus` (`cfa89ef`) remains the RoboMME team's responsibility.
- Two external LLM-relay outages occurred during pool test evaluation (`dev5_*_test` / `_re`). Every episode with a proxy `503`/`504` timeout or unrun skip (175 episodes total across 9 tasks, including both passing and failing initial runs) was re-run unbiasedly on the exact unchanged frozen `<abbr>-c5-final` commit in `_re`/`_re2`, documented episode-by-episode in `eval_800/MERGED_800_SUMMARY.json` with `879/879` answered proxy calls and `0` proxy errors.
- Each `eval_800/dev5_*/summary.md` header boilerplate prints `compass-hybrid-r10` as a template string while pinning the actual `compass2-high-v4-r10` 153-attempt snapshot (`sha256 31708ace09ef81ca...`, `153` attempts before and after every run); this is cosmetic and does not affect Check 2 or Check 3.
- `coordinator_4aa2030e.jsonl` also contains 4 earlier `dev4`/`dev4p2` pilot subagent invocations (in a separate pilot study `dev4_studies/compass2-high-r10`) used to validate the task-agnostic `compass2-meta-v4-high` skill prior to initializing the clean `dev5` study `compass2-high-v4-r10`; zero pilot code or results were passed to any `dev5` subagent.

</details>

## Citations

- Dai, Yinpei, et al. "RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies." *arXiv preprint arXiv:2603.04639*, 2026.
- Physical Intelligence. "$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization." *arXiv preprint arXiv:2504.16054*, 2025.
- Han, Xiaoshen, Jiahang Cao, Xinghang Li, Tao Kong, Hang Lai, and Weinan Zhang. "COMPASS: Bridging Agentic Reasoning and Dexterous Policies via Compiled Task Fields." *arXiv preprint arXiv:2611.37941*, 2026.

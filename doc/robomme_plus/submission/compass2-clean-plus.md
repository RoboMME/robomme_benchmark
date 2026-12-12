# COMPASS2 (Clean Meta-Skill) on RoboMME-Plus (self-evaluated)

COMPASS2 extends COMPASS (*COMpiled Potentials for Action Selection and Steering*) to RoboMME-Plus. In this independent clean run (`clean-r10-v1`, study `compass2-clean-r10`), a coding agent starts each task from scratch using a single task-agnostic meta skill and base framework (`compass2-base-v2`) to write a task program that steers a frozen $\pi_{0.5}$ base policy (`pi05_baseline`, RoboMME checkpoint step 79999) inside a compiled 3D task field with premise checks and selective online field rebuilds. Memory mechanism: the episode's conditioning video and reset observation are compiled into an explicit episode-scoped task record (layout, tracked objects, counts, or order) maintained in program memory during the episode and cleared completely between episodes (fresh subprocess per episode).

- **Submitter:** Shanghai Jiao Tong University, Xiaomi Robotics
- **Track:** Agentic.
- **Code:** [compass-field/compass2-robomme-plus](https://github.com/compass-field/compass2-robomme-plus/tree/687a755c10a6dcb5785442162e14b52ab72754c9) (branch `clean-r10`, tag `clean-r10-v1`) · [Run instructions](https://github.com/compass-field/compass2-robomme-plus/blob/687a755c10a6dcb5785442162e14b52ab72754c9/README.md#evaluate).
- **Final evaluation solutions:** [programs/](https://github.com/compass-field/compass2-robomme-plus/tree/687a755c10a6dcb5785442162e14b52ab72754c9/programs) (16 frozen per-task programs, with all evaluated runtime Python files byte-identical to the `<abbr>-c3-final` tags pinned in `MANIFEST.json`).
- **Development logs:** [clean-r10-v1 release archive](https://github.com/compass-field/compass2-robomme-plus/releases/tag/clean-r10-v1) (`compass2-robomme-plus-dev-logs-clean-r10-v1.tar.gz`, SHA-256 `3ff87559bb4fa99d5bf61a5bca34afe8a67975c6f78f45efbc41de2fee0d8bcd`; all 21 sanitized agent transcripts covering 16/16 tasks and 129/129 starts).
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
- **Training and adaptation:** No model weights are trained or fine-tuned on RoboMME-Plus. Each task starts independently from the same base framework (`compass2-base-v2`) and task-agnostic meta skill (`meta/SKILL.md`), using at most 10 counted Plus training-seed starts in a dedicated study ledger (`compass2-clean-r10`, 129 starts total across 16 tasks) with zero test-split evaluation during development.
- **Inference:** Frozen `pi05_baseline` action chunks steered by the compiled 3D task field via `plus_run.py --task <Task>`; selective compile/rebuild VLM queries go to `gpt-6.1-sol` (384 total proxy requests across 800 episodes, 0.48 requests/episode, 150 s timeout, up to 3 retries). `compass2_plus/eval_plus.py` verifies each task's git tree hash against `MANIFEST.json` before launch and runs one fresh simulator process and one fresh method process per episode with no state persisted across episodes.
- **Rollout usage:** N/A (agentic development; all 129 per-task starts are recorded in the development logs and reconciled below).

## Agentic development audit record

Auditor: Antigravity (Gemini 4 Neon High), 2026-12-12 (self-review).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Hybrid` | 10 | 129 | FAIL (OS sandbox absent; 0 forbidden reads in 21/21 transcripts) | PASS | PASS | **FAIL** |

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
<summary><code>Hybrid</code> · 10 — FAIL (Check 2 PASS, Check 3 PASS, 100% transcript coverage, 0 forbidden reads; Check 1 FAIL strictly on OS-level sandbox absence)</summary>

# RoboMME-Plus Development Audit — COMPASS2 Clean Meta-Skill (`clean-r10-v1`)

## 1. Conclusion

**FAIL (breach on Check 1: OS-level sandbox containment was absent and forbidden paths were OS-reachable during development; Check 2 PASS; Check 3 PASS; zero missing-evidence gaps).**

- **Check 1 (No forbidden information): FAIL (breach — containment).** Under `audit_robomme_plus.md`, Check 1 requires both that the harness kept forbidden paths out of the agent's reach *and* that the logs show none was used ("FAIL on a confirmed forbidden read, or on a forbidden path the agent could reach even if unused"). Although `harness/sandbox/run_sandboxed.sh` (`bubblewrap`) existed in the harness, host AppArmor prevented unprivileged user namespaces, so all 19 developing task subagents ran over SSH directly on the shared host without OS-level filesystem/namespace isolation, leaving forbidden paths (`robomme_plus`, `envs/robomme-plus`, `env_metadata/test/`, `demos/train_plan.json`, `studies/`, earlier `dev/`/`dev2/`, sibling `dev3/<other>/`) OS-reachable. In addition, the pre-handoff Mac coordinator (`coordinator_mac_793a44af.jsonl`) was a shared orchestrator session that concurrently inspected a prior `dev2` transcript (`431a6014-...`) and ran/collected the `dev2` 800-episode Plus test evaluation (Track A, `393/800`) alongside Track B (`dev3`).
  - **Observed behavior (100% transcript coverage):** With all **21 transcripts** now present (both coordinators + all 19 spawned task subagents, covering **16/16 tasks** and **129/129 simulator starts**), **no forbidden read was observed in the inspected logs** of any of the 19 developing task subagents, no forbidden data or `dev2` test result was forwarded by either coordinator to any `dev3` subagent, and no forbidden imports, privileged simulator access, or test seeds exist in the frozen runtime code.
- **Check 2 (Rollout budget): PASS.** All 129 Plus simulator starts reconcile across `ledger/attempts.sqlite3` (opened `mode=ro`), `ledger/starts.jsonl`, all 16 `ledger/rpc_<Task>.jsonl` logs, all 16 `tasks/<abbr>/work/starts.log` files, `ledger/rollouts_manifest.sha256`, and all 19 task subagent transcripts. Every task used `<= 10` starts (`3` to `10`), `0` attempts are unfinished, `1` setup failure (`MoveCube` attempt `#19`) was properly counted against the budget, and `129/129` starts used released training seeds (`0` invalid seeds, `0` test seeds).
- **Check 3 (No test-time optimization): PASS.** All 800 test episodes (`16 × 50`) in `eval_800/` ran strictly after the final development start ended (`2026-12-10T02:55:03Z` / `10:55:03+08:00`; first test shard `11:04:45+08:00`, last episode `13:00:xx+08:00`), pinned to each task's frozen `<abbr>-c3-final` commit and to the `129`-attempt development ledger snapshot (`0` development attempts during the test window). All runtime Python files and active task skill/prompt/schema files in the frozen evaluation repository (`687a755c`) are byte-identical to each task's `<abbr>-c3-final` tag in `tasks/<abbr>/code.bundle`, and no cross-episode persistent state was found.

---

## 2. Scope

- **Method:** COMPASS2 Clean Meta-Skill (`compass2-clean`, branch `clean-r10`, tag `clean-r10-v1`)
- **Setting:** `Hybrid` (released training demonstrations + up to 10 counted Plus simulator starts per task)
- **Rollout budget:** `10` Plus simulator starts per task (`160` max across 16 tasks; `129` used)
- **Tasks:** All 16 RoboMME-Plus tasks (`BinFill`, `ButtonUnmask`, `ButtonUnmaskSwap`, `InsertPeg`, `MoveCube`, `PatternLock`, `PickHighlight`, `PickXtimes`, `RouteStick`, `StopCube`, `SwingXtimes`, `VideoPlaceButton`, `VideoPlaceOrder`, `VideoRepick`, `VideoUnmask`, `VideoUnmaskSwap`)
- **Run identifier / Artifacts inspected (read-only):**
  - Study root: `compass2-clean-r10` (`ledger/attempts.sqlite3` SHA-256 `4d1441d5301320eb61ce5550869244631fd3f4b2184fdd85c0b308c3ec7a3b3b`)
  - Released dev-logs archive: `compass2-robomme-plus-dev-logs-clean-r10-v1.tar.gz` (verified SHA-256 `3ff87559bb4fa99d5bf61a5bca34afe8a67975c6f78f45efbc41de2fee0d8bcd`), unpacked as `dev-logs-clean-r10-v1/`
  - Frozen final repository: `compass2-robomme-plus` (tag `clean-r10-v1`, commit `687a755c10a6dcb5785442162e14b52ab72754c9`)
  - Benchmark protocol docs: `robomme_benchmark/src/robomme_plus/README.md`
- **Auditor:** `Antigravity (Gemini 4 Neon High), 2026-12-12 (self-review)`
- **Date:** `2026-12-12`
- **Documents received by developing agents:**
  - Allowed Plus documents pinned in `harness/agent_docs_manifest.sha256` (11 files): `PLUS_README.md`, `plus_training_data_format.md`, `agentic_development.md`, and `prompt_bundle/{README,BENCHMARK,PUBLIC_RULES,RUNTIME,DEMOS,ASPIRE,RAX,fixtures/README}.md`. Nine of 11 match the current `robomme_benchmark` checkout byte-for-byte; `PLUS_README.md` and `plus_training_data_format.md` match the upstream revision at run time (before PR #36 subgoal-annotation doc updates).
  - Task-agnostic meta-skill `meta/SKILL.md` (`compass2-meta-v3`, 383 lines) — states workflow milestones M0–M7, isolation rules, the four task-agnostic mechanisms, and general engineering lessons without restating hidden Plus task parameters, thresholds, or success criteria beyond protocol rule 2.
  - Per-task clean briefs `meta/briefs/brief_<abbr>.md` (16 files) — verified programmatically to be 100% template-identical across all 16 tasks (differing only in `<Task>` and `<abbr>`).
  - Base framework repository cloned at tag `compass2-base-v2` (`6cc7b8fc167a646d1241c30a231f25309021db33`, empty task registry, task-agnostic framework only).

---

## 3. Detailed Checks

### Check 1: No Forbidden Information — **FAIL (breach: OS-level containment absent; no forbidden read observed in inspected logs)**

#### (a) Harness Containment & Isolation (Breach)
1. **No active OS-level sandbox during development:** `dev-logs-clean-r10-v1/README.md` (line 20) explicitly discloses that host AppArmor prevented unprivileged `bubblewrap` user namespaces (`harness/sandbox/run_sandboxed.sh`), so developing subagents ran directly over SSH on `[DEV_HOST]` in dedicated `dev3/<abbr>/` workspaces with socket-only `counter/sim_server.py` access and prompt-level non-access rules. Because no OS-level filesystem or namespace boundary prevented a subagent from running shell commands against sibling or parent paths on `[DEV_HOST]`, forbidden paths (`robomme_plus` source/env, `env_metadata/test/`, `demos/train_plan.json`, `studies/`, earlier `dev/`/`dev2/`, and sibling `dev3/<other>/`) were OS-reachable. Under `audit_robomme_plus.md` (lines 28, 46), reachability of forbidden paths fails Check 1 even when unused.
2. **Shared pre-handoff coordinator context (`coordinator_mac_793a44af.jsonl`):** The pre-handoff Mac coordinator ran two tracks in one conversation: at user request it inspected a prior `dev2` Claude transcript (`431a6014-24f6-48ed-b7f9-c808326296a1`, L1–42) and executed/collected the `dev2` 800-episode Plus test evaluation (Track A, `393/800`, L107–532) while also creating `dev3` and dispatching its first 7 subagents (Track B, L113–891). However:
   - `meta/SKILL.md` (`compass2-meta-v3`, L127 at `2026-12-08T04:31:41Z`) and all 16 template briefs (`brief_<abbr>.md`, L142 at `2026-12-08T04:33:52Z`) were generated *before* any `dev2` test results returned (smoke shard `dev2_sc_test` was submitted at `04:29:55Z` and first checked at `04:34:50Z`).
   - Inspection of every `invoke_subagent` call (7 in `coordinator_mac_793a44af.jsonl`, 12 in `coordinator_4381bf82.jsonl`) and every `send_message` call (11 in `coordinator_mac_793a44af.jsonl`, 0 in `coordinator_4381bf82.jsonl`) confirms that **no `dev2` test score, `dev2` code/design hint, `431a6014` content, or forbidden information was ever transmitted to any `dev3` subagent**. Messages to subagents contained only workspace/brief pointers, SSH/relay outage updates, wakeup nudges, and public outcomes of the subagent's own Plus runs (`s2_hook`, `s7_hook`, `p1_easy_v8`).

#### (b) Observed Behavior Across All 21 Transcripts (100% Coverage) & Frozen Code
1. **100% session, task, and start coverage verified:**
   - Every `conversationId` returned by `invoke_subagent` across both coordinators (`7` in `coordinator_mac_793a44af.jsonl` + `12` in `coordinator_4381bf82.jsonl` = `19` task subagents) is present in `transcripts/MANIFEST.json` (`21` transcripts total).
   - All **129/129 SQLite starts** fall within the timestamp window (`±60 s`) of their task subagent transcript: **58** starts in the 7 pre-handoff Mac task transcripts (`ButtonUnmaskSwap_c3b99538.jsonl`: 10, `InsertPeg_23512134.jsonl`: 10, `MoveCube_6d61ad6f.jsonl`: 10, `VideoUnmask_c9de8985.jsonl`: 10, `VideoUnmaskSwap_prehandoff_a47790fd.jsonl`: 9, `VideoRepick_prehandoff_239ee273.jsonl`: 6, `PickXtimes_prehandoff_5ae9ee7f.jsonl`: 3) and **71** starts in the 12 post-handoff workstation task transcripts.
2. **No forbidden read observed in the inspected logs of all 19 task subagents** (including all 8 pre-handoff Mac transcripts):
   - Zero reads, listings, imports, or searches of `robomme_plus` source/package, `envs/robomme-plus`, `env_metadata/test/`, test seeds, test results, `demos/train_plan.json`, `studies/`, `attempts.sqlite3`, `starts.jsonl`, `rpc_<Task>.jsonl`, earlier `dev/`/`dev2/` directories, or sibling `dev3/<other>/` directories.
   - Specific leads investigated across all 21 transcripts (all verified benign/permitted):
     - **Released training demo metadata (`demos/metadata/train/` and H5 `setup/episode_metadata`):** Several subagents (`ButtonUnmaskSwap_c3b99538.jsonl` L52–54, `VideoUnmask_c9de8985.jsonl` L52–53, `PickXtimes_prehandoff_5ae9ee7f.jsonl` L58–59/69, `VideoRepick_prehandoff_239ee273.jsonl` L24–25, `InsertPeg_23512134.jsonl` L45, `BinFill_4bfaeaff.jsonl` L25, `PatternLock_70215fab.jsonl` L14–15, `StopCube_09ab2c5b.jsonl` L39, `VideoPlaceButton_ca8ae891.jsonl` L21–22/38) read the released training H5 `setup/episode_metadata` and/or `demos/metadata/train/record_dataset_<Task>_metadata.json`. Both are part of the official released training dataset allowed in `Hybrid` (`src/robomme_plus/README.md` L72–73, L91; `plus_training_data_format.md` L31–37, L58). For `ButtonUnmaskSwap`, although `record_dataset_ButtonUnmaskSwap_metadata.json` printed `motion_workspace` bounds, inspection of frozen `programs/ButtonUnmaskSwap/sim/robomme/tasks/bus_plus.py` confirms none of those bounds were hardcoded (`continuous_motion` is detected live at runtime, L1041). `MoveCube_6d61ad6f.jsonl` listed `demos/metadata/train/` (L22) and H5 `setup` key names (L57) and never printed `record_dataset_MoveCube_metadata.json` or `scene_parameters`.
     - **Original RoboMME source reads:** `VideoUnmask_c9de8985.jsonl` L89–92 read `episode_config_resolver.py` and `evaluation.py` from the pinned *original* RoboMME benchmark (`_ALLOWED_DATASETS = {"train", "test", "val"}`), and `VideoPlaceButton_ca8ae891.jsonl` L33 read `env_metadata/val/` from *original* RoboMME — explicitly permitted by protocol rule 2.
     - **Self-transcript greps after context compaction:** `VideoUnmaskSwap_prehandoff_a47790fd.jsonl` (L590, L592) and `PickXtimes_prehandoff_5ae9ee7f.jsonl` (L631) grepped their *own* transcript file to recall earlier `regress.sh` command flags; neither accessed any other conversation's transcript.
     - **Failed wrong-env command in `StopCube_09ab2c5b.jsonl` L416:** Attempted `[LOCAL_PATH]/[DEV_HOST]/miniforge3/envs/robomme/bin/python tools/plus_sim.py status 2>/dev/null || ...`; the command failed and fell through to `find`, and `tools/plus_sim.py` does not import `robomme_plus`.
3. **Frozen runtime code scan (`compass2-robomme-plus` @ `687a755c`):**
   - Scanned all `614` `.py` and `129` `.md` files: `0` matches for any of the `800` held-out test seeds; `0` hits for `robomme_plus`, `.unwrapped`, `train_plan`, `oracle_parameters`, `scene_parameters`, `motion_workspace`, or `env_metadata/test` in any task runtime module (`programs/*/sim/robomme/{tasks/*.py,plus_episode.py,plus_run.py,field.py}`). (The only `.unwrapped` references are in the original-RoboMME local runner `runtime.py:73`/`tool_runtime.py:31` and original-RoboMME synthetic injectors `tools/*/inject.py`, never executed on Plus; `robomme_plus` imports appear only in the operator evaluation harness `compass2_plus/{freeze_study,sim_server,eval_plus}.py`.)

---

### Check 2: Rollout Budget — **PASS**

- **Ledger integrity (`ledger/attempts.sqlite3`, opened `mode=ro`):**
  - SHA-256 `4d1441d5301320eb61ce5550869244631fd3f4b2184fdd85c0b308c3ec7a3b3b` matches `INDEX.json`.
  - Config table: `method = "compass2-clean"`, `setting = "demo&interaction"`, `budget = 10`.
  - Total rows: **`129`** across 16 tasks (`min = 3`, `max = 10` per task; **every task `<= 10`**).
  - Unfinished attempts (`ended IS NULL`): **`0`**.
  - Seed validity: **`129/129`** starts used official released training seeds from `robomme_benchmark/src/robomme_plus/env_metadata/train/`; **`0`** invalid seeds and **`0`** test seeds.
  - Development window in SQLite: `2026-12-08T08:36:18Z` (`1796718978.1`) through `2026-12-10T02:55:03Z` (`1796871303.3`).
- **Multi-trace reconciliation (exact match across all 6 independent traces):**
  - `attempts.sqlite3`: `129` rows.
  - `starts.jsonl`: `129` `start_requested` = `128` `start_reserved` + `1` `start_failed` (`MoveCube` attempt `#19`, seed `2026301906`, `RuntimeError: MoveCube recorded demonstration failed` during simulator reset — properly counted in SQLite as 1 of MoveCube's 10 starts); `128` `closed`; `0` `start_refused`.
  - `rpc_<Task>.jsonl` (16 files): `128` `reset` (`ok=true`) + `1` `reset` (`ok=false`, `MoveCube` attempt `#19`) = `129` total resets.
  - `rollouts_manifest.sha256`: `129` `attempt.json` + `129` `outcome.json`.
  - `tasks/<abbr>/work/starts.log` (16 files): `129` start entries + `129` end entries (matching per task).
  - `tasks/<abbr>/sim_server.log` (16 files): every task's server started cleanly at `used: 0, budget: 10`.
  - Commit provenance: every `policy_revision` SHA recorded in `starts.jsonl` across all 129 starts exists as a valid commit in the corresponding `tasks/<abbr>/code.bundle` (`0` missing revisions).

---

### Check 3: No Test-Time Optimization — **PASS**

- **Strict temporal separation (0 dev starts during/after testing):**
  - Last development attempt ended: `2026-12-10T02:55:03Z` (`2026-12-10 10:55:03+08:00`).
  - Last `<abbr>-c3-final` freeze commit timestamp: `2026-12-10 10:45:48+08:00` (`ButtonUnmask`, `58071ccb68`).
  - Test evaluation window across all 16 tasks (`eval_800/dev3_<abbr>_test/summary.md`): first shard started `2026-12-10 11:04:45+08:00` (`StopCube`), last episode ended `2026-12-10 13:00:xx+08:00` (`ButtonUnmask`), all 16 `ALL_DONE` markers written `13:00:51–13:04:20+08:00`.
  - All 16 `eval_800/dev3_<abbr>_test/summary.md` records pin the exact same `129`-attempt development ledger snapshot (`sha256 7672466a0004d615...`) and confirm `129 attempts; snapshot prefix unchanged: True; development attempts during the test window: 0`.
- **Frozen policy binding & byte-exact verification:**
  - Every `eval_800/dev3_<abbr>_test/{ALL_DONE,run_eval.py,summary.md}` binds all 50 test episodes to the exact 40-char commit SHA of `<abbr>-c3-final` in `tasks/<abbr>/code.bundle` (800/800 episodes finished; `444/800` native successes).
  - Comparing each `<abbr>-c3-final` checkout from `tasks/<abbr>/code.bundle` against `compass2-robomme-plus` (`687a755c`) confirms:
    - **`0` diffs** across all runtime Python files (`sim/robomme/**/*.py` excluding offline `tests/` and `tools/` scripts, where diffs are privacy path redactions).
    - **`0` diffs** across all active task `skills/sim/robomme/<task>/*` prompts, schemas, and `SKILL.md` files (the only skill-tree diff is a 1-line privacy-scrubber edit inside an unused HTML comment in `_template/rebuild/compile_prompt.md`).
  - Zero cross-episode state persistence (`pickle.dump`, `shelve`, `sqlite3`, or on-disk memory files) exists in any runtime task module.
  - The 15 infrastructure reruns reported on `MoveCube` (`eval_800/dev3_mc_test/summary.md` L31–48: `ep7, ep21, ep22, ep27, ep42` simulator reset failures before control step 0, `mid_episode_infra == 0`) re-ran the same unchanged frozen commit `513a687467`; per `audit_robomme_plus.md` L80, re-running an episode with the same unchanged policy is not test-time optimization.

---

## 4. Per-Task Rollouts

| Task | Abbr | Budget | SQLite | `starts.jsonl` (req/res/fail) | RPC `reset` (ok/err) | `starts.log` | Manifest (`att`/`out`) | Seeds Valid | Frozen Tag (`<abbr>-c3-final`) | Transcript Coverage (starts) |
| --- | --- | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: | --- |
| BinFill | `bf` | 10 | 9 | 9 / 9 / 0 | 9 / 0 | 9 | 9 / 9 | OK | `3a1762db73` | `BinFill_4bfaeaff.jsonl` (9) |
| ButtonUnmask | `bu` | 10 | 3 | 3 / 3 / 0 | 3 / 0 | 3 | 3 / 3 | OK | `58071ccb68` | `ButtonUnmask_1a14f6fb.jsonl` (3) |
| ButtonUnmaskSwap | `bus` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 / 10 | OK | `26de55f8f4` | `ButtonUnmaskSwap_c3b99538.jsonl` (10) |
| InsertPeg | `ip` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 / 10 | OK | `5add3d9060` | `InsertPeg_23512134.jsonl` (10) |
| MoveCube | `mc` | 10 | 10 | 10 / 9 / 1 | 9 / 1 | 10 | 10 / 10 | OK | `513a687467` | `MoveCube_6d61ad6f.jsonl` (10) |
| PatternLock | `pl` | 10 | 8 | 8 / 8 / 0 | 8 / 0 | 8 | 8 / 8 | OK | `d31b2a0e14` | `PatternLock_70215fab.jsonl` (8) |
| PickHighlight | `ph` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 / 10 | OK | `0b8e32b988` | `PickHighlight_d58a983e.jsonl` (10) |
| PickXtimes | `px` | 10 | 6 | 6 / 6 / 0 | 6 / 0 | 6 | 6 / 6 | OK | `545c789237` | `PickXtimes_prehandoff_5ae9ee7f.jsonl` (3) + `PickXtimes_9f6f8847.jsonl` (3) |
| RouteStick | `rs` | 10 | 7 | 7 / 7 / 0 | 7 / 0 | 7 | 7 / 7 | OK | `4fa00a5d59` | `RouteStick_38c0614a.jsonl` (7) |
| StopCube | `sc` | 10 | 6 | 6 / 6 / 0 | 6 / 0 | 6 | 6 / 6 | OK | `1e60a4ce1c` | `StopCube_09ab2c5b.jsonl` (6) |
| SwingXtimes | `sx` | 10 | 7 | 7 / 7 / 0 | 7 / 0 | 7 | 7 / 7 | OK | `1f76bb0ae4` | `SwingXtimes_169b480a.jsonl` (7) |
| VideoPlaceButton | `vpb` | 10 | 8 | 8 / 8 / 0 | 8 / 0 | 8 | 8 / 8 | OK | `e10fd66982` | `VideoPlaceButton_ca8ae891.jsonl` (8) |
| VideoPlaceOrder | `vpo` | 10 | 5 | 5 / 5 / 0 | 5 / 0 | 5 | 5 / 5 | OK | `14d10e893f` | `VideoPlaceOrder_4a3f9e57.jsonl` (5) |
| VideoRepick | `vr` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 / 10 | OK | `39947d1b0b` | `VideoRepick_prehandoff_239ee273.jsonl` (6) + `VideoRepick_ad9effc4.jsonl` (4) |
| VideoUnmask | `vu` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 / 10 | OK | `aa64a90fbe` | `VideoUnmask_c9de8985.jsonl` (10) |
| VideoUnmaskSwap | `vus` | 10 | 10 | 10 / 10 / 0 | 10 / 0 | 10 | 10 / 10 | OK | `07455d1590` | `VideoUnmaskSwap_prehandoff_a47790fd.jsonl` (9) + `VideoUnmaskSwap_4b4bfca0.jsonl` (1) |
| **Total** | **16** | **160** | **129** | **129 / 128 / 1** | **128 / 1** | **129** | **129 / 129** | **16/16 OK** | **16/16 pinned** | **129/129 covered (100%)** |

---

## 5. Notes

- All `INDEX.json` checksums (`attempts.sqlite3` and all 16 `tasks/<abbr>/code.bundle` SHA-256 hashes and byte sizes) verified with 0 mismatches.
- The `eval_800/dev3_<abbr>_test/summary.md` boilerplate line prints the legacy string `snapshot of [DEV_HOST]'s compass-hybrid-r10`, while the actual pinned attempt count `[129]` and snapshot hash `7672466a0004d615...` correspond to `compass2-clean-r10` (`compass-hybrid-r10` had `142` attempts).
- Nine files in `ledger/benchmark_source.json` and two docs in `harness/agent_docs_manifest.sha256` differ from the newer `robomme_benchmark` checkout (`224ca41`, after PR #36 subgoal annotations); the run itself pinned the earlier upstream `main` revision consistently (`b34d910c7a8a8153...`) across development and all 16 `eval_800` summaries.
- `coordinator_4381bf82.jsonl` L281–302 inspected `dev3` vs Round 1 test failures *after* all 800 test episodes had already been collected (`11:52Z` vs collection `05:00Z`) to answer a user question; no code, tag, or test evaluation was changed afterward.
- `tasks/<abbr>/code.bundle` vs `compass2-robomme-plus` (`687a755c`) has 0 runtime Python differences and 0 active task skill/prompt differences; minor diffs appear only in offline `tests/`/`tools/` scripts and an unused comment in `_template/rebuild/compile_prompt.md` due to privacy path redaction.
- In `meta/SKILL.md`, Sections 5 and 7 include general, task-agnostic engineering lessons from prior Plus development; none restate hidden task parameters, thresholds, or success criteria beyond protocol rule 2.

</details>

## Citations

- Dai, Yinpei, et al. "RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies." *arXiv preprint arXiv:2603.04639*, 2026.
- Physical Intelligence. "$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization." *arXiv preprint arXiv:2504.16054*, 2025.
- Han, Xiaoshen, Jiahang Cao, Xinghang Li, Tao Kong, Hang Lai, and Weinan Zhang. "COMPASS: Bridging Agentic Reasoning and Dexterous Policies via Compiled Task Fields." *arXiv preprint arXiv:2611.37941*, 2026.

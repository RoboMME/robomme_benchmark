# COMPASS2 on RoboMME-Plus (self-evaluated)

COMPASS2 extends COMPASS (*COMpiled Potentials for Action Selection and Steering*) to RoboMME-Plus. For each task, a coding agent writes a task program that runs a frozen $\pi_{0.5}$ base policy (`pi05_baseline`, RoboMME checkpoint step 79999) inside a compiled 3D task field: the program perceives the scene from public RGB-D observations and camera calibration, makes one or a few structured VLM/LLM calls ("compile") on the conditioning video and reset observation, and steers the frozen policy online with field primitives, premise checks, and selective online field rebuilds only when scene assumptions break. Memory mechanism: the conditioning video and reset observation are compiled into an explicit episode-scoped task record (layout, tracked object identities, counts, or order) maintained in program memory during the episode and cleared completely between episodes (fresh subprocess per episode).

- **Submitter:** Shanghai Jiao Tong University, Xiaomi Robotics
- **Track:** Agentic.
- **Code:** [compass-field/compass2-robomme-plus](https://github.com/compass-field/compass2-robomme-plus/tree/63057901b6d863cb92abca7076d13e06d8e5c236) (tag `hybrid-r10-v1`) · [Run instructions](https://github.com/compass-field/compass2-robomme-plus/blob/63057901b6d863cb92abca7076d13e06d8e5c236/README.md#evaluate).
- **Final evaluation solutions:** [programs/](https://github.com/compass-field/compass2-robomme-plus/tree/63057901b6d863cb92abca7076d13e06d8e5c236/programs) (16 frozen per-task programs, byte-identical to the git tree hashes pinned in `MANIFEST.json`).
- **Development logs:** [hybrid-r10-v1 release archive](https://github.com/compass-field/compass2-robomme-plus/releases/tag/hybrid-r10-v1) (`compass2-robomme-plus-dev-logs-hybrid-r10-v1.tar.gz`, SHA-256 `98e8e450be6ca4d27b7a8db4d079ce7d9d0e41898ee9e18e905979fd16a083c8`).
- **Paper / website / blog:** [COMPASS Paper (arXiv:2611.37941)](https://arxiv.org/abs/2611.37941) · [Website](https://compass-field.github.io/) (COMPASS2 is the RoboMME-Plus extension of COMPASS with selective online field rebuilds).
- **Model / checkpoint:** Frozen base policy `pi05_baseline` step 79999 ([`Yinpei/pi05_baseline@80caa59a`](https://huggingface.co/Yinpei/pi05_baseline/tree/80caa59a), file `pi05_baseline/79999.zip`; no COMPASS2-specific weights trained on Plus); compile/rebuild API model `gpt-6.1-sol`; development coding agent Claude Opus 5.5.
- **Parameters:** ~3.3B (frozen `pi05_baseline`; `gpt-6.1-sol` is an API model).
- **Evaluated by:** Shanghai Jiao Tong University, Xiaomi Robotics (self-evaluation on all 800 test episodes; awaiting RoboMME Team verification).

## Results

### Overall results

| Setting | Max Rollouts per task | Success | Total development rollouts | Development API cost | Evaluation API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` | 10 | 508/800 (63.50%) | 97 | ≈$970 | ≈$20 |

Outcomes: 508 successes, 162 failures, 128 timeouts, and 2 errors (10 infrastructure-interrupted `VideoUnmaskSwap` episodes from `vus_v3_test` were completed on the identical frozen tag `vus-plus-v3` in `vus_v3b_test`; counting those 10 interrupted episodes as non-successes gives 502/800 = 62.75%).

### Per-task success

| Suite | Task | `Hybrid` |
| --- | --- | ---: |
| Counting | BinFill | 43/50 (86.00%) |
| Counting | PickXtimes | 34/50 (68.00%) |
| Counting | SwingXtimes | 37/50 (74.00%) |
| Counting | StopCube | 36/50 (72.00%) |
| Permanence | VideoUnmask | 29/50 (58.00%) |
| Permanence | VideoUnmaskSwap | 24/50 (48.00%) |
| Permanence | ButtonUnmask | 42/50 (84.00%) |
| Permanence | ButtonUnmaskSwap | 28/50 (56.00%) |
| Reference | PickHighlight | 26/50 (52.00%) |
| Reference | VideoRepick | 34/50 (68.00%) |
| Reference | VideoPlaceButton | 29/50 (58.00%) |
| Reference | VideoPlaceOrder | 33/50 (66.00%) |
| Imitation | MoveCube | 8/50 (16.00%) |
| Imitation | InsertPeg | 18/50 (36.00%) |
| Imitation | PatternLock | 46/50 (92.00%) |
| Imitation | RouteStick | 41/50 (82.00%) |
| **Overall** | **All tasks** | **508/800 (63.50%)** |

Suite averages: Counting 150/200 (75.00%), Permanence 123/200 (61.50%), Reference 122/200 (61.00%), Imitation 113/200 (56.50%).

## Method details

- **Action space:** `joint_angle`.
- **Demo use:** `Hybrid` uses the released RoboMME-Plus H5 demonstrations ([`Yinpei/robomme_plus_data_h5`](https://huggingface.co/datasets/Yinpei/robomme_plus_data_h5), revision `63cb9b5b`, 3 per task and 5 for `MoveCube` — public RGB-D frames, camera calibration, robot state, task goals, and released training metadata), plus original RoboMME data and simulator (permitted freely in all settings).
- **Training and adaptation:** No model weights are trained or fine-tuned on RoboMME-Plus. For each task, a Claude Opus 5.5 coding agent developed the task program, prompts, and field logic using the released demonstrations, the original RoboMME simulator, and at most 10 counted Plus training-seed starts (97 starts total across 16 tasks; see the audit record below). Later tasks inherited shared core modules from earlier frozen tasks.
- **Inference:** Frozen `pi05_baseline` action chunks executed in part (`EXEC_HORIZON` per program) and steered by the compiled 3D task field; structured compile and selective premise-break rebuild calls go to `gpt-6.1-sol` at each program's requested reasoning effort (150 s timeout, up to 3 retries). `compass2_plus/eval_plus.py` verifies each task's git tree hash against `MANIFEST.json` before launch and runs one fresh simulator process and one fresh method process per episode with no state persisted across episodes.
- **Rollout usage:** N/A (agentic development; all per-task starts are recorded in the development logs and summarized below).

## Agentic development audit record

Auditor: Antigravity (Gemini 4 Neon High), 2026-12-10 (self-review).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Hybrid` | 10 | 97 | FAIL | PASS | FAIL | **FAIL** |

### Development starts per task

| Suite | Task | `Hybrid` starts |
| --- | --- | ---: |
| Counting | BinFill | 7 |
| Counting | PickXtimes | 3 |
| Counting | SwingXtimes | 4 |
| Counting | StopCube | 3 |
| Permanence | VideoUnmask | 8 |
| Permanence | VideoUnmaskSwap | 8 |
| Permanence | ButtonUnmask | 7 |
| Permanence | ButtonUnmaskSwap | 8 |
| Reference | PickHighlight | 6 |
| Reference | VideoRepick | 7 |
| Reference | VideoPlaceButton | 5 |
| Reference | VideoPlaceOrder | 3 |
| Imitation | MoveCube | 10 |
| Imitation | InsertPeg | 10 |
| Imitation | PatternLock | 3 |
| Imitation | RouteStick | 5 |
| **Total** | **All tasks** | **97** |

### Full audit reports

<details>
<summary><code>Hybrid</code> · 10 — FAIL</summary>

# Audit: COMPASS2 / Hybrid / R10 (`hybrid-r10-v1`)

Skill: `robomme_benchmark/doc/skills/audit_robomme_plus.md`.
`<archive>` = `dev-logs-hybrid-r10-v1` (unpacked from `compass2-robomme-plus-dev-logs-hybrid-r10-v1.tar.gz`).
`<repo>` = `compass2-robomme-plus` (`63057901b6d863cb92abca7076d13e06d8e5c236`, tag `hybrid-r10-v1`).
All timestamps are UTC. Inspection was strictly read-only (`attempts.sqlite3` opened with `mode=ro`; no generated code, simulators, or external APIs were executed).

---

## 1. Conclusion

**FAIL** — **breach and missing evidence.**

| Check | Verdict | Basis |
| --- | --- | --- |
| 1. No forbidden information | **FAIL** | **Breach** (unsandboxed execution with forbidden paths directly reachable on the host; baseline/leaderboard figures and cross-task test-like failure feedback included in operator prompts) + **missing evidence** (operator main session excluded and 15 mid-session coordinator resumption prompts stripped during sanitization). *No forbidden read of `robomme_plus` source, `env_metadata/test/`, hidden Plus state, or test files was observed in the 27 inspected developing-subagent transcripts.* |
| 2. Rollout budget | **PASS** | All 97 counted starts in the `hybrid-r10-v1` cutoff (rows 1–97, `<= 10` per task; and all 142 rows including post-freeze `dev2` rows 98–142, also `<= 10` per task) reconcile 1:1 across `attempts.sqlite3`, `starts.jsonl`, all 16 `rpc_<Task>.jsonl` logs, and all 16 `tasks/*/work/starts.log` files, with 0 unfinished starts and 100% released training seeds. |
| 3. No test-time optimization | **FAIL** | **Missing evidence** (no 800-episode test-evaluation log tying test episodes to policy hashes is present; official 800-episode evaluation is pending re-run by the RoboMME team) + **concurrent-test policy iteration / missing evidence** (transcripts show internal Plus test evaluations ran on 2026-12-06 while development continued into 2026-12-07, later briefs cited "test-like" failure modes from earlier tasks, four already-frozen tasks were re-opened on 2026-12-07, and the coordinator session running those tests is excluded). *Static inspection of the frozen code repository shows immutable git tree hashes verified pre-run and no cross-episode state.* |

---

## 2. Scope

- **Method / setting / budget:** COMPASS2; `Hybrid` (stored in `study.json` as `demo&interaction`); 10 Plus simulator starts per task.
- **Tasks:** All 16 RoboMME-Plus tasks (`BinFill`, `ButtonUnmask`, `ButtonUnmaskSwap`, `InsertPeg`, `MoveCube`, `PatternLock`, `PickHighlight`, `PickXtimes`, `RouteStick`, `StopCube`, `SwingXtimes`, `VideoPlaceButton`, `VideoPlaceOrder`, `VideoRepick`, `VideoUnmask`, `VideoUnmaskSwap`).
- **Run identifier:** Study `compass-hybrid-r10`, release cutoff `hybrid-r10-v1` (SQLite attempts `1–97`, `2026-12-05T11:30:38Z` to `2026-12-07T07:24:58Z`; frozen code repo commit `63057901b6d863cb92abca7076d13e06d8e5c236`, tag `hybrid-r10-v1`).
- **Models and checkpoints:** Development by Claude Opus 5.5 subagents (plus one read-only reasoning advisor call with model `fable` in `MoveCube`); compile/query LLM calls via broker using `gpt-6.1-sol` (2,625 requests logged in `llm_broker/broker_dev_window.jsonl`); frozen base policy `Yinpei/pi05_baseline@80caa59a` (`pi05_baseline/79999.zip`, step 79999).
- **Auditor / date:** `Antigravity (Gemini 4 Neon High), 2026-12-10 (self-review)`.
- **Documents the developing agents received:**
  - **Allowed Plus documents (`docs/`, verified against `<archive>/harness/agent_docs_manifest.sha256`):** 11 files (`agentic_development.md`, `PLUS_README.md`, `plus_training_data_format.md`, and `prompt_bundle/{ASPIRE,BENCHMARK,DEMOS,PUBLIC_RULES,RAX,README,RUNTIME}.md`, `prompt_bundle/fixtures/README.md`). All 11 SHA-256 hashes match `robomme_benchmark` commit `3f3af5489b65` (pinned in `<archive>/harness/README.md:9`) byte-for-byte.
  - **Released Plus demonstrations (`demos/`):** HuggingFace `Yinpei/robomme_plus_data_h5` (revision `63cb9b5b`) per-task H5 recordings and `metadata/train/record_dataset_<Task>_metadata.json` (permitted in `Hybrid`).
  - **Original RoboMME:** Clean pinned `robomme` simulator and `Yinpei/robomme_data_lerobot` episodes (permitted freely in all settings).
  - **Operator task briefs and notes:** 15 per-task `<archive>/tasks/<abbr>-plus/README_OPERATOR.md` files (none for `vpb-plus`, whose initial prompt is in `transcripts/VideoPlaceButton/agent-a14192e2f4659d972.jsonl:1`), plus initial prompts and local brief files read by the 27 subagents.
- **Evidence inspected:**
  - `<archive>/ledger/`: `attempts.sqlite3` (read-only), `starts.jsonl`, `study.json`, `benchmark_source.json`, and all 16 `rpc_<Task>.jsonl` files.
  - `<archive>/harness/`: `README.md`, `agent_docs_manifest.sha256`, `counter/{plus_counter.py,sim_server.py}`, `sandbox/{run_sandboxed.sh,test_sandbox.sh}`, `llm/broker.py`, `offline_check/{format_check_task.py,offline_check.py}`.
  - `<archive>/transcripts/`: `MANIFEST.json` and all 27 subagent JSONL transcripts (5,558 total tool calls across 4,942 `Bash`, 303 `Read`, 107 `Write`, 82 `TaskStop`, 41 `SubagentHandback`, 36 `Monitor`, 25 `ToolSearch`, 19 `Edit`, 2 `SendMessage`, 1 `Agent`).
  - `<archive>/tasks/`: all 15 `README_OPERATOR.md` files, all 16 `sim_server.log` and `work/starts.log` files, all 5,303 text files under `tasks/*/work/`, and git commit/tag history across all 16 `code.bundle` archives.
  - `<archive>/llm_broker/`: `broker_dev_window.jsonl` (7,880 lines; 2,625 requests) and `broker.stderr.log`.
  - `<repo>`: `MANIFEST.json`, `README.md`, `compass2_plus/{eval_plus.py,dispatch.py,freeze_study.py,sim_server.py}`, git tree hashes for all 16 `programs/<Task>/` directories, and all 4,402 text files under `programs/`.

---

## 3. Checks 1, 2, and 3

### Check 1: no forbidden information — FAIL (breach + missing evidence)

#### A. Harness isolation — BREACH

Per `audit_robomme_plus.md:46`, Check 1 must **FAIL** *"on a confirmed forbidden read, or on a forbidden path the agent could reach even if unused."*

- **Sandbox unused during development:** Although `<archive>/harness/sandbox/run_sandboxed.sh` (using `bubblewrap` `--unshare-all`) was built and passed its 11-check self-test (`<archive>/harness/README.md:100`), it was **never invoked** by any of the 27 developing subagents (`0` invocations of `bwrap` or `run_sandboxed.sh` across all 4,942 `Bash` tool calls). `<archive>/README.md:24` confirms: *"Because unprivileged `bubblewrap` user namespaces were restricted by host AppArmor on the operator workstation, `sandbox/run_sandboxed.sh` was verified on harness smoke runs while the 16-task developing subagents ran in dedicated clean per-task directories (`dev/<abbr>-plus/`) under explicit non-access directives and socket-only `counter/sim_server.py` access."*
- **Forbidden paths directly reachable on `[DEV_HOST]` and locally:** Every developing subagent executed unsandboxed `Bash`/`Read` commands on the operator workstation and ran remote shell commands via SSH (`[LOCAL_PATH] [EMAIL] '<cmd>'`) directly as `[DEV_USER]` on `[DEV_HOST]`. As documented in `<archive>/harness/README.md:20-24` and every `<archive>/tasks/<abbr>-plus/README_OPERATOR.md` ("Rules for the developing agent", e.g., `bf-plus/README_OPERATOR.md:92-100`), the same host filesystem and user account accessible to the subagents contained:
  - the Plus `robomme_benchmark` checkout (`src/robomme_plus/` task, variation, and scoring source, plus `env_metadata/test/`),
  - the original `robomme_benchmark` checkout at the Plus commit (also containing `src/robomme_plus/`),
  - the installed `robomme_plus` Python environments (`envs/robomme-plus` and `envs/robomme`),
  - `studies/compass-hybrid-r10/` (rollout ledger, `study.json`, `attempts.sqlite3`),
  - `offline_check/` and Plus test evaluation directories (`[LOCAL_PATH] (Plus test evaluations)`),
  - forbidden local directories on the operator workstation (`transcripts/VideoPlaceButton/agent-a14192e2f4659d972.jsonl:1`: *"Locally, stay out of `[LOCAL_PATH]`, `[LOCAL_PATH]` and `[LOCAL_PATH]`"*).
- **Direct demonstration of host-wide visibility:** Unsandboxed filesystem and process visibility on `[DEV_HOST]` is directly evidenced by commands such as `find / -maxdepth 6 -type d -iname "*buttonunmaskswap*" | grep -v robomme_plus | grep -v plus_data` (`transcripts/ButtonUnmaskSwap/agent-ad86c394d579917dd.jsonl:97`) and `ps aux | grep sim_server.py` (`transcripts/VideoRepick/agent-a93395f79971ce5ea.jsonl:33`). Relying on honor-system text rules when forbidden paths are reachable fails Check 1.

#### B. Operator prompts — BREACH (baseline results & concurrent test-run failure feedback)

Protocol Rule 2 (`robomme_benchmark/src/robomme_plus/README.md:113-120`) forbids exposing developing agents to *"baseline results"*, *"submissions"*, or *"test results during development"*.

- **Baseline / leaderboard figures provided in initial prompts:**
  - `transcripts/ButtonUnmaskSwap/agent-ad86c394d579917dd.jsonl:1`: *"The overall goal is first place in the Plus leaderboard's Hybrid-R10 column; the best published ButtonUnmaskSwap score there is about 28–30%, so this task is a big opportunity."*
  - `transcripts/MoveCube/agent-a23f766cda4ef3341.jsonl:1`: *"the best published MoveCube score anywhere is about 22% and only ~2% in Hybrid-R10, so even a modest success rate is a big gain."*
  - `transcripts/BinFill/agent-ac63fb0e0b4f54a7f.jsonl:1`: *"Ongoing distractors on hard. Per the leaderboard description: 'Conveyor arrivals and ongoing distractors add counting challenges for hard cases.'"* (wording not present in the allowed `PLUS_README.md` task table).
- **Cross-task failure feedback from concurrent internal test runs:**
  - Transcripts explicitly confirm internal Plus test runs executed concurrently with development on 2026-12-06 (`VideoPlaceOrder` `agent-a17a6ba39c69235a5.jsonl:1` at `04:48Z`: *"a VideoPlaceButton test evaluation is using it right now"*; `PickHighlight` `agent-ac53491fbcb285ff4.jsonl:1` at `13:26Z`: *"an internal test run is also using it"*; `VideoRepick` `agent-a51a02a3b42bd297c.jsonl:1` at `14:55Z`: *"internal test runs use it too"*).
  - Five subsequent task prompts on 2026-12-06 (`SwingXtimes` `agent-a8e5b71b0a04345b8.jsonl:1`, `StopCube` `agent-aaeeed4fb6b82f10e.jsonl:1`, `InsertPeg` `agent-adabfc0200217b112.jsonl:1`, `PatternLock` `agent-a113d6aca64a3f74f.jsonl:1`, `RouteStick` `agent-a63abd3a8f9bfbef7.jsonl:1`) explicitly relay failure patterns from held-out / test-like runs of earlier tasks: *"Other tasks succeeded on their 3 training seeds but lost many test-like episodes because the runner raised errors on scenes unlike the demos"* / *"lost test-like episodes because they raised on unfamiliar scenes or ran out of steps."*

#### C. Transcript and coordinator coverage — MISSING EVIDENCE

- **Operator main session excluded:** `<archive>/README.md:14` states that the coordinator main session (`431a6014-24f6-48ed-b7f9-c808326296a1`), which ran the concurrent internal test evaluations and authored the Dec 6–7 subagent briefs, was excluded from the archive.
- **15 mid-session coordinator resumption prompts stripped:** Because transcript sanitization removed `isMeta` records (`<archive>/README.md:14`), every mid-session coordinator resumption prompt waking up a subagent after `SubagentHandback` is absent from the JSONL files (`user_text_between=0` across 15 resumptions in 9 subagents):
  - `MoveCube` (`agent-a23f766cda4ef3341.jsonl` L74→L76, L920→L922),
  - `VideoUnmaskSwap` (`agent-a7172a2b5cb342ef4.jsonl` L555→L557, 5h17m gap before round 2 `vus-plus-v2`),
  - `VideoUnmask` (`agent-ab797dda1e324f4ad.jsonl` L602→L604, 3h32m gap before round 2 `vu-plus-v2`; and `agent-aa81cd01d65992655.jsonl` L487→L489, L490→L492, L508→L510),
  - `VideoRepick` (`agent-a51a02a3b42bd297c.jsonl` L657→L659, 2h15m gap before round 2 `vr-plus-v2`; L972→L974; and `agent-ac7f8d10707575fe8.jsonl` L335→L337, L441→L443),
  - `StopCube` (`agent-aaeeed4fb6b82f10e.jsonl` L502→L504),
  - `PatternLock` (`agent-a113d6aca64a3f74f.jsonl` L570→L572),
  - `InsertPeg` (`agent-a52061bb0144f727f.jsonl` L309→L311, L375→L377, L397→L399).
- Because internal test runs were active during this exact window, omitting the coordinator session and these 15 resumption prompts leaves an evidence gap that could hide test-result feedback into development.

#### D. What the inspected logs and artifacts show was clean

- **No forbidden read observed in the inspected logs:** Scanning all 27 subagent transcripts (4,942 `Bash`, 303 `Read`, 107 `Write`, 19 `Edit` calls), all 15 `README_OPERATOR.md` files, all 5,303 text files in `tasks/*/work/`, all 7,880 lines in `llm_broker/broker_dev_window.jsonl`, and all 4,402 text files in `<repo>/programs/` found **no forbidden read** of `robomme_plus` source code, `env_metadata/test/`, hidden Plus simulator state, or test-evaluation files.
- **Blocked probe:** One `Bash` command in `VideoPlaceButton` (`agent-a14192e2f4659d972.jsonl:100`) checking `import robomme_plus` in the eval environment was denied by the permission classifier (`L101: Permission for this action was denied`); per `audit_robomme_plus.md:47`, a blocked attempt is not a failure.
- **Allowed docs and training metadata provenance:** All 11 files in `harness/agent_docs_manifest.sha256` match `robomme_benchmark@3f3af5489b65` byte-for-byte. All numeric task details in `tasks/*/README_OPERATOR.md` and task notes (e.g., `PatternLock` grid scale/stick angle, `RouteStick` spacing/yaw/board motion `0.07 m` / `2.0 s` / `1.5 s`, `InsertPeg` `hole_width_m`, `MoveCube` tool parameters/layouts, `ButtonUnmask`/`ButtonUnmaskSwap` deadlines `90`/`180`) come directly from the released `Hybrid` training metadata (`env_metadata/train/record_dataset_<Task>_metadata.json`) or the allowed `prompt_bundle/PUBLIC_RULES.md`.
- **Frozen programs:** `<repo>/programs/` contains `0` imports or references to `robomme_plus` or `env_metadata/test/`.

---

### Check 2: rollout budget — PASS

- **Authoritative SQLite ledger (`<archive>/ledger/attempts.sqlite3`, opened `mode=ro`):**
  - SHA-256 `cec2214f5095c7f3729499194aa2cb687174ccf74b04a2595d3c0ec05fee776c` matches `<archive>/INDEX.json:27`.
  - `config` table: `method="compass"`, `setting="demo&interaction"` (`Hybrid`), `budget=10`, `accounting_version=2`.
  - **Cutoff for `hybrid-r10-v1` (rows `1–97`, `2026-12-05T11:30:38Z` to `2026-12-07T07:24:58Z`):** `97` total starts across 16 tasks (`3` to `10` per task; every task `<= 10`), `0` unfinished (`ended IS NULL` = 0), `0` invalid seeds, `0` test seeds.
  - **Post-freeze rows `98–142` (`2026-12-07T10:46:30Z` to `2026-12-07T21:50:15Z`):** `45` later starts (`dev2` clean-rerun experiments appended to the same ledger). Even across all `142` rows (`1–142`, contiguous IDs), every task remains `<= 10` starts, `0` unfinished, `0` invalid seeds.
  - **Cutoff alignment with frozen code:** All 16 frozen tag commits in `<repo>/MANIFEST.json` were committed between `2026-12-06T04:33:17Z` (`vpb-plus-v3`) and `2026-12-07T06:00:17Z` (`vr-plus-v3`) — strictly before row 97 ended (`2026-12-07T07:24:58Z`) and more than 3 hours before row 98 started (`2026-12-07T10:46:30Z`). For 14/16 tasks, the final attempt in rows `1–97` ran the exact frozen `MANIFEST.json` commit; for `PickXtimes` (`px-plus-final`) and `VideoPlaceButton` (`vpb-plus-v3`), the final tag was committed immediately after the task's last cutoff start with no additional start spent.
- **All non-final and failed starts properly counted:**
  - Attempt #1 (`BinFill`, `2026-12-05T11:30:38Z`, seed `1380945633`, `policy_revision="harness-smoke-e872b474297d"`, 5 hold steps): harness builder verification start, annotated via `note` in `starts.jsonl` and `bf-plus/work/starts.log`, counted in `BinFill`'s `7/10`.
  - Attempts #81 (`RouteStick`, seed `1822726029`) and #82 (`InsertPeg`, seed `2135389715`): failed during simulator setup due to host GPU driver mismatch (`RuntimeError: Failed to find a supported physical device "cuda:0"`), logged as `start_failed` in `starts.jsonl` and `ok: false` in `rpc_*.jsonl`, and counted in SQLite because `Study.reserve()` commits before environment construction (`harness/counter/plus_counter.py:94-118`).
  - Discarded first `InsertPeg` attempt (`agent-adabfc0200217b112`, 8 starts): all 8 starts remain counted in `InsertPeg`'s `10/10` total, leaving only 2 starts for the clean redo (`agent-a52061bb0144f727f`).
- **Four-way trace reconciliation:**
  - `ledger/starts.jsonl` (425 lines): `142` `start_requested` = `142` SQLite rows (0 per-task discrepancy); `140` `start_reserved` + `2` `start_failed` (IDs 81, 82) = `142`; `140` `closed` (exact match to the 140 reserved IDs); `1` `note` (ID 1); `0` `start_refused`.
  - `ledger/rpc_<Task>.jsonl` (all 16 files): `142` total `reset` calls (`140` `ok: true`, `2` `ok: false` for IDs 81 and 82), matching SQLite 1:1 per task.
  - `tasks/<abbr>-plus/work/starts.log` (all 16 files): `96` `start ` lines + `1` noted harness smoke start (`bf-plus`) = `97`, matching SQLite rows `1–97` 1:1 on all 16 tasks.
  - `tasks/*/sim_server.log`: confirms socket listeners read budget counts from the shared study ledger.
- **Seed validity:** All 16 task seed sets in `ledger/study.json` match `robomme_benchmark/src/robomme_plus/env_metadata/train/record_dataset_<Task>_metadata.json` identically (16/16) and are 100% disjoint from `env_metadata/test/`. Every attempt in rows `1–142` used a released training seed.
- **No uncounted Plus starts observed:** No direct `robomme_plus` simulator start or demonstration replay was observed in the 27 transcripts, and `harness/offline_check/{format_check_task.py,offline_check.py}` read only offline H5/Parquet files with zero simulator calls.

---

### Check 3: no test-time optimization — FAIL (missing evidence + concurrent-test policy iteration)

#### A. Frozen evaluation code and runtime isolation — clean (static check)

- **Immutable frozen repository:** `<repo>` is clean at commit `63057901b6d863cb92abca7076d13e06d8e5c236` (tag `hybrid-r10-v1`). All 16 `programs/<Task>/` directories hash identically to the `tree` IDs in `<repo>/MANIFEST.json` (`16/16` verified against `HEAD:programs/<Task>`).
- **Per-episode enforcement in the evaluation driver:**
  - `compass2_plus/dispatch.py:56-62,92-93` recomputes each task directory's git tree hash against `MANIFEST.json` before launching any episode and refuses to run on mismatch.
  - `compass2_plus/eval_plus.py:179-248` spawns a fresh one-episode `sim_server.py` and a fresh method subprocess per episode under a frozen `benchmark_io.evaluation.EvaluationStudy` (`freeze_study.py:80-82`), refuses to overwrite an existing episode directory (`ep_dir.mkdir(exist_ok=False)`), and never retries episodes.
  - Static inspection of all 16 task runners (`programs/<Task>/sim/robomme/plus_run*.py`) shows all runtime writes are confined to the per-episode `--out` directory (`log.txt`, `packet_reset.json`, `compiled.json`, `record.json`, `premise_trace.jsonl`); no cross-episode memory, cache, prompt edit, or weight update is persisted across episodes.

#### B. Missing test-evaluation records & concurrent internal test feedback — FAIL

- **Missing 800-episode evaluation record:** Neither `<archive>` nor `<repo>` includes test-evaluation logs (`results.jsonl`, `run.jsonl`, `summary.json`, `benchmark_outcome.json`, or a frozen `EvaluationStudy` manifest) tying test episodes to the evaluated policy hashes. Official 800-episode evaluation is pending re-run by the RoboMME team from the frozen commit `63057901b6d863cb92abca7076d13e06d8e5c236`. Per `audit_robomme_plus.md:86-90`, evidence tying each test episode to the policy that ran it is required for Check 3 to pass.
- **Policy revisions after concurrent internal test runs (unverified / breach risk):**
  - As documented under Check 1B–C, internal Plus test evaluations ran on 2026-12-06 concurrently with development (`VideoPlaceOrder` L1 at `04:48Z`, `PickHighlight` L1 at `13:26Z`, `VideoRepick` L1 at `14:55Z`).
  - Five later Dec 6 briefs (`SwingXtimes`, `StopCube`, `InsertPeg`, `PatternLock`, `RouteStick`) explicitly referenced failure modes observed on "test-like" episodes of earlier tasks.
  - Four tasks that had already been frozen on Dec 6 (`bf-plus-final` `17:16Z`, `vr-plus-v2` `19:17Z`, `vu-plus-v2` `20:18Z`, `vus-plus-v2` `19:56Z`) were re-opened on `2026-12-07T04:17Z` and updated to `bf-plus-v2`, `vr-plus-v3`, `vu-plus-v3`, and `vus-plus-v3`, and `VideoUnmaskSwap`, `VideoUnmask`, and `VideoRepick` had already been resumed at `2026-12-06T18:27Z` via stripped coordinator prompts.
  - Because the operator main session (`431a6014-24f6-48ed-b7f9-c808326296a1`) and those resumption prompts are absent from the archive, the evidence cannot verify that internal test results were not used by the operator to adjust policies or select among policy versions (`audit_robomme_plus.md:75-76`).

---

## 4. Per-task rollouts

All starts reconcile 1:1 across `ledger/attempts.sqlite3` (`mode=ro`), `ledger/starts.jsonl`, `ledger/rpc_<Task>.jsonl`, and `tasks/<abbr>-plus/work/starts.log`. Every seed used belongs to the official released training set in `robomme_benchmark/src/robomme_plus/env_metadata/train/` (disjoint from `env_metadata/test/`). Zero starts are unfinished (`ended IS NULL` = 0).

| Task | Budget | Starts (`hybrid-r10-v1`, rows 1–97) | Post-freeze starts (rows 98–142) | Total SQLite starts (rows 1–142) | Frozen tag (commit UTC) | Seed validity (rows 1–97 seeds × count) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| BinFill | 10 | 7\* | 3 | 10 | `bf-plus-v2` (`2026-12-07T05:26:22Z`) | Valid released train seeds: `1380945633`×3\*, `1332058911`×2, `1097242262`×2 |
| ButtonUnmask | 10 | 7 | 3 | 10 | `bu-plus-final` (`2026-12-06T13:16:56Z`) | Valid released train seeds: `1567058032`×2, `2043653783`×3, `1878721550`×2 |
| ButtonUnmaskSwap | 10 | 8 | 2 | 10 | `bus-plus-final` (`2026-12-06T10:52:01Z`) | Valid released train seeds: `149013089`×3, `438646560`×2, `1157842054`×3 |
| InsertPeg | 10 | 10† | 0 | 10 | `ip-plus-v2` (`2026-12-07T05:13:21Z`) | Valid released train seeds: `1365734056`×1, `2135389715`×5†, `2082027877`×4 |
| MoveCube | 10 | 10 | 0 | 10 | `mc-plus-final` (`2026-12-06T13:45:33Z`) | Valid released train seeds (of 5): `2026201903`×1, `2027403934`×6, `2026522092`×3 |
| PatternLock | 10 | 3 | 3 | 6 | `pl-plus-final` (`2026-12-06T21:33:43Z`) | Valid released train seeds: `1223285224`×1, `1583389125`×1, `760060850`×1 |
| PickHighlight | 10 | 6 | 4 | 10 | `ph-plus-final` (`2026-12-06T17:12:32Z`) | Valid released train seeds: `1115689320`×2, `1794738199`×2, `1650955332`×2 |
| PickXtimes | 10 | 3 | 7 | 10 | `px-plus-final` (`2026-12-06T18:26:08Z`) | Valid released train seeds: `2083218884`×1, `1702144992`×1, `1646712862`×1 |
| RouteStick | 10 | 5† | 3 | 8 | `rs-plus-final` (`2026-12-06T22:16:03Z`) | Valid released train seeds: `1882199712`×1, `1178335854`×2, `1822726029`×2† |
| StopCube | 10 | 3 | 3 | 6 | `sc-plus-final` (`2026-12-06T20:42:19Z`) | Valid released train seeds: `1085639442`×1, `1705263663`×1, `1637987667`×1 |
| SwingXtimes | 10 | 4 | 4 | 8 | `sx-plus-final` (`2026-12-06T19:45:11Z`) | Valid released train seeds: `1133203492`×1, `1822653288`×2, `1369628921`×1 |
| VideoPlaceButton | 10 | 5 | 3 | 8 | `vpb-plus-v3` (`2026-12-06T04:33:17Z`) | Valid released train seeds: `1155046303`×1, `1911834806`×1, `1073749011`×3 |
| VideoPlaceOrder | 10 | 3 | 3 | 6 | `vpo-plus-final` (`2026-12-06T05:47:04Z`) | Valid released train seeds: `1834444142`×1, `1775545447`×1, `2124331336`×1 |
| VideoRepick | 10 | 7 | 3 | 10 | `vr-plus-v3` (`2026-12-07T06:00:17Z`) | Valid released train seeds: `1470886341`×2, `1284088509`×3, `1863484279`×2 |
| VideoUnmask | 10 | 8 | 2 | 10 | `vu-plus-v3` (`2026-12-07T05:53:32Z`) | Valid released train seeds: `1656454887`×2, `1751945273`×2, `1497627596`×4 |
| VideoUnmaskSwap | 10 | 8 | 2 | 10 | `vus-plus-v3` (`2026-12-07T05:26:17Z`) | Valid released train seeds: `1243015950`×4, `1900429819`×1, `1618074148`×3 |
| **Total** | **160** | **97** | **45** | **142** | **All 16 frozen before row 98** | **142/142 released train seeds; 0 test seeds** |

\* `BinFill` includes Attempt #1 (harness builder verification start on `2026-12-05T11:30:38Z`, seed `1380945633`, 5 hold steps).
† `RouteStick` Attempt #81 (seed `1822726029`) and `InsertPeg` Attempt #82 (seed `2135389715`) failed during env setup (`RuntimeError: Failed to find a supported physical device "cuda:0"`) and are properly counted; `InsertPeg` also counts all 8 starts of the quarantined first attempt (`agent-adabfc0200217b112`).

---

## 5. Notes

- `VideoPlaceButton` (`vpb-plus`) has no `README_OPERATOR.md` file; its full initial prompt is preserved in `transcripts/VideoPlaceButton/agent-a14192e2f4659d972.jsonl:1`.
- An earlier `InsertPeg` attempt (`agent-adabfc0200217b112`) calibrated offline against ground-truth poses recorded by its original-RoboMME fake-Plus harness (`fake_plus_ip.py`); the operator quarantined that branch and ran a clean redo (`agent-a52061bb0144f727f`) within the remaining 2 starts.
- One read-only reasoning advisor subagent (`Fable advisor: cue grasp`, model `fable`) was invoked from `MoveCube` (`agent-a23f766cda4ef3341.jsonl:614`) with no simulator or filesystem tools, reasoning strictly over observed demo and rollout measurements.
- `llm_broker/broker_dev_window.jsonl` logs 7,880 lines (`2,625` requests, `2,624` dispatches, `2,622` results, `1` timeout, `6` rejects, `2` starts) from `2026-12-05T12:24:12Z` to `2026-12-07T06:20:35Z`, all using `gpt-6.1-sol`, with 0 forbidden-keyword hits.
- `code.bundle` archives in `tasks/*/code.bundle` were rewritten with `git fast-export` to scrub local paths and host aliases (`README.md:25`), which alters commit SHAs relative to `MANIFEST.json` while preserving commit timestamps, tags, and code diffs; `MANIFEST.json` records both `pre_redaction_tree` and post-redaction `tree` hashes and notes AST-equivalence of all evaluated runtime Python code.
- Because the developing subagents ran unsandboxed, Check 2's assurance against uncounted simulator starts outside `sim_server.py` rests on log inspection (0 direct `robomme_plus` invocations observed across 4,942 `Bash` calls) rather than OS-level sandbox enforcement.
- Privacy sanitization in `tasks/*/code.bundle` left an unredacted author email address in several annotated tag headers (not a protocol failure, noted for release hygiene).

</details>

## Citations

- Dai, Yinpei, et al. "RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies." *arXiv preprint arXiv:2603.04639*, 2026.
- Physical Intelligence. "$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization." *arXiv preprint arXiv:2504.16054*, 2025.
- Han, Xiaoshen, Jiahang Cao, Xinghang Li, Tao Kong, Hang Lai, and Weinan Zhang. "COMPASS: Bridging Agentic Reasoning and Dexterous Policies via Compiled Task Fields." *arXiv preprint arXiv:2611.37941*, 2026.

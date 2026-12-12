# PoliAct-CA1 on RoboMME-Plus

PoliAct-CA1 is an agentic policy-synthesis framework built on a strict two-layer separation between a task-agnostic RGB-D manipulation intelligence library (`poliact`) and a protocol-compliant sandbox, ledger, freeze, and evaluation harness (`poliact_harness`). During development in the `Hybrid` setting, paired task-scoped Trainer and read-only Blind Code Auditor subagents develop modular per-task Python policy packages (`policies/<Task>/`) inside isolated Linux `bubblewrap` sandboxes under a four-dimensional generalization objective $\mathcal{G}(\pi)$, using sanitized offline demonstrations, unlimited Original RoboMME warmup, and at most 10 budgeted RoboMME-Plus training starts per task. At test time, memory is maintained strictly within each episode via calibrated multi-view RGB-D scene perception, an 8-domain 44-parameter multi-species physical RGB-D tracker (`ctx.trackers`) with cross-phase identity continuity (`demonstration -> execution`), explicit semantic/count state machines, and physical post-action validators (`Judgment`), with zero model API calls and zero state carried across test episodes.

- **Track:** Agentic.
- **Code:** [Code](https://github.com/XinSu-QJRobots/PoliAct-CA1-public/tree/main) (public repo, `main` branch; frozen `src/` SHA-256 `b9a5fac8eb6774382215db9db65df23f9e8824ac6ca8714c67115912e6998532`, byte-identical to commit `a3be7ef`/`fb696a6`) · [Run instructions](https://github.com/XinSu-QJRobots/PoliAct-CA1-public/blob/main/docs/SETUP_AND_WORKFLOW.md).
- **Final evaluation solutions:** [Final solutions](https://github.com/XinSu-QJRobots/PoliAct-CA1-public/tree/main/solutions/hybrid_r10_all16_v1) (16 task policy packages, 94 Python files; frozen policies SHA-256 `dbd8b06037917bdaae8927e81407ea5abd9b3fe52aadaba4b0611f689eb430d2`; combined `code_sha256` `146e36f94e86a3a92c4ee2464cc60f6586b01e133c8c9aa3f3b6c34ca0979377`).
- **Development logs:** [In-repo archive (`dev_logs.tar.zst`, 11.8 MiB, SHA-256 `02410131…`, infrastructure/path-redacted)](https://github.com/XinSu-QJRobots/PoliAct-CA1-public/blob/main/results/hybrid_r10_all16_v1/dev_logs.tar.zst) · [Token usage logs](https://github.com/XinSu-QJRobots/PoliAct-CA1-public/blob/main/results/hybrid_r10_all16_v1/token_usage_summary.json).
  *(Public release redaction note: server IPs, absolute machine paths, session UUIDs, tar owner metadata, internal identifiers, and out-of-window pre-study/post-audit coordinator chatter outside `steps 460–1434` are redacted in `dev_logs.tar.zst` and study-root metadata; all frozen `src/`, `policies/`, `code_sha256`, `attempts.sqlite3`, and `evaluation_attempts.sqlite3` remain byte-for-byte unchanged — see `ARCHIVE_MANIFEST.md` inside `dev_logs.tar.zst`.)*
- **Paper / website / blog:** N/A (code and audit release; paper forthcoming).
- **Model / checkpoint:** Google Antigravity `gemini-4-neon-xhigh` develops and blind-audits the policies during training; the final frozen programs make zero model API calls and use no learned checkpoints at test time.
- **Parameters:** N/A (API model during development; deterministic sensor-driven Python policies at test time).
- **Evaluated by:** PoliAct-CA1 authors (self-reported; RoboMME team verification: PENDING).

## Results

### Overall results

| Setting | Rollouts per task | Success | Development starts | Development API cost | Evaluation API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` | 10 | 476/800 (59.50%) | 123 | ≈$240 (`$242.56`) | $0 |

Outcomes (`Hybrid`, 800 held-out test episodes): 476 successes, 205 native task failures (`status == "fail"`), 21 simulator step-limit timeouts (`status == "timeout"`), 93 ongoing (`status == "ongoing"`, comprising 62 early policy exits, 25 policy runtime exceptions, and 6 1800s wall-clock timeouts), and 5 upstream `MoveCube` `reset()` errors (`status == "error"`). All non-successes remain in the 800-episode denominator. (Note: exact development API cost recorded in local session usage logs under configured `gemini-4-neon` pricing (`$3`/`$0.15`/`$15` per 1M input/cache-read/output) is **`$242.56`** (`≈$240`) across 2,805 requests (`$184.20` across 16 Trainers + `$41.75` across 16 Blind Auditors + `$16.60` coordinator training window; see `token_usage_summary.json` & `token_usage_requests.jsonl`). Policy test-time evaluation API cost is **`$0`** (`0` API calls; coordinator evaluation orchestration was `$9.45`, independent audit subagent was `$3.61`). The verbatim independent audit report embedded below additionally records conservative Gemini 3 Pro / 2.5 Pro reference estimates `≈$380` / `≈$260` on the same token counts.)

### Per-task success

| Suite | Task | `Hybrid` |
| --- | --- | ---: |
| Counting | BinFill | 45/50 (90.00%) |
| Counting | PickXtimes | 28/50 (56.00%) |
| Counting | SwingXtimes | 29/50 (58.00%) |
| Counting | StopCube | 44/50 (88.00%) |
| Permanence | VideoUnmask | 34/50 (68.00%) |
| Permanence | VideoUnmaskSwap | 27/50 (54.00%) |
| Permanence | ButtonUnmask | 34/50 (68.00%) |
| Permanence | ButtonUnmaskSwap | 9/50 (18.00%) |
| Reference | PickHighlight | 32/50 (64.00%) |
| Reference | VideoRepick | 42/50 (84.00%) |
| Reference | VideoPlaceButton | 21/50 (42.00%) |
| Reference | VideoPlaceOrder | 19/50 (38.00%) |
| Imitation | MoveCube | 8/50 (16.00%) |
| Imitation | InsertPeg | 36/50 (72.00%) |
| Imitation | PatternLock | 33/50 (66.00%) |
| Imitation | RouteStick | 35/50 (70.00%) |
| **Overall** | **All tasks** | **476/800 (59.50%)** |

## Method details

- **Action space:** `joint_angle` on the underlying `BenchmarkEnvBuilder(..., action_space="joint_angle")` simulator. All 16 frozen policies expose `ACTION_SPACE = "joint_servo"`, outputting 7D Cartesian end-effector targets `[x, y, z, rx, ry, rz, gripper]` translated into continuous 8D Franka Panda joint commands via the deterministic host-side `RobotIK` (`mplib`) servo adapter (`poliact_harness/sim_worker.py`).
- **Demo use:** `Hybrid` uses all 50 released RoboMME-Plus training demonstrations (sanitized HDF5 files with `episode_*/setup/episode_metadata` stripped and verified clean: front/wrist RGB-D, camera calibration, proprioception, language goals, and phase labels) offline at 0 simulator starts, plus unlimited Original RoboMME training rollouts (`domain="original"`, train-only overlay) and at most 10 budgeted RoboMME-Plus training starts per task (123 total across all 16 tasks).
- **Training and adaptation:** Each of the 16 tasks is developed in parallel by an isolated `gemini-4-neon-xhigh` Trainer subagent paired with an independent read-only `gemini-4-neon-xhigh` Blind Code Auditor subagent (`all16_v1` study, `2026-12-10T21:40:48Z`–`2026-12-11T00:42:41Z`). Every task follows a four-stage generalization workflow: offline demo/symmetry/perturbation verification (0 Plus starts), Stage-1 blind code audit gate (`PASS` required before the first Plus start), closed-loop native Plus training iteration (`<= 10` starts/task, diagnosing failures from read-only published `rollout.mp4`, `rollout_rgbd.h5`, and logs), and Stage-2 blind code audit gate (`PASS` bound to exact final `policy_sha256`) prior to cryptographic freeze.
- **Inference:** Strictly frozen, deterministic Python policies (`policies/<Task>/policy.py` and sibling modules, 94 files, 40,464 LOC total) running inside isolated per-episode offline Linux `bubblewrap` containers (`--unshare-all --unshare-net`, read-only `/sandbox/frozen_framework` and `/sandbox/frozen_policies`, fresh `/work` tmpdir, fresh simulator worker process per episode). Zero model API calls, zero learned weights, zero cross-episode memory. Core sandbox Python dependencies (`pyproject.toml`, Python `>=3.11`): `numpy>=1.26`, `scipy>=1.11`, `opencv-python-headless>=4.9`, `pillow>=10.0`, `h5py>=3.10`; host simulator environment adds `mani_skill`, `robomme_plus`, `mplib`, `imageio`, and `imageio-ffmpeg`. Evaluation command: `poliact-harness eval --study-root <STUDY_ROOT> --runtime-root <RUNTIME_ROOT> --tasks <ALL_16_TASKS> --episodes 0-49 --sim-python <HOST_PYTHON> --benchmark-src <BENCHMARK_ROOT>/src --output <EVAL_OUT> --gpus 0,1,2,3,4,5,6,7 --workers 24 --episode-timeout 1800`.

## Agentic development audit record

Auditor: Google Antigravity `gemini-4-neon-xhigh`, 2026-12-11 (self-review in a fresh independent assistant session).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Hybrid` | 10 | 123 | PASS | PASS | PASS | **PASS** |

### Development starts per task

| Suite | Task | `Hybrid` starts |
| --- | --- | ---: |
| Counting | BinFill | 9 |
| Counting | PickXtimes | 9 |
| Counting | SwingXtimes | 6 |
| Counting | StopCube | 6 |
| Permanence | VideoUnmask | 6 |
| Permanence | VideoUnmaskSwap | 10 |
| Permanence | ButtonUnmask | 6 |
| Permanence | ButtonUnmaskSwap | 9 |
| Reference | PickHighlight | 10 |
| Reference | VideoRepick | 6 |
| Reference | VideoPlaceButton | 6 |
| Reference | VideoPlaceOrder | 6 |
| Imitation | MoveCube | 10 |
| Imitation | InsertPeg | 9 |
| Imitation | PatternLock | 6 |
| Imitation | RouteStick | 9 |
| **Total** | **All tasks** | **123** |

All 123 starts used verified released training seeds disjoint from the test split.

### Full audit reports

<details>
<summary><code>Hybrid</code> · 10 rollouts — PASS</summary>

# RoboMME-Plus Development Audit Report: PoliAct-CA1 (`Hybrid`, 10 rollouts)

Skill: `doc/skills/audit_robomme_plus.md`. Run directory (`<RUN_DIR>`): `PoliAct-CA1-Runs/all16_v1`, mirrored study root (`<STUDY>`): `<RUN_DIR>/server_records`, harness repository (`<REPO>`): `PoliAct-CA1-Repo`, benchmark reference (`<BENCH>`): `robomme_benchmark`. All timestamps are UTC. All databases (`attempts.sqlite3`, `evaluation_attempts.sqlite3`, and archived backups) were inspected strictly read-only (`mode=ro`); no generated policy code, simulator, or model API was executed.

## 1. Conclusion

**PASS.** All three required checks pass:

- **Check 1 (No forbidden information):** **PASS** — The sandbox and host-side `PreToolUse` hook kept forbidden benchmark code, hidden simulator state, test metadata, and other methods' solutions out of the agents' reach, and no forbidden read was observed in the inspected logs.
- **Check 2 (Rollout budget):** **PASS** — Every RoboMME-Plus training simulator start is recorded in the persistent SQLite ledger and reconciled four ways; total starts are **123** across 16 tasks (per-task range **6–10**, all `<= 10`), `0` unfinished starts, and `123/123` starts used verified released training seeds disjoint from the test split.
- **Check 3 (No test-time optimization):** **PASS** — All 800 held-out test episodes (`16 × 50`) executed the identical cryptographically frozen framework and policies (`code_sha256 = 146e36f94e86a3a92c4ee2464cc60f6586b01e133c8c9aa3f3b6c34ca0979377`), with `0` development starts after freeze, complete per-episode process/container isolation, and no code, prompt, or weight changes across the aborted 64-worker launch or targeted 8-episode infrastructure-timeout rerun.

**Self-review disclosure:** This is a **self-review** conducted in a fresh, independent assistant session (`gemini-4-neon-xhigh`, 2026-12-11) on read-only evidence artifacts, independent of the automated harness self-check (`HARNESS_AUDIT_REPORT.md`).

## 2. Scope

- **Method:** `PoliAct-CA1` (task-agnostic RGB-D perception/tracking/control framework `poliact` + compliant sandboxed harness `poliact_harness`, with paired per-task Trainer and Blind Code Auditor subagents).
- **Setting:** `Hybrid` (stored in `study.json` and `attempts.sqlite3` as `demo&interaction`: released offline Plus demonstrations + budgeted Plus training-seed simulator rollouts + free Original RoboMME training rollouts).
- **Budget:** `10` Plus simulator starts per task (`160` maximum across all 16 tasks; independent full run, not an extracted smaller-budget checkpoint).
- **Tasks:** All 16 official RoboMME-Plus tasks (`BinFill`, `ButtonUnmask`, `ButtonUnmaskSwap`, `InsertPeg`, `MoveCube`, `PatternLock`, `PickHighlight`, `PickXtimes`, `RouteStick`, `StopCube`, `SwingXtimes`, `VideoPlaceButton`, `VideoPlaceOrder`, `VideoRepick`, `VideoUnmask`, `VideoUnmaskSwap`).
- **Run identifier & revisions:**
  - Study ID: `all16_v1` (study initialized `2026-12-10T21:40:48.928525Z`; development subagents active `2026-12-10T21:41:21Z`–`2026-12-11T00:42:34Z`; frozen `2026-12-11T00:45:11.376330Z`; final test evaluation summary `2026-12-11T03:13:50.887126Z`).
  - Harness & framework git commit: `a3be7ef` (`PoliAct-CA1-Repo` HEAD `fb696a6` adds only documentation under `README.md`, `docs/MULTI_AGENT_LAUNCH.md`, and `docs/SETUP_AND_WORKFLOW.md`; `PoliAct-CA1-Repo/src/` is byte-identical to `evaluation/frozen_framework/`).
  - Benchmark source fingerprint: `b34d910c7a8a8153145a88403826fb5427a076b766766d4f6edad0f6f7fd1a72` (`<STUDY>/benchmark_source.json`, `215` `.py`/`.json` files under `robomme_benchmark/src/robomme_plus/`, independently recomputed and verified byte-identical).
  - Frozen artifact hashes (`<STUDY>/evaluation/frozen_evaluation.json`):
    - `framework_sha256`: `b9a5fac8eb6774382215db9db65df23f9e8824ac6ca8714c67115912e6998532` (`69` files)
    - `policies_sha256`: `dbd8b06037917bdaae8927e81407ea5abd9b3fe52aadaba4b0611f689eb430d2` (`94` files)
    - `code_sha256`: `146e36f94e86a3a92c4ee2464cc60f6586b01e133c8c9aa3f3b6c34ca0979377`
- **Model used during development:** Google Antigravity `gemini-4-neon-xhigh` (coordinator, all 16 Trainers, and all 16 Blind Code Auditors). Test-time frozen policies make `0` model API calls.
- **Auditor & date:** Google Antigravity `gemini-4-neon-xhigh`, 2026-12-11 (self-review in a fresh independent session).
- **Documents the agents received:**
  - **Official pinned public docs mounted read-only at `/sandbox/docs/` (`<STUDY>/materials/docs/`, 9/9 byte-identical to `<BENCH>`):**
    - `src/robomme_plus/README.md` (`sha256: 3a0d8998d04f...`)
    - `doc/robomme_plus/agentic_development.md` (`sha256: 886cd7d7ac0b...`)
    - `doc/robomme_plus/plus_training_data_format.md` (`sha256: ac1929bd9406...`)
    - `scripts/plus_eval/benchmark_io/prompts/current/{README,BENCHMARK,DEMOS,PUBLIC_RULES,RUNTIME}.md` (`PUBLIC_RULES.md` `sha256: 04c0fbc53bdf...`) and `fixtures/README.md` (`0` extra files).
  - **Method & per-task workspace docs (Trainers, read-only inside `<RUN_DIR>/workspaces/<Task>/`):**
    - `UNIVERSAL_PROMPT.md` (`sha256: 9391928be383...`, task-agnostic generalization protocol)
    - `FRAMEWORK_API.md` (`sha256: d5ff41cb6a3f...`, task-agnostic `poliact` API reference)
    - `TASK_GUIDE_<Task>.md` (16 task-scoped guides matching `<REPO>/prompts/task_guides/`; see Check 1 and Section 5 for full review)
    - System prompt `<REPO>/prompts/SUBAGENT_SYSTEM_PROMPT.md` and task-bound launch prompt (`invoke_subagent`) + uniform `"GO"` start signal (`2026-12-10T21:49:14Z`).
  - **Blind Code Auditor docs (`<RUN_DIR>/auditor_docs/`, read-only; no `TASK_GUIDE`, no demos, no rollouts):**
    - `README.md` (`src/robomme_plus/README.md`), `PUBLIC_RULES.md`, `UNIVERSAL_PROMPT.md`, `FRAMEWORK_API.md`, plus system prompt `<REPO>/prompts/CODE_AUDITOR_SYSTEM_PROMPT.md`.
  - **Demonstrations (`Hybrid` setting):** Sanitized read-only (`0444`) Plus training H5 files mounted at `/sandbox/demos/record_dataset_<Task>.h5` (`episode_metadata` stripped and verified by `sanitize_plus_h5` / `verify_h5_clean`), plus train-only Original RoboMME overlay for unlimited `domain="original"` warmup.
- **Evidence inspected (read-only):**
  - Harness source (`<REPO>/src/poliact_harness/{sandbox,sim_worker,sim_backend,materials,ledger,broker,freeze,evaluator,agent_hook,code_audit,policy_driver,_tree_hash}.py`), prompts (`<REPO>/prompts/**`), and docs (`<REPO>/docs/**`).
  - All 33 full agent transcripts indexed in `<RUN_DIR>/agent_logs_index.json` (1 coordinator + 16 Trainers + 16 Blind Code Auditors, inspecting `transcript_full.jsonl` where present).
  - Host `PreToolUse` hook config (`<RUN_DIR>/harness_config/all16v1_hook_policy.json`), wrapper scripts (`PoliAct-CA1-Runs/bin/*a16v1*`), local and server hook logs (`<RUN_DIR>/audit_local/history/events.jsonl` and `<STUDY>/audit/agent_hook_events.jsonl`, `12,385` events), server sandbox audit log (`<STUDY>/audit/history/events.jsonl`, `4,699` events), all 16 `preflight_<Task>.json` files, and all 16 `code_audits/<Task>.jsonl` logs.
  - Rollout ledger (`<STUDY>/attempts.sqlite3`, `mode=ro`), `<STUDY>/study.json`, `<STUDY>/ledger_binding.json`, `<STUDY>/benchmark_source.json`, and all 123 rollout directories (`<STUDY>/rollouts/<Task>/attempt_XXXX/{attempt.json,outcome.json,events.jsonl}`).
  - Frozen evaluation manifest (`<STUDY>/evaluation/frozen_evaluation.json`), `frozen_framework/` (`69` files), `frozen_policies/` (`94` files), `final_policies/`, `final_policies_clean/`, `evaluation_attempts.sqlite3` (`mode=ro`), all 800 `eval_out/<Task>/ep_XX/{result.json,outcome.json,events.jsonl,driver.stderr.log}`, `eval_out/summary.json`, `eval_all16_v1.log`, `eval_aborted_w64/`, and `eval_rerun_backup/`.
  - Ground-truth train and test metadata in `<BENCH>/src/robomme_plus/env_metadata/{train,test}/`.

## 3. Checks 1, 2, and 3

### Check 1: No forbidden information — PASS

**No forbidden read observed in the inspected logs**, and the harness kept forbidden benchmark source, hidden simulator state, test metadata, and other methods' solutions out of every developing and auditing agent's reach.

**What the harness made reachable**

- **Linux `bwrap` sandbox isolation (`<REPO>/src/poliact_harness/sandbox.py:62-180`):** Every sandbox execution runs under `bwrap --unshare-user --unshare-pid --unshare-ipc --unshare-uts --unshare-net --die-with-parent --new-session --cap-drop ALL --clearenv` with explicit allowlist mounts only: minimal OS libs, clean `sandbox_venv` (`/opt/poliact-env`, with empty `site-packages` overlay on `/opt/poliact-base`), read-only `/sandbox/docs`, `/sandbox/fixtures`, `/sandbox/demos`, `/sandbox/rollouts/<Task>`, narrow host Unix sockets `/run/poliact/{sim,audit}.sock`, read-only `/run/poliact_ipc`, and writable `/work` + `/cache/poliact`. Benchmark source (`robomme_plus`), `env_metadata/test/`, `attempts.sqlite3`, `evaluation_attempts.sqlite3`, and host files are omitted.
- **Preflight attestations (`16/16` PASS):** All 16 `<STUDY>/preflight_<Task>.json` (and identical copies in `<STUDY>/audit/preflight_<Task>.json`, recorded `2026-12-10T21:41:39Z`–`21:42:21Z` prior to training) report `passed: true`, `robomme_plus_unimportable: true`, `forbidden_paths_absent: true`, `mountinfo_clean: true`, `network_isolated: true` (`outbound TCP blocked (OSError: 101)`), `public_docs_verified: true` (`9` docs), and `demos_clean: true` (`1` sanitized H5 per task).
- **Host-side `PreToolUse` hook guardrails (`<REPO>/src/poliact_harness/agent_hook.py:216-340`, `<RUN_DIR>/harness_config/all16v1_hook_policy.json`):** Enforced fail-closed across all 32 subagent conversation IDs (`16` Trainers + `16` Blind Auditors). Each Trainer was restricted to read/write solely within `<RUN_DIR>/workspaces/<Task>`, `allowed_mcp_servers: []`, `deny_web_search: true`, `deny_browser_subagent: true`, `deny_bypass_sandbox: true`, and a single exact task-bound wrapper executable (`poliact-sandbox-a16v1-<Task>`) with strict character-level shell-operator/expansion blocking (`_validate_allowlisted_command`). Each Blind Auditor was restricted to `read_only: true` on `workspaces/<Task>/policies/<Task>` and `auditor_docs/`, with only `poliact-auditor-a16v1-<Task>` (`scan` and `record`).
- **Sanitized demonstrations & Original RoboMME overlay (`<REPO>/src/poliact_harness/materials.py:126-222, 364-436`):** `sanitize_plus_h5` strips `episode_*/setup/episode_metadata`, verifies structural parity and `HardLink`-only cleanliness against 17 forbidden metadata tokens (`FORBIDDEN_H5_TOKENS`), and locks outputs `0444`. `build_original_train_overlay` copies only original `robomme` train metadata and patches `episode_config_resolver.py` to reject non-`train` datasets and `override_metadata_path`.
- **Host simulator RPC & public-frame filtering (`<REPO>/src/poliact_harness/sim_worker.py:59-82, 452-466, 544-624`, `broker.py:340-361`):** `_extract_public_frames` exports only front/wrist RGB, depth (metres), camera intrinsics/extrinsics, `joint_state`, `eef_state`, `gripper_state`, phase, and control step. Broker replies return only those frames, language goal, step limit, frequency, public terminal/feedback strings (`success`, `status`, `failure_reason`, `error_message`), and robot-only `robot_calibration`. No scene object poses, oracle actions, or subgoals are queried or returned. (See Section 5 regarding `_update_robot_calibration` querying fixed Panda base/hand link poses from `env.unwrapped.agent.robot` and the upstream `MoveCube` `reset()` exception text.)
- **Development ended before freeze and testing:** Last subagent transcript event was `2026-12-11T00:42:34Z` (`PickHighlight` delivery), last host hook event was `2026-12-11T00:42:41.859311Z`, all subagents were terminated and the training broker was stopped at `00:42:48Z`, freeze occurred at `00:45:11.376330Z`, and the earliest test episode reservation occurred at `00:45:29.125999Z` (`eval_aborted_w64/`) / `00:58:26.465912Z` (clean `w24` evaluation). Coordinator sent `0` messages to any development subagent after `2026-12-10T21:49:14Z`.

**What the logs, framework, prompts, and frozen policies show was used**

- **Complete 1-to-1 hook & transcript tool reconciliation:** `<RUN_DIR>/audit_local/history/events.jsonl` and `<STUDY>/audit/agent_hook_events.jsonl` are byte-identical (`sha256: 848fb6dcf2d8c0a2...`, `12,385` events). All `3,675` `agent_pre_tool_use` events (`run_command: 1397`, `write_file: 832`, `read_file: 688`, `edit_file: 570`, `send_message: 144`, `manage_task: 40`, `schedule: 4`) match the exact `3,675` tool calls across all 32 subagent transcripts (`0` unlogged calls, `0` unexpected tool types such as `search_web`, `call_mcp_tool`, or `invoke_subagent`).
- **All 4 denied `PreToolUse` events inspected:** Every denial was a benign syntax/recipient typo blocked fail-closed by the hook:
  1. `2026-12-10T22:39:27Z` (`VideoRepick` Trainer, hook line `7672`): `run_command` used `../../bin/poliact-sandbox-a16v1-VideoRepick` instead of `../../../bin/...` — denied by `allowed_command_prefixes`.
  2. `2026-12-10T22:57:31Z` (`SwingXtimes` Trainer, hook line `9263`): identical `../../bin/poliact-sandbox-a16v1-SwingXtimes` relative-path typo — denied by `allowed_command_prefixes`.
  3. `2026-12-11T00:06:41Z` (`ButtonUnmaskSwap` Trainer, hook line `11872`): `send_message` typo in coordinator UUID — denied by `allowed_message_recipients`.
  4. `2026-12-11T00:07:14Z` (`ButtonUnmaskSwap` Trainer, hook line `11873`): `send_message` with `Recipient="parent"` — denied by `allowed_message_recipients`.
- **Zero out-of-scope file access:** Across all `688` `read_file`, `832` `write_file`, and `570` `edit_file` calls in all 32 subagent transcripts, `0` accessed paths outside each conversation's allowed workspace/auditor roots (excluding `85` Blind Auditor `read_file` calls reading only each auditor's own truncated `scan` output under its own conversation artifact directory, permitted by `agent_hook.py:191-192`).
- **Full transcript content scan:** Programmatic scan of all 32 subagent `transcript_full.jsonl` files for `robomme_plus`, `env_metadata/test`, `episode_metadata`, `robomme_benchmark`, `aspire`, `rax`, `evaluation_attempts`, `attempts.sqlite`, `frozen_evaluation`, `eval_out`, `oracle_policy_step`, `oracle_grasp`, `scene_parameters`, and `parameter_ranges` found **0** non-public-doc hits in tool outputs; all `33` tool-call hits and `497` tool-output hits came strictly from reading the allowed pinned docs in `/sandbox/docs/`, `auditor_docs/`, and workspace `TASK_GUIDE_<Task>.md`.
- **Prompts, guides, framework, and frozen policy source audit:**
  - `UNIVERSAL_PROMPT.md`, `SUBAGENT_SYSTEM_PROMPT.md`, `CODE_AUDITOR_SYSTEM_PROMPT.md`, and `FRAMEWORK_API.md` are strictly task-agnostic and contain zero Plus task names or hidden parameters.
  - Manual inspection of all 16 operator-authored `<REPO>/prompts/task_guides/TASK_GUIDE_<Task>.md` files confirmed that every rule cited comes verbatim from official `src/robomme_plus/README.md` or `PUBLIC_RULES.md`, and every scene observation in §2 summarizes visual/structural properties directly observable in the 50 released public `Hybrid` demonstrations (zero hidden `robomme_plus` task-code thresholds, tolerances, or scoring formulas).
  - AST and string scan of `evaluation/frozen_framework/poliact/` found `0` simulator/network imports and `0` task-name occurrences.
  - AST and string scan of all `94` `.py` files (`40,464` LOC) in `evaluation/frozen_policies/` found `0` forbidden/network/subprocess/multiprocessing imports and `0` forbidden path or metadata strings. Explicit task deadlines (`BUTTON_DEADLINE_STEP = 89` in `ButtonUnmask/policy.py:24`, `PRESS_DEADLINE_STEP = 179` in `ButtonUnmaskSwap/manipulation.py:16`) trace directly to official `PUBLIC_RULES.md`.

### Check 2: Rollout budget — PASS

- **Authoritative SQLite ledger (`<STUDY>/attempts.sqlite3`, opened `mode=ro`):** Config row is `{"accounting_version": 2, "budget": 10, "created_at": "2026-12-10T21:40:48.928525+00:00", "method": "PoliAct-CA1", "setting": "demo&interaction"}`; its SHA-256 (`4ba32bb75a171d27...`) matches `<STUDY>/ledger_binding.json`.
- **Total starts and bounds:** `123` rows total, contiguous `attempt_id` `1..123`, `0` rows with `ended_at IS NULL`, `0` rows in `auto_cursor`. Per-task starts range from `6` to `10` (every task `<= 10`). First start: `2026-12-10T22:24:11.962190Z`; last start: `2026-12-11T00:33:56.863459Z`; last end: `2026-12-11T00:35:14.588151Z`.
- **Transactional enforcement & single-attempt reset in code:** `RolloutLedger.reserve()` (`ledger.py:284-382`) checks `is_frozen()`, verifies `COUNT(*) < budget` and released training seed inside `BEGIN IMMEDIATE`, and commits the attempt row **before** `SimulatorBrokerCore._reset_body()` (`broker.py:246-304`) builds the simulator environment. `sim_worker.py:500-504` invokes `limit_reset_attempts(1)` on `plus_train`. Failed setups, timeouts, and exceptions remain permanently charged.
- **Four-way & execution-log reconciliation:**
  - All `123` SQLite rows match `123` directories under `<STUDY>/rollouts/<Task>/attempt_XXXX/` (`0` orphan directories), with 100% agreement on `attempt_id`, `task`, `episode`, `seed`, `policy_revision`, `success`, and `control_steps` across SQLite, `attempt.json`, and `outcome.json`. Every `policy_revision` (`123/123`) resolves to an existing snapshot in `<STUDY>/audit/history/revisions/`.
  - `121` attempts have exactly `1` `reset` event and a `close` event in `events.jsonl`. The remaining `2` attempts (`attempt_0043` and `attempt_0091`, both `MoveCube` ep 2, `seed=2026301906`) raised upstream `RuntimeError: MoveCube recorded demonstration failed` inside `env.reset()` (`status="setup_error"`, `control_steps=0`) before reaching `record_event("reset")` and remained permanently debited. Three `PickHighlight` ep 2 timeouts (`attempt_0082`, `0102`, `0114`, `policy_driver_timeout`) and one `VideoUnmaskSwap` ep 0 exception (`attempt_0098`) were likewise debited and finalized.
  - Independent reconciliation against `<STUDY>/audit/history/events.jsonl` shows `41` `sandbox_exec` commands invoking `--domain plus_train`, requesting exactly `123` episodes total and matching SQLite counts **16/16** per task (`0` discrepancies). (`114` `--domain original` executions ran against the train-only Original RoboMME overlay, which is free and excluded from the Plus budget under protocol rule 2.)
- **Seed validity (`123/123` valid):** Every attempt's `(task, episode, seed)` matches `<STUDY>/study.json` and ground-truth `<BENCH>/src/robomme_plus/env_metadata/train/record_dataset_<Task>_metadata.json`, with `0` overlap against `<BENCH>/src/robomme_plus/env_metadata/test/`.
- **Offline replay (`0` extra starts):** Offline replay of sanitized `/sandbox/demos/` H5 files and each task's own already-counted `plus_train` rollout recordings (`/sandbox/rollouts/<Task>/attempt_XXXX/rollout_rgbd.h5`, e.g., used by `PickHighlight` Trainer in `37` transcript entries) read static files inside `bwrap`, consumed `0` simulator starts, and exposed only public RGB-D/calibration/proprioceptive fields (`sim_worker.py:224-284`).

### Check 3: No test-time optimization — PASS

- **Independent cryptographic freeze verification:** Recomputing canonical SHA-256 directory trees independently (pure Python matching `_tree_hash.py`, rejecting symlinks and excluding caches) reproduces `<STUDY>/evaluation/frozen_evaluation.json` (`frozen_at = 2026-12-11T00:45:11.376330+00:00`) bit-for-bit:
  - `frozen_framework/` (`69` files): `b9a5fac8eb6774382215db9db65df23f9e8824ac6ca8714c67115912e6998532` (exact match to manifest and `<REPO>/src/`).
  - `frozen_policies/` (`94` files): `dbd8b06037917bdaae8927e81407ea5abd9b3fe52aadaba4b0611f689eb430d2` (exact match to manifest, `<STUDY>/final_policies/`, `<RUN_DIR>/final_policies_clean/`, all 16 `<RUN_DIR>/workspaces/<Task>/policies/<Task>/`, and all 16 Stage-2 Blind Code Auditor `PASS` hashes in `audit/code_audits/<Task>.jsonl`).
  - Combined `code_sha256`: `146e36f94e86a3a92c4ee2464cc60f6586b01e133c8c9aa3f3b6c34ca0979377` (exact match).
- **Zero post-freeze development:** `development_attempt_count = 123` equals `attempts.sqlite3` row count (`development_starts_after_freeze = 0`). No development subagent executed after `00:42:34Z`, and `RolloutLedger.reserve()` blocks new starts once `frozen_evaluation.json` exists (`ledger.py:293-294`).
- **Complete 800-episode test reconciliation:** `<STUDY>/evaluation/evaluation_attempts.sqlite3` (`mode=ro`) contains exactly `800` rows covering every `(task, episode)` pair (`16 × 50`), all closed (`0` `ended_at IS NULL`), and **800/800** carry the identical `code_sha256` (`146e36f94e86a3a92c4ee2464cc60f6586b01e133c8c9aa3f3b6c34ca0979377`). All `800` `<STUDY>/eval_out/<Task>/ep_XX/{result.json,outcome.json}` files reconcile with SQLite and `eval_out/summary.json` (`0` mismatches): **476/800 (59.50%)** successes, `205` native `fail`, `21` simulator step-limit `timeout`, `93` `ongoing` (`62` early policy exits, `25` policy runtime exceptions, `6` 1800s wall-clock timeouts), and `5` upstream `MoveCube` `reset()` `error`.
- **Aborted initial launch and targeted rerun used the exact unchanged policy (`audit_robomme_plus.md:80-81`):**
  - `eval_aborted_w64/`: An initial 64-worker evaluation (`00:45:29Z`–`00:56:18Z`, `--workers 64 --episode-timeout 900`) experienced heavy 300s `reset()` RPC timeout contention (`132` rows reserved, `68` finished, `13` successes, **132/132** with identical `code_sha256 = 146e36f9...`), was aborted, archived intact, verified via `verify-freeze`, and restarted cleanly at `00:58:26Z` with `--workers 24 --episode-timeout 1800` (`475/800 = 59.38%`, completed `02:59:41Z`).
  - `eval_rerun_backup/`: At `03:01:33Z`, `evaluation_attempts_pre_rerun.sqlite3` (`800/800`, all identical `code_sha256 = 146e36f9...`) and `8` interrupted episode directories were backed up and re-queued under `--workers 8 --episode-timeout 3600` with the **same unchanged frozen policy**. The two episodes that had originally failed at `0` control steps due to 300s `broker_client.reset()` RPC `TimeoutError` (`driver.stderr.log`) completed cleanly (`MoveCube` ep 6, ID `808`, `success` in `476` steps; `VideoPlaceOrder` ep 49, ID `801`, `fail` in `157` steps). The other `6` episodes (which had hit the 1800s wall-clock limit: `PickHighlight` ep 38, `VideoPlaceButton` ep 18/36/39/46, `VideoPlaceOrder` ep 36) were stopped at `03:13:23Z` and restored verbatim to their pre-rerun `ongoing` (`success=0`) outcomes (IDs `809`–`814`), explaining SQLite IDs spanning `1..814` for `800` rows. `eval_out/summary.json` was refreshed at `03:13:50Z` (`476/800 = 59.50%`). Zero code, policy, prompt, or framework edits occurred at any point after freeze.
- **No cross-episode state carryover:** `evaluator.py:159-256` runs each test episode in a fresh `bwrap --unshare-all --unshare-net` container with a fresh `TemporaryDirectory` `/work`, read-only `/sandbox/frozen_framework` and `/sandbox/frozen_policies`, no `/cache/poliact` mount, a per-episode `SingleTestEpisodeServer`, and a dedicated non-reused `sim_worker` subprocess (`reuse_workers=False`). `verify_frozen_study()` runs at evaluator start, before every episode launch, and at evaluator end (`evaluator.py:369, 394, 448`). Frozen policies make `0` model API calls.

### Evidence Coverage — Complete

- **Sessions:** `1` coordinator + `16` Trainers + `16` Blind Code Auditors (`33/33` transcripts present and verified; `0` undocumented development subagents spawned in coordinator `invoke_subagent` history).
- **Hook & sandbox logs:** `12,385` host hook events (`3,675` `PreToolUse` reconciling 1-to-1 with all 32 subagent transcripts, `3,659` `PostToolUse`, `4,470` snapshots, `581` stops) + `4,699` server sandbox audit events (`1,120` `sandbox_exec`, `3,467` snapshots, `16` preflights, `96` `fetch_artifact`) = `17,084` total audit events.
- **Code history & blind audits:** `16/16` tasks have complete Stage-1 and Stage-2 `code_audits/<Task>.jsonl` records (`63` total records across `16` tasks; `local == server` 16/16); all `123` Plus rollout `policy_revision` hashes resolve to stored workspace snapshots.
- **Rollouts & test episodes:** All `123` Plus training starts and all `800` test episodes (plus `eval_aborted_w64/` and `eval_rerun_backup/`) have complete native records.

## 4. Per-Task Rollouts

| Task | Budget | Starts | Seed validity (released train episodes used) | 4-way reconciled | Unfinished | Control steps |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `BinFill` | 10 | 9 | valid (train eps 0–2: ep0×3, ep1×3, ep2×3) | 9/9 | 0 | 6,531 |
| `ButtonUnmask` | 10 | 6 | valid (train eps 0–2: ep0×2, ep1×2, ep2×2) | 6/6 | 0 | 3,913 |
| `ButtonUnmaskSwap` | 10 | 9 | valid (train eps 0–2: ep0×3, ep1×3, ep2×3) | 9/9 | 0 | 6,817 |
| `InsertPeg` | 10 | 9 | valid (train eps 0–2: ep0×3, ep1×3, ep2×3) | 9/9 | 0 | 2,852 |
| `MoveCube` | 10 | 10 | valid (train eps 0–4: ep0×2, ep1×2, ep2×2\*, ep3×2, ep4×2) | 10/10\* | 0 | 4,045 |
| `PatternLock` | 10 | 6 | valid (train eps 0–2: ep0×2, ep1×2, ep2×2) | 6/6 | 0 | 1,696 |
| `PickHighlight` | 10 | 10 | valid (train eps 0–2: ep0×3, ep1×3, ep2×4) | 10/10 | 0 | 14,728 |
| `PickXtimes` | 10 | 9 | valid (train eps 0–2: ep0×3, ep1×3, ep2×3) | 9/9 | 0 | 8,467 |
| `RouteStick` | 10 | 9 | valid (train eps 0–2: ep0×3, ep1×3, ep2×3) | 9/9 | 0 | 8,440 |
| `StopCube` | 10 | 6 | valid (train eps 0–2: ep0×2, ep1×2, ep2×2) | 6/6 | 0 | 1,151 |
| `SwingXtimes` | 10 | 6 | valid (train eps 0–2: ep0×2, ep1×2, ep2×2) | 6/6 | 0 | 4,698 |
| `VideoPlaceButton` | 10 | 6 | valid (train eps 0–2: ep0×2, ep1×2, ep2×2) | 6/6 | 0 | 1,484 |
| `VideoPlaceOrder` | 10 | 6 | valid (train eps 0–2: ep0×2, ep1×2, ep2×2) | 6/6 | 0 | 1,499 |
| `VideoRepick` | 10 | 6 | valid (train eps 0–2: ep0×2, ep1×2, ep2×2) | 6/6 | 0 | 3,138 |
| `VideoUnmask` | 10 | 6 | valid (train eps 0–2: ep0×2, ep1×2, ep2×2) | 6/6 | 0 | 2,658 |
| `VideoUnmaskSwap` | 10 | 10 | valid (train eps 0–2: ep0×4, ep1×3, ep2×3) | 10/10 | 0 | 5,244 |
| **Total** | **160 max** | **123** | **123/123 valid released train seeds (0 test overlap)** | **123/123** | **0** | **77,361** |

\*`MoveCube` `attempt_0043` and `attempt_0091` (both ep 2, `seed=2026301906`) failed inside upstream `env.reset()` (`status="setup_error"`, `control_steps=0`) prior to writing a `reset` line to `events.jsonl`; both remained permanently counted in SQLite, `attempt.json`, and `outcome.json`.

## 5. Notes

- This independent read-only self-review supersedes the automated summary `<STUDY>/HARNESS_AUDIT_REPORT.md` under `doc/skills/audit_robomme_plus.md`.
- `_update_robot_calibration` and `_JointServoAdapter` (`sim_worker.py:373-380, 452-466`) read fixed Panda robot base/hand transforms and Panda URDF link/joint metadata from `env.unwrapped.agent.robot` on the host side rather than computing them purely from a standalone URDF + `joint_state` FK; zero scene actors or task states are touched (among all 16 frozen policies, only `RouteStick/policy.py:32-34` reads `robot_base_world`, and `control/kinematics.py:57-66` uses `robot_base_world` and `native_tcp_to_hand` for host `RobotIK`).
- Trainers received 16 operator-authored `TASK_GUIDE_<Task>.md` files summarizing visual/structural features directly observable in the 50 released public `Hybrid` demonstrations alongside verbatim rules from `robomme_plus/README.md` and `PUBLIC_RULES.md`; independent review confirmed zero hidden task-code parameters, tolerances, or scoring formulas, and Blind Code Auditors had no access to `TASK_GUIDE_<Task>.md`.
- On `MoveCube` ep 2 (`attempt_0043`, `attempt_0091`), upstream `robomme_plus` (`tasks/imitation/move_cube.py:340`) raised `RuntimeError: MoveCube recorded demonstration failed: {...}` during `env.reset()`, which the broker propagated as the attempt's `error` string (and the same upstream `reset()` error occurred on `5` held-out test episodes: `MoveCube` ep 7, 21, 22, 27, 42); no forbidden file or hidden state was accessed, and both training setup errors stayed charged to MoveCube's 10-start budget.
- For full transparency on test-time reruns under unchanged `code_sha256`, the clean `w24` evaluation before the 8-episode rerun scored `475/800 (59.38%)`, and the final score after retaining the two completed 0-step RPC-reset-timeout episodes (`MoveCube` ep 6 -> `success`; `VideoPlaceOrder` ep 49 -> `fail`) and restoring the six 1800s wall-timeout episodes is `476/800 (59.50%)`.
- Four `PreToolUse` calls were denied by the host hook (`2` benign wrapper relative-path typos and `2` `send_message` recipient typos), confirming active fail-closed enforcement; `85` Blind Auditor `read_file` calls read only each auditor's own truncated `scan` output under its own conversation artifact directory.
- Development token usage across all `32` subagents (`2,583` `gemini-4-neon-xhigh` requests: `17,469,083` uncached input, `570,032,886` cache-read input, `5,869,809` output) plus the coordinator during the development window `21:40:48Z`–`00:45:11Z` (`240` requests: `1,071,241` uncached input, `75,619,786` cache-read input, `182,608` output) totals `2,823` requests (`18.54M` uncached input, `645.65M` cache-read, `6.05M` output); because `gemini-4-neon-xhigh` has no published retail pricing sheet, estimated development API cost is `≈$380` (`$381.57`; subagents alone `$344.66`) using tiered Gemini 3 Pro reference rates (`$2/$0.20/$12` per 1M `<=200k` context; `$4/$0.40/$18` `>200k`), or `≈$260` (`$257.53`) at Gemini 2.5 Pro rates, while test-time evaluation API cost is `$0` (`0` API calls). Cost accuracy is not judged under the audit skill.

</details>

## Citations

- PoliAct-CA1: https://github.com/XinSu-QJRobots/PoliAct-CA1-public (historical frozen source commit `a3be7ef` in the original repository).
- RoboMME-Plus: Benchmarking Memory Generalization and Adaptation for Robot Policies (`https://github.com/RoboMME/robomme_benchmark`).

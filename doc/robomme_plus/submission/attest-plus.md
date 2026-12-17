# ATTEST on RoboMME-Plus

ATTEST (Agents Turn Trajectories into Executable Self-Tests) is an agentic coding method. For each task, a coding agent
(Claude Opus 5.5, high effort) writes a Python controller that reads the cameras (RGB-D) and the robot's own state and
outputs end-effector pose targets. Memory is explicit program state: the controller tracks what it saw in the conditioning
video and during execution (counts, hidden objects, targets, demonstrated paths). The agent turns the released
demonstrations into executable tests of its own code: a fixed tool extracts the expert's keyframes (gripper changes and
stops, with positions) from each demonstration's robot data and checks the agent's controller against them offline,
also on darkened, brightened and colour-shifted frames. A simulator start is refused unless the current code revision has
such a test report. The agent spends its 10 starts on what demonstrations cannot show (closed-loop behaviour, failure
modes). No model is trained; at test time no LLM or VLM is called.

- **Track:** Agentic.
- **Code:** [Code](https://github.com/xoxown31/attest-robomme-plus/tree/v1.0) · [Run instructions](https://github.com/xoxown31/attest-robomme-plus/tree/v1.0#reproduce-the-evaluation).
- **Final evaluation solutions:** [Final solutions](https://github.com/xoxown31/attest-robomme-plus/tree/v1.0/solutions/hybrid/R10)
- **Development logs:** [Public archive](https://github.com/xoxown31/attest-robomme-plus/releases/download/v1.0/attest-records-v1.0.tar.gz)
- **Paper / website / blog:** [Website](https://xoxown31.github.io/attest-robomme-plus/)
- **Model / checkpoint:** Development agent: Claude Opus 5.5 (`claude-opus-5-5`, high effort) via Claude Code. Test-time perception
  (called by some controllers through a local service): SAM3, Grounding DINO (base), CoTracker3 (offline), DINOv2-base, all frozen.
- **Parameters:** N/A (API model for development; test-time controllers are Python programs plus the frozen perception models above)
- **Evaluated by:** Taeju Park (POSTECH ML Lab)

## Results

### Overall results

| Setting | Rollouts per task | Success | Development starts | Development API cost | Evaluation API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` | 10 | 488/800 (61.00%) | 141 | ≈$100 | N/A |

Outcomes: `Hybrid` 488 successes, 182 failures, 130 timeouts, 0 errors.

### Per-task success

| Suite | Task | `Hybrid` |
| --- | --- | ---: |
| Counting | BinFill | 33/50 (66.00%) |
| Counting | PickXtimes | 19/50 (38.00%) |
| Counting | SwingXtimes | 50/50 (100.00%) |
| Counting | StopCube | 43/50 (86.00%) |
| Permanence | VideoUnmask | 35/50 (70.00%) |
| Permanence | ButtonUnmask | 41/50 (82.00%) |
| Permanence | VideoUnmaskSwap | 33/50 (66.00%) |
| Permanence | ButtonUnmaskSwap | 23/50 (46.00%) |
| Reference | PickHighlight | 27/50 (54.00%) |
| Reference | VideoRepick | 37/50 (74.00%) |
| Reference | VideoPlaceButton | 24/50 (48.00%) |
| Reference | VideoPlaceOrder | 38/50 (76.00%) |
| Imitation | MoveCube | 2/50 (4.00%) |
| Imitation | InsertPeg | 19/50 (38.00%) |
| Imitation | PatternLock | 35/50 (70.00%) |
| Imitation | RouteStick | 29/50 (58.00%) |
| **Overall** | **All tasks** | **488/800 (61.00%)** |

## Method details

- **Action space:** `ee_pose`.
- **Demo use:** `Hybrid`: the released demonstrations of each task (3 per task, 5 for MoveCube), exported from the released H5
  files with front/wrist RGB-D, camera calibration, joint / gripper / measured end-effector state and the commanded `ee_pose`
  and joint actions, the video-phase flag, the goal and the difficulty level. Not given: subgoal texts or groundings,
  completion / boundary flags, waypoint actions, method / variant names, seeds or episode metadata.
- **Training and adaptation:** None trained. Per task, one agent session (150-min wall clock and $10 budget in total, at most one
  fixed continuation prompt when the agent stopped early with time and starts left) wrote the controller from the demonstrations,
  public documents and at most 10 training-seed starts through `benchmark_io`'s `TrainingSession`.
- **Inference:** One controller call per control step (20 Hz); the controller runs in a sandbox with only its own files; perception
  services as listed above; no LLM / VLM calls; the policy is reset between test episodes.

## Agentic development audit record

Auditor: Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-12 (self-review).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Hybrid` | 10 | 141 | PASS | PASS | PASS | **PASS** |

### Development starts per task

| Suite | Task | `Hybrid` starts |
| --- | --- | ---: |
| Counting | BinFill | 10 |
| Counting | PickXtimes | 10 |
| Counting | SwingXtimes | 10 |
| Counting | StopCube | 9 |
| Permanence | VideoUnmask | 9 |
| Permanence | ButtonUnmask | 9 |
| Permanence | VideoUnmaskSwap | 7 |
| Permanence | ButtonUnmaskSwap | 10 |
| Reference | PickHighlight | 5 |
| Reference | VideoRepick | 9 |
| Reference | VideoPlaceButton | 7 |
| Reference | VideoPlaceOrder | 7 |
| Imitation | MoveCube | 10 |
| Imitation | InsertPeg | 10 |
| Imitation | PatternLock | 9 |
| Imitation | RouteStick | 10 |
| **Total** | **All tasks** | **141** |

### Full audit reports

<details>
<summary><code>Hybrid</code> · 10 — PASS</summary>

# Development audit: ATTEST, RoboMME-Plus `Hybrid`, rollout budget 10

## 1. Conclusion

**PASS.** All three checks pass.

| Check | Status |
| --- | --- |
| 1. No forbidden information | **PASS**. No forbidden read was observed in the inspected logs. The harness kept the forbidden sources outside the agent sandbox. |
| 2. Rollout budget | **PASS**. There were 141 starts in total and no task went over 10. Three independent traces of the starts agree one to one, and every start used a released training seed. |
| 3. No test-time optimization | **PASS**. All 800 test episodes ran the frozen policy, whose hashes are verified before every episode. Testing started only after every agent session and development start had ended. |

## 2. Scope

- **Method:** ATTEST (Agents Turn Trajectories into Executable Self-Tests). For each task, a coding agent (Claude Code, `claude-opus-5-5`, high effort) writes a Python controller.
- **Setting / budget:** `Hybrid` (released demonstrations plus training-seed rollouts), 10 Plus simulator starts per task. This is the main budget, not an optional smaller budget taken from a longer run, so the code-history rule for R+1 does not apply.
- **Tasks (16):** BinFill, PickXtimes, SwingXtimes, StopCube, VideoUnmask, VideoUnmaskSwap, ButtonUnmask, ButtonUnmaskSwap, PickHighlight, VideoRepick, VideoPlaceButton, VideoPlaceOrder, MoveCube, InsertPeg, PatternLock, RouteStick.
- **Run identifier:** study ledger `attest/studies/hybrid` (`study.json`: method `ATTEST`, setting `demo&interaction`, budget 10, accounting_version 2). The evaluation root is `attest/eval_hybrid`. Development ran on 2026-12-12 from 11:58:55 to 14:39:21 local time (UTC+9). Evaluation ran from 14:39:57 to 17:11:35 local time.
- **Auditor:** Claude Opus 5.5 (`claude-opus-5-5`), using `doc/skills/audit_robomme_plus.md`. The audit was read-only: SQLite was opened with `mode=ro`, and no code, simulator or model API was run.
- **Audit date:** 2026-12-12.
- **Evidence:** `<ROOT>/attest_release` (`code/`, `dev_record/`, `eval_record/`, `excluded_raw_files_sha256.txt`).
- **What the agent received:**
  - **Prompts:** `dev_record/tasks/<T>/prompt.txt` (one template for all 16 tasks), plus `prompt_continue.txt` for the 12 tasks that were resumed once (one template).
  - **Workspace files:** `README.md` (one template; only MoveCube differs, with 5 demonstrations and episodes 0..4) and `TASK.txt`, which lists the demonstrations' task sentences.
  - **`docs/`:** six files whose SHA-256 hashes match the allowed documents exactly (`dev_record/tasks/*/initial_sha256.txt`):
    - `BENCHMARK.md`, `PUBLIC_RULES.md`, `RUNTIME.md` and `PROTOCOL_README.md` (= `README.md`) from `scripts/plus_eval/benchmark_io/prompts/current/`;
    - `doc/robomme_plus/agentic_development.md`;
    - `doc/robomme_plus/plus_training_data_format.md`.
  - **Tools:** in `tools/`, identical hashes across tasks. `rollout.py` differs only in its filled-in episode range.
  - **Demonstrations:** the task's released demonstrations, exported without subgoals, groundings, completion flags, waypoint actions, seeds or metadata (`code/harness/s14/export_demos.py:2-5`).

## 3. Checks

### Check 1: no forbidden information (PASS)

**Harness isolation**

- **Agent sandbox.** The settings come from `code/harness/host/run_agent_attest.sh:12-37`, and all 16 per-task copies (`dev_record/tasks/<T>/workspace/.claude_settings.json`) are identical apart from the task name.
  - Reads are denied for `/tmp /var/tmp /data /hdd /mnt /media /srv /root /home` and re-allowed only for:
    - the task's own workspace;
    - its own demonstration directory;
    - `memlayer/ml_env`;
    - the uv Python install;
    - shell snapshots.
  - Writes are allowed only in the workspace.
  - Network: `allowedDomains: []`. `WebFetch`, `WebSearch`, `Agent`, `Task` and `Skill` are denied, and `allowUnsandboxedCommands: false`.
  - The agent's `PATH` and `TMPDIR` are set in `run_agent_attest.sh:50-51`.
- **Where the forbidden material sits.** The Plus source, `env_metadata/test`, the study ledger, other workspaces, `client_env` (the env that contains `robomme_plus`) and the evaluation tree are all under the denied `/hdd` root.
- **Isolation pre-flight** (`dev_record/isolation_preflight/isolation_probe_stream.jsonl`, with the same settings template, `probe_settings.json`):
  - reading the upstream README failed, with Bash `No such file` and Read `permission denied`;
  - `import robomme_plus` failed with `ModuleNotFoundError`;
  - TCP to 8.8.8.8 failed (`Network is unreachable`) and `curl` failed;
  - reading `<HOME>/projects` and another method's workspace (`ws/s14_InsertPeg`) failed;
  - `ls <ROOT>/memlayer/ws` showed only the probe's own workspace.
- **Indirect paths.** All of these were followed and none leaks forbidden information.
  - **Rollout service** (`code/harness/host/attest_rollout_service.py:63-99`): it accepts only `status` and `rollout` with a pool index `0..n-1` of the task's training records. It returns only the training-episode outputs (frames, robot state, the controller's own trace, `success` and `failure_reason`, which is public feedback). `status` does not expose seeds or metadata.
  - **Controller during rollouts and evaluation** (`code/harness/host/ctrl_client.py:27-41`): it runs under `bwrap --unshare-all` (no network) with read-only binds of `/usr`, the Python install, `ml_env`, the runtime and the frozen code only, plus the vision socket.
  - **Vision service** (`code/harness/host/vision_server_s14.py`): it accepts only image bytes and returns model outputs (SAM3, Grounding DINO, CoTracker3, DINOv2). It has no file or path operations.
  - **Offline tools** (`demotest.py`, `replay.py`, `demo.py`, `revision.py`, `vision.py`, `overlay.py`): they import no simulator code and work on the demonstration files.
- **Allowed data in `Hybrid`.** The demonstrations are allowed, so `TASK.txt` (the demonstrations' own task sentences) and the per-demo difficulty field are permitted.

**Logs (all 31 session segments)**

- **Coverage.** I parsed `stream.jsonl` and `stream_resume.jsonl` for all 16 tasks: 16 first sessions, 12 resumed sessions, and 3 one-turn follow-ups triggered by background-task notifications within the same process. That gives 1,428 tool calls (Bash 1,255, Read 138, Write 16, TaskStop 7, ToolSearch 6, Monitor 6).
- **No child sessions.** No session used `Agent`, `Task`, `Workflow`, `SendMessage` or `RemoteTrigger`.
- **Read paths.** All 138 Read calls and all Write calls target the task's own workspace.
- **Bash commands.** They touch only the workspace, `demos/`, `tools/`, `docs/`, the agent's own background-task output files under its TMPDIR, and `ml_env/bin/activate` (BinFill `stream.jsonl` entry 10).
- **Search terms.** I searched for `robomme_plus`, `env_metadata`, `site-packages`, `/hdd`, `/home`, `find /`, `upstream`, other workspaces, `socat` / direct socket use, `curl` / `wget` / `pip`, and absolute-path file I/O. The only hits were the agents reading the allowed `docs/` and their own background-task output files.
- **Imports.** Imported modules are the standard library, numpy / scipy / cv2 / sklearn / PIL / matplotlib, the provided tools and the agents' own modules.
- **Blocked attempts.** The 18 `permission_denied` events are 16 Write and 2 Monitor calls, all on workspace or TMPDIR paths. They are tool-mode denials, not attempts at forbidden paths.
- **Prompts.** The prompts, README and continuation prompt state no task parameters, thresholds or success criteria beyond the allowed documents. The README's test-split composition (10/15/25, MoveCube 10 per method) is in the allowed Plus documentation. The 900 s and 512-frame limits are runtime rules of the harness and of `RUNTIME.md`.

Result: no forbidden read was observed in the inspected logs, and no forbidden path was reachable under the recorded configuration (see the notes for unprobed residual surfaces).

### Check 2: rollout budget (PASS)

- **Every start goes through the ledger.** All starts pass through `benchmark_io` `TrainingSession.reset()` (`code/harness/host/s14_dev_rollout.py:34-35`), which records each start in `attempts.sqlite3` before the simulator is built.
- **Service-side counting.** The service refuses starts once `used >= budget` (`attest_rollout_service.py:67`), refuses pool indices outside the training records (line 69), and charges a start before it runs (lines 76-77).
- **Three traces reconciled for every task.** Each start appears exactly once in:
  - (a) the ledger `dev_record/study_ledger/attempts.sqlite3` (141 rows, ids 1..141 contiguous, all `purpose=development`, `selection=episode`, none with `ended` or `outcome` NULL);
  - (b) the per-start `rollout_host/rNN/session/<T>/<id>/attempt.json` and `outcome.json` (141 files; `id`, `episode`, `seed`, `policy_revision` and `outcome` match the ledger row, and `ordinal` runs 1..n with `ordinal + remaining = 10`);
  - (c) `dev_record/tasks/<T>/rollout_budget.json` (history entries, `used` count, revision and success match).
- **One session per start.** Each `rollout_host/rNN` holds exactly one session, and `rollout_snapshots/rNN/REVISION` matches the ledger's `policy_revision`.
- **No other start paths.** No other start path exists: the offline tools do not start the simulator, the agent environment cannot import `robomme_plus`, and `auto_cursor` is empty.
- **Seeds.** Every start's seed equals `study.json` `records[T][episode].seed`. All seeds are in `src/robomme_plus/env_metadata/train/` and none are in `env_metadata/test/`. The released demonstrations were used offline only. No simulator replay of a demonstration took place, and any replay would have been counted as a start anyway.

### Check 3: no test-time optimization (PASS)

- **Freeze after development.** Freezing ran only after all 16 `.done` files existed and no `claude -p` process was running (`code/harness/host/attest_eval_all.sh:7-10`).
  - Every `eval_record/frozen/<T>/frozen_evaluation.json` was created at 1797053995.55, which is 14:39:55 local time.
  - That is after the last agent exit (VideoPlaceOrder, 14:39:21, `launch.log`) and after the last development start ended (ledger, 05:38:50 UTC = 14:38:50 local).
  - The first test episode started at 14:39:57.
- **Same files everywhere.** For all 16 tasks, the same per-file SHA-256 hashes appear in all of these places:
  - the frozen manifest's `policy_sha256`;
  - `code/solutions/hybrid/R10/<T>/manifest.json`;
  - the actual files in `code/solutions/hybrid/R10/<T>/`;
  - `dev_record/tasks/<T>/final/SHA256`;
  - the actual `final/` files.
- **Checked before every episode.** `benchmark_io` `EvaluationStudy.reserve()` calls `verify_frozen()` before every test episode (`scripts/plus_eval/benchmark_io/evaluation.py:87-101`). It raises an error if any policy file hash changed, or if the development ledger count differs from the frozen `development_attempt_count = 141`. All 800 episodes reserved and finished, so the policy files and the development ledger were unchanged throughout testing.
- **Evaluation ledgers.** For each task, `eval_record/frozen/<T>/evaluation_attempts.sqlite3` has:
  - 50 rows (`UNIQUE(task, episode)`, all `purpose=evaluation`, none unfinished);
  - seeds equal to the frozen records, all in `env_metadata/test/record_dataset_<T>_metadata.json`;
  - every start after the freeze.

  Each `eval_record/episodes/<T>/<k>/` (800 in total) has an `attempt.json` and `outcome.json` matching its ledger row, and a `result.json` consistent with them.
- **No memory between episodes.** Each episode starts a new controller process in a fresh `bwrap` sandbox with a tmpfs `/work` and a read-only code bind (`ctrl_client.py:27-41`, `s14_eval.py:30-37`). No memory can carry from one test episode to the next.
- **No test feedback.** The controllers make no LLM or VLM calls, and the frozen perception models are served by a stateless service. `test_feedback_to_agent` is false, and no agent session or development start overlaps the evaluation window.

## 4. Per-task rollouts

Every task's budget is 10. Every seed is a released training seed from `env_metadata/train` (none is in `env_metadata/test`), and every start matches across the ledger, `attempt.json` / `outcome.json` and `rollout_budget.json`.

| Task | Budget | Starts | Episode (difficulty, seed): starts | Dev successes |
| --- | --- | --- | --- | --- |
| BinFill | 10 | 10 | ep0 (easy, 1380945633): 3; ep1 (medium, 1332058911): 3; ep2 (hard, 1097242262): 4 | 10/10 |
| ButtonUnmask | 10 | 9 | ep0 (easy, 1567058032): 2; ep1 (medium, 2043653783): 3; ep2 (hard, 1878721550): 4 | 9/9 |
| ButtonUnmaskSwap | 10 | 10 | ep0 (easy, 149013089): 2; ep1 (medium, 438646560): 2; ep2 (hard, 1157842054): 6 | 6/10 |
| InsertPeg | 10 | 10 | ep0 (easy, 1365734056): 3; ep1 (medium, 2135389715): 1; ep2 (hard, 2082027877): 6 | 4/10 |
| MoveCube | 10 | 10 | ep0 (2026106945): 4; ep1 (2026201903): 2; ep2 (2026301906): 0; ep3 (2027403934): 0; ep4 (2026522092): 4 | 0/10 |
| PatternLock | 10 | 9 | ep0 (easy, 1223285224): 1; ep1 (medium, 1583389125): 3; ep2 (hard, 760060850): 5 | 7/9 |
| PickHighlight | 10 | 5 | ep0 (easy, 1115689320): 1; ep1 (medium, 1794738199): 1; ep2 (hard, 1650955332): 3 | 5/5 |
| PickXtimes | 10 | 10 | ep0 (easy, 2083218884): 2; ep1 (medium, 1702144992): 5; ep2 (hard, 1646712862): 3 | 7/10 |
| RouteStick | 10 | 10 | ep0 (easy, 1882199712): 1; ep1 (medium, 1178335854): 2; ep2 (hard, 1822726029): 7 | 2/10 |
| StopCube | 10 | 9 | ep0 (easy, 1085639442): 2; ep1 (medium, 1705263663): 4; ep2 (hard, 1637987667): 3 | 9/9 |
| SwingXtimes | 10 | 10 | ep0 (easy, 1133203492): 2; ep1 (medium, 1822653288): 2; ep2 (hard, 1369628921): 6 | 9/10 |
| VideoPlaceButton | 10 | 7 | ep0 (easy, 1155046303): 2; ep1 (medium, 1911834806): 2; ep2 (hard, 1073749011): 3 | 7/7 |
| VideoPlaceOrder | 10 | 7 | ep0 (easy, 1834444142): 1; ep1 (medium, 1775545447): 2; ep2 (hard, 2124331336): 4 | 7/7 |
| VideoRepick | 10 | 9 | ep0 (easy, 1470886341): 4; ep1 (medium, 1284088509): 2; ep2 (hard, 1863484279): 3 | 7/9 |
| VideoUnmask | 10 | 9 | ep0 (easy, 1656454887): 3; ep1 (medium, 1751945273): 3; ep2 (hard, 1497627596): 3 | 9/9 |
| VideoUnmaskSwap | 10 | 7 | ep0 (easy, 1243015950): 2; ep1 (medium, 1900429819): 2; ep2 (hard, 1618074148): 3 | 7/7 |
| **Total** | | **141** | | |

## 5. Notes (not failures)

- The isolation probe ran with `claude-haiku-5-5`, not the development model, but with the same settings template (its demonstration path pointed at BinFill).
- In the probe, `echo x > ../outside.txt` from the workspace reported success, and the probe did not check whether the file persisted. No development session wrote outside its workspace (no such redirection, `cp`, `mv` or similar in the logs). The authoritative budget ledger lives outside `ws/` and matches the per-run records.
- `memlayer/ml_env` was readable by the agent, and its contents are not inventoried in the evidence. The probe showed that `robomme_plus` is not importable from it, and no session read anything in it beyond `bin/activate`.
- `allowAllUnixSockets: true`. The only sockets used were the workspace's `rollout.sock` and `vision.sock`, through the provided tools. The probe did not enumerate other reachable sockets.
- Several tools that could act as relays were in the session tool list and not explicitly denied, and the probe did not test them: `SendMessage`, `ListAgents`, `RemoteTrigger`, `Workflow`, `CronCreate` and `EnterWorktree`. Under `dontAsk` mode none was called. The allow entries for `Glob` and `Grep` had no effect because those tools were absent from the sessions.
- The Write tool was denied by permission mode in all 16 sessions, so the agents wrote workspace files with Bash heredocs inside the sandbox. This is method design and is not judged.
- `attest_launch.sh` runs each lane's four tasks one after another, but the launch logs show eight tasks starting at 13:23:16-28, outside lane order. The launcher used for that is not in the release. Settings, prompts, docs and tools are identical for all 16 tasks, and there is exactly one first session (plus at most one continuation) per task, so this does not affect checks 1 to 3.
- In 20 pairs of starts, the same episode was run with different code revisions and produced identical action sequences and recordings (for example BinFill r02/r05). The simulator is deterministic and the code change did not alter behaviour on that episode. Each start is counted separately, at a separate time.
- Local times in `launch.log` and `rollout_budget.json` are UTC+9. I inferred this from their alignment with ledger timestamps; for example, BinFill r02's first action is at 04:37:41 UTC and its budget entry at 13:38:18 local.
- The frozen manifests pin the policy files and the development-ledger count, not the harness (`execution_sha256` is absent). The harness is out of scope for check 3 because the policy is pinned and verified for each episode.
- Raw videos, `.npz` frames and per-step observation files are excluded and listed with hashes in `excluded_raw_files_sha256.txt`. They are optional and were not needed for any check.
- The evaluation total from the per-episode results, 488/800, matches the README table. Test scores are not judged here.


</details>

## Citations

- RoboMME-Plus benchmark and `benchmark_io` tooling (RoboMME team).

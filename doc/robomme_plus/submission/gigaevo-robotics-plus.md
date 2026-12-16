# GigaEvo-Robotics on RoboMME-Plus

GigaEvo-Robotics uses a coding agent to adapt task-specific Python controllers from RoboMME Original using offline demonstrations and offline candidate comparisons. Each controller keeps explicit task state within an episode, such as counts, object associations or a demonstrated trajectory. The selected controllers are frozen before held-out evaluation.

- **Submitter:** GigaEvo-Robotics team (Cognitive AI Systems Lab and collaborators).
- **Track:** Agentic.
- **Code:** [Public framework](https://github.com/CognitiveAISystems/GigaEvo-Robotics/tree/a17e222944011e20b37cdd7582ddb680a3fd27e1). Frozen runnable release and its `REPRODUCTION.md`: **PENDING public link** at clean publication commit `3778e86d665f7e216becb450a1ed37da2946619c`.
- **Final evaluation solutions:** **PENDING public link** to `release/demo-only/R0/solutions/` at the clean publication commit. The original freeze is `614adefea5ea501d6d9712cc1df5f3555340e7ad`. The publication copy preserves the evaluated controller bytes and package identities.
- **Development logs:** **PENDING public link** to the Demo-only R0 development archive. It includes the saved agent and conductor history, code and prompt revisions, rollout accounting, and the final solutions.
- **Paper / website:** [Paper](https://arxiv.org/abs/2612.02290) · [Project website](https://gigaevo-robotics.com/).
- **Model / checkpoint:** Codex CLI, `gpt-6.2-sol`, high reasoning effort for controller authoring and selection, chosen to stay within the team’s weekly usage limits. The frozen controllers use no method-specific learned weights.
- **Parameters:** N/A (API development model and executable controllers).
- **Evaluated by:** GigaEvo-Robotics team. RoboMME team verification is **PENDING**.

## Results

### Overall results

| Setting | Max rollouts per task | Success (team evaluation) | Total development rollouts | Development API cost | Evaluation API cost |
| --- | ---: | ---: | ---: | --- | --- |
| `Demo-only` | 0 | 112/800 (14.00%) | 0 | PENDING complete estimate and organizer verification | N/A (no paid inference API) |

Outcomes: 112 successes, 436 task failures, 250 timeouts and 2 errors. The 800-slot denominator includes five MoveCube environment-reset outcomes (three timeouts and two errors). Organizer-verified score and cost fields remain **PENDING**.

The historical list-price estimate for captured native authoring and selection usage is **$37.40 USD**. Usage was available for 63 of 65 requests, covering 8,046,907 input tokens (5,054,592 cached) and 285,925 output tokens (133,120 reasoning tokens), for 8,332,832 known tokens. Two requests have missing usage and operational sessions were tracked separately. Actual billing and a complete development estimate are unknown. The historical estimate has yet to be repriced at a verified rate for the reported development model.

### Per-task success

| Suite | Task | `Demo-only` (team evaluation) |
| --- | --- | ---: |
| Counting | BinFill | 9/50 (18.00%) |
| Counting | PickXtimes | 10/50 (20.00%) |
| Counting | SwingXtimes | 8/50 (16.00%) |
| Counting | StopCube | 11/50 (22.00%) |
| Permanence | VideoUnmask | 29/50 (58.00%) |
| Permanence | VideoUnmaskSwap | 0/50 (0.00%) |
| Permanence | ButtonUnmask | 7/50 (14.00%) |
| Permanence | ButtonUnmaskSwap | 0/50 (0.00%) |
| Reference | PickHighlight | 9/50 (18.00%) |
| Reference | VideoRepick | 8/50 (16.00%) |
| Reference | VideoPlaceButton | 0/50 (0.00%) |
| Reference | VideoPlaceOrder | 1/50 (2.00%) |
| Imitation | MoveCube | 0/50 (0.00%) |
| Imitation | InsertPeg | 0/50 (0.00%) |
| Imitation | PatternLock | 10/50 (20.00%) |
| Imitation | RouteStick | 10/50 (20.00%) |
| **Overall** | **All tasks** | **112/800 (14.00%)** |

## Method details

- **Action space:** `joint_angle`.
- **Demo use:** 50 released offline Plus demonstrations across 16 tasks (three per task, five for MoveCube). Development used the released demonstration-derived observations, trajectory and action data, and selected images for offline assessment.
- **Training and adaptation:** The agent started from Original RoboMME controller packages and used offline proposal, assessment and selection to produce one frozen controller per task. The Plus simulator start count was zero on all tasks. The evaluated benchmark revision was `45efbf21036b40af201b24a6d5d37f0d1b088c64`.
- **Inference:** Fresh sandboxed Python controller per episode, policy seed 0, and within-episode state. The controller reads the episode's permitted observations and conditioning history. Evaluation uses the frozen packages without model API calls, cross-episode state or policy updates.

## Agentic development audit record

Auditor: OpenAI Codex, high reasoning effort, 2026-11-26 UTC (organizational self-review). The auditor’s exact model identifier is omitted from this draft.

### Audit summary

| Setting | Budget per task | Development starts | No forbidden information | Rollout budget | No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Demo-only` | 0 | 0 | PASS | PASS | PASS | **PASS** |

### Development starts per task

| Suite | Task | `Demo-only` starts |
| --- | --- | ---: |
| Counting | BinFill | 0 |
| Counting | PickXtimes | 0 |
| Counting | SwingXtimes | 0 |
| Counting | StopCube | 0 |
| Permanence | VideoUnmask | 0 |
| Permanence | VideoUnmaskSwap | 0 |
| Permanence | ButtonUnmask | 0 |
| Permanence | ButtonUnmaskSwap | 0 |
| Reference | PickHighlight | 0 |
| Reference | VideoRepick | 0 |
| Reference | VideoPlaceButton | 0 |
| Reference | VideoPlaceOrder | 0 |
| Imitation | MoveCube | 0 |
| Imitation | InsertPeg | 0 |
| Imitation | PatternLock | 0 |
| Imitation | RouteStick | 0 |
| **Total** | **All tasks** | **0** |

### Full audit reports

**Demo-only R0 — PASS**

The submitting team identifies the development model as `gpt-6.2-sol`. The original model identifiers are omitted from this copy of the historical audit.

#### RoboMME-Plus development audit for GigaEvo-Robotics, Demo-only R0

**Conclusion: PASS.** All three protocol checks pass for study `gigaevo-demo-r0-01`. The development record supports zero Plus simulator starts on every task. All 800 held-out slots staged the policy selected for their task before testing. Five slots stopped during environment reset.

| Scope | Record |
|---|---|
| Method and setting | GigaEvo-Robotics, Demo-only, R0. All 16 RoboMME-Plus tasks. The released training demonstration manifests contain 50 trajectories. |
| Campaign | `gigaevo-robomme-plus-three-20261124`, study digest `e91a70ee9493937a171dbd657a6bba9d122de932e3237fdbeeafd9914fa7cac8` |
| Benchmark revision | `45efbf21036b40af201b24a6d5d37f0d1b088c64` |
| Frozen evaluation | `4bced3a5c81efb7df55cdea12ec395f726bdac741c2d3f2ed25a7fe74800df5d` |
| Reviewed local release | `robomme-plus-demo` at `614adefea5ea501d6d9712cc1df5f3555340e7ad` |
| Development model | Recorded native admissions for OpenAI Codex [model identifier omitted], high effort. The frozen controllers run as Python planners. |
| Auditor and date | OpenAI Codex session `[REDACTED]`, 2026-11-26 UTC. Configured model [identifier omitted], high reasoning effort, confirmed by the supervising session’s spawn record. |
| Independence | Fresh auditor context with no inherited conversation. I did not author the planners, choose the winners or operate the test. I am part of the submitting team. This is an organizational self-review. |

I applied the official audit skill (SHA-256 `80d437d97020954f71edde7b0d9e4f15f9bc858b32ddc80134b0c4e4379f9630`) and the protocol in the Plus README (`3a0d8998d04f945c1b8873a855a8e1e8ca6e7d831be07772f1396ac4cc86c757`). I inspected the native event streams, frozen journal files, Git objects, primary worker archives and owned remote queue read-only. No simulator, generated policy or model API was invoked. The adjacent machine-readable inventory (`DEMO_ONLY_FRESH_OFFICIAL_AUDIT_20261126.inventory.json`) gives the full evidence paths, per-call stream digests, task policy identities, event-chain heads and file hashes. Its SHA-256 is `0175d21b961505be7836cadaec3c778f8ed873c7285733ad7a9769f578bd2a17`.

##### 1. Forbidden information — PASS

**No forbidden read observed in the inspected logs.** The per-task journal closure events and archive receipts account for 49 native proposal or ranking streams and 31 offline assessment calls. A separate conductor archive contains 16 final-review streams. I read each native stream and its original `turn/start` wire payload at the archived location. All 65 thread IDs are distinct. Each thread starts ephemeral, with empty dynamic tools, environments and runtime workspace roots. The recorded activity comprises user messages, reasoning-item metadata and assistant messages. The transcripts contain no executed tools, resumed threads or child sessions.

Each native `docker` event has the same pinned image, a read-only root, disabled container network, dropped capabilities and no-new-privileges. Each has three mounts: the read-only standalone CLI release, the empty read-only working directory and the individual call jail. I compared the boundary to the container construction in `src/gigaevo_robotics/coding_agents/linux_container.py` (lines 202–242 and 408–462) and the host relay’s CONNECT/SNI checks in `egress.py` (lines 282–333). Only `chatgpt.com:443` appears as an egress destination. The three streams with SNI denials also record the denial. The pinned image is `sha256:468167bf74197c406c17ba230f0ee621e0609ac3dd805dd47ea33577c1b4717b`. The capture, native activation and coding-agent image recipe support the isolation finding. My access to the current local Docker daemon did not permit a separate image-layer inspection.

The seven official documents delivered to each of the 49 proposal and ranking calls are the Plus README, the agentic development guide, the training-data format and the public prompt files `BENCHMARK.md`, `DEMOS.md`, `PUBLIC_RULES.md` and `RUNTIME.md`. I matched all 343 delivered texts to the official allowlist. I also matched 251 delivered demonstration JSON documents to the released files, checking the source hashes and parsed JSON content, and checked 240 image placements by hashing the decoded PNGs from the actual wire payloads. All 240 were byte-identical to their named released source. The 49 Original-training documents matched their sources. All 16 bootstrap packages matched package files in Original commit `564b0df9f61cec3c3e9a900fd11563187573c4b0`. Both prior-method excerpts delivered across 98 placements matched the exact byte ranges in commit `fc9f79f084647b7ea16445f1c94db3c3e85db945`.

All 49 delivered guidance strings match recorded prompt revisions. I checked the prompt variants and traced 98 raw diagnostic records to the public projection of the development observations, then matched their filtered text to what the model actually received. The assessment tolerances have per-task provenance in the Original-control measurement, arm limits and public training-format records. The diagnostic labels and method code identify offline comparisons on released recordings. Final-review instructions match the pinned shared and Demo-only method prompts. The final-review candidate maps refer to development policies, their text blobs match their keys, and all 248 referenced review-history entries resolve to the corresponding task’s development journal.

Relevant records include `independent-archive-wire-index-8jgEntOD/index.json`, `closed-attempt-crosswalk-current-v2/index.json`, `final-review-audit-crosswalk-1795518651583700953/final-reviews.json`, `release.json`, `priors.json`, `live-activation-native.json`, and `protocol-package-v1/demo-only/allowed-documents.json`. For example, BinFill’s first proposal has closure event `a169c04d490b8524bc58687eb88c7e439574be0f5e8d78952fb35073850876d7` and native stream `fb75539f1bcb7040867a798d27b6fe29e22671d218ece5b64485a9307aa79f4b`. The conductor archive is `d8add9cc3caee815f9578629a65ffb4494476414115a804d87c763558b9e3597`.

##### 2. Development simulator budget — PASS

The deployment sets the overall and per-task limit to zero and lists no eligible development starts. I recomputed every event hash and predecessor in 426 study events and 210 conductor events through the per-task final choices. Neither sequence contains a TRAIN request or issued TRAIN intent. The conductor issued 31 offline intents, 16 generation intents, 16 choice intents and three named review or replacement intents. Across the closed attempts, all 31 assessment request payloads specify `read_offline`. The native records cover the retries and failures. The ranked candidates and final reviewers had no simulator endpoint. Inspection of the offline player and recorded observations supports teacher-forced playback from files.

The initial ledger observation and five subsequent verification receipts report zero charged starts across the same 16 tasks, with empty attempts, orphan claims and policy gaps. I independently inspected the owned TRAIN queue on jobrunner. Its `requests`, `claims` and `policies` directories are all empty. Its identity hash matches the original registered identity, `0807fe230f57a50ad5f77e023a8ac7b08d4991a70cdd93647d5035832221b091`. This reconciles the simulator-side record with the persistent development histories across coordinator restarts. Sources include `zero-budget-audit/installation.json`, `zero-budget-audit/verification-1795506967956497430/read-only-verification.json` (SHA-256 `7ae2de687b9551759d9eada58e66f3da9e6669641b25f37ab371d52b4a4910ba`), `[PRIVATE-EVIDENCE-REFERENCE:acda41b58f27b02bb55ef6b1cae864f9183255f51320499ed831aedf4abac2c3]` and conductor archive members `[PRIVATE-EVIDENCE-REFERENCE:34ed74ccc847e39ed75f792e7c1f97aca34667e83b1b6e34c06e9deefad35086]`.

| Task | Budget | Plus development starts | Training seed validity | Frozen TEST slots |
|---|---:|---:|---|---:|
| BinFill | 0 | 0 | N/A | 50 |
| ButtonUnmask | 0 | 0 | N/A | 50 |
| ButtonUnmaskSwap | 0 | 0 | N/A | 50 |
| InsertPeg | 0 | 0 | N/A | 50 |
| MoveCube | 0 | 0 | N/A | 50 |
| PatternLock | 0 | 0 | N/A | 50 |
| PickHighlight | 0 | 0 | N/A | 50 |
| PickXtimes | 0 | 0 | N/A | 50 |
| RouteStick | 0 | 0 | N/A | 50 |
| StopCube | 0 | 0 | N/A | 50 |
| SwingXtimes | 0 | 0 | N/A | 50 |
| VideoPlaceButton | 0 | 0 | N/A | 50 |
| VideoPlaceOrder | 0 | 0 | N/A | 50 |
| VideoRepick | 0 | 0 | N/A | 50 |
| VideoUnmask | 0 | 0 | N/A | 50 |
| VideoUnmaskSwap | 0 | 0 | N/A | 50 |

Seed validity is inapplicable in every row because no development episode started.

##### 3. No test-time optimization — PASS

For each task I recomputed the canonical genome digest from the committed release files, byte-compared those files to the selected development package, and checked the final-choice event and the pre- and post-test journal heads. I then joined the signed admission, 32 dispatch shards, authenticated terminal readback and exported denominator by task and index. The joins cover indices 0–49 exactly once per task. Each of the 800 policy assignments matches its development winner. Every dispatch token matches its terminal claim. The recovered signed envelope is byte-identical to the persisted authenticated readback (SHA-256 `140fe4af8314e1f3491090f5eb32af97db3c1b594845f4943d020d7551c6a2d0`). I used that readback and the pinned original artifacts without accessing the signing secret.

I streamed the private original evaluation archive (SHA-256 `4d2c26268ea3565328e544c6e67a0cf43f137a3e260c051d2ce651f15092beee`) in place. All 2,400 original `worker.json`, `episode.json` and `events.jsonl` files matched their slot-specific terminal hashes. In every journal the `snapshot` and `policy_ready` events contain that slot’s preselected digest, including the five reset errors. There are 800 distinct worker IDs. Every episode has the same worker SHA-256 `64e5babf40fd36ca087dfbda5dcd19bc14055897cae342081a173985fc487239` and the same adapter SHA-256 `a72e9a6f9be6f3e860327f54ea3c5981552d4ffa988b156dd6cbffa112b0d273`.

The dispatcher starts a fresh supervisor per slot (`frozen-dispatch-v1/worker.py`, lines 120–136). The evaluator gates and stages the package in a temporary directory, constructs a fresh sandboxed planner and calls its episode reset (`scripts/robomme_plus/worker.py`, lines 290–358). The planner sandbox grants read-only access to its input package and approved runtime files, makes only `[LOCAL_PATH] writable, and denies networking (`src/gigaevo_robotics/runtime/planner_sandbox.py`, lines 311–345). The frozen worker probe confirmed denied benchmark imports, three denied private-file reads and disabled network. Completed resets report `landlock+seccomp`. The source-identity record binds the interpreter, library and asset measurements. The committed controllers use package-local modules and only `__future__`, `math`, `numpy` and `scipy` externally. These conditions exclude cross-episode policy memory through shared files or a persistent planner. The unchanged selections, matching primary journals, and surviving development heads show no TEST-driven policy selection or revision.

The key records are `frozen-dispatch-v1/sealed-admission-copy-v1/native-signed-admission.json`, `frozen-dispatch-v1/shards.json`, `[PRIVATE-EVIDENCE-REFERENCE:24cd94989a5529d646d6b8172a047b617df5cdd4d88d34479146ccb438c59195]`, `frozen-audit-continuity-v1/progress.json`, `frozen-source-identity-iG6L86o7/source-identity.json` and `score-release-review-7IeQTshJ/evaluation-log-receipt.json`.

##### Notes

- The native result records 795 verified outcomes and five MoveCube infrastructure outcomes at `reset_env`, indices 7, 21, 22, 27 and 42. All 800 belong in the denominator. For the five reset errors, the journal establishes package staging and assignment only. Organizer verification is pending and the official native seal is false.
- The two failed SwingXtimes calls have one classified receive frame apiece. The input, thread, item-stream and egress records remain present. Their closures are `bd4498068f063995391f8917524390161859ba81b0e67f45ae877cd7c44396dc` and `b4b318c3759719d59f6114b6e1c69078a99b1e2ff6be8cd7157a3c2547325857`.
- This is a private development-protocol audit. Test scores, organizer reproduction and public release clearance are separate decisions.

## Citations

- [Cherepanov et al., GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots](https://arxiv.org/abs/2612.02290).
- [Dai et al., RoboMME-Plus: Benchmarking Memory Generalization and Adaptation for Robot Policies](https://robomme.github.io/plus.html).

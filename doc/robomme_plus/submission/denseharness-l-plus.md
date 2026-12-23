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

OpenAI Codex (`gpt-6.3-astra`, High) performed a read-only internal self-review on 20 December 2026 UTC. The [v1.0 records archive](https://github.com/DenseAI-OSS/Denseharness-L/releases/tag/v1.0) contains the full report in `audit/original-review.md`, the follow-up evidence in `audit/supplementary-review.md` and the evaluation timeline in `history/README.md`. This submission links to the report in the archive. Official verification is pending.

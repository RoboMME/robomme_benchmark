# GPS-VLA (extra data, 2.2×) on RoboMME-Plus

GPS-VLA is a π0.5 policy with two memories built from the same observations. The **perceptual memory** keeps 128
past frames as 4 learned tokens each, stamped with absolute time and recency, and modulates the action expert. The
**symbolic memory** is a set of up to 64 records (goals, beliefs, events, groundings) that a rule-based writer
updates from the observations; a small transformer turns each record into one token of the VLM prefix. This entry is the checkpoint trained on the 1,600 official RoboMME demonstrations plus 1,988 generated episodes of original RoboMME tasks (2.2× in total; see our RoboMME submission `doc/submission/gps-vla-extra-data.md`).
We evaluate the released RoboMME checkpoint on RoboMME-Plus without any adaptation.

- **Submitter:** Kumar Manas, PEARL Lab, Technical University Darmstadt
- **Track:** Non-Agentic.
- **Code:** [kumarmanas/GPS-VLA at `2747256`](https://github.com/kumarmanas/GPS-VLA/tree/27472564bcaddd6c76ffdbfb047875a48a34062f) · [Run instructions](https://github.com/kumarmanas/GPS-VLA/tree/27472564bcaddd6c76ffdbfb047875a48a34062f#-evaluation).
- **Final evaluation solutions:** N/A (no agentic development).
- **Development logs:** N/A (no agentic development).
- **Paper / website / blog:** [Paper](https://arxiv.org/abs/2612.14078) · [Website](https://kumarmanas.github.io/GPS-VLA/)
- **Model / checkpoint:** [`checkpoints/gps_vla/109999`](https://huggingface.co/manasmishra/GPS-VLA/tree/76e498a324531e721c3dfce9502625b38dc6b5b3/checkpoints/gps_vla/109999) in
  [manasmishra/GPS-VLA](https://huggingface.co/manasmishra/GPS-VLA), revision `76e498a324531e721c3dfce9502625b38dc6b5b3`, together with the frame
  compressor `token_compressor/latest.pt` from the same revision. No RoboMME-Plus data or fine-tuning was used.
- **Parameters:** 3.45B (3,453,529,104): π0.5 with its SigLIP encoder and action expert, the perceptual memory
  encoder, the symbolic-memory reader and the encoder part of the frame compressor. Frozen parameters are included;
  shared weights are counted once. The symbolic-memory writer has no parameters.
- **Evaluated by:** GPS-VLA authors.

## Results

### Overall results

| Setting | Max Rollouts per task | Success | Total development rollouts | Development API cost | Evaluation API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Zero-shot` | 0 | 103/2400 (4.29%), mean of three model seeds | 0 | N/A | N/A |

Outcomes: seed 7: 37 successes, 659 failures and 104 timeouts; seed 17: 30 successes, 656 failures and 114 timeouts; seed 27: 36 successes, 645 failures and 119 timeouts. No errors.

### Per-task success

`Zero-shot`, three runs of the same checkpoint with model seeds 7, 17 and 27 (the seed of the flow-matching noise).

| Suite | Task | Seed 7 | Seed 17 | Seed 27 | Mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Counting | BinFill | 1/50 (2.00%) | 0/50 (0.00%) | 1/50 (2.00%) | 1.33% |
| Counting | PickXtimes | 10/50 (20.00%) | 8/50 (16.00%) | 10/50 (20.00%) | 18.67% |
| Counting | SwingXtimes | 1/50 (2.00%) | 1/50 (2.00%) | 1/50 (2.00%) | 2.00% |
| Counting | StopCube | 6/50 (12.00%) | 3/50 (6.00%) | 5/50 (10.00%) | 9.33% |
| Permanence | VideoUnmask | 0/50 (0.00%) | 0/50 (0.00%) | 0/50 (0.00%) | 0.00% |
| Permanence | VideoUnmaskSwap | 0/50 (0.00%) | 0/50 (0.00%) | 0/50 (0.00%) | 0.00% |
| Permanence | ButtonUnmask | 0/50 (0.00%) | 0/50 (0.00%) | 0/50 (0.00%) | 0.00% |
| Permanence | ButtonUnmaskSwap | 0/50 (0.00%) | 0/50 (0.00%) | 1/50 (2.00%) | 0.67% |
| Reference | PickHighlight | 0/50 (0.00%) | 0/50 (0.00%) | 0/50 (0.00%) | 0.00% |
| Reference | VideoRepick | 3/50 (6.00%) | 1/50 (2.00%) | 2/50 (4.00%) | 4.00% |
| Reference | VideoPlaceButton | 9/50 (18.00%) | 10/50 (20.00%) | 9/50 (18.00%) | 18.67% |
| Reference | VideoPlaceOrder | 7/50 (14.00%) | 7/50 (14.00%) | 7/50 (14.00%) | 14.00% |
| Imitation | MoveCube | 0/50 (0.00%) | 0/50 (0.00%) | 0/50 (0.00%) | 0.00% |
| Imitation | InsertPeg | 0/50 (0.00%) | 0/50 (0.00%) | 0/50 (0.00%) | 0.00% |
| Imitation | PatternLock | 0/50 (0.00%) | 0/50 (0.00%) | 0/50 (0.00%) | 0.00% |
| Imitation | RouteStick | 0/50 (0.00%) | 0/50 (0.00%) | 0/50 (0.00%) | 0.00% |
| **Overall** | **All tasks** | **37/800 (4.62%)** | **30/800 (3.75%)** | **36/800 (4.50%)** | **4.29%** |

## Method details

- **Action space:** `joint_angle`.
- **Demo use:** none of the released RoboMME-Plus demonstrations. The model was trained on the 1,600 official RoboMME demonstrations and 1,988 generated episodes of original RoboMME tasks (solver demonstrations and corrections on new scene seeds); none of them comes from RoboMME-Plus.
- **Training and adaptation:** none on RoboMME-Plus. The checkpoint, its training data and all code were fixed on
  original RoboMME. The checkpoint was chosen by its RoboMME test results, not by RoboMME-Plus results.
  During the project we also evaluated other variants of our model on the RoboMME-Plus test split; none of these
  results changed the submitted checkpoint or code.
- **Inference:** 10 flow-matching steps, 20-action chunks of which 16 are executed per query. The perceptual memory
  samples up to 128 frames of the episode so far, including the demonstration segment the environment plays before
  execution. The symbolic-memory writer runs online in the client on the front RGB image, the end-effector pose, the
  gripper opening and the front camera's extrinsic calibration; it uses no depth, segmentation or simulator state.
  Each test episode starts with empty memory.
- **Rollout usage:** N/A (no RoboMME-Plus rollouts before testing).
- **Evaluation setup:** `BENCHMARK=plus CKPT=<checkpoint> CONFIG=gps_vla SEED=<7|17|27> scripts/eval.sh` with the
  RoboMME-Plus benchmark at revision `5753639` of RoboMME/robomme_benchmark. Long demonstrations (up to about 2,000
  frames) need more than 32 GB of GPU memory on the policy server: on 32 GB V100 GPUs it runs out of memory on the
  longest VideoPlaceButton and VideoPlaceOrder episodes; a 40 GB A100 is sufficient. The episodes of this entry ran on A100 and
  RTX 6000 GPUs.
  For RoboMME-Plus, `scripts/eval.sh` raises the client's frame-buffer limit to 8,192 frames
  (`ROBOMME_MEMORY_MAX_STEPS`), because demonstration and execution together can exceed the RoboMME default of 4,096.
- **Extra data:** the 1,988 generated RoboMME episodes are released at https://huggingface.co/manasmishra/GPS-VLA/tree/main/generated_data.

## Agentic development audit record

Not applicable: no agentic development.

## Citations

- [GPS-VLA: Grounded Perceptual and Symbolic Memory for Vision-Language-Action Models](https://arxiv.org/abs/2612.14078).
- [RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies](https://arxiv.org/abs/2603.04639).

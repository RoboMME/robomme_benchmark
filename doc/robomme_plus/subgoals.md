# RoboMME-Plus language subgoals

RoboMME-Plus labels every frame with a language subgoal on two tracks:

- **planner**: the data-generation track. One subgoal covers one complete planned movement. A pick
  includes the lift; a press or a put-down (put/place/drop) includes moving back up.
- **online**: the task-state track. It switches as soon as the task state is reached (for example the
  cube is grasped), so it usually changes first.

Each label comes in three forms:

| Field | Example |
| --- | --- |
| `simple` | `pick up the first red cube` |
| `grounded_front` | `pick up the first red cube at <100, 142>` (front camera, regular RoboMME format) |
| `grounded` | `pick up the first red cube at <front: [100, 142]; wrist: [178, 156]>` |

`targets` lists each referent as `{"front": [row, col] | null, "wrist": [row, col] | null}`. Pixels
are [row, column] in the 256×256 images, and a view that does not see the referent is `null`. If no
camera sees a referent, both grounded forms equal the simple text. Online labels add
`target_states`, one of `visible`, `not_visible` or `held` per target. A grasped object keeps its
point from just before the grasp.

The subgoals are an annotation layer. With subgoals off, task code, scoring and observations are
unchanged.

## Live, while interacting with the simulator

```python
from robomme_plus import BenchmarkEnvBuilder

env = BenchmarkEnvBuilder("BinFill", dataset="train", action_space="joint_angle") \
    .make_env_for_episode(0, include_dual_subgoals=True)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)
info["dual_subgoals"]["planner"]["grounded"]   # also "online"; "simple", "grounded_front", "targets"
```

`include_dual_subgoals` is for the training split only; other splits raise an error, so held-out
evaluation never sees oracle subgoals. A reset returns the demonstration frames' labels as
`info["dual_subgoals_list"]`. `info["dual_subgoals_raw"]` is the current frame before the rules
below.

Live labels are causal. A `remain static` is shown once it has lasted 16 frames, and a StopCube
press is labeled after 3 moving frames. Offline annotations see the whole episode.

## Rules

Implemented in `robomme_plus.subgoals.rules`:

- **Planner clock.** When the online subgoal changes while the robot is still moving, the planner
  keeps the previous subgoal until that movement ends. That is when arm and gripper motion drops below
  0.002 per step. For a press or a put-down, the gripper must also be back up 3 cm above the bottom of
  its descent. A switch at rest is not delayed. A subgoal is never hidden: if the movement runs into
  the next subgoal without stopping, the switch is not delayed. A `remain static` right after the
  switch counts as the robot still finishing, so the planner may hold through it.
- **Planner points** are taken when a subgoal starts. They are checked again every 10 frames and
  updated if a point moved 3 px or more in either camera. A grasped target is not updated. Online
  points follow the current frame.
- **`remain static`** shorter than 16 frames is merged into the neighbouring subgoal. BinFill waits for
  a conveyor cube (arm still for 16 frames during a pick) are `remain static`.
- **StopCube**: the press starts when the gripper starts to move down.
- **ButtonUnmask(Swap)**: a press includes lifting off the button. "press the first button" is
  grounded on the button the oracle presses first.
- **MoveCube**: the task's generic subgoal is split by physical state into tool-use subgoals. These
  are "pick up the hook/stick/pan/ball" or "grasp the cue", then "use the hook to pull the cube at <…>
  to the target at <…>" (stick: push, pan: carry, cue: strike; ball: "put the ball on the ramp at
  <…> to knock the cube to the target at <…>"), and for the ball "remain static" while it rolls
  (`robomme_plus.subgoals.move_cube`).

## Offline annotations of the training data

```bash
# replay each H5 episode, check it frame by frame, and write frames.json + raw_labels.json per episode
python -m robomme_plus.subgoals.export --root out --h5 data/plus_train/h5      # [--tasks BinFill --episodes 0]
python -m robomme_plus.subgoals.export --root out --h5 data/plus_train/h5 --reapply-rules   # after a rule change; no simulator
python -m robomme_plus.subgoals.validate --root out
# add subgoals/ to local copies of the two Hugging Face datasets (existing files are not modified)
uv run --with "pyarrow<17" python -m robomme_plus.subgoals.publish --annotations out/episodes \
    --h5-repo robomme_plus_data_h5 --lerobot-repo robomme_plus_data_lerobot
```

The released datasets contain `subgoals/<Task>/episode_<k>.jsonl`, with one line per frame. Line `t`
is H5 `episode_<k>/timestep_<t>` and LeRobot `frame_index == t`. The LeRobot copy also has
`subgoals/subgoals.parquet`. Each line also has an `interval` per track: the inclusive
`[first, last]` frame of the current subgoal. Read them with:

```python
from robomme_plus.subgoals import load_episode, subgoal

frames = load_episode("robomme_plus_data_h5", "BinFill", 0)
subgoal(frames[100], "planner", "grounded_front")   # 'pick up the first red cube at <100, 142>'
```

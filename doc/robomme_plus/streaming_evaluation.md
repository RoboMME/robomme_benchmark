# RoboMME-Plus streaming evaluation

In the standard evaluation the simulator waits while the policy computes: a policy that needs 10
seconds per action sees the same scene as one that needs 10 milliseconds. Streaming evaluation
removes this. The scene goes on while the policy computes.

| Mode | While the policy computes | Use |
| --- | --- | --- |
| **Serial** | The simulator waits | The standard evaluation, `env.step()` |
| **Streaming** | The simulator repeats the last action and goes on | This document |

There are only these two modes. Tasks, test episodes, step limits, observations and success rules are
the same. We claim **no waiting**, not real time: simulator steps take as long as they take.

> **Status:** experimental. The leaderboard uses serial mode. Report streaming results separately.

## How it works

The simulator runs in its own process and owns the clock. The policy sends actions into a queue and
reads frames from shared memory. It cannot pause the simulator.

```text
 policy process                               simulator process
 ┌──────────────┐   actions    ┌───────┐      ┌──────────────────────────────┐
 │ read frames  │ ───────────► │ queue │ ───► │ action queued?  run it now   │
 │ compute      │              └───────┘      │ queue empty?    wait 200 ms, │
 │ send actions │ ◄─────────────────────────  │                 then repeat  │
 └──────────────┘   every frame, marked       │                 the last one │
                                              └──────────────────────────────┘
```

### Rules

1. **The start is not timed.** The simulator waits for the first action, so the policy can take its
   time with the demonstration (at most 10 minutes). When MoveCube grants a second trial, the first
   action of that trial is not timed either, and actions left from the first trial are dropped.
2. **A queued action runs at once.**
3. **An empty queue waits at most 200 ms**, counted from the moment the last observation was
   available. Then the last action is repeated. The repeated step counts toward the step limit.
   200 ms is the same for every task and for both action types.
4. **An action that caused an error is not repeated**, because each error costs 100 steps. The last
   action that worked is repeated instead.
5. **New actions replace the queued ones** by default, or extend the queue. Actions whose step has
   passed are dropped.
6. **The policy gets every frame**, including those of repeated actions, which are marked. The policy
   decides which to use.
7. **Load and warm up models before the first action.** For example, JAX compiles again for each new
   input shape, which can take seconds.

`joint_angle` and `ee_pose` are supported. `waypoint` is not: one waypoint runs many control steps.

### What this means for a policy

- **Under 200 ms per call:** no repeats, so the policy gets the same frames as in serial mode.
- **Slower, one action per call:** about one repeat per 200 ms of extra computing time.
- **Slower, with action chunks:** queued actions run without waiting. Send the next chunk before the
  queue is empty and no action is repeated.

Repeating an absolute joint or pose target moves the robot to it and then holds it there. Moving objects, deadlines and
the step limit go on.

## Use

### An existing policy: `StreamingEnv`

It has the usual `reset()` and `step()`:

```python
from robomme_plus.streaming import StreamingEnv

env = StreamingEnv("StopCube", 5, "runs/streaming/StopCube-05", action_space="joint_angle")
try:
    obs, info = env.reset()
    goal = info["task_goal"][0]
    while True:
        action = policy.predict(obs, goal)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            success = info["status"] == "success"
            break
finally:
    env.close()
```

Differences from serial mode:

- `step()` returns all frames since the previous call, so the lists in `obs` can hold more than one
  frame. `obs[key][-1]` is still the newest. `info["repeated"]` has one true/false value per frame.
- **Do not count your own calls to `step()` to keep time.** Count frames, or use
  `info["execution_control_steps"]`.
- Depth and camera parameters are always included. `reward` is 1 for success, otherwise 0.
- `info` holds only public fields. Oracle subgoals and reference step counts stay in the simulator.

### Computing while the robot moves: `StreamingSession`

```python
from robomme_plus.streaming import StreamingSession

with StreamingSession("StopCube", 5, "runs/streaming/StopCube-05") as session:
    chunk = policy.plan(session.demo, session.latest(), session.goal)
    session.send(chunk)                          # returns at once and starts the clock
    while not session.ended:
        frame = session.latest()                 # newest frame, never waits
        step = int(frame["step"])
        chunk = policy.predict(frame)            # queued actions run meanwhile
        session.send(chunk, start_step=step + 1) # rows whose step has passed are dropped
    result = session.finish()
```

| Call | Meaning |
| --- | --- |
| `session.demo`, `session.goal`, `session.intrinsics` | Demonstration frames, language goal, camera intrinsics |
| `session.latest()`, `session.history(start)` | Newest frame; all frames from index `start` |
| `session.send(actions)` | One action or a chunk; replaces the queue |
| `session.send(actions, start_step=n)` | Row `i` runs at simulator step `n + i` |
| `session.send(actions, replace=False)` | Adds the rows after those already queued |

A frame has the observation keys of serial mode (`frame["front_rgb_list"]` is one image) plus `step`,
`trial` and `source`: the number of the message its action came from, `-1` for a repeated action, `-2`
before the first action.

### Policies in another Python environment

The client needs only numpy. Put `src/` on `PYTHONPATH` and point `ROBOMME_SIM_PYTHON` (or
`sim_python=`) to the Python that has the simulator. Both processes must run on the same machine; a
remote model is called from the policy process, and its network time counts.

## Results of an episode

The output folder gets:

- `result.json`: `status`, `success`, `steps`, `repeated_steps`, `wait_ms`, `sim_ms_median`,
  `sim_ms_max`, and why the episode ended (`end`).
- `steps.jsonl`: every executed action with its source and times. Running these actions in serial mode
  gives the same frames, up to the simulator's own repeatability.
- `simulator.log`

An episode whose policy stops or never sends an action has the status `error` and counts as not
successful.

**Report** the success rate, the share of repeated steps, the median time per policy call, and the
hardware of policy and simulator.

**Use a machine that is not overloaded.** A slow simulator step never causes a repeat by itself, because
the 200 ms start after the observation. But fewer repeats fit into the same computing time, so a slow
simulator makes a slow policy look better. A step normally takes about 10–60 ms. We suggest repeating
runs with `sim_ms_median` above 100.

## Case study: Code-as-Memory

The published [Code-as-Memory](https://github.com/YinpeiDai/Code-as-Memory) Hybrid R10 solutions are
Python programs that control the robot one `ee_pose` step at a time. We ran them unchanged in both
modes on two test episodes (10 and 30) of each of the 16 tasks, on 30 December 2026.

| | Serial | Streaming |
| --- | ---: | ---: |
| Successes | 16/32 | 16/32 |
| Repeated steps | – | 68 of 20,184 (0.34%) |

- **All 32 episodes ended the same way** in both modes. With two episodes per task this does not rule
  out a small effect on the full test set.
- **21 episodes had no repeats.** In 20 of them every action was identical to serial mode. The other
  one, InsertPeg episode 30, also differs between two serial runs: the simulator is not exactly
  repeatable there.
- **Python code is not always fast enough.** A step takes 7 ms (median), but 31 of about 20,000 took
  more than 200 ms and up to 2 s, when a program looked through many past frames at once. All repeats
  came from such pauses, in 11 episodes of six tasks:

| Task (2 episodes) | Repeated steps | Calls over 200 ms |
| --- | ---: | ---: |
| PickHighlight | 24 | 10 |
| VideoUnmaskSwap | 20 | 4 |
| ButtonUnmaskSwap | 18 | 11 |
| VideoUnmask | 3 | 3 |
| ButtonUnmask | 2 | 2 |
| VideoPlaceOrder | 1 | 1 |

The machine was shared with other jobs (median simulator step 127 ms), so these times are not a clean
speed measurement. Two runs that failed before the first action because the GPU was out of memory were
started again.

To repeat it, see `scripts/plus_eval/streaming/run_code_as_memory.py` and `compare_modes.py`.

## Checks

```bash
# Queue, clock and information rules; no simulator
uv run python -m pytest tests/lightweight/test_plus_streaming.py
# A live episode, then the same actions in serial mode: every image must be equal
uv run python scripts/plus_eval/streaming/check_replay.py --task StopCube --episode 5
```

`check_replay.py` gave equal frames (images, depth and robot state) for all 1,671 compared frames of six
episodes: StopCube, PickHighlight, BinFill and MoveCube (with its second trial) in `joint_angle`,
RouteStick and VideoUnmaskSwap in `ee_pose`. A queued action started after 0.6 ms, a repeated one after
201–202 ms.

## Faster PickHighlight planning

PickHighlight plans its cube rearrangements during the episode. The planner used to test up to 960
random paths per group one at a time, which could stop the simulator for more than a second. It now
tests them in batches and is more than three times faster. Plans and random numbers are exactly those of
the one-by-one search, so episodes do not change
(`tests/lightweight/test_plus_highlight_planner.py`).

## Code

| File | Content |
| --- | --- |
| `src/robomme_plus/streaming/server.py` | Simulator process: clock, queue, frames |
| `src/robomme_plus/streaming/client.py` | `StreamingEnv` and `StreamingSession` |
| `src/robomme_plus/streaming/protocol.py` | Settings and the fields a policy may see |
| `scripts/plus_eval/streaming/` | Replay check; Code-as-Memory runner and comparison |

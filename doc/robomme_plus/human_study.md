# RoboMME-Plus human study website

A website where people control the robot with language subgoals, as an experimental human baseline (not
an official evaluation mode). Each person opens their own link, takes a short tour, and plays 8 of the
16 tasks: a guided and a practice round on training episodes, then their held-out **test** episodes.
They pick a subgoal from a menu and, when needed, click its target in either camera; the motion planner
carries it out. The page never shows the oracle's next step, ground-truth points or episode metadata,
except as hints in the guided rounds (training split only).

Code: `scripts/plus_subgoals/human_study/` (server) and `scripts/plus_subgoals/web/study/` (page).

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts/plus_subgoals"
STUDY=runs/human_study
.venv/bin/python -m human_study --root "$STUDY" init --names <16 names> --sandbox   # once (default names p01..p16)
.venv/bin/python -m human_study --root "$STUDY" set-admin admin                     # password for the statistics page
.venv/bin/python -m human_study --root "$STUDY" serve --host 0.0.0.0 --port 8877
.venv/bin/python -m human_study --root "$STUDY" links --base-url https://<site>     # one personal link per person
.venv/bin/python -m human_study --root "$STUDY" rename p07 alice                    # server stopped; keeps plan and progress
.venv/bin/python -m human_study --root "$STUDY" status                              # progress per person
.venv/bin/python -m human_study --root "$STUDY" results --json results.json
```

**Personal links.** There is no participant sign-in. Each person opens `https://<site>/<name>`, and the
name in the link is their identity: the page, the API (`/api/u/<name>/...`) and saved progress all use
it. Links ignore case. `/` and unknown names show a short message and never list names. A link is not
a secret: anyone who knows a name can open that person's study, so use less guessable names
(e.g. `alice-7k2m`) if that matters. `init` refuses to overwrite an existing study.
`--no-demo-replay` hides the demonstration after a participant's first move (default: replayable at
any time). `serve` options: `--max-simulators` (default: one per participant plus two),
`--idle-minutes` (default 30; stops an idle simulator between rounds) and `--secure-cookies` (marks
the statistics cookie Secure).

**Saving and resuming.** Progress is saved after every round. Closing the browser in the middle of a
round loses nothing: the round stays open on the server, and the link reopens it at the same step, on
any computer. Only stopping the server (or a simulator crash) ends an open round; it is saved as
`interrupted` and that same episode starts again from its beginning. Restart the server when nobody
is *in a round* on the statistics page.

**Hosting.** The default `--host 127.0.0.1` accepts local connections only. Participants on the same
network can use `--host 0.0.0.0` and `http://<server>:8877`. For participants elsewhere, put the
server behind an HTTPS tunnel or reverse proxy (for example `cloudflared tunnel --url
http://127.0.0.1:8877`, or nginx with `proxy_set_header Host $host` and `X-Forwarded-Proto`), and add
`--secure-cookies`. Slow requests (setting up a round, long robot moves) return `{"pending": true}`
every 20 s and the page polls, so proxy timeouts do not interrupt them.

**Capacity.** Each participant with an open round gets their own simulator process (about 740 MB
of GPU memory and 1 GB of RAM), so people never wait on each other. The process starts in the
background when they open their link and is reused for that person's later rounds. Setting up a round takes about
10–60 s (longer on a busy machine or for long demonstration videos); a robot move usually takes 2–6 s
(MoveCube up to about 30 s). With 16 people pressing Start at the same moment (measured, 32-core
server already half loaded), rounds without a demonstration were ready in about 30 s and video tasks
in 100–175 s, moves took 2–19 s (MoveCube 46 s), and the simulators used about 12 GB of GPU memory.

## Plan

`study.json` lists, per participant, their task blocks: `{"task", "practice": [train episodes],
"guided": [train episodes], "episodes": [test episodes]}`. You may edit it before the study starts.
With 16 participants (the default plan needs a multiple of 16):

- Each person does **8 of the 16 tasks**, two per suite. Neighbouring tasks in benchmark order
  (BinFill/PickXtimes, SwingXtimes/StopCube, …) form eight pairs, and a person does one task of each
  pair. Every task has 8 people, any two tasks of different pairs share exactly 4 people, and person
  *i*+8 does exactly the tasks person *i* does not (`half_tasks` in `plan.py`).
- The test split is covered **exactly once, with no overlap**: a task's 50 test episodes are dealt out
  between its 8 people, 6 or 7 each, so **50 per person** and 800 in total. Each person holds a
  different share number in each of their tasks (`deal`), so everyone gets the same difficulty mix:
  10 easy, 15 medium and 25 hard. Each MoveCube player gets all five methods.
- Per person that is 50 test rounds plus a guided and a practice round for each task: at least 66.
- `init --all-tasks` gives everyone all 16 tasks instead, 3 or 4 test episodes each.
- Participants **choose** which task to do next (any task not yet cleared), but a started task must
  be finished (guided, practice and all its testing episodes) before another can be chosen. The
  welcome page groups their tasks into the four suites (Counting, Permanence, Reference, Imitation)
  in benchmark order and numbers them from 1; the card and round header use the same number. The
  balanced Latin square (Williams design) in `study.json` no longer sets any order, so it no longer
  controls order effects; each attempt records its start time, so the order a
  person actually played can be recovered for analysis.
- Before a task's real rounds come two training rounds on training episodes, and **each must
  succeed**: a **guided round** (step-by-step hints) and then a **practice round** (no hints). A
  failed or interrupted training round repeats on the next training episode. The guided round starts
  at episode 0 and the practice round one episode later, so they are different scenes.
- Guided rounds use only training episodes **verified passable by following the hints**: take the
  hinted action, click the middle of the hinted box, press Run. The list is
  `scripts/plus_subgoals/human_study/guided_episodes.json`; regenerate it after changing hints or study
  motions with `python -m human_study.verify_guided --workers 8`. A task with no verified episode keeps
  all of them. Practice rounds and testing always use every episode. New studies store the list per
  task (`guided`); older study folders read the current file.

## Admin dashboard

`/admin` asks for the password chosen with `set-admin` (hash in `admins.json`; HttpOnly cookie, 12 h;
eight wrong tries within 10 minutes lock it for 10 minutes) and shows only a **Study overview**, refreshed every 15 s. It shows headline tiles (real
rounds done against the plan, success rate, participants started and finished, people in a round now
and simulators running, practice rounds, restarted rounds), a participants table (progress, success,
current task and round, practice count, restarts, last activity), success by task with a per-level
breakdown (easy/medium/hard; MoveCube by method), and the 30 most recent rounds. Counts use the
latest finished attempt of each test episode, as `results` does. Participants cannot open the
statistics. Any password is accepted for an
admin, so choose a strong one if the site is reachable by others.

## What participants see

1. Their **personal link** opens straight where they left off: an open round, the current task's card,
   or the welcome page.
2. **Welcome** page: an animated robot arm (picks a cube, places it on a target; paused for
   reduced-motion users), the three-step routine, and their 8 tasks as game-style levels. With no
   task open the title is “Choose a task” and every uncleared tile is an open padlock to click; once a
   task is started, its tile is the only open one and the others are locked (“Finish StopCube
   first”). Cleared tasks get a star. The top bar counts “N of 50 episodes
   done”, or “N of 2 tutorial episodes done” during a task's guided and practice rounds.
3. **Tour**, once at the very beginning: six short slides on the screen layout. The first explains
   that each action is a language subgoal (“pick up the cube”) that the robot carries out.
4. Per task, a minimal **task card**: the task name (e.g. *StopCube*), a one-line description and a
   stepper (*① Guided → ② Practice → ③ Real rounds k/n*, with “try 2” on retries), then **Start**.
   The same stepper is in the round header.
5. **Guided round**, then **practice round**, then the real (held-out) rounds, shown to participants
   as **Testing** (“Testing 1/4”, “Start testing episode 1 of 4”), tracked by the stepper in the
   round header. Training rounds cannot be ended early; a real round can be
   given up (`gave_up`, not successful).
6. **The round screen**, all visible without scrolling at 1280×800 or larger. The page avoids helper
   text: no captions under videos, no action tags, no success notes; only errors and hints speak.
   - *Look back* (left): **one timeline video**: the video demo, then every executed action, joined
     losslessly after each action (`timeline-<turn>.mp4`). Its play button, timeline bar and speed
     (1×, **1.5× default**, 2×) sit **below** the video. The demo waits for a click: until it has been
     watched, the play button shines red. Replays of the participant's own actions play by themselves. While the playhead is in the demo, the video has a red
     frame and a “Video demo” label, and that part of the bar is red. Dragging or playing highlights
     the matching list entry (Video demo, 1 Pick up the cube, …); clicking an entry plays it. Each
     action type has its own color (a color-blind-safe palette in menu order; helper actions gray, the
     demo red), shared by its timeline segment and list entry. Each entry also shows where the
     participant clicked (e.g. “front-view [105, 150]”, [row, column] in that 256×256 image), and
     while that action plays the video marks the click with a dot in the matching half (front | wrist).
   - *Right now* (middle): the current front-view and wrist-view camera images and a time-left bar. They follow the
     video: after an action they keep showing the scene before it until its replay has played to the
     end (dragging to the end counts), and on a video task's first turn they appear when the demo ends.
     No note or dimming is shown. Clicking and **Run** wait until then.
     A click snaps to the object, which is outlined in orange; clicking again changes it.
   - *Your action* (right): 1 choose an action, 2 click the target, **Run**. The two helper actions,
     *Remain static* and *Back to home position*, are gray with a one-line explanation. A wait is short or long
     (16 or 32 control steps); on StopCube it advances to the next checkpoint.
7. **Procedural hints (guided rounds only).** The step to do now shines red with a pop-up message:
   first the hinted action button (“Next: pick up the container that hides the blue cube. Choose this
   action.”), then, once it is chosen, a red box on the object in each camera. The message for that
   step sits **under** the camera images, so it never covers them or their names (“Click the object
   in the red box in either view: front-view (left image above) or wrist-view (right image above).”;
   a click elsewhere gets “Not that one…”). Then **Run** (“Press Run.”). On every turn the
   next-action hint waits until the newest video has played to its end: “Watch the video demo
   first.” for a task's conditioning video, “Check the execution video first.” for the replay of the
   last action. BinFill's put-down command reads “put it down”, as in the other tasks. The **Hints on/off** switch at the right
   of the round header turns hints off and on. The hint comes from the
   training-only oracle subgoal (`include_dual_subgoals`), so practice and held-out rounds never have
   hints. Each turn's hint and whether the participant followed it are logged in `events.jsonl`.
   A target hidden behind the arm or the held object (a PatternLock dot, a placement ring, the bin, a
   button) can still be clicked where it is, within the usual snap radius of its projected position.
   The hint then boxes that spot. Objects to pick up must be visible to be selected.
8. A **result** panel replaces the controls when a round ends. A failure reads **Task failed** with the
   simulator's reason (e.g. “Picked up the wrong container for the current step.”; time-outs: “The
   robot ran out of time.”). Its single button goes to the next round or the next task.

Participants never choose an episode. Reloading or reopening the link resumes the round.

## Debug participant

`init --sandbox` (or `add_participant(..., debug=True)` in `plan.py`) adds `sandbox` (link `/sandbox`),
a debug participant with all 16 tasks. It plays exactly like a participant, but
is left out of the dashboard totals, per-task numbers and `results`, and is tagged *debug* in the
participant and recent-round tables. Its **Reset** button on the dashboard (or `reset-progress
sandbox` while the server is stopped) archives its progress to `participants/.archive/` so it starts
again from the welcome page. Real participants cannot be reset this way.

## Data

```
<study>/study.json, admins.json
<study>/participants/<user>/progress.json
<study>/participants/<user>/<NN>-<Task>/<practice|test>-<episode>-try<k>/
    events.jsonl              one line per reset/command: action, raw clicks, snapped points,
                              segment ids, status, control step, remaining steps, UTC time
    turn-<k>-{front,wrist}.jpg  the exact images shown before command k+1
    turn-<k>.mp4              front|wrist video returned by command k (turn-0: demonstration)
    timeline-<k>.mp4          the look-back video after command k (latest two kept)
```

`progress.json` keeps every attempt: `kind` (`guided`/`practice`/`test`), `task`, `split`, `episode`,
`round`, `attempt`, start/end time, `outcome`, `commands` and `control_step`. Outcomes are `success`,
`fail`, `timeout` and `gave_up` (real rounds only). If the server stops or a simulator
crashes mid-round, the attempt is saved as `interrupted`, and the same round starts again from the
beginning with `attempt` + 1. That person has then seen part of that held-out episode before. `results`
counts the latest finished attempt per episode and reports how many were retries; filter on
`attempt == 1` in `--json` if you need first attempts only. Stopping the server with Ctrl-C or SIGTERM
saves open rounds this way.

## Before running people

Simulator checks are operator-only; never give an oracle loop to participants. An operator probe
drove the training-style oracle labels through the participant menu on test episodes (it calls
`make_episode` directly, because `BenchmarkEnvBuilder` refuses oracle labels on test). On test
episode 0 (easy), 14 of 16 tasks reached success. **InsertPeg's `grasp_end` raised
`ScrewPlanFailure`**, and PatternLock failed only because the probe paused mid-drawing. Across all 800 test
episodes, 522 succeeded. (That sweep predates the interception, covered-target and arrival fixes
under *Action interface*, so rerun it before relying on the numbers.) On **medium and hard** episodes, BinFill, PickXtimes and RouteStick never
succeeded (easy: all 10). PickXtimes reported "Tracking timed out before reaching the selected object"
on its moving targets. ButtonUnmaskSwap (14 of 40 medium/hard; tracking timeouts), PatternLock
(11 of 40), InsertPeg (29 of 50; planner failures while grasping) and MoveCube's cue method (4 of 10)
were also low.
Some of this is the probe itself (for BinFill the oracle label often had no visible target), but
where a primitive fails, a participant cannot succeed either. Resolve these, or report the affected
tasks separately, before the study. Spot-check fixes with a dev root
(`--root runs/human_study_dev`).

## Action interface

```python
from robomme_plus import BenchmarkEnvBuilder

env = BenchmarkEnvBuilder('PickXtimes', dataset='train', action_space='multi_choice').make_env_for_episode(0)
try:
    obs, info = env.reset()
    print(info['task_goal'], info['available_multi_choices'])
    obs, reward, terminated, truncated, info = env.step({
        'choice': 'pick', 'points': {'wrist': [110, 127]},  # train episode 0, initial frame only
    })
finally:
    env.close()
```

How the study's commands move the robot (`robomme_plus/control/choices.py`, `study_motion.py`):
reaching a PatternLock dot or a RouteStick target holds still until the task accepts the arrival (up
to 1.5 s, for its dwell and slow-activation rules). The real RouteStick start uses the task's own
`start_drawing`. Placing on PickXtimes' moving ring and picking BinFill's conveyor cubes intercept the
object where it will be, as the oracle does. On BinFill's conveyor (medium and
hard) the study's planner also uses the
demonstrations' speed limits (`conveyor_pace`), grasps whichever side of the cube needs the least wrist
turn, releases above the bin without backing away, and refuses a cube that will have left the belt.
With perfect play from visible cubes, 49 of the 50 BinFill test episodes were won (episode 47 was not);
before these changes medium and hard ones were lost.
Buttons are approached by a curved path when no straight one exists. Approaches retry with RRT-Connect when the straight
(screw) path fails, and finish once the gripper reaches a moving goal. MoveCube's demonstrated method
uses execution parameters calibrated on a clone of the scene (`find_reference`), cached per episode.

Menus use task language such as **pick up the cube** and **place the cube on the target**.
The click supplies the referent; it is not part of the subgoal wording. Menus are task-specific
but do **not** change to reveal the current correct action. Supply one or two
points in the **latest displayed frame**, not a point from earlier in the video. If both are supplied
they must independently identify the same eligible physical object. Clicks use distance to **visible
mask pixels**, not the centroid. A direct hit wins; otherwise snap at most 8 native-image pixels,
rejecting a near miss if the next actor is within 2 pixels of the winner's distance. Parts of one
actor count together; fewer than 10 visible pixels cannot establish a lock. The outline previews
only the selected object in clicked views. Previewing or rejecting a web click does not advance
physics. The execution log records the raw clicks, snapped points and episode-local segment IDs.

The planner locks identity at submission; it never searches for another object mid-action. Moving
pick/lift and placement/swing primitives refresh the selected actor's pose during motion; a grasp
is checked against that actor. Once locked, subsequent camera occlusion does not require a new click.
The simulator still decides contact, task success and failure; tracking can time out or lose a grasp.

The two nonspatial observation choices never reveal a hidden location:

- **Back to home position** (`{'choice': 'home'}`) physically moves the arm to the standard Panda
  home joint angles and preserves the commanded gripper state. This gives a fresh wrist and front
  image, not a guarantee of visibility. It does not reset time, the task, or objects. There are no
  directional wrist-shift choices.
- **Remain static** (`{'choice': 'wait'}`) keeps the arm and gripper still while the scene moves.
  On **StopCube**, each selection advances to the next precomputed episode checkpoint, skipping
  checkpoints already passed. Like regular RoboMME, the cadence is 100 native control steps, with
  a final checkpoint before the requested crossing. Plus uses the seeded route's crossing time;
  preparing above the button refines the final checkpoint using the planned descent's time to
  contact. There is no duration selector or `steps` override. Waiting again at the last checkpoint
  does not advance time, incur a penalty, or press. The participant must choose the press separately.
  On **all other tasks**, a wait lasts **16 control steps by default**, or **32** when selected
  (`{'choice': 'wait', 'steps': 32}`). A hold stops early at termination, timeout, or trial reset.

`action_space='multi_choice'` is available on the train and test splits (not with custom metadata).
The fixed benchmark test interface and regular RoboMME are unchanged.

The study website (above) shows participants only the goal, the two current images, the
demonstration clip and their own commands. Each turn clears the action and target, so old pixels
cannot be submitted by accident. A command error or a trial reset is not a round result. The
participant boundary is covered by `tests/lightweight/test_plus_human_study.py`.

A successful **recorded-trajectory**
replay is not a guarantee that arbitrary participant choices, moving grasps, or every planner path
will succeed. The participant is responsible for choosing the right action, target, and timing.

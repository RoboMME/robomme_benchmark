"""What the simulator process and the policy process share: settings and frames."""

import numpy as np

WAIT_MS = 200  # The one streaming setting: the same for every task and action type.
FIRST_ACTION_S = 600  # The demonstration and the first action of a trial are not timed.

NO_ACTION, REPEATED = -2, -1  # Frame "source" values; otherwise the message number.
WAITING, RUNNING, ENDED = 0, 1, 2  # Header "phase" values.
HEADER = ("published", "demo_frames", "phase", "trial", "queued")

# Only these fields of the simulator's info reach a policy. The rest includes oracle
# subgoals and reference step counts.
PUBLIC_INFO = (
    "status", "task_goal", "reset_attempts", "failure_reason",
    "action_error", "error_message", "exception_type", "error_penalty_steps", "observation_error",
    "execution_control_steps", "execution_penalty_steps", "execution_total_control_steps",
    "max_steps", "remaining_steps",
    "trial_reset", "trial_index", "trials_remaining", "message",
)
FRAME_INFO = ("step", "source", "trial")  # Extra fields stored with every frame.


def frame_type(fields):
    """Record type of one frame. fields: [[observation key, numpy type, shape], ...]."""
    return np.dtype([(k, t, tuple(s)) for k, t, s in fields] + [(k, "<i8") for k in FRAME_INFO])


def open_shared(path, fields, capacity, mode):
    """Header and frames as memory-mapped files; the simulator writes, the policy reads."""
    header = np.memmap(path + ".header", "<i8", mode, shape=(len(HEADER),))
    frames = np.memmap(path + ".frames", frame_type(fields), mode, shape=(capacity,))
    return header, frames

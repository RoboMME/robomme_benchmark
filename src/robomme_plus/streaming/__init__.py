"""Streaming evaluation: the simulator does not wait for the policy.

Rules and usage: doc/robomme_plus/streaming_evaluation.md. The client needs only
numpy, so a policy can run in its own Python environment.
"""

from .client import StreamingEnv, StreamingSession
from .protocol import WAIT_MS

__all__ = ["StreamingEnv", "StreamingSession", "WAIT_MS"]

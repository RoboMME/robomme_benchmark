"""RoboMME-Plus language subgoals on two clocks (planner and online), in three forms.

- ``rules``: the label rules, offline (``relabel_episode``) and live (``LiveSubgoalRules``, used by
  ``include_dual_subgoals=True``, which returns ``info['dual_subgoals']``).
- ``move_cube``: MoveCube tool-use subgoals.
- ``dataset``: read the published ``subgoals/`` files of the training data.
- ``publish``: ``python -m robomme_plus.subgoals.publish`` adds ``subgoals/`` to local data copies.

Each label has ``simple``, ``grounded_front`` (front camera, ``<row, col>``, regular RoboMME) and
``grounded`` (``<front: [row, col]; wrist: [row, col]>``), plus ``targets``.
"""

from robomme_plus.subgoals.dataset import FORMS, TRACKS, load_episode, subgoal
from robomme_plus.subgoals.rules import LiveSubgoalRules, front_grounded, relabel_episode

__all__ = ['FORMS', 'TRACKS', 'LiveSubgoalRules', 'front_grounded', 'load_episode', 'relabel_episode', 'subgoal']

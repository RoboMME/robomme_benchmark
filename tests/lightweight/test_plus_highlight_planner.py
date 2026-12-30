"""The batched PickHighlight planner equals a one-by-one search: same plan, same random state."""

from itertools import permutations
import os

import numpy as np
import pytest

from robomme_plus.tasks.reference.utils import highlight_motion as motion

pytestmark = pytest.mark.lightweight


def one_by_one(positions, eligible, resting, button, tcp, radius, rng, *,
               reserved, slots, cube_waits, max_cluster_size):
    """The original implementation, kept as the reference."""
    far = [int(i) for i in eligible if np.linalg.norm(positions[i] - tcp) >= motion.START_CLEARANCE]
    max_size = min(max_cluster_size, max(2, len(far) - 2*(min(slots, len(far)//2)-1)))
    reserved_ids = {i for plan in reserved for i in plan['indices']}
    paths = [plan['path'][np.minimum(np.arange(motion.DURATION+1) + plan['progress'], motion.DURATION)]
             for plan in reserved]
    moving = np.concatenate(paths, axis=1) if paths else None
    for indices, anchor, cell in motion.candidate_groups(positions, far, rng, max_size, cube_waits):
        stationary = positions[[i for i in resting if i not in indices and i not in reserved_ids]]
        points = positions[indices]
        assignments = [list(a) for a in permutations(range(len(points)))
                       if motion.changed_arrangement(points, points[list(a)])]
        if not assignments:
            continue
        for _ in range(40):
            goal = motion.sample_destinations(points, rng, assignments)
            if not motion.changed_arrangement(points, goal) or not motion.clear_path(
                    np.stack((goal, goal)), stationary, button, tcp, radius, endpoint_gap=radius,
                    moving_obstacles=None if moving is None else moving[[-1, -1]]):
                continue
            for route in range(24):
                path = motion.group_path(points, goal, rng, arc=route % 3 == 2)
                if np.linalg.norm(path - path[0], axis=-1).max() > motion.MAX_EXCURSION:
                    continue
                if motion.clear_path(path, stationary, button, tcp, radius, endpoint_gap=radius,
                                     moving_obstacles=moving):
                    yaw = rng.choice([-1, 1], len(indices)) * rng.uniform(np.pi/9, np.pi/3, len(indices))
                    return dict(indices=indices, path=path, kind="rearrange", yaw=yaw,
                                anchor=anchor, region=cell)
    return None


def scene(rng):
    bounds, radius = np.asarray(motion.DENSE_CUBE_BOUNDS), np.sqrt(2)*.02
    count, cubes = int(rng.integers(4, 16)), []
    for _ in range(4000):
        point = rng.uniform(bounds[:, 0] + radius, bounds[:, 1] - radius)
        if all(np.linalg.norm(point - other) > 2*radius + .002 for other in cubes):
            cubes.append(point)
        if len(cubes) == count:
            break
    button = rng.uniform(bounds[:, 0] - .1, bounds[:, 1] + .1)
    return np.array(cubes), button, rng.uniform(bounds[:, 0], bounds[:, 1]), radius


FIRST, COUNT = (int(os.environ.get(k, d)) for k, d in (("PLANNER_FIRST", 0), ("PLANNER_SCENES", 24)))


@pytest.mark.parametrize("seed", range(FIRST, FIRST + COUNT))
def test_same_plans_and_random_state(seed):
    rng = np.random.default_rng(seed)
    positions, button, tcp, radius = scene(rng)
    count = len(positions)
    waits = {i: int(rng.integers(0, 5)) for i in range(count)}
    size, slots = int(rng.integers(3, 6)), int(rng.integers(1, 4))
    first, second = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 1])
    active = []
    for slot in range(slots):
        busy = {i for plan in active for i in plan['indices']}
        free = [i for i in range(count) if i not in busy]
        if len(free) < 2:
            break
        args = positions, free, list(range(count)), button, tcp, radius
        options = dict(reserved=active, slots=slots-slot, cube_waits=waits, max_cluster_size=size)
        expected = one_by_one(*args, first, **options)
        plan = motion.plan_adjustment(*args, second, **options)
        assert first.bit_generator.state == second.bit_generator.state
        assert (expected is None) == (plan is None)
        if plan is None:
            break
        for key in expected:
            np.testing.assert_array_equal(expected[key], plan[key])
        active.append(dict(plan, progress=int(rng.integers(0, 10))))

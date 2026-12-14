"""Space Sweeper: the planner must clear the module without a collision, in zero g and on the Moon;
the baselines that ignore momentum or the map must not (otherwise the task got too easy)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sweeper import planner as pl  # noqa: E402
from sweeper.env import Sweeper  # noqa: E402
from sweeper.run import run  # noqa: E402
from sweeper.scene import OBSTACLES  # noqa: E402


@pytest.mark.parametrize("world", ["space", "moon"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_planner_clears_module(world, seed):
    r = run(Sweeper(), "planner", seed=seed, world=world)
    assert r["passed"], r["summary"]


@pytest.mark.parametrize("policy", ["naive", "greedy"])
def test_baselines_fail(policy):
    r = run(Sweeper(), policy, seed=1, world="space")
    assert not r["passed"], r["summary"]


def test_astar_goes_around_the_column():
    grid = pl.Grid()
    path = pl.astar(grid, np.array([-1.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0]))
    assert path is not None and len(path) > 2  # the straight line goes through the column
    for a, b in zip(path, path[1:]):
        assert grid.line_free(a, b)
    c, s = OBSTACLES[0]
    for p in np.linspace(path[0], path[1], 20):
        assert np.any(np.abs(p - c) > np.asarray(s))


def test_predict_bounces_off_walls():
    p = pl.predict([1.9, 0, 1], [0.1, 0, 0], 2.0)
    assert p[0] < 1.98 and abs(p[0] - (1.97 - 0.13)) < 0.02

from random import Random
from typing import Callable, Sequence, Any

import pytest

from src.engine.engine import Direction, Engine2048, UnsupportedDirection
from src.engine.typings import State


@pytest.fixture
def initial_state() -> State:
    return [[0, 8, 2, 2], [4, 2, 0, 2], [0, 0, 0, 0], [0, 0, 0, 2]]


@pytest.fixture
def choice_fn() -> Callable[[Sequence[Any]], Any]:
    rng = Random(0)
    return rng.choice


def test_generate_state_exceeding_maximum_number_of_borders_raises(choice_fn):
    with pytest.raises(ValueError):
        Engine2048.generate_state(2, [], choice_fn, 2)


def test_generate_state_without_boulders(choice_fn):
    result_state = Engine2048.generate_state(3, [3, 7], choice_fn, 0)
    assert result_state == [[7, 0, 0], [0, 0, 0], [7, 0, 0]]


def test_generate_state_with_boulders(choice_fn):
    result_state = Engine2048.generate_state(3, [3], choice_fn, 2)
    assert result_state == [[-1, 0, 0], [0, 3, 3], [-1, 0, 0]]


@pytest.mark.parametrize(
    "direction, expected_state, expected_score",
    [
        (
            Direction.LEFT,
            [[8, 4, 0, 0], [4, 4, 0, 0], [0, 0, 0, 0], [2, 0, 0, 0]],
            8,
        ),
        (
            Direction.RIGHT,
            [[0, 0, 8, 4], [0, 0, 4, 4], [0, 0, 0, 0], [0, 0, 0, 2]],
            8,
        ),
        (
            Direction.UP,
            [[4, 8, 2, 4], [0, 2, 0, 2], [0, 0, 0, 0], [0, 0, 0, 0]],
            4,
        ),
        (
            Direction.DOWN,
            [[0, 0, 0, 0], [0, 0, 0, 0], [0, 8, 0, 2], [4, 2, 2, 4]],
            4,
        ),
    ],
)
def test_merge(initial_state, direction, expected_state, expected_score):
    result_state, result_score = Engine2048.merge(initial_state, direction)

    assert result_state == expected_state
    assert result_score == expected_score


@pytest.mark.parametrize(
    "initial_state, expected_state",
    [
        ([0, -1, 2, 2], [0, -1, 4, 0]),
        ([-1, 2, 2, 2], [-1, 4, 2, 0]),
        ([2, 2, 2, -1], [4, 2, 0, -1]),
    ],
)
def test_merge_row_left_with_boulder(initial_state, expected_state):
    result_state, result_score = Engine2048.merge_row_left(initial_state)

    assert result_state == expected_state


@pytest.mark.parametrize("direction", [None, 4, "string"])
def test_merge_in_unsupported_direction(initial_state, direction):
    with pytest.raises(UnsupportedDirection):
        Engine2048.merge(initial_state, direction)


@pytest.mark.parametrize(
    "state, expect_game_over",
    [
        ([[1, 1], [0, 0]], False),
        ([[1, 1], [2, 2]], False),
        ([[0, 1], [2, 3]], False),
        ([[1, 2], [3, 4]], True),
    ],
)
def test_game_over(state, expect_game_over):
    assert Engine2048.check_game_over(state) is expect_game_over


def test_spawn_random(initial_state, choice_fn):
    result_state = Engine2048.spawn_random(initial_state, [2, 4], choice_fn)
    assert result_state == [[0, 8, 2, 2], [4, 2, 0, 2], [0, 0, 0, 0], [4, 0, 0, 2]]


def test_engine_init():
    engine = Engine2048(board_size=3, seed=0)
    assert engine.state == [[2, 0, 0], [0, 0, 0], [2, 0, 0]]
    assert engine.game_over == False
    assert engine.score == 0


def test_engine_spawn(initial_state):
    engine = Engine2048(board_size=2, seed=0)
    engine.state = [[0, 0], [2, 2]]
    assert engine.spawn()
    assert engine.state == [[0, 2], [2, 2]]


def test_engine_spawn_on_full_field(initial_state):
    engine = Engine2048(board_size=2, seed=0)
    engine.state = [[2, 2], [2, 2]]
    assert not engine.spawn()
    assert engine.state == [[2, 2], [2, 2]]


def test_engine_evolve(initial_state):
    engine = Engine2048(board_size=4, seed=0)
    engine.state = initial_state

    assert engine.evolve(Direction.LEFT)

    assert engine.state == [
        [8, 4, 0, 0],
        [4, 4, 0, 0],
        [0, 0, 0, 0],
        [2, 0, 0, 0],
    ]
    assert engine.score == 8
    assert engine.game_over == False

    assert engine.evolve(Direction.DOWN)

    assert engine.state == [
        [0, 0, 0, 0],
        [8, 0, 0, 0],
        [4, 0, 0, 0],
        [2, 8, 0, 0],
    ]
    assert engine.score == 16
    assert engine.game_over == False


def test_engine_evolve_when_game_already_over(initial_state):
    engine = Engine2048(board_size=2, seed=0)
    engine.state = [[1, 2], [3, 4]]
    assert not engine.evolve(Direction.LEFT)


def test_engine_evolve_when_game_over_after_move(initial_state):
    engine = Engine2048(board_size=2, seed=3)
    engine.state = [[1, 1], [3, 5]]
    assert engine.evolve(Direction.LEFT)
    assert not engine.spawn()
    assert engine.state == [[2, 4], [3, 5]]


def test_engine_evolve_when_move_does_not_alter_state(initial_state):
    engine = Engine2048(board_size=2, seed=0)
    engine.state = [[1, 0], [0, 0]]
    assert not engine.evolve(Direction.LEFT)


def test_engine_reset(initial_state):
    engine = Engine2048(board_size=2, seed=0)
    engine.score = 100
    assert engine.score == 100
    state_before = engine.state
    engine.reset()
    assert state_before != engine.state
    assert engine.score == 0


def test_engine_max_tile(initial_state):
    engine = Engine2048(board_size=2, seed=0)
    engine.state = [[1, 5, 5], [0, 7, 8]]
    assert engine.max_tile == 8

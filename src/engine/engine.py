import copy
from enum import Enum
from random import Random
from typing import List, Callable, Sequence, Any, Tuple

from src.engine.typings import State, StateRow


class UnsupportedDirection(Exception):
    pass


class Direction(Enum):
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4


class Engine2048:
    init_choices = [2]
    spawn_choices = [2] * 9 + [4]

    def __init__(self, board_size: int, difficulty: int = 0, seed: int | None = None):
        self.board_size = board_size
        self.difficulty = difficulty
        self.rng = Random(seed)
        self.state = self.generate_state(
            board_size, self.init_choices, self.rng.choice, difficulty
        )
        self.score = 0

    @staticmethod
    def generate_state(
        size: int,
        choices: List[int | None],
        choice_fn: Callable[[Sequence[int]], int],
        boulders: int,
    ) -> State:
        if boulders >= size * size - 3:
            raise ValueError("Too many boulders")

        state = [[0] * size for _ in range(size)]
        for _ in range(boulders):
            state = Engine2048.spawn_random(state, [-1], choice_fn)

        for _ in range(2):
            state = Engine2048.spawn_random(state, choices, choice_fn)

        return state

    @staticmethod
    def merge_partial_row_left(row: StateRow) -> Tuple[StateRow, int]:
        row_length = len(row)
        row = [e for e in row if e != 0]

        merged_row: StateRow = []
        row_score = 0
        i = 0
        while i < len(row):
            current = row[i]
            if i + 1 < len(row) and row[i + 1] == current:
                merged_value = current * 2
                merged_row.append(merged_value)
                row_score += merged_value
                i += 2
            else:
                merged_row.append(current)
                i += 1

        if len(merged_row) < row_length:
            merged_row.extend([0] * (row_length - len(merged_row)))
        return merged_row, row_score

    @staticmethod
    def merge_row_left(row: StateRow) -> Tuple[StateRow, int]:
        partial_rows: List[List[int]] = [[]]

        index = 0
        for value in row:
            if value != -1:
                partial_rows[index].append(value)
            if value == -1:
                if len(partial_rows[index]) != 0:
                    partial_rows.append([])
                    index += 1
                partial_rows[index].append(value)
                partial_rows.append([])
                index += 1

        merged_row: StateRow = []
        merge_score = 0
        for partial_row in partial_rows:
            if len(partial_row) == 1 and partial_row[0] == -1:
                merged_row.append(-1)
                continue

            merged_partial_row, partial_row_score = Engine2048.merge_partial_row_left(
                partial_row
            )
            merged_row.extend(merged_partial_row)
            merge_score += partial_row_score

        return merged_row, merge_score

    @staticmethod
    def merge_left(state: State) -> Tuple[State, int]:
        next_state: State = []
        total_score = 0
        for row in state:
            next_row, row_score = Engine2048.merge_row_left(row)
            next_state.append(next_row)
            total_score += row_score
        return next_state, total_score

    @staticmethod
    def flip(state: State) -> State:
        return [list(reversed(row)) for row in state]

    @staticmethod
    def rotate_clockwise(state: State) -> State:
        return [[state[j][i] for j in range(len(state))] for i in range(len(state))]

    @staticmethod
    def merge(state: State, direction: Direction) -> Tuple[State, int]:
        if direction == Direction.LEFT:
            return Engine2048.merge_left(state)
        if direction == Direction.RIGHT:
            prepared_state = Engine2048.flip(state)
            next_state, next_score = Engine2048.merge_left(prepared_state)
            return Engine2048.flip(next_state), next_score
        if direction == Direction.UP:
            prepared_state = Engine2048.rotate_clockwise(Engine2048.flip(state))
            next_state, next_score = Engine2048.merge_left(prepared_state)
            return Engine2048.flip(Engine2048.rotate_clockwise(next_state)), next_score
        if direction == Direction.DOWN:
            prepared_state = Engine2048.flip(Engine2048.rotate_clockwise(state))
            next_state, next_score = Engine2048.merge_left(prepared_state)
            return Engine2048.rotate_clockwise(Engine2048.flip(next_state)), next_score

        raise UnsupportedDirection(
            f"The given direction '{direction}' is not supported."
        )

    @staticmethod
    def check_game_over(state: State) -> bool:
        for i in range(len(state)):
            for j in range(len(state[0])):
                if state[i][j] == 0:
                    return False
                if i != 0 and state[i - 1][j] == state[i][j]:
                    return False
                if j != 0 and state[i][j - 1] == state[i][j]:
                    return False
        return True

    @staticmethod
    def spawn_random(
        state: State,
        choices: List[int],
        choice_fn: Callable[[Sequence[Any]], Any],
    ) -> State:
        empty_field_indexes = [
            (i_col, i_row)
            for i_col in range(len(state))
            for i_row in range(len(state[i_col]))
            if state[i_col][i_row] == 0
        ]

        index = choice_fn(empty_field_indexes)

        new_state = copy.deepcopy(state)
        new_state[index[0]][index[1]] = choice_fn(choices)
        return new_state

    @property
    def game_over(self) -> bool:
        return self.check_game_over(self.state)

    @property
    def max_tile(self) -> int:
        return max([max(row) for row in self.state])

    def spawn(self) -> bool:
        try:
            self.state = self.spawn_random(
                self.state, self.spawn_choices, self.rng.choice
            )
        except IndexError:
            return False
        if self.game_over:
            return False

        return True

    def evolve(self, direction: Direction) -> bool:
        if self.game_over:
            return False

        merged_state, merge_score = self.merge(self.state, direction)

        if self.state == merged_state:
            return False

        self.state = merged_state
        self.score += merge_score
        return True

    def reset(self):
        self.state = self.generate_state(
            self.board_size, self.init_choices, self.rng.choice, self.difficulty
        )
        self.score = 0

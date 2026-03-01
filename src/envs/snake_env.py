from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

try:
    import pygame
except ImportError:  # pragma: no cover - optional during headless training
    pygame = None


@dataclass(frozen=True)
class Point:
    x: int
    y: int


class SnakeEnv:
    ACTION_STRAIGHT = 0
    ACTION_LEFT = 1
    ACTION_RIGHT = 2

    DIRECTIONS = (
        Point(0, -1),
        Point(1, 0),
        Point(0, 1),
        Point(-1, 0),
    )

    def __init__(self, width: int = 10, height: int = 10, max_steps_without_food: int = 100) -> None:
        self.width = width
        self.height = height
        self.max_steps_without_food = max_steps_without_food
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.snake: list[Point] = []
        self.direction_index = 1
        self.food = Point(0, 0)
        self._screen = None
        self._clock = None
        self.reset()

    @property
    def observation_size(self) -> int:
        return 11

    @property
    def action_size(self) -> int:
        return 3

    def reset(self) -> np.ndarray:
        center = Point(self.width // 2, self.height // 2)
        self.snake = [
            center,
            Point(center.x - 1, center.y),
            Point(center.x - 2, center.y),
        ]
        self.direction_index = 1
        self.food = self._spawn_food()
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        return self._get_state()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, int]]:
        self.steps += 1
        self.steps_since_food += 1
        self._turn(action)

        head = self.snake[0]
        move = self.DIRECTIONS[self.direction_index]
        new_head = Point(head.x + move.x, head.y + move.y)

        if self._is_collision(new_head):
            return self._get_state(), -10.0, True, {"score": self.score, "steps": self.steps}

        self.snake.insert(0, new_head)
        reward = -0.01
        done = False

        if new_head == self.food:
            self.score += 1
            self.steps_since_food = 0
            reward = 10.0
            self.food = self._spawn_food()
        else:
            self.snake.pop()

        if self.steps_since_food >= self.max_steps_without_food:
            done = True
            reward = -5.0

        return self._get_state(), reward, done, {"score": self.score, "steps": self.steps}

    def render(self, cell_size: int = 32, fps: int = 12) -> None:
        if pygame is None:
            raise RuntimeError("pygame is not installed. Add it from requirements.txt before rendering.")

        if self._screen is None:
            pygame.init()
            self._screen = pygame.display.set_mode((self.width * cell_size, self.height * cell_size))
            pygame.display.set_caption("Snake RL")
            self._clock = pygame.time.Clock()

        assert self._clock is not None
        assert self._screen is not None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                raise SystemExit

        self._screen.fill((18, 18, 18))

        for point in self.snake[1:]:
            pygame.draw.rect(
                self._screen,
                (40, 180, 99),
                (point.x * cell_size, point.y * cell_size, cell_size - 1, cell_size - 1),
            )

        head = self.snake[0]
        pygame.draw.rect(
            self._screen,
            (52, 211, 153),
            (head.x * cell_size, head.y * cell_size, cell_size - 1, cell_size - 1),
        )
        pygame.draw.rect(
            self._screen,
            (239, 68, 68),
            (self.food.x * cell_size, self.food.y * cell_size, cell_size - 1, cell_size - 1),
        )

        pygame.display.flip()
        self._clock.tick(fps)

    def close(self) -> None:
        if pygame is not None and self._screen is not None:
            pygame.quit()
        self._screen = None
        self._clock = None

    def _get_state(self) -> np.ndarray:
        head = self.snake[0]
        direction = self.DIRECTIONS[self.direction_index]
        left_direction = self.DIRECTIONS[(self.direction_index - 1) % 4]
        right_direction = self.DIRECTIONS[(self.direction_index + 1) % 4]

        point_straight = Point(head.x + direction.x, head.y + direction.y)
        point_left = Point(head.x + left_direction.x, head.y + left_direction.y)
        point_right = Point(head.x + right_direction.x, head.y + right_direction.y)

        state = np.array(
            [
                int(self._is_collision(point_straight)),
                int(self._is_collision(point_left)),
                int(self._is_collision(point_right)),
                int(self.direction_index == 0),
                int(self.direction_index == 1),
                int(self.direction_index == 2),
                int(self.direction_index == 3),
                int(self.food.x < head.x),
                int(self.food.x > head.x),
                int(self.food.y < head.y),
                int(self.food.y > head.y),
            ],
            dtype=np.float32,
        )
        return state

    def _turn(self, action: int) -> None:
        if action == self.ACTION_LEFT:
            self.direction_index = (self.direction_index - 1) % 4
        elif action == self.ACTION_RIGHT:
            self.direction_index = (self.direction_index + 1) % 4

    def _spawn_food(self) -> Point:
        occupied = set(self.snake)
        choices = [Point(x, y) for x in range(self.width) for y in range(self.height) if Point(x, y) not in occupied]
        return random.choice(choices)

    def _is_collision(self, point: Point) -> bool:
        if point.x < 0 or point.x >= self.width or point.y < 0 or point.y >= self.height:
            return True
        return point in self.snake[:-1]

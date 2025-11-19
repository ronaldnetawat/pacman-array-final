"""Pacman game helpers focused entirely on the 2D array view.

This module exposes a thin wrapper around :class:`PacmanGame` that makes it
simple to capture the grid at every step and relay it to an LLM (or a human
controlling the agent manually). Rendering, screenshots, and ASCII art were
removed so that every entry point speaks the array representation.
"""

import os
from datetime import datetime
from typing import Iterable, Sequence

import numpy as np

from .game import PacmanGame
from .config import (
    ACTION_UP,
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    GRID_SIZE,
    REWARD_DOT,
    REWARD_POWER_PELLET,
    REWARD_GHOST,
    REWARD_DEATH,
    REWARD_STEP,
    REWARD_WIN,
    REWARD_ILLEGAL_MOVE,
    DOT,
    POWER_PELLET,
    WALL,
)


def _format_coordinate_list(coords: Sequence[tuple[int, int]]) -> str:
    """Format (row, column) coordinate pairs for logging."""
    if not coords:
        return "None"
    return ", ".join(f"({row}, {col})" for row, col in coords)


def _extract_coordinates(game_map, values: Iterable[int]) -> list[tuple[int, int]]:
    """Return (row, column) coordinates for cells matching ``values``."""
    if game_map is None:
        return []
    target_values = list(values)
    if not target_values:
        return []
    mask = np.isin(game_map, target_values)
    if not np.any(mask):
        return []
    coordinates = np.argwhere(mask)
    return [(int(row), int(col)) for row, col in coordinates]


class LLMPacmanGame(PacmanGame):
    """Pacman game class that only emits array representations."""

    def __init__(self, state_dir: str = "array_states", action_repeat: int = 1):
        super().__init__()
        self.state_dir = state_dir
        self.state_count = 0
        self.action_repeat = action_repeat
        os.makedirs(self.state_dir, exist_ok=True)

    def reset(self):
        observation = super().reset()
        self.wall_coordinates = _extract_coordinates(self.original_map, [WALL])
        return observation

    def capture_array(self, step_number: int | None = None, last_reward: float = 0):
        """Capture the current grid, format it as text, and persist it to disk."""
        if step_number is None:
            step_number = self.state_count
            self.state_count += 1

        array_repr = self.render_array()
        array_text = self._format_array_as_text(array_repr, last_reward)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pacman_step_{step_number:04d}_{timestamp}_array.txt"
        filepath = os.path.join(self.state_dir, filename)
        with open(filepath, "w", encoding="utf-8") as handle:
            handle.write(array_text)

        return array_text, filepath

    def _format_array_as_text(self, array_repr, last_reward: float = 0) -> str:
        char_map = {
            0: "E",
            1: "W",
            2: ".",
            3: "O",
            4: "P",
            5: "G",
        }

        lines = []
        lines.append(f"2D Array Representation ({GRID_SIZE}x{GRID_SIZE}):")
        lines.append("Legend: E=Empty, W=Wall, .=Pellet, O=PowerPellet, P=Pacman, G=Ghost")
        lines.append("")
        lines.append("Row/Col: " + " ".join(f"{i:2d}" for i in range(GRID_SIZE)))
        lines.append("-" * (GRID_SIZE * 3 + 10))

        for y in range(GRID_SIZE):
            row_str = f"Row {y:2d}: "
            row_str += " ".join(f"{char_map.get(array_repr[y, x], '?'):>2s}" for x in range(GRID_SIZE))
            lines.append(row_str)

        lines.append("")
        lines.append(f"Score: {self.score} | Last Reward: {last_reward:.2f}")
        lines.append(f"Powered Up: {self.powered_up} | Power Timer: {self.power_timer if self.powered_up else 0}")
        pacman_rc, ghost_rc = self._get_entity_coordinates()
        pacman_text = f"({pacman_rc[0]}, {pacman_rc[1]})"
        ghost_text = _format_coordinate_list(ghost_rc)
        lines.append(f"Pacman Coordinates (row, column): {pacman_text}")
        lines.append(f"Ghost Coordinates (row, column): {ghost_text}")
        pellet_text = _format_coordinate_list(self._get_pellet_coordinates())
        lines.append(f"Pellet Coordinates (row, column): {pellet_text}")
        wall_text = _format_coordinate_list(self.wall_coordinates)
        lines.append(f"Wall Coordinates (row, column): {wall_text}")

        if self.game_over:
            lines.append("*** GAME OVER ***")
        elif self.game_won:
            lines.append("*** YOU WIN! ***")

        return "\n".join(lines)

    def capture_state(self, step_number: int | None = None, last_reward: float = 0):
        """Alias for :meth:`capture_array` for backwards compatibility."""
        return self.capture_array(step_number, last_reward)

    def _get_pellet_coordinates(self) -> list[tuple[int, int]]:
        """Return remaining pellet (dot + power pellet) coordinates."""
        return _extract_coordinates(self.game_map, [DOT, POWER_PELLET])

    def _get_entity_coordinates(self) -> tuple[tuple[int, int], list[tuple[int, int]]]:
        """Return (row, column) coordinate pairs for Pacman and all ghosts."""
        pacman_rc = (int(self.pacman_y), int(self.pacman_x))
        ghost_rc = [(int(ghost.y), int(ghost.x)) for ghost in self.ghosts]
        return pacman_rc, ghost_rc

    def get_game_state_text(self, last_reward: float = 0) -> str:
        pacman_rc, ghost_rc = self._get_entity_coordinates()
        pellet_text = _format_coordinate_list(self._get_pellet_coordinates())
        wall_text = _format_coordinate_list(self.wall_coordinates)
        ghost_text = _format_coordinate_list(ghost_rc)

        return f"""
=== Current Game State ===
Score: {self.score}
Last Reward: {last_reward}
Powered Up: {self.powered_up}
Power Timer: {self.power_timer if self.powered_up else 0}
Game Over: {self.game_over}
Game Won: {self.game_won}
Pacman Coordinates (row, column): ({pacman_rc[0]}, {pacman_rc[1]})
Ghost Coordinates (row, column): {ghost_text}
Pellet Coordinates (row, column): {pellet_text}
Wall Coordinates (row, column): {wall_text}

Available Actions:
0 - Up
1 - Down
2 - Left
3 - Right
==================
"""

    def step_with_repeat(self, action: int):
        """Repeat an action for ``action_repeat`` frames and capture the final grid."""
        total_reward = 0
        done = False
        info = {}
        observation = self.get_observation()

        for _ in range(self.action_repeat):
            if not done:
                observation, reward, done, info = self.step(action)
                total_reward += reward
                if done:
                    break

        representation, filepath = self.capture_state(self.steps, last_reward=total_reward)
        return observation, total_reward, done, info, representation, filepath


def run_llm_game(action_repeat: int = 1) -> LLMPacmanGame:
    """Print usage instructions and return a configured :class:`LLMPacmanGame`."""
    game = LLMPacmanGame(action_repeat=action_repeat)

    print("=" * 60)
    print("Pacman Game - LLM Agent Control (Array Mode)")
    print("=" * 60)
    print("This variant only exposes the grid as text. Send it to your agent,")
    print("parse the numbers, and respond with an action (0-3).\n")
    print("Reward Scheme:")
    print(f"  Eat dot: +{REWARD_DOT}")
    print(f"  Eat power pellet: +{REWARD_POWER_PELLET}")
    print(f"  Eat ghost: +{REWARD_GHOST}")
    print(f"  Death: {REWARD_DEATH}")
    print(f"  Step penalty: {REWARD_STEP}")
    print(f"  Win game: +{REWARD_WIN}")
    print(f"  Illegal move: {REWARD_ILLEGAL_MOVE}")
    print(f"\nAction Repeat: Each action repeats for {action_repeat} frame(s)")
    print("=" * 60)

    return game


def get_action_from_input() -> int:
    """Read an action from stdin (enter 0-3 or 'q' to quit)."""
    while True:
        try:
            action_input = input("\nEnter action (0-3) or 'q' to quit: ").strip().lower()

            if action_input == "q":
                return -1

            action = int(action_input)
            if 0 <= action <= 3:
                return action
            print("Invalid action! Please enter 0-3.")
        except ValueError:
            print("Invalid input! Please enter a number 0-3 or 'q' to quit.")
        except EOFError:
            return -1


def play_with_manual_actions(action_repeat: int = 1):
    """CLI loop for playing the array-only game manually."""
    game = run_llm_game(action_repeat=action_repeat)
    representation, filepath = game.capture_state(0, last_reward=0)
    print(f"Initial array saved to: {filepath}\n")
    print(representation)

    running = True
    done = False

    while running:
        if not done:
            action = get_action_from_input()
            if action == -1:
                running = False
                break

            observation, reward, done, info, representation, filepath = game.step_with_repeat(action)

            print("\n" + "=" * 60)
            print(f"Action taken: {action}")
            print(f"Reward: {reward}")
            print(f"Array state saved: {filepath}\n")
            print(representation)

            if done:
                print("\n" + "=" * 60)
                print("GAME OVER!")
                print(f"Final Score: {info['score']}")
                print(f"Total Reward: {info['total_reward']}")
                print(f"Steps: {info['steps']}")
                print(f"Dots Remaining: {info['dots_remaining']}")
                print("=" * 60)

                play_again = input("\nPlay again? (y/n): ").strip().lower()
                if play_again == "y":
                    game.reset()
                    game.state_count = 0
                    done = False
                    representation, filepath = game.capture_state(0, last_reward=0)
                    print(f"\nNew array saved: {filepath}\n")
                    print(representation)
                else:
                    running = False
        else:
            representation, filepath = game.capture_state(game.steps, last_reward=0)
            print(f"Waiting... Latest array saved to {filepath}")
            done = False

    game.close()
    print("\nGame closed. Goodbye!")


def play_with_llm_function(get_llm_action_func, action_repeat: int = 1):
    """Integrate a callable that returns actions based on the array text."""
    game = run_llm_game(action_repeat=action_repeat)
    representation, filepath = game.capture_state(0, last_reward=0)
    print(f"Initial array saved to: {filepath}\n")
    print(representation)

    running = True
    done = False

    while running:
        if not done:
            game_state = game.get_game_state_text(last_reward=0)
            try:
                action = get_llm_action_func(representation, game_state)
            except Exception as exc:
                print(f"Error getting action from LLM: {exc}")
                break

            if not isinstance(action, int) or action not in {ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT}:
                print(f"Invalid action from agent: {action}. Defaulting to ACTION_UP.")
                action = ACTION_UP

            observation, reward, done, info, representation, filepath = game.step_with_repeat(action)

            print("\n" + "=" * 60)
            print(f"Action taken: {action}")
            print(f"Reward: {reward}")
            print(f"Array state saved: {filepath}\n")
            print(representation)

            if done:
                print("\n" + "=" * 60)
                print("GAME OVER!")
                print(f"Final Score: {info['score']}")
                print(f"Total Reward: {info['total_reward']}")
                print(f"Steps: {info['steps']}")
                print("=" * 60)
                running = False
        else:
            representation, filepath = game.capture_state(game.steps, last_reward=0)
            print(f"Waiting... Latest array saved to {filepath}")
            done = False

    game.close()
    print("\nGame closed. Goodbye!")


if __name__ == "__main__":
    try:
        ACTION_REPEAT = 1

        def my_llm_agent(array_text, game_state_text):
            """Replace this stub with calls out to your model."""
            return ACTION_UP

        play_with_llm_function(my_llm_agent, action_repeat=ACTION_REPEAT)
    except KeyboardInterrupt:
        print("\n\nGame interrupted by user. Goodbye!")
"""Manual Pacman test harness for the array-only environment.

Run this script locally to play the game yourself and confirm that the
underlying environment is behaving as expected. Each turn prints the grid
layout plus score/reward details so you can verify movement, power pellets,
and ghost behaviour without hooking up an LLM.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from environments.pacman_array.llm_game import LLMPacmanGame, get_action_from_input


def print_state(representation: str, filepath: str | Path) -> None:
    """Pretty-print the currently captured grid."""
    print(f"\nArray snapshot saved to: {filepath}")
    print("-" * 60)
    print(representation)
    print("-" * 60)


def play(action_repeat: int, state_dir: str) -> None:
    """Interactive gameplay loop relying on LLMPacmanGame."""
    game = LLMPacmanGame(state_dir=state_dir, action_repeat=action_repeat)
    representation, filepath = game.capture_state(0, last_reward=0)
    print("Starting Pacman (array mode only). Use 0=Up, 1=Down, 2=Left, 3=Right, q=quit.")
    print_state(representation, filepath)

    running = True
    done = False

    while running:
        if not done:
            action = get_action_from_input()
            if action == -1:
                break

            observation, reward, done, info, representation, filepath = game.step_with_repeat(action)
            print("\nAction:", action, "Reward:", reward)
            print_state(representation, filepath)

            if done:
                print("Game finished!")
                print(f"Score: {info['score']} | Total Reward: {info['total_reward']} | Steps: {info['steps']}")
                again = input("Play again? (y/n): ").strip().lower()
                if again == "y":
                    game.reset()
                    game.state_count = 0
                    done = False
                    representation, filepath = game.capture_state(0, last_reward=0)
                    print_state(representation, filepath)
                else:
                    running = False
        else:
            done = False

    game.close()
    print("Goodbye!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual Pacman array-mode tester")
    parser.add_argument("--action-repeat", type=int, default=1, help="Frames to repeat each action (default: 1)")
    parser.add_argument(
        "--state-dir",
        default="array_states",
        help="Directory where array snapshots are written (default: array_states)",
    )
    args = parser.parse_args()
    Path(args.state_dir).mkdir(parents=True, exist_ok=True)
    play(action_repeat=args.action_repeat, state_dir=args.state_dir)


if __name__ == "__main__":
    main()

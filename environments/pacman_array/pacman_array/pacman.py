"""
Pacman Environment for Verifiers
================================

A multi-turn environment where the LLM plays Pacman by reading a 10x10 grid
representation of the board and responding with movement actions.

Each turn:
1. The environment emits the array representation plus game stats
2. The model returns an action inside ``<action>...</action>`` tags
3. The action is applied for one or more frames

Action Space:
- 0: Up
- 1: Down
- 2: Left
- 3: Right
"""

import logging
import os
import re
from typing import Iterable, Sequence

import numpy as np
from datasets import Dataset

import verifiers as vf
from verifiers.types import Messages, State

from .game import PacmanGame
from .config import (
    ACTION_UP,
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    GRID_SIZE,
    DOT,
    POWER_PELLET,
    WALL,
)

logger = logging.getLogger(__name__)


def _format_coordinate_list(coords: Sequence[tuple[int, int]]) -> str:
    """Convert a sequence of (row, column) coordinates into a readable string."""
    if not coords:
        return "None"
    return ", ".join(f"({row}, {col})" for row, col in coords)


def _extract_coordinates(game_map: np.ndarray, values: Iterable[int]) -> list[tuple[int, int]]:
    """Return (row, column) coordinates for every cell whose value is in ``values``."""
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


def _compute_static_layout() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Compute wall and pellet coordinates from the pristine map layout."""
    sample_game = PacmanGame()
    base_map = sample_game.original_map
    walls = _extract_coordinates(base_map, [WALL])
    pellets = _extract_coordinates(base_map, [DOT, POWER_PELLET])
    return walls, pellets


def _get_pacman_coordinate(game: PacmanGame) -> tuple[int, int]:
    """Return Pacman's coordinate in (row, column) order."""
    return int(game.pacman_y), int(game.pacman_x)


def _get_ghost_coordinates(game: PacmanGame) -> list[tuple[int, int]]:
    """Return ghost coordinates in (row, column) order."""
    return [(int(ghost.y), int(ghost.x)) for ghost in game.ghosts]


STATIC_WALL_COORDS, STARTING_PELLET_COORDS = _compute_static_layout()
STATIC_WALL_COORDS_TEXT = _format_coordinate_list(STATIC_WALL_COORDS)
STARTING_PELLETS_TEXT = _format_coordinate_list(STARTING_PELLET_COORDS)


SYSTEM_PROMPT = f"""You are playing Pacman! Your goal is to eat all the dots while avoiding ghosts. The ghosts will be following you. You have to avoid them!

Game Rules:
- Eat dots to gain points (small dots = 10 points, power pellets = 50 points)
- When you eat a power pellet, you become powered up and can eat ghosts for 200 points
- If a ghost touches you while you're not powered up, you lose
- Eating all dots wins the game

At each turn, you will receive:
1. A 2D array ({GRID_SIZE}x{GRID_SIZE}) representation of the current game state
2. Game information (score, position, etc.)

Array Legend (each cell contains a letter):
- E: Empty space
- W: Wall
- .: Small dot/pellet (10 points)
- O: Power pellet (50 points)
- P: Pacman (you)
- G: Ghost (dangerous when you're not powered up, can be eaten when you are powered up)

The array is indexed as array[row][column] where:
- Row 0 is the top of the game board
- Column 0 is the left side of the game board
- Row increases downward
- Column increases rightward

Static Layout Coordinates (row, column):
- Walls: {STATIC_WALL_COORDS_TEXT}
- Starting Pellets: {STARTING_PELLETS_TEXT}

You must respond with a single <action>...</action> block. Inside that block include:
1. One short reasoning sentence explaining your choice (prefix it with "Reasoning:")
2. The move written as `Move: N` where N is 0, 1, 2, or 3 on its own line.

Available Actions:
- 0: Up (decreases row: if someone is at (r, c), taking 0 puts them at (r-1, c))
- 1: Down (increases row: if someone is at (r, c), taking 0 puts them at (r+1, c))
- 2: Left (decreases column: if someone is at (r, c), taking 0 puts them at (r, c-1))
- 3: Right (increases column: if someone is at (r, c), taking 0 puts them at (r, c+1))

Example response format:
<action>
Reasoning: Looking at the map, I see where the nearest ghost is and want to keep my distance from it. I also want to avoid running into any walls and try to move toward dot/pellet or a power pellet if one is nearby to gain an advantage.
Move: 2
</action>
"""


class PacmanVerifiersEnv(vf.MultiTurnEnv):
    """Pacman environment integrated with verifiers for LLM evaluation."""

    def __init__(
        self,
        max_turns: int = 200,
        action_repeat: int = 1,
        screenshot_dir: str = "screenshots",
        **kwargs,
    ):
        """
        Initialize the Pacman verifiers environment.

        Args:
            max_turns: Maximum number of LLM decision turns (default: 200)
            action_repeat: Number of game frames per LLM action (default: 1)
            screenshot_dir: Directory to save screenshots (default: "screenshots")
            **kwargs: Additional arguments passed to MultiTurnEnv
        """
        super().__init__(max_turns=max_turns, **kwargs)
        self.action_repeat = action_repeat
        self.screenshot_dir = screenshot_dir

        # Create screenshots directory if it doesn't exist
        if not os.path.exists(self.screenshot_dir):
            os.makedirs(self.screenshot_dir)

    async def setup_state(self, state: State, **kwargs) -> State:
        """
        Initialize the game state at the start of a rollout.

        This creates a new Pacman game instance and captures the initial array state.
        """
        # Create a unique subdirectory for this rollout
        task_id = state.get("task_id", "unknown")
        rollout_dir = os.path.join(self.screenshot_dir, task_id)
        if not os.path.exists(rollout_dir):
            os.makedirs(rollout_dir)
        state["rollout_screenshot_dir"] = rollout_dir
        
        # Initialize Pacman game (array mode only)
        game = PacmanGame()

        # Store game instance in state
        state["game"] = game
        state["game_step"] = 0
        state["representations"] = []  # Store array-formatted text states

        # Get initial game state text
        game_state_text = self._get_game_state_text(game)
        state["game_state_text"] = game_state_text

        # Capture initial array representation
        initial_array = self._capture_and_save_array(game, state["game_step"], rollout_dir)
        state["representations"].append(initial_array)

        # Add initial game array to the prompt
        initial_message = {
            "role": "user",
            "content": initial_array,
        }

        state["prompt"].append(initial_message)

        return state

    def _capture_and_save_array(self, game: PacmanGame, step: int, rollout_dir: str = None) -> str:
        """
        Capture the current game state as a 2D array and save it.

        Args:
            game: The PacmanGame instance
            step: The current game step number
            rollout_dir: Directory to save array files for this rollout (optional)

        Returns:
            Array text representation of the game state
        """
        # Get array representation
        array_repr = game.render_array()
        
        # Format the array as text
        array_text = self._format_array_as_text(game, array_repr)

        # Save to file
        save_dir = rollout_dir if rollout_dir else self.screenshot_dir
        array_path = os.path.join(
            save_dir, f"pacman_step_{step:04d}_array.txt"
        )
        with open(array_path, 'w', encoding='utf-8') as f:
            f.write(array_text)

        return array_text
    
    def _format_array_as_text(self, game: PacmanGame, array_repr) -> str:
        """
        Format the 2D array as readable text for the LLM.
        
        Args:
            game: The PacmanGame instance
            array_repr: numpy array of game state
            
        Returns:
            str: Formatted text representation of the array
        """
        
        # Define character mapping
        char_map = {
            0: 'E',  # Empty
            1: 'W',  # Wall
            2: '.',  # Dot/Pellet
            3: 'O',  # Power Pellet
            4: 'P',  # Pacman
            5: 'G',  # Ghost
        }
        
        lines = []
        lines.append(f"2D Array Representation ({GRID_SIZE}x{GRID_SIZE}):")
        lines.append("Legend: E=Empty, W=Wall, .=Pellet, O=PowerPellet, P=Pacman, G=Ghost")
        lines.append("")
        lines.append("Row/Col: " + " ".join(f"{i:2d}" for i in range(GRID_SIZE)))
        lines.append("-" * (GRID_SIZE * 3 + 10))
        
        for y in range(GRID_SIZE):
            row_str = f"Row {y:2d}: "
            # Convert numbers to characters
            row_str += " ".join(f"{char_map.get(array_repr[y, x], '?'):>2s}" for x in range(GRID_SIZE))
            lines.append(row_str)
        
        lines.append("")
        dots_remaining = np.sum(game.game_map == DOT) + np.sum(game.game_map == POWER_PELLET)
        lines.append(f"Score: {game.score} | Reward: {game.total_reward:.2f} | Steps: {game.steps}")
        lines.append(f"Dots Remaining: {dots_remaining}")
        lines.append(f"Powered Up: {game.powered_up} | Power Timer: {game.power_timer if game.power_timer else 0}")
        pacman_rc = _get_pacman_coordinate(game)
        ghost_rc = _get_ghost_coordinates(game)
        lines.append(f"Pacman Coordinates (row, column): ({pacman_rc[0]}, {pacman_rc[1]})")
        lines.append(f"Ghost Coordinates (row, column): {_format_coordinate_list(ghost_rc)}")
        pellet_text = _format_coordinate_list(self._get_pellet_coordinates(game))
        lines.append(f"Pellet Coordinates (row, column): {pellet_text}")
        lines.append(f"Wall Coordinates (row, column): {STATIC_WALL_COORDS_TEXT}")
        
        if game.game_over:
            lines.append("*** GAME OVER ***")
        elif game.game_won:
            lines.append("*** YOU WIN! ***")
        
        return '\n'.join(lines)

    def _get_pellet_coordinates(self, game: PacmanGame) -> list[tuple[int, int]]:
        """Compute remaining pellet coordinates from the current map state."""
        return _extract_coordinates(game.game_map, [DOT, POWER_PELLET])

    def _get_game_state_text(self, game: PacmanGame) -> str:
        """
        Get a text representation of the current game state.

        Args:
            game: The PacmanGame instance

        Returns:
            Formatted string with game state information
        """
        dots_remaining = (
            np.sum(game.game_map == DOT) + np.sum(game.game_map == POWER_PELLET)
        )
        pellet_text = _format_coordinate_list(self._get_pellet_coordinates(game))

        state_text = f"""
Game State:
- Score: {game.score}
- Total Reward: {game.total_reward:.2f}
- Steps: {game.steps}
- Dots Remaining: {dots_remaining}
- Powered Up: {game.powered_up}
- Pacman Coordinates (row, column): {_get_pacman_coordinate(game)}
- Ghost Coordinates (row, column): {_format_coordinate_list(_get_ghost_coordinates(game))}
- Pellet Coordinates (row, column): {pellet_text}
- Wall Coordinates (row, column): {STATIC_WALL_COORDS_TEXT}
"""
        return state_text.strip()

    async def is_completed(self, messages: Messages, state: State, **kwargs) -> bool:
        """
        Check if the game episode is complete.

        The game completes when:
        1. Maximum turns reached
        2. Pacman dies (game_over)
        3. All dots collected (game_won)
        """
        # Check parent class conditions (max turns, prompt too long)
        if await super().is_completed(messages, state, **kwargs):
            return True

        # Check game-specific completion conditions
        game: PacmanGame = state.get("game")
        if game is None:
            return False

        return game.game_over or game.game_won

    async def env_response(
        self, messages: Messages, state: State, **kwargs
    ) -> tuple[Messages, State]:
        """
        Generate environment response after the LLM takes an action.

        This method:
        1. Parses the action from the LLM's response
        2. Executes the action in the game (with action_repeat)
        3. Captures a new array representation
        4. Returns the updated game state to the LLM

        Args:
            messages: Current conversation messages
            state: Current state including game instance

        Returns:
            Tuple of (new_messages, updated_state)
        """
        game: PacmanGame = state["game"]

        # Parse action from LLM's last response
        action = self._parse_action(messages)

        # Execute action with repeat (multiple game frames per LLM decision)
        total_reward = 0
        done = False
        info = {}

        for _ in range(self.action_repeat):
            if not done:
                observation, reward, done, info = game.step(action)
                total_reward += reward

                if done:
                    break

        # Update state counters
        state["game_step"] += 1

        # Get updated game state text
        game_state_text = self._get_game_state_text(game)
        state["game_state_text"] = game_state_text

        # Capture new state (array text only)
        rollout_dir = state.get("rollout_screenshot_dir", self.screenshot_dir)

        # Create feedback message for the LLM
        feedback = f"""
Action executed: {action} (repeated for {self.action_repeat} frames)
Reward: {total_reward:.2f}

{game_state_text}
"""

        if game.game_over:
            feedback += "\n⚠️ GAME OVER! You were caught by a ghost."
        elif game.game_won:
            feedback += "\n🎉 YOU WIN! All dots collected!"

        # Capture array representation only
        array_text = self._capture_and_save_array(game, state["game_step"], rollout_dir)
        state["representations"].append(array_text)

        # Create message with textual feedback plus array state
        env_message = [
            {
                "role": "user",
                "content": f"{feedback.strip()}\n\n{array_text}",
            }
        ]

        return env_message, state

    def _parse_action(self, messages: Messages) -> int:
        """
        Parse the action from the LLM's response.

        Looks for <action>N</action> tags in the last assistant message.
        Defaults to ACTION_UP if parsing fails.

        Args:
            messages: Conversation messages

        Returns:
            Action integer (0-3)
        """
        # Get the last assistant message
        if not messages:
            logger.warning("No messages to parse action from")
            return ACTION_UP

        last_message = messages[-1]
        if last_message["role"] != "assistant":
            logger.warning("Last message is not from assistant")
            return ACTION_UP

        content_raw = last_message.get("content", "")
        content_str = self._stringify_content(content_raw)
        if not content_str:
            logger.warning("Last message has no content")
            return ACTION_UP

        parsed_action = None
        parser = getattr(self, "parser", None)
        if parser is not None:
            try:
                parsed_action = parser.parse_answer(messages)
            except Exception as exc:
                logger.warning(f"Parser failed to extract action: {exc}")

        candidate_action = parsed_action
        if isinstance(candidate_action, str):
            candidate_action = candidate_action.strip()
            extracted = self._extract_action_from_text(candidate_action)
            if extracted is not None:
                candidate_action = extracted
        elif candidate_action is not None and not isinstance(candidate_action, int):
            candidate_action = self._extract_action_from_text(str(candidate_action))

        if candidate_action is None:
            candidate_action = self._extract_action_from_text(content_str)

        if candidate_action is None:
            preview = content_str[:100]
            logger.warning(
                f"Failed to parse action from response: {preview}. Using ACTION_UP."
            )
            return ACTION_UP

        try:
            action = int(candidate_action)
            if action not in [0, 1, 2, 3]:
                logger.warning(
                    f"Invalid action {action}, must be 0-3. Using ACTION_UP."
                )
                return ACTION_UP
            return action
        except (ValueError, TypeError):
            logger.warning(
                f"Could not convert parsed action to int: {candidate_action}. Using ACTION_UP."
            )
            return ACTION_UP

    def _stringify_content(self, content) -> str:
        """Flatten message content (string, list, or dict) into a single string."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    text_val = block.get("text")
                    if isinstance(text_val, str):
                        parts.append(text_val)
                    elif isinstance(text_val, list):
                        parts.append(self._stringify_content(text_val))
                else:
                    parts.append(str(block))
            return "\n".join(part for part in parts if part)
        if isinstance(content, dict):
            text_val = content.get("text")
            if isinstance(text_val, str):
                return text_val
            if isinstance(text_val, list):
                return self._stringify_content(text_val)
        return str(content)

    def _extract_action_from_text(self, text: str | None):
        """Extract the numeric action embedded inside <action> tags."""
        if not text:
            return None
        match = re.search(r"<action>(.*?)</action>", text, re.IGNORECASE | re.DOTALL)
        action_block = match.group(1) if match else text
        move_match = re.search(r"Move:\s*([0-3])", action_block, re.IGNORECASE)
        if not move_match:
            move_match = re.search(r"\b([0-3])\b", action_block)
        if not move_match:
            move_match = re.search(r"([0-3])", action_block)
        if move_match:
            return move_match.group(1).strip()
        return None

    async def cleanup_state(self, state: State) -> None:
        """
        Clean up resources when the rollout is complete (no-op for array mode).
        """
        game: PacmanGame = state.get("game")
        if game is not None:
            game.close()


def load_environment(
    num_examples: int = 10,
    max_turns: int = 200,
    action_repeat: int = 1,
    screenshot_dir: str = "screenshots",
    **kwargs,
) -> vf.Environment:
    """
    Load the Pacman environment for verifiers evaluation.

    Args:
        num_examples: Number of Pacman games to evaluate (default: 10)
        max_turns: Maximum LLM decision turns per game (default: 200)
        action_repeat: Game frames per LLM action (default: 1)
        screenshot_dir: Directory to save array logs (default: "screenshots")
        **kwargs: Additional arguments passed to the environment

    Returns:
        PacmanVerifiersEnv instance configured for evaluation
    """
    system_prompt = SYSTEM_PROMPT
    
    # Create a simple dataset with multiple game instances
    # Each "example" is a separate Pacman game
    # The array prompt is added dynamically in setup_state
    dataset = Dataset.from_dict(
        {
            "task_id": [f"pacman_game_{i}" for i in range(num_examples)],
            "prompt": [
                [{"role": "system", "content": system_prompt}]
                for _ in range(num_examples)
            ],
        }
    )

    # Create parser for extracting actions from <action>...</action> tags
    parser = vf.XMLParser(fields=["action"], answer_field="action")

    # Define reward functions
    def final_score_reward(parser, completion, answer, state, **kwargs) -> float:
        """Reward based on final game score (normalized)."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        # Normalize score (typical winning score is ~2000-3000)
        return min(game.score / 2560.0, 1.0)

    def win_reward(parser, completion, answer, state, **kwargs) -> float:
        """Binary reward for winning the game."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        return 1.0 if game.game_won else 0.0

    def survival_reward(parser, completion, answer, state, **kwargs) -> float:
        """Reward for surviving longer (normalized by steps)."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        # Normalize by reasonable game length
        return min(game.steps / 160.0, 1.0)

    def efficiency_reward(parser, completion, answer, state, **kwargs) -> float:
        """Reward for winning quickly (lower steps is better)."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        if game.game_won:
            # Reward inversely proportional to steps (max reward at ~100 steps)
            return max(0.0, 1.0 - (game.steps / 300.0))
        return 0.0

    def total_reward_normalized(parser, completion, answer, state, **kwargs) -> float:
        """Normalized total reward from the game."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        # Max total reward: 156 dots × 0.1 + 4 pellets × 0.5 + 2 ghosts × 2.0 + 10 win ≈ 31.6
        # Allow up to 35 to account for multiple ghost eats
        return min(game.total_reward / 35.0, 1.0)

    # Create rubric with reward functions
    rubric = vf.Rubric(parser=parser)
    rubric.add_reward_func(win_reward, weight=0.7)
    rubric.add_reward_func(final_score_reward, weight=0.5)
    rubric.add_reward_func(survival_reward, weight=0.2)
    # rubric.add_reward_func(efficiency_reward, weight=0.2)
    # rubric.add_reward_func(total_reward_normalized, weight=0.5)

    # Add format checking reward
    rubric.add_reward_func(parser.get_format_reward_func(), weight=0.1)

    # Create initial prompt with game instructions
    def create_initial_prompt(example: dict) -> Messages:
        """Create the initial prompt with game instructions."""
        return [
            {
                "role": "system",
                "content": system_prompt,
            }
        ]

    # Create environment
    vf_env = PacmanVerifiersEnv(
        dataset=dataset,
        system_prompt=system_prompt,
        parser=parser,
        rubric=rubric,
        max_turns=max_turns,
        action_repeat=action_repeat,
        screenshot_dir=screenshot_dir,
        **kwargs,
    )

    return vf_env
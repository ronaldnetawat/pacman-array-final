import numpy as np
import random

from .config import (
    GRID_SIZE,
    ACTION_UP,
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    NUM_ACTIONS,
    REWARD_DOT,
    REWARD_POWER_PELLET,
    REWARD_GHOST,
    REWARD_DEATH,
    REWARD_STEP,
    REWARD_WIN,
    REWARD_ILLEGAL_MOVE,
    WALL,
    DOT,
    POWER_PELLET,
    EMPTY,
    PACMAN,
    GHOST,
    POWER_TIME,
)

class Ghost:
    """Ghost enemy class for the array-only environment"""
    def __init__(self, x, y):
        self.start_x = x
        self.start_y = y
        self.x = x
        self.y = y
        self.direction = random.choice([ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT])
        
    def move(self, game_map, pacman_x, pacman_y):
        """Move ghost towards Pacman using Manhattan distance"""
        possible_moves = []
        
        # Check all directions and calculate distances to Pacman
        moves_with_distances = []
        
        # Check UP
        if self.y - 1 >= 0 and game_map[self.y - 1][self.x] != WALL:
            distance = abs(self.x - pacman_x) + abs((self.y - 1) - pacman_y)
            moves_with_distances.append((ACTION_UP, distance))
        
        # Check DOWN
        if self.y + 1 < GRID_SIZE and game_map[self.y + 1][self.x] != WALL:
            distance = abs(self.x - pacman_x) + abs((self.y + 1) - pacman_y)
            moves_with_distances.append((ACTION_DOWN, distance))
        
        # Check LEFT
        if self.x - 1 >= 0 and game_map[self.y][self.x - 1] != WALL:
            distance = abs((self.x - 1) - pacman_x) + abs(self.y - pacman_y)
            moves_with_distances.append((ACTION_LEFT, distance))
        
        # Check RIGHT
        if self.x + 1 < GRID_SIZE and game_map[self.y][self.x + 1] != WALL:
            distance = abs((self.x + 1) - pacman_x) + abs(self.y - pacman_y)
            moves_with_distances.append((ACTION_RIGHT, distance))
        
        # Choose the move that gets closest to Pacman
        if moves_with_distances:
            # Find the minimum distance
            min_distance = min(move[1] for move in moves_with_distances)
            # Get all moves with minimum distance (in case of tie)
            best_moves = [move[0] for move in moves_with_distances if move[1] == min_distance]
            # Pick randomly among best moves
            self.direction = random.choice(best_moves)
            
        # Apply movement
        if self.direction == ACTION_UP and self.y - 1 >= 0 and game_map[self.y - 1][self.x] != WALL:
            self.y -= 1
        elif self.direction == ACTION_DOWN and self.y + 1 < GRID_SIZE and game_map[self.y + 1][self.x] != WALL:
            self.y += 1
        elif self.direction == ACTION_LEFT and self.x - 1 >= 0 and game_map[self.y][self.x - 1] != WALL:
            self.x -= 1
        elif self.direction == ACTION_RIGHT and self.x + 1 < GRID_SIZE and game_map[self.y][self.x + 1] != WALL:
            self.x += 1
            
    def reset(self):
        """Reset ghost to starting position"""
        self.x = self.start_x
        self.y = self.start_y


class PacmanGame:
    """Main Pacman game class that exposes only the 2D array view."""

    def __init__(self):
        """Initialize the Pacman game state."""
        self.reset()
        
    def create_map(self):
        """Create a 10x10 board with walls forming corridors."""
        # Start with dots everywhere
        game_map = np.full((GRID_SIZE, GRID_SIZE), DOT, dtype=int)

        # Build a compact 2x2 wall block in the middle of the board
        center_low = max(0, GRID_SIZE // 2 - 1)
        center_high = min(GRID_SIZE - 1, center_low + 1)
        for y in range(center_low, center_high + 1):
            for x in range(center_low, center_high + 1):
                game_map[y, x] = WALL

        # Add additional walls to create corridors (with gaps for navigation)
        # Vertical walls on left and right sides (with gaps)
        for y in range(3, GRID_SIZE - 3):
            if y != GRID_SIZE // 2:  # Leave a gap in the middle
                game_map[y, 2] = WALL
                game_map[y, GRID_SIZE - 3] = WALL
        
        # Horizontal walls on top and bottom (with gaps)
        for x in range(3, GRID_SIZE - 3):
            if x != GRID_SIZE // 2:  # Leave a gap in the middle
                game_map[2, x] = WALL
                game_map[GRID_SIZE - 3, x] = WALL
        
        # Add sparse diagonal walls (fewer to avoid trapping)
        # Top-left area - only one wall
        game_map[3, 1] = WALL
        
        # Top-right area - only one wall
        game_map[3, GRID_SIZE - 2] = WALL
        
        # Bottom-left area - only one wall
        game_map[GRID_SIZE - 4, 1] = WALL
        
        # Bottom-right area - only one wall
        game_map[GRID_SIZE - 4, GRID_SIZE - 2] = WALL

        # Drop power pellets in the four corners if the grid is large enough
        if GRID_SIZE >= 2:
            corners = [
                (0, 0),
                (0, GRID_SIZE - 1),
                (GRID_SIZE - 1, 0),
                (GRID_SIZE - 1, GRID_SIZE - 1),
            ]
            for y, x in corners:
                game_map[y, x] = POWER_PELLET

        return game_map
    
    def _get_random_start_position(self):
        """
        Get a random valid starting position for Pacman.
        
        Returns:
            tuple: (x, y) coordinates for Pacman's starting position
        """
        # Find all valid positions (not walls)
        valid_positions = []
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                if self.game_map[y, x] != WALL:
                    valid_positions.append((x, y))
        
        # If we have valid positions, choose one randomly
        if valid_positions:
            return random.choice(valid_positions)
        else:
            # Fallback to a corner if no valid positions found
            return (0, 0)
    
    def reset(self):
        """Reset the game to initial state"""
        self.game_map = self.create_map()
        self.original_map = self.game_map.copy()
        
        # Pacman starting position (randomized)
        self.pacman_x, self.pacman_y = self._get_random_start_position()
        self.pacman_direction = ACTION_RIGHT  # Track direction for mouth orientation
        
        # Create ghosts near the center but off the wall block
        center = GRID_SIZE // 2
        candidate_positions = [
            (center, center - 1),
            (center, center + 1),
            (center - 1, center),
            (center + 1, center),
        ]
        ghost_positions = []
        for x, y in candidate_positions:
            if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE and self.game_map[y, x] != WALL:
                if (x, y) not in ghost_positions:
                    ghost_positions.append((x, y))
            if len(ghost_positions) == 2:
                break

        while len(ghost_positions) < 2:
            fallback = self._get_random_start_position()
            if fallback not in ghost_positions:
                ghost_positions.append(fallback)

        self.ghosts = [Ghost(x, y) for x, y in ghost_positions]
        
        # Game state
        self.score = 0
        self.total_reward = 0
        self.game_over = False
        self.game_won = False
        self.powered_up = False
        self.power_timer = 0
        self.steps = 0
        self.total_dots = np.sum(self.game_map == DOT) + np.sum(self.game_map == POWER_PELLET)
        
        return self.get_observation()
    
    def get_observation(self):
        """
        Get the current state as an observation.
        Returns a grid representation of the game state.
        """
        # Create observation: combine map with entity positions
        obs = self.game_map.copy()
        
        # Mark Pacman position
        obs_visual = obs.copy()
        obs_visual[self.pacman_y, self.pacman_x] = PACMAN
        
        # Mark ghost positions
        for ghost in self.ghosts:
            obs_visual[ghost.y, ghost.x] = GHOST
        
        return obs_visual
    
    def _check_collision(self):
        """Check for collision between Pacman and ghosts."""
        reward = 0
        if self.game_over:
            return reward

        for ghost in self.ghosts:
            if self.pacman_x == ghost.x and self.pacman_y == ghost.y:
                if self.powered_up:
                    # Eat ghost
                    reward += REWARD_GHOST
                    self.score += 200
                    ghost.reset()
                else:
                    # Game over
                    reward += REWARD_DEATH
                    self.game_over = True
        return reward

    def step(self, action):
        """
        Execute one step in the game.
        
        Args:
            action: Integer representing the action (0-3)
            
        Returns:
            observation: Current game state
            reward: Reward for this step
            done: Whether the game is over
            info: Additional information
        """
        if self.game_over or self.game_won:
            # Return proper info even when game is already over
            dots_remaining = np.sum(self.game_map == DOT) + np.sum(self.game_map == POWER_PELLET)
            info = {
                'score': self.score,
                'total_reward': self.total_reward,
                'steps': self.steps,
                'dots_remaining': dots_remaining
            }
            return self.get_observation(), 0, True, info
        
        reward = REWARD_STEP  # Small negative reward for each step
        self.steps += 1
        
        # Move Pacman based on action
        new_x, new_y = self.pacman_x, self.pacman_y
        
        if action == ACTION_UP:
            new_y -= 1
            self.pacman_direction = ACTION_UP
        elif action == ACTION_DOWN:
            new_y += 1
            self.pacman_direction = ACTION_DOWN
        elif action == ACTION_LEFT:
            new_x -= 1
            self.pacman_direction = ACTION_LEFT
        elif action == ACTION_RIGHT:
            new_x += 1
            self.pacman_direction = ACTION_RIGHT
        
        # Check if move is valid (stay on board and avoid walls)
        if (
            0 <= new_x < GRID_SIZE
            and 0 <= new_y < GRID_SIZE
            and self.game_map[new_y, new_x] != WALL
        ):
            self.pacman_x = new_x
            self.pacman_y = new_y
        else:
            # Illegal move - tried to move into a wall
            reward += REWARD_ILLEGAL_MOVE
        
        # Check collision with ghosts (after Pacman moves, before ghosts move)
        reward += self._check_collision()
        if self.game_over:
            self.total_reward += reward
            dots_remaining = np.sum(self.game_map == DOT) + np.sum(self.game_map == POWER_PELLET)
            info = {
                'score': self.score,
                'total_reward': self.total_reward,
                'steps': self.steps,
                'dots_remaining': dots_remaining
            }
            return self.get_observation(), reward, True, info
        
        # Check what Pacman is on
        cell_value = self.game_map[self.pacman_y, self.pacman_x]
        
        if cell_value == DOT:
            reward += REWARD_DOT
            self.score += 10
            self.game_map[self.pacman_y, self.pacman_x] = EMPTY
            
        elif cell_value == POWER_PELLET:
            reward += REWARD_POWER_PELLET
            self.score += 50
            self.game_map[self.pacman_y, self.pacman_x] = EMPTY
            self.powered_up = True
            self.power_timer = POWER_TIME
        
        # Update power-up timer
        if self.powered_up:
            self.power_timer -= 1
            if self.power_timer <= 0:
                self.powered_up = False
        
        # Move ghosts
        for ghost in self.ghosts:
            ghost.move(self.game_map, self.pacman_x, self.pacman_y)
        
        # Check collision with ghosts
        reward += self._check_collision()
        
        # Check if all dots are collected
        dots_remaining = np.sum(self.game_map == DOT) + np.sum(self.game_map == POWER_PELLET)
        if dots_remaining == 0:
            reward += REWARD_WIN
            self.game_won = True
        
        self.total_reward += reward
        
        done = self.game_over or self.game_won
        info = {
            'score': self.score,
            'total_reward': self.total_reward,
            'steps': self.steps,
            'dots_remaining': dots_remaining
        }
        
        return self.get_observation(), reward, done, info
    
    def render_array(self):
        """
        Render the game as a 2D numpy array representation.
        Returns a 2D array where each cell contains information about what's at that position.
        
        Array values:
        - 0: EMPTY
        - 1: WALL
        - 2: DOT
        - 3: POWER_PELLET
        - 4: PACMAN
        - 5: GHOST
        
        Returns:
            numpy.ndarray: 2D array of shape (GRID_SIZE, GRID_SIZE) representing the game state
        """
        # Start with a copy of the game map
        array_representation = self.game_map.copy()
        
        # Place ghosts on the array (ghosts go before Pacman so Pacman can overlap if needed)
        for ghost in self.ghosts:
            array_representation[ghost.y, ghost.x] = GHOST
        
        # Place Pacman on the array (Pacman goes last so it's visible even if on same cell as ghost)
        array_representation[self.pacman_y, self.pacman_x] = PACMAN
        
        return array_representation
    
    def get_array_representation(self):
        """
        Get the array representation.
        This is an alias for render_array() for clarity.
        
        Returns:
            numpy.ndarray: 2D array representation of the game state
        """
        return self.render_array()
    
    def get_random_action(self):
        """Return a random action"""
        return random.randint(0, NUM_ACTIONS - 1)
    
    def close(self):
        """Array mode has no persistent resources to clean up."""
        return None
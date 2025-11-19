# Configuration file for the array-only Pacman game

# Grid layout
GRID_SIZE = 10  # 10x10 grid (compact map)

# Action space (discrete)
ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
NUM_ACTIONS = 4

# Rewards
REWARD_DOT = 0.1
REWARD_POWER_PELLET = 0.5
REWARD_GHOST = 2.0
REWARD_DEATH = 0.0
REWARD_STEP = 0.0
REWARD_WIN = 10.0
REWARD_ILLEGAL_MOVE = 0.0  # Penalty for trying to move into a wall

# Game elements
WALL = 1
DOT = 2
POWER_PELLET = 3
EMPTY = 0
PACMAN = 4
GHOST = 5

# Ghost settings
POWER_TIME = 15  # Number of frames Pacman is powered up
"""Pacman Environment for Verifiers"""

# Try to import verifiers-specific components
try:
    from .pacman import load_environment, PacmanVerifiersEnv
    __all__ = ["load_environment", "PacmanVerifiersEnv"]
except ImportError:
    # If verifiers dependencies are not available, only expose game classes
    __all__ = []


import os


def create_directories():
    """
    Create required project directories if they don't exist.
    """
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
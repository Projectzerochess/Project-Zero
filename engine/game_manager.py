"""
Project Zero - Game Manager
Version: 0.2

Manages saved and imported chess games.

Features:
- Finds games in human, stockfish and imported folders
- Reads PGN game information
- Supports files containing multiple games
- Imports valid PGN files
- Saves human and Stockfish games through one central system
- Uses safe, unique filenames and atomic file writes
- Keeps imported games separate
- Rejects invalid or empty PGN files
- Provides a consistent interface for the GUI and engine

The project folder is detected automatically.
"""

from datetime import datetime
from pathlib import Path
import re

import chess
import chess.pgn


class GameManager:

    CATEGORIES = ("human", "stockfish", "imported")

    def __init__(self, games_directory=None):

        if games_directory is None:
            project_folder = Path(__file__).resolve().parent.parent
            games_directory = project_folder / "games"

        self.games_directory = Path(games_directory).expanduser().resolve()
        self.ensure_directories()

    # -----------------------------------------------------
    # FOLDER MANAGEMENT
    # -----------------------------------------------------

    def ensure_directories(self):
        """Create the standard game folders if needed."""

        for category in self.CATEGORIES:
            folder = self.games_directory / category
            folder.mkdir(parents=True, exist_ok=True)

    def get_category_folder(self, category):
        """Return a game folder after validating its category."""

        if category not in self.CATEGORIES:
            raise ValueError(f"Unknown game category: {category}")

        folder = self.games_directory / category
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    # -----------------------------------------------------
    # FILE NAMING AND SAVING
    # -----------------------------------------------------

    @staticmethod
    def _safe_filename(value):
        """Turn a name into a safe filename component."""

        value = str(value).strip()
        value = re.sub(r"[^A-Za-z0-9._-]+", "_", value)
        value = value.strip("._-")
        return value[:60] or "game"

    def _new_game_path(self, category, filename=None):
        """Create a unique destination path for a saved PGN."""

        folder = self.get_category_folder(category)

        if filename:
            name = self._safe_filename(Path(filename).stem)
            if not name.lower().endswith(".pgn"):
                name += ".pgn"
            else:
                name = name[:-4] + ".pgn"
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            name = f"{category}_{timestamp}.pgn"

        destination = folder / name

        if destination.exists():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            destination = folder / f"{destination.stem}_{timestamp}.pgn"

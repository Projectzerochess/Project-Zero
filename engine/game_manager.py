
"""
Project Zero - Game Manager
Version: 0.1

Manages saved and imported chess games.

Features:
- Finds games in human, stockfish and imported folders
- Reads PGN game information
- Supports files containing multiple games
- Imports valid PGN files
- Keeps imported games separate
- Rejects invalid or empty PGN files
- Provides a consistent interface for the GUI

The project folder is detected automatically.
"""

from datetime import datetime
from pathlib import Path

import chess.pgn


class GameManager:

    CATEGORIES = ("human", "stockfish", "imported")

    def __init__(self, games_directory=None):

        if games_directory is None:
            project_folder = Path(__file__).resolve().parent.parent
            games_directory = project_folder / "games"

        self.games_directory = Path(games_directory).resolve()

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
            raise ValueError(
                f"Unknown game category: {category}"
            )

        folder = self.games_directory / category
        folder.mkdir(parents=True, exist_ok=True)

        return folder

    # -----------------------------------------------------
    # PGN READING
    # -----------------------------------------------------

    def read_pgn_file(self, file_path):
        """
        Read every game from a PGN file.

        Raises ValueError if the file is empty or contains
        invalid PGN data.
        """

        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Game file not found: {file_path}"
            )

        games = []

        try:
            with file_path.open(
                "r",
                encoding="utf-8-sig"
            ) as file:

                while True:
                    game = chess.pgn.read_game(file)

                    if game is None:
                        break

                    if game.errors:
                        raise ValueError(
                            f"Invalid PGN game in {file_path.name}: "
                            f"{game.errors[0]}"
                        )

                    games.append(game)

        except UnicodeDecodeError as error:
            raise ValueError(
                "The PGN file is not valid UTF-8 text."
            ) from error

        if not games:
            raise ValueError(
                "The PGN file does not contain any games."
            )

        return games

    # -----------------------------------------------------
    # GAME INFORMATION
    # -----------------------------------------------------

    def get_game_information(
        self,
        game,
        file_path=None,
        category="unknown",
        game_index=0
    ):
        """Return useful information about a PGN game."""

        board = game.board()
        moves = list(game.mainline_moves())

        for move in moves:
            board.push(move)

        headers = game.headers

        date = headers.get("Date", "Unknown")

        if date == "????.??.??":
            date = "Unknown"

        return {
            "category": category,
            "file_name": (
                Path(file_path).name
                if file_path is not None
                else "Unknown"
            ),
            "path": (
                Path(file_path)
                if file_path is not None
                else None
            ),
            "game_index": game_index,
            "event": headers.get("Event", "Unknown"),
            "white": headers.get("White", "Unknown"),
            "black": headers.get("Black", "Unknown"),
            "result": headers.get("Result", "*"),
            "date": date,
            "move_count": len(moves),
            "starting_fen": game.board().fen(),
            "final_fen": board.fen()
        }

    # -----------------------------------------------------
    # FIND SAVED GAMES
    # -----------------------------------------------------

    def list_games(self, category=None):
        """
        Find games in the managed folders.

        If category is supplied, only that folder is scanned.
        """

        if category is not None:
            categories = [category]
            self.get_category_folder(category)
        else:
            categories = self.CATEGORIES

        found_games = []

        for current_category in categories:

            folder = self.get_category_folder(
                current_category
            )

            files = sorted(
                folder.glob("*.pgn"),
                key=lambda path: path.stat().st_mtime,
                reverse=True
            )

            for file_path in files:

                try:
                    games = self.read_pgn_file(file_path)

                    for index, game in enumerate(games):

                        information = self.get_game_information(
                            game,
                            file_path,
                            current_category,
                            index
                        )

                        found_games.append(information)

                except (OSError, ValueError):
                    # Ignore files that cannot be read.
                    continue

        found_games.sort(
            key=lambda item: (
                item["path"].stat().st_mtime
                if item["path"] and item["path"].exists()
                else 0
            ),
            reverse=True
        )

        return found_games

    # -----------------------------------------------------
    # LOAD A SAVED GAME
    # -----------------------------------------------------

    def load_game(self, file_path, game_index=0):
        """Load one game from a managed PGN file."""

        file_path = Path(file_path).resolve()

        try:
            file_path.relative_to(self.games_directory)
        except ValueError:
            raise ValueError(
                "The game file is outside the Project Zero "
                "games directory."
            )

        games = self.read_pgn_file(file_path)

        if game_index < 0 or game_index >= len(games):
            raise IndexError(
                "The requested game number does not exist."
            )

        return games[game_index]

    # -----------------------------------------------------
    # IMPORT PGN FILES
    # -----------------------------------------------------

    def import_pgn(self, source_path):
        """
        Import one or more games from an external PGN file.

        Each imported game is saved as a separate file.
        Original files are never changed or deleted.

        Returns a list of imported file paths.
        """

        source_path = Path(source_path).expanduser()

        if not source_path.is_file():
            raise FileNotFoundError(
                f"Import file not found: {source_path}"
            )

        games = self.read_pgn_file(source_path)

        imported_folder = self.get_category_folder(
            "imported"
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        imported_files = []

        try:
            for index, game in enumerate(games, start=1):

                filename = (
                    f"imported_{timestamp}_{index:03d}.pgn"
                )

                destination = imported_folder / filename

                with destination.open(
                    "w",
                    encoding="utf-8"
                ) as file:

                    print(
                        game,
                        file=file,
                        end="\n\n"
                    )

                imported_files.append(destination)

        except OSError:
            # Remove files created by this import if saving fails.
            for file_path in imported_files:
                try:
                    file_path.unlink()
                except OSError:
                    pass

            raise

        return imported_files

    # -----------------------------------------------------
    # GAME COUNTS
    # -----------------------------------------------------

    def get_game_counts(self):
        """Return the number of readable games in each folder."""

        counts = {}

        for category in self.CATEGORIES:
            counts[category] = len(
                self.list_games(category)
            )

        counts["total"] = sum(counts.values())

        return counts


# ---------------------------------------------------------
# QUICK API INFORMATION
# ---------------------------------------------------------

if __name__ == "__main__":

    manager = GameManager()

    print("PROJECT ZERO - GAME MANAGER")
    print("============================")

    counts = manager.get_game_counts()

    print(f"Human games:     {counts['human']}")
    print(f"Stockfish games: {counts['stockfish']}")
    print(f"Imported games:  {counts['imported']}")
    print(f"Total games:     {counts['total']}")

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

        return destination

    def save_game(self, game, category="human", filename=None):
        """
        Save a completed chess.pgn.Game in the selected category.

        Args:
            game: A python-chess PGN Game object.
            category: "human" or "stockfish" (or another valid category).
            filename: Optional preferred filename, without requiring .pgn.

        Returns:
            Path to the saved PGN file.
        """

        if not isinstance(game, chess.pgn.Game):
            raise TypeError("save_game() requires a chess.pgn.Game object.")

        destination = self._new_game_path(category, filename)
        temporary = destination.with_name(destination.name + ".tmp")

        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as file:
                exporter = chess.pgn.FileExporter(file)
                game.accept(exporter)
                file.write("\n")

            temporary.replace(destination)

        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        return destination

    def save_board_game(self, board, headers=None, category="human", filename=None):
        """
        Create and save a PGN game from a python-chess Board.

        The board's move history is preserved. Optional PGN headers are
        copied onto the new game. If no Result header is supplied, the
        result is determined from the board when possible.
        """

        if not isinstance(board, chess.Board):
            raise TypeError("save_board_game() requires a chess.Board object.")

        game = chess.pgn.Game.from_board(board)

        if headers:
            for key, value in headers.items():
                game.headers[str(key)] = str(value)

        if "Date" not in game.headers or game.headers["Date"] == "????.??.??":
            game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")

        if "Result" not in game.headers or game.headers["Result"] == "*":
            outcome = board.outcome(claim_draw=True)
            if outcome is not None:
                game.headers["Result"] = outcome.result()
            else:
                game.headers["Result"] = "*"

        return self.save_game(game, category=category, filename=filename)

    def save_human_game(self, board, headers=None, filename=None):
        """Save a Human vs Project Zero game in games/human."""

        return self.save_board_game(
            board,
            headers=headers,
            category="human",
            filename=filename
        )

    def save_stockfish_game(self, board, headers=None, filename=None):
        """Save a Project Zero vs Stockfish game in games/stockfish."""

        return self.save_board_game(
            board,
            headers=headers,
            category="stockfish",
            filename=filename
        )

    # -----------------------------------------------------
    # PGN READING
    # -----------------------------------------------------

    def read_pgn_file(self, file_path):
        """Read every game from a PGN file."""

        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(f"Game file not found: {file_path}")

        games = []

        try:
            with file_path.open("r", encoding="utf-8-sig") as file:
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
            raise ValueError("The PGN file does not contain any games.")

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
            "file_name": Path(file_path).name if file_path is not None else "Unknown",
            "path": Path(file_path) if file_path is not None else None,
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
        """Find games in the managed folders."""

        if category is not None:
            categories = [category]
            self.get_category_folder(category)
        else:
            categories = self.CATEGORIES

        found_games = []

        for current_category in categories:
            folder = self.get_category_folder(current_category)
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
        """Load one game from a PGN file inside the games directory."""

        file_path = Path(file_path).expanduser().resolve()

        try:
            file_path.relative_to(self.games_directory)
        except ValueError as error:
            raise ValueError(
                "The game file is outside the Project Zero games directory."
            ) from error

        games = self.read_pgn_file(file_path)

        if game_index < 0 or game_index >= len(games):
            raise IndexError("The requested game number does not exist.")

        return games[game_index]

    # -----------------------------------------------------
    # IMPORT PGN FILES
    # -----------------------------------------------------

    def import_pgn(self, source_path):
        """Import one or more games from an external PGN file."""

        source_path = Path(source_path).expanduser()

        if not source_path.is_file():
            raise FileNotFoundError(f"Import file not found: {source_path}")

        games = self.read_pgn_file(source_path)
        imported_folder = self.get_category_folder("imported")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        imported_files = []

        try:
            for index, game in enumerate(games, start=1):
                filename = f"imported_{timestamp}_{index:03d}.pgn"
                destination = imported_folder / filename

                with destination.open("w", encoding="utf-8", newline="\n") as file:
                    exporter = chess.pgn.FileExporter(file)
                    game.accept(exporter)
                    file.write("\n")

                imported_files.append(destination)

        except OSError:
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
            counts[category] = len(self.list_games(category))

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

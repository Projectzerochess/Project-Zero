
"""
Project Zero - Learning Data Manager
Version: 0.2

Features:
- Scans original games from all game categories
- Matches analysis files to original PGN games
- Validates original PGN games
- Validates analysis positions
- Verifies FEN against the original game
- Verifies played moves against the original game
- Verifies recorded game results
- Verifies analysis position order
- Checks recommended moves are legal
- Identifies ready, incomplete and invalid games
- Saves a learning data report
"""

import json
import math
from pathlib import Path

import chess
import chess.pgn


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

GAMES_FOLDER = PROJECT_FOLDER / "games"
ANALYSIS_FOLDER = PROJECT_FOLDER / "training" / "analysis"

REPORT_FILE = PROJECT_FOLDER / "training" / "learning_data_report.json"

GAME_SOURCES = (
    "human",
    "stockfish",
    "imported",
)


# ---------------------------------------------------------
# LEARNING DATA MANAGER
# ---------------------------------------------------------

class LearningDataManager:

    def __init__(self):

        self.project_folder = PROJECT_FOLDER
        self.games_folder = GAMES_FOLDER
        self.analysis_folder = ANALYSIS_FOLDER
        self.report_file = REPORT_FILE

        self.games_folder.mkdir(parents=True, exist_ok=True)
        self.analysis_folder.mkdir(parents=True, exist_ok=True)

        for source in GAME_SOURCES:
            (self.games_folder / source).mkdir(
                parents=True,
                exist_ok=True
            )

        self.report = None

    # -----------------------------------------------------
    # READ ORIGINAL PGN GAMES
    # -----------------------------------------------------

    def read_pgn_games(self, path):

        games = []

        try:
            with path.open(
                "r",
                encoding="utf-8",
                errors="replace"
            ) as file:

                while True:

                    game = chess.pgn.read_game(file)

                    if game is None:
                        break

                    games.append(game)

        except OSError as error:
            return [], str(error)

        return games, None

    # -----------------------------------------------------
    # VALIDATE ORIGINAL GAME
    # -----------------------------------------------------

    def validate_original_game(self, game):

        if game is None:
            return False, "Game could not be read"

        if game.errors:
            return False, "Original PGN contains parsing errors"

        moves = list(game.mainline_moves())

        if not moves:
            return False, "Game contains no moves"

        result = game.headers.get("Result", "*")

        if result not in ("1-0", "0-1", "1/2-1/2"):
            return False, "Game is unfinished or has an unknown result"

        board = game.board()

        for move in moves:

            if move not in board.legal_moves:
                return False, "Original game contains an illegal move"

            board.push(move)

        return True, None

    # -----------------------------------------------------
    # ANALYSIS FILE PATH
    # -----------------------------------------------------

    def get_analysis_path(self, source, filename):

        stem = Path(filename).stem

        return self.analysis_folder / (
            f"{source}_{stem}_analysis.json"
        )

    # -----------------------------------------------------
    # LOAD ANALYSIS FILE
    # -----------------------------------------------------

    def load_analysis_file(self, path):

        if not path.exists():
            return None, "Analysis file does not exist"

        try:
            with path.open(
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

        except (OSError, json.JSONDecodeError) as error:
            return None, f"Could not read analysis file: {error}"

        if not isinstance(data, dict):
            return None, "Analysis file has an invalid format"

        if not isinstance(data.get("games"), list):
            return None, "Analysis file has no valid games list"

        return data, None

    # -----------------------------------------------------
    # VALIDATE INDIVIDUAL POSITION
    # -----------------------------------------------------

    def validate_position(self, position):

        if not isinstance(position, dict):
            return False, "Position is not a valid object"

        fen = position.get("fen")

        if not isinstance(fen, str) or not fen.strip():
            return False, "Position has no valid FEN"

        try:
            board = chess.Board(fen)

        except (ValueError, TypeError):
            return False, "Position contains an invalid FEN"

        if not board.is_valid():
            return False, "Position contains an invalid board"

        best_move_uci = position.get("best_move")

        if not isinstance(best_move_uci, str):
            return False, "Position has no recommended move"

        try:
            best_move = chess.Move.from_uci(best_move_uci)

        except (ValueError, TypeError):
            return False, "Recommended move has invalid UCI notation"

        if best_move not in board.legal_moves:
            return False, "Recommended move is illegal"

        played_move_uci = position.get("played_move")

        if not isinstance(played_move_uci, str):
            return False, "Position has no recorded played move"

        try:
            played_move = chess.Move.from_uci(played_move_uci)

        except (ValueError, TypeError):
            return False, "Played move has invalid UCI notation"

        if played_move not in board.legal_moves:
            return False, "Played move is illegal in the recorded position"

        evaluation = position.get("evaluation_white")

        if (
            isinstance(evaluation, bool)
            or not isinstance(evaluation, (int, float))
            or not math.isfinite(evaluation)
        ):
            return False, "Position has an invalid evaluation"

        return True, None

    # -----------------------------------------------------
    # VALIDATE ANALYSIS AGAINST ORIGINAL GAME
    # -----------------------------------------------------

    def validate_analysis_game(
        self,
        analysis_game,
        original_game
    ):

        if not isinstance(analysis_game, dict):
            return False, [], "Analysis game has an invalid format"

        positions = analysis_game.get("positions")

        if not isinstance(positions, list):
            return False, [], "Analysis game has no positions list"

        original_moves = list(
            original_game.mainline_moves()
        )

        if len(positions) != len(original_moves):
            return (
                False,
                [],
                "Analysis position count does not match original game"
            )

        expected_result = original_game.headers.get("Result", "*")

        board = original_game.board()

        for index, original_move in enumerate(original_moves):

            position = positions[index]

            # Validate the position itself.

            valid, reason = self.validate_position(position)

            if not valid:
                return (
                    False,
                    [],
                    f"Position {index + 1}: {reason}"
                )

            # Verify the FEN matches the original game.

            expected_fen = board.fen()
            recorded_fen = position.get("fen")

            if recorded_fen != expected_fen:
                return (
                    False,
                    [],
                    f"Position {index + 1} has a mismatched FEN"
                )

            # Verify the played move.

            expected_move = original_move.uci()
            recorded_move = position.get("played_move")

            if recorded_move != expected_move:
                return (
                    False,
                    [],
                    f"Position {index + 1} has a played move mismatch"
                )

            # Verify the recorded result.

            recorded_result = position.get("game_result")

            if recorded_result != expected_result:
                return (
                    False,
                    [],
                    f"Position {index + 1} has a game result mismatch"
                )

            # Advance to the next original position.

            board.push(original_move)

        return True, positions, None

    # -----------------------------------------------------
    # SCAN ONE ORIGINAL PGN FILE
    # -----------------------------------------------------

    def scan_game_file(self, source, path):

        analysis_path = self.get_analysis_path(
            source,
            path.name
        )

        original_games, read_error = self.read_pgn_games(path)

        if read_error:
            return [{
                "source": source,
                "source_file": path.name,
                "game_number": 1,
                "status": "invalid",
                "reason": read_error,
                "positions": 0
            }]

        analysis_data, analysis_error = self.load_analysis_file(
            analysis_path
        )

        results = []

        for game_number, original_game in enumerate(
            original_games,
            start=1
        ):

            entry = {
                "source": source,
                "source_file": path.name,
                "game_number": game_number,
                "status": None,
                "reason": None,
                "positions": 0
            }

            valid_original, original_reason = (
                self.validate_original_game(original_game)
            )

            if not valid_original:

                entry["status"] = "invalid"
                entry["reason"] = original_reason

                results.append(entry)
                continue

            if analysis_error:

                entry["status"] = "waiting_for_analysis"
                entry["reason"] = analysis_error

                results.append(entry)
                continue

            matching_analysis = None

            for candidate in analysis_data["games"]:

                if (
                    isinstance(candidate, dict)
                    and candidate.get("game_number") == game_number
                ):
                    matching_analysis = candidate
                    break

            if matching_analysis is None:

                entry["status"] = "waiting_for_analysis"
                entry["reason"] = "No matching analysis game found"

                results.append(entry)
                continue

            valid, positions, reason = self.validate_analysis_game(
                matching_analysis,
                original_game
            )

            if not valid:

                entry["status"] = "incomplete"
                entry["reason"] = reason

                results.append(entry)
                continue

            entry["status"] = "ready"
            entry["positions"] = len(positions)

            results.append(entry)

        return results

    # -----------------------------------------------------
    # SCAN ALL GAMES
    # -----------------------------------------------------

    def scan(self):

        all_games = []

        for source in GAME_SOURCES:

            source_folder = self.games_folder / source

            source_results = []

            for path in sorted(source_folder.glob("*.pgn")):

                file_results = self.scan_game_file(
                    source,
                    path
                )

                source_results.extend(file_results)

            all_games.extend(source_results)

        summary = {
            "total_games": len(all_games),
            "ready_games": 0,
            "waiting_for_analysis": 0,
            "incomplete_games": 0,
            "invalid_games": 0,
            "ready_positions": 0
        }

        sources = {}

        for source in GAME_SOURCES:

            source_games = [
                game for game in all_games
                if game["source"] == source
            ]

            sources[source] = {
                "total_games": len(source_games),
                "ready_games": 0,
                "waiting_for_analysis": 0,
                "incomplete_games": 0,
                "invalid_games": 0
            }

            for game in source_games:

                status = game["status"]

                if status == "ready":

                    summary["ready_games"] += 1
                    summary["ready_positions"] += game["positions"]

                    sources[source]["ready_games"] += 1

                elif status == "waiting_for_analysis":

                    summary["waiting_for_analysis"] += 1
                    sources[source]["waiting_for_analysis"] += 1

                elif status == "incomplete":

                    summary["incomplete_games"] += 1
                    sources[source]["incomplete_games"] += 1

                elif status == "invalid":

                    summary["invalid_games"] += 1
                    sources[source]["invalid_games"] += 1

        self.report = {
            "project": "Project Zero",
            "manager_version": "0.2",
            "summary": summary,
            "sources": sources,
            "games": all_games
        }

        self.save_report()

        return self.report

    # -----------------------------------------------------
    # SAVE REPORT
    # -----------------------------------------------------

    def save_report(self):

        if self.report is None:
            return False

        self.report_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_file = self.report_file.with_suffix(".tmp")

        try:

            with temporary_file.open(
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    self.report,
                    file,
                    indent=4
                )

            temporary_file.replace(self.report_file)

            return True

        except OSError:

            try:
                temporary_file.unlink(missing_ok=True)
            except OSError:
                pass

            return False

    # -----------------------------------------------------
    # DISPLAY REPORT
    # -----------------------------------------------------

    def display_report(self):

        if self.report is None:
            self.scan()

        summary = self.report["summary"]

        print()
        print("=" * 50)
        print("PROJECT ZERO - LEARNING DATA REPORT")
        print("=" * 50)

        print(f"Total games: {summary['total_games']}")
        print(f"Ready games: {summary['ready_games']}")
        print(
            "Waiting for analysis: "
            f"{summary['waiting_for_analysis']}"
        )
        print(f"Incomplete games: {summary['incomplete_games']}")
        print(f"Invalid games: {summary['invalid_games']}")
        print(f"Ready positions: {summary['ready_positions']}")

        print()
        print("SOURCE BREAKDOWN")

        for source, data in self.report["sources"].items():

            print()
            print(source.upper())

            for key, value in data.items():
                print(f"  {key.replace('_', ' ').title()}: {value}")

        print()
        print(f"Report saved to: {self.report_file}")
        print("=" * 50)

    # -----------------------------------------------------
    # GET READY GAMES
    # -----------------------------------------------------

    def get_ready_games(self):

        if self.report is None:
            self.scan()

        return [
            game for game in self.report["games"]
            if game["status"] == "ready"
        ]


# ---------------------------------------------------------
# SHARED INSTANCE
# ---------------------------------------------------------

_manager = None


def get_learning_data_manager():

    global _manager

    if _manager is None:
        _manager = LearningDataManager()

    return _manager


# ---------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------

def main():

    import argparse

    parser = argparse.ArgumentParser(
        description="Project Zero Learning Data Manager"
    )

    parser.add_argument(
        "command",
        choices=("scan", "status"),
        help="Command to run"
    )

    args = parser.parse_args()

    manager = get_learning_data_manager()

    if args.command == "scan":

        manager.scan()
        manager.display_report()

    elif args.command == "status":

        manager.scan()
        manager.display_report()


if __name__ == "__main__":
    main()


"""
Project Zero - Learning Data Manager
Version: 0.1

Manages and validates chess data used for neural-network learning.

Features:
- Finds human, Stockfish and imported games.
- Finds corresponding Stockfish analysis files.
- Validates analysis JSON and training positions.
- Checks FEN positions and legal recommended moves.
- Checks evaluation values and game results.
- Identifies games that need analysis.
- Identifies incomplete or invalid analysis.
- Generates a learning data status report.
- Does not modify original games, analysis files or datasets.

Run from the project folder:

    python training/data_manager.py
    python training/data_manager.py scan
    python training/data_manager.py status
"""

import argparse
import json
import math

from pathlib import Path

import chess
import chess.pgn


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GAME_FOLDERS = {
    "human": PROJECT_ROOT / "games" / "human",
    "stockfish": PROJECT_ROOT / "games" / "stockfish",
    "imported": PROJECT_ROOT / "games" / "imported"
}

ANALYSIS_FOLDER = PROJECT_ROOT / "training" / "analysis"

REPORT_FILE = PROJECT_ROOT / "training" / "learning_data_report.json"


# ---------------------------------------------------------
# GAME VALIDATION
# ---------------------------------------------------------

VALID_RESULTS = {"1-0", "0-1", "1/2-1/2"}


def read_pgn_games(path):
    """Read all games from a PGN file."""

    games = []

    try:
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace"
        ) as pgn_file:

            while True:
                game = chess.pgn.read_game(pgn_file)

                if game is None:
                    break

                games.append(game)

    except OSError as error:
        return None, str(error)

    return games, None


def validate_original_game(game):
    """Check whether an original game is suitable for analysis."""

    if game.errors:
        return False, "PGN contains parsing errors"

    if game.end().ply() == 0:
        return False, "Game contains no moves"

    result = game.headers.get("Result", "*")

    if result not in VALID_RESULTS:
        return False, "Game has no completed result"

    board = game.board()

    for move in game.mainline_moves():

        if move not in board.legal_moves:
            return False, "Game contains an illegal move"

        board.push(move)

    return True, "Valid"


# ---------------------------------------------------------
# ANALYSIS VALIDATION
# ---------------------------------------------------------

def validate_position(position):
    """Validate one analysed training position."""

    if not isinstance(position, dict):
        return False, "Position is not a JSON object"

    try:
        fen = position["fen"]
        best_move = position["best_move"]
        evaluation = position["evaluation_white"]

        if not isinstance(fen, str):
            return False, "Invalid FEN value"

        if not isinstance(best_move, str):
            return False, "Missing best move"

        if not isinstance(evaluation, (int, float)):
            return False, "Invalid evaluation value"

        if not math.isfinite(float(evaluation)):
            return False, "Evaluation is not finite"

        board = chess.Board(fen)

        if not board.is_valid():
            return False, "Invalid chess position"

        move = chess.Move.from_uci(best_move)

        if move not in board.legal_moves:
            return False, "Recommended move is illegal"

        return True, "Valid"

    except (KeyError, ValueError, TypeError):
        return False, "Position data is incomplete or invalid"


def validate_analysis_game(analysis_game, original_game):
    """Validate an analysed game against its original PGN game."""

    if not isinstance(analysis_game, dict):
        return False, 0, "Analysis game is invalid"

    positions = analysis_game.get("positions")

    if not isinstance(positions, list):
        return False, 0, "Missing positions list"

    if not positions:
        return False, 0, "No analysed positions"

    original_moves = list(original_game.mainline_moves())

    if len(positions) != len(original_moves):
        return (
            False,
            len(positions),
            "Analysis is incomplete"
        )

    for position in positions:

        valid, reason = validate_position(position)

        if not valid:
            return False, len(positions), reason

    return True, len(positions), "Ready"


# ---------------------------------------------------------
# ANALYSIS FILE LOADING
# ---------------------------------------------------------

def load_analysis_file(path):
    """Load and validate the structure of an analysis file."""

    try:
        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        return None, str(error)

    if not isinstance(data, dict):
        return None, "Analysis file must contain a JSON object"

    games = data.get("games")

    if not isinstance(games, list):
        return None, "Analysis file has no valid games list"

    return data, None


# ---------------------------------------------------------
# LEARNING DATA MANAGER
# ---------------------------------------------------------

class LearningDataManager:

    def __init__(self):

        self.report = {
            "project": "Project Zero",
            "manager_version": "0.1",
            "summary": {
                "total_games": 0,
                "ready_games": 0,
                "waiting_for_analysis": 0,
                "incomplete_games": 0,
                "invalid_games": 0,
                "ready_positions": 0
            },
            "sources": {},
            "games": []
        }

    # -----------------------------------------------------
    # FIND ANALYSIS FILE
    # -----------------------------------------------------

    def find_analysis_file(self, source, filename):

        analysis_name = (
            f"{source}_{Path(filename).stem}_analysis.json"
        )

        return ANALYSIS_FOLDER / analysis_name

    # -----------------------------------------------------
    # SCAN ONE GAME FILE
    # -----------------------------------------------------

    def scan_game_file(self, source, path):

        original_games, error = read_pgn_games(path)

        if error:
            return [{
                "source": source,
                "source_file": path.name,
                "game_number": None,
                "status": "invalid",
                "reason": error,
                "positions": 0
            }]

        if not original_games:
            return [{
                "source": source,
                "source_file": path.name,
                "game_number": None,
                "status": "invalid",
                "reason": "No PGN games found",
                "positions": 0
            }]

        analysis_path = self.find_analysis_file(
            source,
            path.name
        )

        analysis_data = None

        if analysis_path.exists():

            analysis_data, error = load_analysis_file(
                analysis_path
            )

        else:
            error = "Analysis file not found"

        if analysis_data is None:

            status = (
                "waiting_for_analysis"
                if error == "Analysis file not found"
                else "invalid"
            )

            return [
                {
                    "source": source,
                    "source_file": path.name,
                    "game_number": number,
                    "status": status,
                    "reason": error,
                    "positions": 0
                }
                for number in range(1, len(original_games) + 1)
            ]

        analysis_games = analysis_data.get("games", [])

        results = []

        for index, original_game in enumerate(
            original_games
        ):

            game_number = index + 1

            original_valid, original_reason = (
                validate_original_game(original_game)
            )

            if not original_valid:

                results.append({
                    "source": source,
                    "source_file": path.name,
                    "game_number": game_number,
                    "status": "invalid",
                    "reason": original_reason,
                    "positions": 0
                })

                continue

            matching_analysis = None

            for analysis_game in analysis_games:

                if not isinstance(analysis_game, dict):
                    continue

                if analysis_game.get("game_number") == game_number:
                    matching_analysis = analysis_game
                    break

            if matching_analysis is None:

                results.append({
                    "source": source,
                    "source_file": path.name,
                    "game_number": game_number,
                    "status": "waiting_for_analysis",
                    "reason": "No matching analysis game",
                    "positions": 0
                })

                continue

            valid, positions, reason = (
                validate_analysis_game(
                    matching_analysis,
                    original_game
                )
            )

            if valid:
                status = "ready"

            elif reason == "Analysis is incomplete":
                status = "incomplete"

            else:
                status = "invalid"

            results.append({
                "source": source,
                "source_file": path.name,
                "game_number": game_number,
                "status": status,
                "reason": reason,
                "positions": positions if valid else 0
            })

        return results

    # -----------------------------------------------------
    # SCAN ALL GAMES
    # -----------------------------------------------------

    def scan(self):

        self.report = {
            "project": "Project Zero",
            "manager_version": "0.1",
            "summary": {
                "total_games": 0,
                "ready_games": 0,
                "waiting_for_analysis": 0,
                "incomplete_games": 0,
                "invalid_games": 0,
                "ready_positions": 0
            },
            "sources": {},
            "games": []
        }

        for source, folder in GAME_FOLDERS.items():

            source_results = {
                "total": 0,
                "ready": 0,
                "waiting_for_analysis": 0,
                "incomplete": 0,
                "invalid": 0
            }

            if folder.exists():

                pgn_files = sorted(
                    folder.glob("*.pgn")
                )

                for path in pgn_files:

                    results = self.scan_game_file(
                        source,
                        path
                    )

                    for result in results:

                        self.report["games"].append(result)

                        status = result["status"]

                        source_results["total"] += 1
                        self.report["summary"]["total_games"] += 1

                        if status == "ready":
                            source_results["ready"] += 1
                            self.report["summary"]["ready_games"] += 1

                            self.report["summary"]["ready_positions"] += (
                                result["positions"]
                            )

                        elif status == "waiting_for_analysis":
                            source_results["waiting_for_analysis"] += 1

                            self.report["summary"][
                                "waiting_for_analysis"
                            ] += 1

                        elif status == "incomplete":
                            source_results["incomplete"] += 1

                            self.report["summary"][
                                "incomplete_games"
                            ] += 1

                        else:
                            source_results["invalid"] += 1

                            self.report["summary"][
                                "invalid_games"
                            ] += 1

            self.report["sources"][source] = source_results

        self.save_report()

        return self.report

    # -----------------------------------------------------
    # SAVE REPORT
    # -----------------------------------------------------

    def save_report(self):

        REPORT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_file = REPORT_FILE.with_suffix(".tmp")

        with temporary_file.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.report,
                file,
                indent=4
            )

        temporary_file.replace(REPORT_FILE)

    # -----------------------------------------------------
    # DISPLAY REPORT
    # -----------------------------------------------------

    def display_report(self):

        summary = self.report["summary"]

        print("\nProject Zero - Learning Data Report")
        print("-----------------------------------")

        print("Total games:", summary["total_games"])
        print("Ready games:", summary["ready_games"])

        print(
            "Waiting for analysis:",
            summary["waiting_for_analysis"]
        )

        print(
            "Incomplete games:",
            summary["incomplete_games"]
        )

        print(
            "Invalid games:",
            summary["invalid_games"]
        )

        print(
            "Ready training positions:",
            summary["ready_positions"]
        )

        print("\nGames by source:")

        for source, counts in self.report["sources"].items():

            print(f"\n{source.title()}:")

            print("  Total:", counts["total"])
            print("  Ready:", counts["ready"])
            print(
                "  Waiting:",
                counts["waiting_for_analysis"]
            )
            print("  Incomplete:", counts["incomplete"])
            print("  Invalid:", counts["invalid"])

        print("\nGame details:")

        for game in self.report["games"]:

            print(
                f"  [{game['status']}] "
                f"{game['source']}/"
                f"{game['source_file']} "
                f"(Game {game['game_number']})"
            )

            if game["reason"] != "Ready":
                print("    Reason:", game["reason"])

        print("\nReport saved to:")
        print(REPORT_FILE)


# ---------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Manage Project Zero learning data."
    )

    parser.add_argument(
        "command",
        nargs="?",
        choices=["scan", "status"],
        default="scan",
        help="Scan learning data or display its status."
    )

    args = parser.parse_args()

    manager = LearningDataManager()

    if args.command == "status" and REPORT_FILE.exists():

        try:
            with REPORT_FILE.open(
                "r",
                encoding="utf-8"
            ) as file:

                manager.report = json.load(file)

            manager.display_report()

        except (OSError, json.JSONDecodeError):
            print("Could not read the saved report.")
            print("Run a fresh scan.")

    else:

        print("Scanning Project Zero learning data...")

        manager.scan()
        manager.display_report()


if __name__ == "__main__":
    main()

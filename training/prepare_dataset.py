
"""
Project Zero - Dataset Preparation
Version: 0.4

Converts validated Stockfish analysis into neural-network
training data.

Inputs:
    games/human/
    games/stockfish/
    games/imported/
    training/analysis/*_analysis.json

Outputs:
    training/datasets/project_zero_dataset.npz
    training/datasets/dataset_summary.json

Features:
- Uses Learning Data Manager validation.
- Only includes games marked as ready.
- Supports human, Stockfish and imported games.
- Validates positions, legal moves and evaluations.
- Tracks original game sources and game numbers.
- Preserves compatibility with train_model.py.
- Saves datasets safely.
- Generates a detailed dataset summary.
"""

import json
import math

import numpy as np
import chess

from pathlib import Path

from encoding import encode_board, move_to_index
from data_manager import LearningDataManager


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANALYSIS_FOLDER = PROJECT_ROOT / "training" / "analysis"
DATASET_FOLDER = PROJECT_ROOT / "training" / "datasets"

OUTPUT_FILE = DATASET_FOLDER / "project_zero_dataset.npz"
SUMMARY_FILE = DATASET_FOLDER / "dataset_summary.json"


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def evaluation_to_target(evaluation):
    """Convert a White-perspective evaluation into -1 to +1."""

    evaluation = float(evaluation)

    if not math.isfinite(evaluation):
        raise ValueError("Invalid evaluation")

    return float(np.tanh(evaluation / 4.0))


# ---------------------------------------------------------
# ANALYSIS FILE LOADING
# ---------------------------------------------------------

def load_analysis_file(path):
    """Load positions from an analysis file."""

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "Analysis file must contain a JSON object"
        )

    games = data.get("games")

    if not isinstance(games, list):
        raise ValueError(
            "Analysis file has no valid games list"
        )

    return data


# ---------------------------------------------------------
# READY GAME LOOKUP
# ---------------------------------------------------------

def build_ready_game_lookup(report):
    """Find games approved by the Learning Data Manager."""

    ready_games = set()

    for game in report.get("games", []):

        if not isinstance(game, dict):
            continue

        if game.get("status") != "ready":
            continue

        key = (
            game.get("source"),
            game.get("source_file"),
            game.get("game_number")
        )

        ready_games.add(key)

    return ready_games


# ---------------------------------------------------------
# DATASET PREPARATION
# ---------------------------------------------------------

def prepare_dataset():
    """Build a dataset using only validated games."""

    DATASET_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    if not ANALYSIS_FOLDER.exists():
        print("No analysis folder found.")
        return

    # -----------------------------------------------------
    # VALIDATE LEARNING DATA
    # -----------------------------------------------------

    print("Checking learning data...")

    manager = LearningDataManager()
    report = manager.scan()

    ready_games = build_ready_game_lookup(report)

    print("Validated games:", len(ready_games))

    if not ready_games:
        print("No validated games are ready.")
        print("Existing dataset was not changed.")
        return

    # -----------------------------------------------------
    # FIND ANALYSIS FILES
    # -----------------------------------------------------

    analysis_files = sorted(
        ANALYSIS_FOLDER.glob("*_analysis.json")
    )

    if not analysis_files:
        print("No analysis files found.")
        return

    boards = []
    policy_targets = []
    value_targets = []

    fens = []
    source_files = []
    game_sources = []
    game_numbers = []

    skipped_games = 0
    skipped_positions = 0

    file_count = 0
    games_used = 0

    source_counts = {}
    game_source_counts = {}

    # -----------------------------------------------------
    # PROCESS ANALYSIS FILES
    # -----------------------------------------------------

    for path in analysis_files:

        print(f"\nLoading {path.name}")

        try:
            data = load_analysis_file(path)

        except (
            OSError,
            json.JSONDecodeError,
            ValueError
        ) as error:

            print("Skipping file:", error)
            skipped_games += 1
            continue

        source = data.get("source", "unknown")
        original_filename = data.get("source_file")

        if not isinstance(source, str):
            skipped_games += 1
            continue

        if not isinstance(original_filename, str):
            skipped_games += 1
            continue

        analysis_games = data.get("games", [])

        if not isinstance(analysis_games, list):
            skipped_games += 1
            continue

        file_count += 1

        # -------------------------------------------------
        # PROCESS INDIVIDUAL GAMES
        # -------------------------------------------------

        for analysis_game in analysis_games:

            if not isinstance(analysis_game, dict):
                skipped_games += 1
                continue

            game_number = analysis_game.get("game_number")

            if (
                not isinstance(game_number, int)
                or isinstance(game_number, bool)
                or game_number < 1
            ):
                skipped_games += 1
                continue

            game_key = (
                source,
                original_filename,
                game_number
            )

            if game_key not in ready_games:
                skipped_games += 1
                continue

            positions = analysis_game.get("positions")

            if not isinstance(positions, list):
                skipped_games += 1
                continue

            game_position_count = 0

            # ---------------------------------------------
            # PROCESS POSITIONS
            # ---------------------------------------------

            for position in positions:

                if not isinstance(position, dict):
                    skipped_positions += 1
                    continue

                try:
                    fen = position["fen"]
                    best_move_uci = position["best_move"]
                    evaluation = position["evaluation_white"]

                    if not isinstance(fen, str):
                        raise ValueError("Invalid FEN")

                    if not isinstance(best_move_uci, str):
                        raise ValueError("Invalid move")

                    board = chess.Board(fen)

                    if not board.is_valid():
                        raise ValueError("Invalid chess position")

                    move = chess.Move.from_uci(best_move_uci)

                    if move not in board.legal_moves:
                        raise ValueError("Illegal recommended move")

                    encoded_board = encode_board(board)

                    policy_index = move_to_index(move)

                    value_target = evaluation_to_target(
                        evaluation
                    )

                    # Existing training data.
                    boards.append(encoded_board)
                    policy_targets.append(policy_index)
                    value_targets.append(value_target)

                    # Position information.
                    fens.append(fen)

                    # Original game information.
                    source_files.append(original_filename)
                    game_sources.append(source)
                    game_numbers.append(game_number)

                    source_counts[source] = (
                        source_counts.get(source, 0) + 1
                    )

                    game_position_count += 1

                except (
                    KeyError,
                    ValueError,
                    TypeError,
                    IndexError
                ):

                    skipped_positions += 1
                    continue

            if game_position_count > 0:

                games_used += 1

                game_source_counts[source] = (
                    game_source_counts.get(source, 0) + 1
                )

            else:
                skipped_games += 1

    # -----------------------------------------------------
    # CHECK RESULTS
    # -----------------------------------------------------

    if not boards:

        print("\nNo valid training positions found.")
        print("Existing dataset was not changed.")
        return

    # -----------------------------------------------------
    # CREATE ARRAYS
    # -----------------------------------------------------

    boards_array = np.stack(
        boards
    ).astype(np.float32)

    policy_array = np.asarray(
        policy_targets,
        dtype=np.int64
    )

    value_array = np.asarray(
        value_targets,
        dtype=np.float32
    )

    fen_array = np.asarray(
        fens,
        dtype=str
    )

    source_file_array = np.asarray(
        source_files,
        dtype=str
    )

    game_source_array = np.asarray(
        game_sources,
        dtype=str
    )

    game_number_array = np.asarray(
        game_numbers,
        dtype=np.int64
    )

    # -----------------------------------------------------
    # SAVE DATASET SAFELY
    # -----------------------------------------------------

    temporary_dataset = OUTPUT_FILE.with_suffix(
        ".npz.tmp"
    )

    try:

        with temporary_dataset.open("wb") as file:

            np.savez_compressed(
                file,

                # Required by train_model.py.
                boards=boards_array,
                policy_targets=policy_array,
                value_targets=value_array,

                # Position information.
                fens=fen_array,

                # Original game information.
                source_files=source_file_array,
                game_sources=game_source_array,
                game_numbers=game_number_array
            )

        temporary_dataset.replace(OUTPUT_FILE)

    except OSError as error:

        if temporary_dataset.exists():
            temporary_dataset.unlink()

        print("Could not save dataset:", error)
        return

    # -----------------------------------------------------
    # CREATE SUMMARY
    # -----------------------------------------------------

    summary = {
        "project": "Project Zero",
        "dataset_version": "0.4",

        "total_positions": len(boards_array),
        "games_used": games_used,

        "analysis_files_read": file_count,

        "skipped_games": skipped_games,
        "skipped_positions": skipped_positions,

        "sources": source_counts,
        "games_by_source": game_source_counts,

        "board_shape": list(boards_array.shape),
        "policy_shape": list(policy_array.shape),
        "value_shape": list(value_array.shape),

        "metadata_fields": [
            "fens",
            "source_files",
            "game_sources",
            "game_numbers"
        ],

        "dataset_file": str(OUTPUT_FILE)
    }

    temporary_summary = SUMMARY_FILE.with_suffix(
        ".json.tmp"
    )

    try:

        with temporary_summary.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4
            )

        temporary_summary.replace(SUMMARY_FILE)

    except OSError as error:

        if temporary_summary.exists():
            temporary_summary.unlink()

        print("Could not save dataset summary:", error)
        return

    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print("\nDataset preparation complete!")

    print("Games used:", games_used)
    print("Positions:", len(boards_array))

    print("Board shape:", boards_array.shape)
    print("Policy targets:", policy_array.shape)
    print("Value targets:", value_array.shape)

    print("Skipped games:", skipped_games)
    print("Skipped positions:", skipped_positions)

    print("\nGames by source:")

    for source, count in sorted(
        game_source_counts.items()
    ):
        print(f"  {source}: {count}")

    print("\nPositions by source:")

    for source, count in sorted(
        source_counts.items()
    ):
        print(f"  {source}: {count}")

    print("\nDataset saved to:", OUTPUT_FILE)
    print("Summary saved to:", SUMMARY_FILE)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":
    prepare_dataset()

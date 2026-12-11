
"""
Project Zero - Dataset Preparation
Version: 0.2

Converts Stockfish analysis into neural network training data.

Inputs:
    training/analysis/*_analysis.json

Output:
    training/datasets/project_zero_dataset.npz
    training/datasets/dataset_summary.json

Features:
- Supports the new nested analysis format.
- Supports the older flat analysis format.
- Includes Stockfish, human, and imported games.
- Validates positions and legal moves.
- Skips incomplete or invalid entries safely.
- Creates a dataset summary.
"""

import json
import math
import numpy as np
import chess

from pathlib import Path
from encoding import encode_board, move_to_index


PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANALYSIS_FOLDER = PROJECT_ROOT / "training" / "analysis"
DATASET_FOLDER = PROJECT_ROOT / "training" / "datasets"

OUTPUT_FILE = DATASET_FOLDER / "project_zero_dataset.npz"
SUMMARY_FILE = DATASET_FOLDER / "dataset_summary.json"


def evaluation_to_target(evaluation):
    """Convert a White-perspective evaluation into a value from -1 to +1."""

    evaluation = float(evaluation)

    if not math.isfinite(evaluation):
        raise ValueError("Invalid evaluation")

    return float(np.tanh(evaluation / 4.0))


def load_analysis_file(path):
    """
    Load positions from an analysis file.

    Supports:
    1. New format:
       {
           "games": [
               {
                   "positions": [...]
               }
           ]
       }

    2. Older format:
       {
           "positions": [...]
       }
    """

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Analysis file must contain a JSON object")

    all_positions = []

    # New nested format.
    if isinstance(data.get("games"), list):
        for game in data["games"]:
            if not isinstance(game, dict):
                continue

            positions = game.get("positions", [])

            if isinstance(positions, list):
                all_positions.extend(positions)

    # Older flat format.
    elif isinstance(data.get("positions"), list):
        all_positions = data["positions"]

    else:
        raise ValueError("No valid games or positions were found")

    return all_positions


def prepare_dataset():
    """Build the complete neural network dataset."""

    DATASET_FOLDER.mkdir(parents=True, exist_ok=True)

    analysis_files = sorted(
        ANALYSIS_FOLDER.glob("*_analysis.json")
    )

    if not analysis_files:
        print("No analysis files found.")
        print("Analyse some games before preparing a dataset.")
        return

    boards = []
    policy_targets = []
    value_targets = []
    fens = []
    source_files = []

    skipped = 0
    file_count = 0
    source_counts = {}

    for path in analysis_files:
        print(f"\nLoading {path.name}")

        try:
            positions = load_analysis_file(path)
            file_count += 1

        except (OSError, json.JSONDecodeError, ValueError) as error:
            print(f"Skipping file: {error}")
            skipped += 1
            continue

        for position in positions:

            if not isinstance(position, dict):
                skipped += 1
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

                # Only learn from legal recommended moves.
                if move not in board.legal_moves:
                    skipped += 1
                    continue

                encoded_board = encode_board(board)
                policy_index = move_to_index(move)
                value_target = evaluation_to_target(evaluation)

                # Determine the source of the original game.
                source = position.get("source", "unknown")

                if not isinstance(source, str):
                    source = "unknown"

                boards.append(encoded_board)
                policy_targets.append(policy_index)
                value_targets.append(value_target)
                fens.append(fen)
                source_files.append(path.name)

                source_counts[source] = (
                    source_counts.get(source, 0) + 1
                )

            except (
                KeyError,
                ValueError,
                TypeError,
                IndexError
            ):
                skipped += 1
                continue

    if not boards:
        print("\nNo valid training positions were found.")
        print("The dataset was not changed.")
        return

    boards_array = np.stack(boards).astype(np.float32)

    policy_array = np.asarray(
        policy_targets,
        dtype=np.int64
    )

    value_array = np.asarray(
        value_targets,
        dtype=np.float32
    )

    fen_array = np.asarray(fens, dtype=str)
    source_array = np.asarray(source_files, dtype=str)

    np.savez_compressed(
        OUTPUT_FILE,
        boards=boards_array,
        policy_targets=policy_array,
        value_targets=value_array,
        fens=fen_array,
        source_files=source_array
    )

    summary = {
        "project": "Project Zero",
        "dataset_version": "0.2",
        "total_positions": len(boards_array),
        "analysis_files_read": file_count,
        "skipped_entries": skipped,
        "sources": source_counts,
        "board_shape": list(boards_array.shape),
        "policy_shape": list(policy_array.shape),
        "value_shape": list(value_array.shape),
        "dataset_file": str(OUTPUT_FILE)
    }

    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nDataset preparation complete!")
    print("Positions:", len(boards_array))
    print("Board shape:", boards_array.shape)
    print("Policy targets:", policy_array.shape)
    print("Value targets:", value_array.shape)
    print("Skipped entries:", skipped)

    print("\nPositions by source:")

    for source, count in sorted(source_counts.items()):
        print(f"  {source}: {count}")

    print("\nDataset saved to:", OUTPUT_FILE)
    print("Summary saved to:", SUMMARY_FILE)


if __name__ == "__main__":
    prepare_dataset()

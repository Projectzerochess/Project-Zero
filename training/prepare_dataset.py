
"""
Project Zero - Dataset Preparation
Version: 0.1

Converts Stockfish analysis into neural network training data.

Inputs:
    training/analysis/*.json

Output:
    training/datasets/project_zero_dataset.npz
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


def evaluation_to_target(evaluation):
    """
    Convert Stockfish's evaluation into a value between -1 and +1.

    Positive values favour White.
    Negative values favour Black.
    """

    evaluation = float(evaluation)

    if not math.isfinite(evaluation):
        raise ValueError("Invalid evaluation")

    # Smoothly compress large evaluations into the network's range.
    return float(np.tanh(evaluation / 4.0))


def load_analysis_file(path):
    """Load and validate one Stockfish analysis file."""

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    positions = data.get("positions", [])

    if not isinstance(positions, list):
        raise ValueError("Positions must be a list")

    return positions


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

    for path in analysis_files:
        print(f"Loading {path.name}")

        try:
            positions = load_analysis_file(path)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            print(f"Skipping file: {error}")
            skipped += 1
            continue

        for position in positions:
            try:
                fen = position["fen"]
                best_move_uci = position["best_move"]
                evaluation = position["evaluation_white"]

                board = chess.Board(fen)

                move = chess.Move.from_uci(best_move_uci)

                # Only learn from valid legal moves.
                if move not in board.legal_moves:
                    skipped += 1
                    continue

                encoded_board = encode_board(board)
                policy_index = move_to_index(move)
                value_target = evaluation_to_target(evaluation)

                boards.append(encoded_board)
                policy_targets.append(policy_index)
                value_targets.append(value_target)
                fens.append(fen)
                source_files.append(path.name)

            except (
                KeyError,
                ValueError,
                TypeError,
                IndexError
            ):
                skipped += 1
                continue

    if not boards:
        print("No valid training positions were found.")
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

    print("\nDataset preparation complete!")
    print("Positions:", len(boards_array))
    print("Board shape:", boards_array.shape)
    print("Policy targets:", policy_array.shape)
    print("Value targets:", value_array.shape)
    print("Skipped entries:", skipped)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    prepare_dataset()

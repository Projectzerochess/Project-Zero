
"""
Project Zero - Dataset Validator
Version: 0.1

Features:
- Validates generated neural network datasets
- Checks board tensor dimensions
- Checks policy targets
- Checks value targets
- Detects invalid numerical values
- Validates metadata array lengths
- Validates source game information
- Validates recorded FEN positions
- Detects empty datasets
- Saves a validation report
- Does not modify the original dataset
"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import chess
import numpy as np


# ---------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

DATASET_FILE = (
    PROJECT_FOLDER
    / "training"
    / "datasets"
    / "project_zero_dataset.npz"
)

REPORT_FILE = (
    PROJECT_FOLDER
    / "training"
    / "dataset_validation_report.json"
)

EXPECTED_BOARD_SHAPE = (18, 8, 8)
POLICY_SIZE = 64 * 64 * 5

VALID_SOURCES = {
    "human",
    "stockfish",
    "imported"
}

REQUIRED_ARRAYS = (
    "boards",
    "policy_targets",
    "value_targets",
    "game_sources",
    "game_numbers",
    "source_files",
    "fens"
)


# ---------------------------------------------------------
# DATASET VALIDATOR
# ---------------------------------------------------------

class DatasetValidator:

    def __init__(self, dataset_path=DATASET_FILE):

        self.dataset_path = Path(dataset_path)
        self.report_file = REPORT_FILE

        self.errors = []
        self.warnings = []

        self.report = None

    # -----------------------------------------------------
    # ERROR AND WARNING HELPERS
    # -----------------------------------------------------

    def add_error(self, message):

        self.errors.append(str(message))

    def add_warning(self, message):

        self.warnings.append(str(message))

    # -----------------------------------------------------
    # LOAD DATASET
    # -----------------------------------------------------

    def load_dataset(self):

        if not self.dataset_path.exists():

            self.add_error(
                f"Dataset file does not exist: {self.dataset_path}"
            )

            return None

        try:

            with np.load(
                self.dataset_path,
                allow_pickle=False
            ) as data:

                dataset = {
                    name: data[name].copy()
                    for name in data.files
                }

            return dataset

        except (OSError, ValueError, EOFError) as error:

            self.add_error(
                f"Could not load dataset: {error}"
            )

            return None

    # -----------------------------------------------------
    # CHECK REQUIRED ARRAYS
    # -----------------------------------------------------

    def validate_required_arrays(self, dataset):

        missing = [
            name
            for name in REQUIRED_ARRAYS
            if name not in dataset
        ]

        if missing:

            self.add_error(
                "Missing required arrays: "
                + ", ".join(missing)
            )

            return False

        return True

    # -----------------------------------------------------
    # CHECK ARRAY LENGTHS
    # -----------------------------------------------------

    def validate_array_lengths(self, dataset):

        boards = dataset["boards"]

        if boards.ndim == 0:

            self.add_error("Boards array has no dimensions")
            return False

        position_count = len(boards)

        if position_count == 0:

            self.add_error("Dataset contains no positions")
            return False

        for name in REQUIRED_ARRAYS:

            array = dataset[name]

            if array.ndim == 0:

                self.add_error(
                    f"{name} is not a valid array"
                )

                continue

            if len(array) != position_count:

                self.add_error(
                    f"{name} contains {len(array)} entries; "
                    f"expected {position_count}"
                )

        return position_count

    # -----------------------------------------------------
    # VALIDATE BOARD DATA
    # -----------------------------------------------------

    def validate_boards(self, boards):

        if boards.ndim != 4:

            self.add_error(
                "Boards must have four dimensions: "
                "(positions, 18, 8, 8)"
            )

            return

        if tuple(boards.shape[1:]) != EXPECTED_BOARD_SHAPE:

            self.add_error(
                f"Incorrect board shape: {boards.shape[1:]}; "
                f"expected {EXPECTED_BOARD_SHAPE}"
            )

            return

        if not np.issubdtype(boards.dtype, np.number):

            self.add_error(
                "Boards array must contain numerical data"
            )

            return

        if not np.isfinite(boards).all():

            self.add_error(
                "Boards array contains NaN or infinite values"
            )

            return

        if np.any(boards < 0) or np.any(boards > 1):

            self.add_error(
                "Board encoding contains values outside 0 to 1"
            )

    # -----------------------------------------------------
    # VALIDATE POLICY TARGETS
    # -----------------------------------------------------

    def validate_policy_targets(self, targets):

        if targets.ndim != 1:

            self.add_error(
                "Policy targets must be a one-dimensional array"
            )

            return

        if not np.issubdtype(targets.dtype, np.integer):

            self.add_error(
                "Policy targets must contain integer move indices"
            )

            return

        if np.any(targets < 0) or np.any(targets >= POLICY_SIZE):

            self.add_error(
                f"Policy targets must be between 0 and {POLICY_SIZE - 1}"
            )

    # -----------------------------------------------------
    # VALIDATE VALUE TARGETS
    # -----------------------------------------------------

    def validate_value_targets(self, targets):

        if targets.ndim != 1:

            self.add_error(
                "Value targets must be a one-dimensional array"
            )

            return

        if not np.issubdtype(targets.dtype, np.number):

            self.add_error(
                "Value targets must contain numerical values"
            )

            return

        if not np.isfinite(targets).all():

            self.add_error(
                "Value targets contain NaN or infinite values"
            )

            return

        if np.any(targets < -1) or np.any(targets > 1):

            self.add_error(
                "Value targets must be between -1 and 1"
            )

    # -----------------------------------------------------
    # VALIDATE GAME SOURCES
    # -----------------------------------------------------

    def validate_game_sources(self, sources):

        if sources.ndim != 1:

            self.add_error(
                "Game sources must be a one-dimensional array"
            )

            return

        for index, source in enumerate(sources):

            if not isinstance(source, (str, np.str_)):

                self.add_error(
                    f"Game source at position {index} is invalid"
                )

                continue

            if str(source) not in VALID_SOURCES:

                self.add_error(
                    f"Unknown game source at position {index}: "
                    f"{source}"
                )

    # -----------------------------------------------------
    # VALIDATE GAME NUMBERS
    # -----------------------------------------------------

    def validate_game_numbers(self, numbers):

        if numbers.ndim != 1:

            self.add_error(
                "Game numbers must be a one-dimensional array"
            )

            return

        if not np.issubdtype(numbers.dtype, np.integer):

            self.add_error(
                "Game numbers must contain integers"
            )

            return

        if np.any(numbers < 1):

            self.add_error(
                "Game numbers must be positive"
            )

    # -----------------------------------------------------
    # VALIDATE SOURCE FILES
    # -----------------------------------------------------

    def validate_source_files(self, files):

        if files.ndim != 1:

            self.add_error(
                "Source files must be a one-dimensional array"
            )

            return

        for index, filename in enumerate(files):

            if not isinstance(filename, (str, np.str_)):

                self.add_error(
                    f"Source filename at position {index} is invalid"
                )

                continue

            if not str(filename).strip():

                self.add_error(
                    f"Source filename at position {index} is empty"
                )

    # -----------------------------------------------------
    # VALIDATE FENS
    # -----------------------------------------------------

    def validate_fens(self, fens):

        if fens.ndim != 1:

            self.add_error(
                "FEN metadata must be a one-dimensional array"
            )

            return

        invalid_count = 0

        for index, fen in enumerate(fens):

            if not isinstance(fen, (str, np.str_)):

                invalid_count += 1
                continue

            try:

                board = chess.Board(str(fen))

                if not board.is_valid():
                    invalid_count += 1

            except (ValueError, TypeError):
                invalid_count += 1

        if invalid_count:

            self.add_error(
                f"{invalid_count} positions contain invalid FEN data"
            )

    # -----------------------------------------------------
    # RUN VALIDATION
    # -----------------------------------------------------

    def validate(self):

        self.errors = []
        self.warnings = []

        dataset = self.load_dataset()

        if dataset is not None:

            required_valid = self.validate_required_arrays(
                dataset
            )

            if required_valid:

                position_count = self.validate_array_lengths(
                    dataset
                )

                if position_count is not False:

                    self.validate_boards(
                        dataset["boards"]
                    )

                    self.validate_policy_targets(
                        dataset["policy_targets"]
                    )

                    self.validate_value_targets(
                        dataset["value_targets"]
                    )

                    self.validate_game_sources(
                        dataset["game_sources"]
                    )

                    self.validate_game_numbers(
                        dataset["game_numbers"]
                    )

                    self.validate_source_files(
                        dataset["source_files"]
                    )

                    self.validate_fens(
                        dataset["fens"]
                    )

        valid = len(self.errors) == 0

        self.report = {
            "project": "Project Zero",
            "validator_version": "0.1",
            "validation_time": datetime.now(
                timezone.utc
            ).isoformat(),
            "dataset_file": str(self.dataset_path),
            "valid": valid,
            "summary": {
                "positions": (
                    len(dataset["boards"])
                    if dataset is not None
                    and "boards" in dataset
                    and dataset["boards"].ndim > 0
                    else 0
                ),
                "errors": len(self.errors),
                "warnings": len(self.warnings)
            },
            "errors": self.errors,
            "warnings": self.warnings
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
            self.validate()

        print()
        print("=" * 55)
        print("PROJECT ZERO - DATASET VALIDATION")
        print("=" * 55)

        status = (
            "VALID"
            if self.report["valid"]
            else "INVALID"
        )

        print(f"Dataset status: {status}")

        summary = self.report["summary"]

        print(f"Positions: {summary['positions']}")
        print(f"Errors: {summary['errors']}")
        print(f"Warnings: {summary['warnings']}")

        if self.errors:

            print()
            print("ERRORS")

            for error in self.errors:
                print(f"- {error}")

        if self.warnings:

            print()
            print("WARNINGS")

            for warning in self.warnings:
                print(f"- {warning}")

        print()
        print(f"Report saved to: {self.report_file}")
        print("=" * 55)


# ---------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Project Zero Dataset Validator"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_FILE,
        help="Path to the dataset NPZ file"
    )

    args = parser.parse_args()

    validator = DatasetValidator(
        dataset_path=args.dataset
    )

    report = validator.validate()

    validator.display_report()

    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

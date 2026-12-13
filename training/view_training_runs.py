
"""
Project Zero - Training Run Viewer
Version: 0.1

Displays and compares previous neural network training runs.

Features:
- Lists all training runs
- Shows completed and interrupted runs
- Displays training run IDs
- Shows start and completion timestamps
- Displays best validation losses
- Displays final training and validation losses
- Inspects individual epoch results
- Identifies the best completed training run
- Provides a simple command-line interface
"""

import argparse
import json

from pathlib import Path


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RUN_HISTORY_FILE = (
    PROJECT_ROOT
    / "training"
    / "checkpoints"
    / "training_runs.json"
)


# ---------------------------------------------------------
# TRAINING RUN VIEWER
# ---------------------------------------------------------

class TrainingRunViewer:

    def __init__(self, history_path=RUN_HISTORY_FILE):

        self.history_path = Path(history_path)

        self.data = self.load_history()

    # -----------------------------------------------------
    # LOAD HISTORY
    # -----------------------------------------------------

    def load_history(self):

        if not self.history_path.exists():

            return {
                "project": "Project Zero",
                "runs": []
            }

        try:

            with open(
                self.history_path,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            if not isinstance(data, dict):

                raise ValueError(
                    "Training history must be a JSON object."
                )

            if not isinstance(data.get("runs"), list):

                raise ValueError(
                    "Training history contains an invalid runs list."
                )

            return data

        except (json.JSONDecodeError, OSError) as error:

            raise RuntimeError(
                f"Could not load training history: {error}"
            ) from error

    # -----------------------------------------------------
    # GET RUNS
    # -----------------------------------------------------

    def get_runs(self):

        return self.data["runs"]

    # -----------------------------------------------------
    # FIND RUN
    # -----------------------------------------------------

    def find_run(self, run_id):

        for run in self.get_runs():

            if run.get("run_id") == run_id:

                return run

        return None

    # -----------------------------------------------------
    # FORMAT LOSS
    # -----------------------------------------------------

    @staticmethod
    def format_loss(value):

        if value is None:

            return "N/A"

        try:

            return f"{float(value):.6f}"

        except (TypeError, ValueError):

            return "Invalid"

    # -----------------------------------------------------
    # DISPLAY SUMMARY
    # -----------------------------------------------------

    def display_summary(self):

        runs = self.get_runs()

        completed = sum(
            run.get("status") == "completed"
            for run in runs
        )

        interrupted = sum(
            run.get("status") == "interrupted"
            for run in runs
        )

        running = sum(
            run.get("status") == "running"
            for run in runs
        )

        print("\n" + "=" * 60)
        print("PROJECT ZERO - TRAINING RUN SUMMARY")
        print("=" * 60)

        print("Total runs:", len(runs))
        print("Completed runs:", completed)
        print("Interrupted runs:", interrupted)
        print("Currently running:", running)

        print("=" * 60)

    # -----------------------------------------------------
    # DISPLAY ALL RUNS
    # -----------------------------------------------------

    def display_runs(self):

        runs = self.get_runs()

        self.display_summary()

        if not runs:

            print("\nNo training runs have been recorded yet.")

            return

        print("\nTRAINING RUNS")
        print("-" * 60)

        for index, run in enumerate(runs, start=1):

            print(f"\nRun #{index}")

            print(
                "ID:",
                run.get("run_id", "Unknown")
            )

            print(
                "Status:",
                run.get("status", "Unknown").upper()
            )

            print(
                "Started:",
                run.get("started_at", "Unknown")
            )

            print(
                "Completed:",
                run.get("completed_at") or "Not completed"
            )

            print(
                "Epochs completed:",
                run.get("epochs_completed", 0)
            )

            print(
                "Best validation loss:",
                self.format_loss(
                    run.get("best_validation_loss")
                )
            )

            print("-" * 60)

    # -----------------------------------------------------
    # DISPLAY INDIVIDUAL RUN
    # -----------------------------------------------------

    def display_run(self, run_id):

        run = self.find_run(run_id)

        if run is None:

            print("\nTraining run not found.")

            return

        print("\n" + "=" * 60)
        print("TRAINING RUN DETAILS")
        print("=" * 60)

        print("Run ID:", run.get("run_id"))
        print("Status:", run.get("status", "Unknown").upper())

        print("Started:", run.get("started_at"))
        print("Completed:", run.get("completed_at") or "Not completed")

        print(
            "Starting epoch:",
            run.get("starting_epoch", 1)
        )

        print(
            "Target final epoch:",
            run.get("target_final_epoch", "Unknown")
        )

        print(
            "Epochs completed:",
            run.get("epochs_completed", 0)
        )

        print(
            "Dataset size:",
            run.get("dataset_size", "Unknown")
        )

        print(
            "Device:",
            run.get("device", "Unknown")
        )

        print(
            "Batch size:",
            run.get("batch_size", "Unknown")
        )

        print(
            "Learning rate:",
            run.get("learning_rate", "Unknown")
        )

        print(
            "Final training loss:",
            self.format_loss(
                run.get("final_training_loss")
            )
        )

        print(
            "Final validation loss:",
            self.format_loss(
                run.get("final_validation_loss")
            )
        )

        print(
            "Best validation loss:",
            self.format_loss(
                run.get("best_validation_loss")
            )
        )

        if run.get("interruption_reason"):

            print(
                "Interruption reason:",
                run["interruption_reason"]
            )

        # ---------------------------------------------
        # EPOCH HISTORY
        # ---------------------------------------------

        print("\nEPOCH RESULTS")
        print("-" * 60)

        epoch_records = run.get("epochs", [])

        if not epoch_records:

            print("No epoch records available.")

        else:

            print(
                f"{'Epoch':<10}"
                f"{'Training Loss':<22}"
                f"{'Validation Loss':<22}"
            )

            print("-" * 60)

            for record in epoch_records:

                epoch = record.get("epoch", "?")

                training_loss = self.format_loss(
                    record.get("training_loss")
                )

                validation_loss = self.format_loss(
                    record.get("validation_loss")
                )

                print(
                    f"{str(epoch):<10}"
                    f"{training_loss:<22}"
                    f"{validation_loss:<22}"
                )

        print("=" * 60)

    # -----------------------------------------------------
    # BEST COMPLETED RUN
    # -----------------------------------------------------

    def display_best_run(self):

        completed_runs = [
            run
            for run in self.get_runs()
            if (
                run.get("status") == "completed"
                and run.get("best_validation_loss") is not None
            )
        ]

        if not completed_runs:

            print(
                "\nNo completed training runs with "
                "validation results are available."
            )

            return

        best_run = min(
            completed_runs,
            key=lambda run: float(
                run["best_validation_loss"]
            )
        )

        print("\n" + "=" * 60)
        print("BEST COMPLETED TRAINING RUN")
        print("=" * 60)

        print("Run ID:", best_run.get("run_id"))

        print(
            "Best validation loss:",
            self.format_loss(
                best_run.get("best_validation_loss")
            )
        )

        print(
            "Final training loss:",
            self.format_loss(
                best_run.get("final_training_loss")
            )
        )

        print(
            "Final validation loss:",
            self.format_loss(
                best_run.get("final_validation_loss")
            )
        )

        print(
            "Epochs completed:",
            best_run.get("epochs_completed", 0)
        )

        print("=" * 60)

    # -----------------------------------------------------
    # COMPARE RUNS
    # -----------------------------------------------------

    def compare_runs(self):

        runs = [
            run
            for run in self.get_runs()
            if run.get("best_validation_loss") is not None
        ]

        if not runs:

            print("\nNo training results available to compare.")

            return

        runs.sort(
            key=lambda run: float(
                run["best_validation_loss"]
            )
        )

        print("\n" + "=" * 75)
        print("TRAINING RUN COMPARISON")
        print("=" * 75)

        print(
            f"{'Rank':<8}"
            f"{'Run ID':<25}"
            f"{'Status':<16}"
            f"{'Best Validation Loss':<22}"
        )

        print("-" * 75)

        for rank, run in enumerate(runs, start=1):

            run_id = run.get("run_id", "Unknown")

            status = run.get("status", "Unknown")

            loss = self.format_loss(
                run.get("best_validation_loss")
            )

            print(
                f"{rank:<8}"
                f"{run_id:<25}"
                f"{status:<16}"
                f"{loss:<22}"
            )

        print("=" * 75)


# ---------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="View Project Zero training runs."
    )

    parser.add_argument(
        "--history",
        type=Path,
        default=RUN_HISTORY_FILE,
        help="Path to training_runs.json."
    )

    parser.add_argument(
        "--run",
        type=str,
        help="Display details for a specific run ID."
    )

    parser.add_argument(
        "--best",
        action="store_true",
        help="Display the best completed training run."
    )

    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare all training runs."
    )

    args = parser.parse_args()

    try:

        viewer = TrainingRunViewer(
            history_path=args.history
        )

        if args.run:

            viewer.display_run(args.run)

        elif args.best:

            viewer.display_best_run()

        elif args.compare:

            viewer.compare_runs()

        else:

            viewer.display_runs()

    except (RuntimeError, ValueError) as error:

        parser.error(str(error))


if __name__ == "__main__":
    main()

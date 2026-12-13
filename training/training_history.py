
"""
Project Zero - Training History Manager
Version: 0.1

Keeps a permanent record of training runs.

Features:
- Records completed or failed training runs
- Stores dates, dataset sizes and training metrics
- Tracks candidate model and checkpoint paths
- Preserves previous training records
- Finds the best run by validation loss
- Saves history safely using atomic file replacement
- Provides a command-line history summary
"""

import argparse
import json
import math
import threading

from datetime import datetime, timezone
from pathlib import Path


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

HISTORY_FILE = (
    PROJECT_ROOT / "training" / "training_runs.json"
)


# --------------------------------------------------
# TRAINING HISTORY MANAGER
# --------------------------------------------------

class TrainingHistoryManager:

    def __init__(self, history_file=HISTORY_FILE):

        self.history_file = Path(history_file)
        self.lock = threading.Lock()

        self.history_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------------
    # GENERAL HELPERS
    # --------------------------------------------------

    @staticmethod
    def current_time():

        return datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")

    @staticmethod
    def create_run_id():

        return datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

    @staticmethod
    def validate_number(value, field_name):

        if value is None:
            return None

        if isinstance(value, bool):
            raise ValueError(
                f"{field_name} must be a number."
            )

        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{field_name} must be a number."
            )

        if not math.isfinite(number):
            raise ValueError(
                f"{field_name} must be finite."
            )

        return number

    # --------------------------------------------------
    # LOAD HISTORY
    # --------------------------------------------------

    def load_history(self):

        if not self.history_file.exists():

            return {
                "project": "Project Zero",
                "version": "0.1",
                "runs": []
            }

        try:

            with self.history_file.open(
                "r",
                encoding="utf-8"
            ) as file:

                history = json.load(file)

        except (OSError, json.JSONDecodeError) as error:

            raise ValueError(
                f"Could not read training history: {error}"
            )

        if not isinstance(history, dict):

            raise ValueError(
                "Training history has an invalid format."
            )

        if not isinstance(
            history.get("runs"),
            list
        ):

            raise ValueError(
                "Training history is missing its runs list."
            )

        return history

    # --------------------------------------------------
    # SAVE HISTORY
    # --------------------------------------------------

    def save_history(self, history):

        temporary_file = self.history_file.with_suffix(
            self.history_file.suffix + ".tmp"
        )

        try:

            with temporary_file.open(
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    history,
                    file,
                    indent=4,
                    allow_nan=False
                )

                file.flush()

            temporary_file.replace(
                self.history_file
            )

        except OSError:

            if temporary_file.exists():
                temporary_file.unlink()

            raise

    # --------------------------------------------------
    # RECORD A TRAINING RUN
    # --------------------------------------------------

    def record_run(
        self,
        status,
        epochs_completed=0,
        dataset_size=0,
        best_validation_loss=None,
        final_training_loss=None,
        final_validation_loss=None,
        candidate_model=None,
        checkpoint=None,
        started_at=None,
        notes=""
    ):

        if status not in ("completed", "failed"):

            raise ValueError(
                "Status must be 'completed' or 'failed'."
            )

        if isinstance(epochs_completed, bool):
            raise ValueError(
                "Epoch count must be an integer."
            )

        if isinstance(dataset_size, bool):
            raise ValueError(
                "Dataset size must be an integer."
            )

        if not isinstance(epochs_completed, int) or epochs_completed < 0:
            raise ValueError(
                "Epoch count must be a non-negative integer."
            )

        if not isinstance(dataset_size, int) or dataset_size < 0:
            raise ValueError(
                "Dataset size must be a non-negative integer."
            )

        best_validation_loss = self.validate_number(
            best_validation_loss,
            "Best validation loss"
        )

        final_training_loss = self.validate_number(
            final_training_loss,
            "Final training loss"
        )

        final_validation_loss = self.validate_number(
            final_validation_loss,
            "Final validation loss"
        )

        if not isinstance(notes, str):
            raise ValueError(
                "Notes must be text."
            )

        run = {
            "run_id": self.create_run_id(),
            "started_at": started_at or self.current_time(),
            "completed_at": self.current_time(),
            "status": status,
            "epochs_completed": epochs_completed,
            "dataset_size": dataset_size,
            "best_validation_loss": best_validation_loss,
            "final_training_loss": final_training_loss,
            "final_validation_loss": final_validation_loss,
            "candidate_model": candidate_model,
            "checkpoint": checkpoint,
            "notes": notes
        }

        with self.lock:

            history = self.load_history()

            history["project"] = "Project Zero"
            history["version"] = "0.1"

            history["runs"].append(run)

            self.save_history(history)

        return run

    # --------------------------------------------------
    # GET TRAINING RUNS
    # --------------------------------------------------

    def get_runs(self):

        with self.lock:

            history = self.load_history()

            return list(
                reversed(history["runs"])
            )

    # --------------------------------------------------
    # FIND BEST TRAINING RUN
    # --------------------------------------------------

    def get_best_run(self):

        runs = self.get_runs()

        successful_runs = [
            run for run in runs
            if (
                run.get("status") == "completed"
                and isinstance(
                    run.get("best_validation_loss"),
                    (int, float)
                )
                and math.isfinite(
                    run["best_validation_loss"]
                )
            )
        ]

        if not successful_runs:
            return None

        return min(
            successful_runs,
            key=lambda run: run["best_validation_loss"]
        )

    # --------------------------------------------------
    # DISPLAY HISTORY
    # --------------------------------------------------

    def display_history(self):

        runs = self.get_runs()

        print("\n================================")
        print(" PROJECT ZERO - TRAINING HISTORY")
        print("================================\n")

        if not runs:

            print("No training runs have been recorded.")
            return

        for run in runs:

            print(f"Run ID: {run.get('run_id')}")
            print(f"Status: {run.get('status')}")
            print(f"Completed: {run.get('completed_at')}")
            print(f"Epochs: {run.get('epochs_completed')}")
            print(f"Dataset size: {run.get('dataset_size')}")

            print(
                "Best validation loss: "
                f"{run.get('best_validation_loss')}"
            )

            print(
                "Final training loss: "
                f"{run.get('final_training_loss')}"
            )

            print(
                "Final validation loss: "
                f"{run.get('final_validation_loss')}"
            )

            print("-" * 40)

        best = self.get_best_run()

        if best:

            print("\nBEST TRAINING RUN")
            print(f"Run ID: {best['run_id']}")
            print(
                "Best validation loss: "
                f"{best['best_validation_loss']}"
            )

    # --------------------------------------------------
    # HISTORY INFORMATION
    # --------------------------------------------------

    def get_information(self):

        runs = self.get_runs()

        completed = [
            run for run in runs
            if run.get("status") == "completed"
        ]

        failed = [
            run for run in runs
            if run.get("status") == "failed"
        ]

        return {
            "total_runs": len(runs),
            "completed_runs": len(completed),
            "failed_runs": len(failed),
            "best_run": self.get_best_run()
        }


# --------------------------------------------------
# COMMAND LINE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Project Zero Training History"
    )

    parser.add_argument(
        "command",
        nargs="?",
        choices=["history", "best", "status"],
        default="history"
    )

    args = parser.parse_args()

    manager = TrainingHistoryManager()

    if args.command == "history":

        manager.display_history()

    elif args.command == "best":

        best = manager.get_best_run()

        if best is None:
            print("No successful training runs found.")
        else:
            print(json.dumps(best, indent=4))

    elif args.command == "status":

        print(
            json.dumps(
                manager.get_information(),
                indent=4
            )
        )


if __name__ == "__main__":
    main()

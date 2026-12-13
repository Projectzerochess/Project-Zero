
"""
Project Zero - Training Run Tracker
Version: 0.2

Tracks individual neural network training runs.

Features:
- Unique training run IDs
- Start and completion timestamps
- Epoch-by-epoch loss tracking
- Sequential epoch validation
- Supports resumed training sessions
- Prevents duplicate or skipped epochs
- Enforces planned epoch counts
- Best validation loss tracking
- Final training and validation losses
- Completed and interrupted run statuses
- Automatic JSON saving
- Atomic file updates
- Detects unfinished runs when a new run starts
- Returns protected copies of run history
"""

import copy
import json
import math
import os
import uuid

from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

CHECKPOINT_FOLDER = PROJECT_FOLDER / "training" / "checkpoints"

RUN_HISTORY_FILE = CHECKPOINT_FOLDER / "training_runs.json"


# ---------------------------------------------------------
# VERSION
# ---------------------------------------------------------

TRACKER_VERSION = "0.2"


# ---------------------------------------------------------
# TRAINING RUN TRACKER
# ---------------------------------------------------------

class TrainingRunTracker:

    def __init__(self, history_path=RUN_HISTORY_FILE):

        self.history_path = Path(history_path)

        self.history_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.data = self.load_history()

        self.current_run = None

    # -----------------------------------------------------
    # TIME
    # -----------------------------------------------------

    @staticmethod
    def get_timestamp():

        return datetime.now(
            timezone.utc
        ).isoformat()

    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    @staticmethod
    def validate_loss(value, name):

        try:
            value = float(value)

        except (TypeError, ValueError):

            raise ValueError(
                f"{name} must be a valid number."
            )

        if not math.isfinite(value):

            raise ValueError(
                f"{name} must be finite."
            )

        return value

    @staticmethod
    def validate_positive_integer(value, name):

        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 1
        ):

            raise ValueError(
                f"{name} must be a positive integer."
            )

        return value

    # -----------------------------------------------------
    # LOAD HISTORY
    # -----------------------------------------------------

    def load_history(self):

        if not self.history_path.exists():

            return {
                "project": "Project Zero",
                "tracker_version": TRACKER_VERSION,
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
                    "Training run history must be a JSON object."
                )

            if not isinstance(data.get("runs"), list):

                raise ValueError(
                    "Training run history has an invalid runs list."
                )

            data["project"] = "Project Zero"
            data["tracker_version"] = TRACKER_VERSION

            return data

        except (json.JSONDecodeError, OSError) as error:

            raise RuntimeError(
                f"Could not load training run history: {error}"
            ) from error

    # -----------------------------------------------------
    # SAVE HISTORY
    # -----------------------------------------------------

    def save_history(self):

        self.history_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_file = self.history_path.with_name(
            self.history_path.name + ".tmp"
        )

        try:

            with open(
                temporary_file,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    self.data,
                    file,
                    indent=4,
                    allow_nan=False
                )

                file.flush()
                os.fsync(file.fileno())

            temporary_file.replace(
                self.history_path
            )

        except Exception:

            if temporary_file.exists():

                temporary_file.unlink()

            raise

    # -----------------------------------------------------
    # FIND RUN
    # -----------------------------------------------------

    def find_run(self, run_id):

        for run in self.data["runs"]:

            if run.get("run_id") == run_id:

                return run

        return None

    # -----------------------------------------------------
    # START RUN
    # -----------------------------------------------------

    def start_run(self, planned_epochs=None):

        if self.current_run is not None:

            raise RuntimeError(
                "This tracker already has an active run."
            )

        if planned_epochs is not None:

            self.validate_positive_integer(
                planned_epochs,
                "Planned epochs"
            )

        # Mark unfinished runs from previous sessions.

        for run in self.data["runs"]:

            if run.get("status") == "running":

                run["status"] = "interrupted"

                run["completed_at"] = self.get_timestamp()

                run["interruption_reason"] = (
                    "The previous training session ended "
                    "without completing this run."
                )

        timestamp = self.get_timestamp()

        run_id = (
            datetime.now(timezone.utc).strftime(
                "%Y%m%d_%H%M%S"
            )
            + "_"
            + uuid.uuid4().hex[:8]
        )

        run = {
            "run_id": run_id,
            "status": "running",
            "started_at": timestamp,
            "completed_at": None,
            "planned_epochs": planned_epochs,
            "starting_epoch": 1,
            "epochs_completed": 0,
            "final_training_loss": None,
            "final_validation_loss": None,
            "best_validation_loss": None,
            "interruption_reason": None,
            "epochs": []
        }

        self.data["runs"].append(run)

        self.current_run = run

        self.save_history()

        return run_id

    # -----------------------------------------------------
    # RECORD EPOCH
    # -----------------------------------------------------

    def record_epoch(
        self,
        epoch,
        training_loss,
        validation_loss
    ):

        if self.current_run is None:

            raise RuntimeError(
                "No active training run."
            )

        self.validate_positive_integer(
            epoch,
            "Epoch"
        )

        training_loss = self.validate_loss(
            training_loss,
            "Training loss"
        )

        validation_loss = self.validate_loss(
            validation_loss,
            "Validation loss"
        )

        run = self.current_run

        recorded_epochs = run.get("epochs", [])

        starting_epoch = run.get(
            "starting_epoch",
            1
        )

        expected_epoch = (
            starting_epoch + len(recorded_epochs)
        )

        # ---------------------------------------------
        # SEQUENTIAL EPOCH VALIDATION
        # ---------------------------------------------

        if epoch != expected_epoch:

            raise ValueError(
                f"Unexpected epoch number: {epoch}. "
                f"The next expected epoch is {expected_epoch}."
            )

        # ---------------------------------------------
        # PLANNED EPOCH VALIDATION
        # ---------------------------------------------

        planned_epochs = run.get("planned_epochs")

        if (
            planned_epochs is not None
            and len(recorded_epochs) >= planned_epochs
        ):

            raise ValueError(
                "This run has already recorded all planned epochs."
            )

        # ---------------------------------------------
        # CREATE EPOCH RECORD
        # ---------------------------------------------

        epoch_record = {
            "epoch": epoch,
            "training_loss": training_loss,
            "validation_loss": validation_loss,
            "timestamp": self.get_timestamp()
        }

        run["epochs"].append(epoch_record)

        run["epochs_completed"] = len(
            run["epochs"]
        )

        run["final_training_loss"] = training_loss

        run["final_validation_loss"] = validation_loss

        if (
            run["best_validation_loss"] is None
            or validation_loss < run["best_validation_loss"]
        ):

            run["best_validation_loss"] = validation_loss

        self.save_history()

    # -----------------------------------------------------
    # COMPLETE RUN
    # -----------------------------------------------------

    def complete_run(self):

        if self.current_run is None:

            raise RuntimeError(
                "No active training run."
            )

        run = self.current_run

        planned_epochs = run.get("planned_epochs")

        completed_epochs = run.get(
            "epochs_completed",
            0
        )

        if (
            planned_epochs is not None
            and completed_epochs != planned_epochs
        ):

            raise RuntimeError(
                "Cannot complete training run. "
                f"Expected {planned_epochs} epochs, "
                f"but only {completed_epochs} were recorded."
            )

        if completed_epochs < 1:

            raise RuntimeError(
                "Cannot complete a training run without "
                "recording at least one epoch."
            )

        run["status"] = "completed"

        run["completed_at"] = self.get_timestamp()

        self.save_history()

        self.current_run = None

    # -----------------------------------------------------
    # INTERRUPT RUN
    # -----------------------------------------------------

    def interrupt_run(self, reason="Training interrupted."):

        if self.current_run is None:

            return

        run = self.current_run

        run["status"] = "interrupted"

        run["completed_at"] = self.get_timestamp()

        run["interruption_reason"] = str(reason)

        self.save_history()

        self.current_run = None

    # -----------------------------------------------------
    # GET RUNS
    # -----------------------------------------------------

    def get_runs(self):

        return copy.deepcopy(
            self.data["runs"]
        )

    # -----------------------------------------------------
    # GET RUN
    # -----------------------------------------------------

    def get_run(self, run_id):

        run = self.find_run(run_id)

        if run is None:
            return None

        return copy.deepcopy(run)

    # -----------------------------------------------------
    # GET SUMMARY
    # -----------------------------------------------------

    def get_summary(self):

        runs = self.data["runs"]

        return {
            "total_runs": len(runs),

            "completed_runs": sum(
                run.get("status") == "completed"
                for run in runs
            ),

            "interrupted_runs": sum(
                run.get("status") == "interrupted"
                for run in runs
            ),

            "running_runs": sum(
                run.get("status") == "running"
                for run in runs
            )
        }


# ---------------------------------------------------------
# SHARED TRACKER
# ---------------------------------------------------------

_tracker = None


def get_training_run_tracker():

    global _tracker

    if _tracker is None:

        _tracker = TrainingRunTracker()

    return _tracker

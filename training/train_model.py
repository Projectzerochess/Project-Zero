
"""
Project Zero - Neural Network Training
Version: 0.5

Trains Project Zero using its prepared chess dataset.

Input:
    training/datasets/project_zero_dataset.npz

Outputs:
    models/candidate/project_zero_candidate.pt
    training/checkpoints/latest_checkpoint.pt
    training/checkpoints/training_history.json
    training/checkpoints/training_runs.json

Features:
- Automatic dataset validation before training
- Stops training if dataset validation fails
- Training and validation
- Resume interrupted training
- Dataset SHA-256 fingerprint protection
- Prevents resuming with a changed dataset
- Atomic checkpoint and candidate saving
- Automatic best-candidate saving
- Gradient clipping
- Training history tracking
- Individual training-run tracking
- Unique run IDs
- Run start and completion timestamps
- Epoch-by-epoch run records
- Completed and interrupted run statuses
- CPU and CUDA support
- Candidate model metadata
"""

import argparse
import hashlib
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader, random_split

from model import create_model
from validate_dataset import DatasetValidator
from run_tracker import get_training_run_tracker


# ---------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_FILE = (
    PROJECT_ROOT / "training" / "datasets"
    / "project_zero_dataset.npz"
)

CANDIDATE_FOLDER = PROJECT_ROOT / "models" / "candidate"
CHECKPOINT_FOLDER = PROJECT_ROOT / "training" / "checkpoints"

CANDIDATE_FILE = (
    CANDIDATE_FOLDER / "project_zero_candidate.pt"
)

CHECKPOINT_FILE = (
    CHECKPOINT_FOLDER / "latest_checkpoint.pt"
)

HISTORY_FILE = (
    CHECKPOINT_FOLDER / "training_history.json"
)

POLICY_SIZE = 64 * 64 * 5

TRAINING_VERSION = "0.5"


# ---------------------------------------------------------
# DATASET FINGERPRINT
# ---------------------------------------------------------

def calculate_dataset_sha256(path):
    """Calculate a SHA-256 fingerprint of the dataset file."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


# ---------------------------------------------------------
# ATOMIC TORCH SAVING
# ---------------------------------------------------------

def atomic_torch_save(data, destination):
    """Save a PyTorch checkpoint using a temporary file."""

    destination = Path(destination)

    temporary_file = destination.with_name(
        destination.name + ".tmp"
    )

    try:

        torch.save(
            data,
            temporary_file
        )

        temporary_file.replace(destination)

    except Exception:

        if temporary_file.exists():
            temporary_file.unlink()

        raise


# ---------------------------------------------------------
# DATASET VALIDATION
# ---------------------------------------------------------

def validate_dataset_before_training():
    """Validate the dataset before training is allowed."""

    print("\nRunning dataset validation...")

    validator = DatasetValidator(
        dataset_path=DATASET_FILE
    )

    report = validator.validate()

    validator.display_report()

    if not report["valid"]:

        raise ValueError(
            "\nDataset validation failed. "
            "Training has been cancelled.\n"
            "Review training/dataset_validation_report.json "
            "and correct the reported problems."
        )

    print("\nDataset validation successful.")
    print("Training is allowed to continue.")

    return report


# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------

def load_dataset():
    """Load the prepared chess dataset."""

    if not DATASET_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}\n"
            "Run prepare_dataset.py first."
        )

    with np.load(
        DATASET_FILE,
        allow_pickle=False
    ) as data:

        required = (
            "boards",
            "policy_targets",
            "value_targets"
        )

        for key in required:

            if key not in data:

                raise ValueError(
                    f"Dataset is missing required array: {key}"
                )

        boards = data["boards"]
        policies = data["policy_targets"]
        values = data["value_targets"]

    if len(boards) < 2:

        raise ValueError(
            "At least two training positions are required."
        )

    if boards.ndim != 4 or boards.shape[1:] != (18, 8, 8):

        raise ValueError(
            "Unexpected board encoding shape."
        )

    if policies.ndim != 1:

        raise ValueError(
            "Policy targets must be a one-dimensional array."
        )

    if values.ndim not in (1, 2):

        raise ValueError(
            "Value targets must be a one-dimensional or column array."
        )

    if values.ndim == 2 and values.shape[1] != 1:

        raise ValueError(
            "Value targets must have one value per position."
        )

    if not (
        len(boards) == len(policies) == len(values)
    ):

        raise ValueError(
            "Dataset arrays have different lengths."
        )

    if not (
        np.isfinite(boards).all()
        and np.isfinite(values).all()
    ):

        raise ValueError(
            "Dataset contains invalid numerical values."
        )

    if not np.issubdtype(policies.dtype, np.integer):

        raise ValueError(
            "Policy targets must contain integer values."
        )

    if np.any(policies < 0) or np.any(policies >= POLICY_SIZE):

        raise ValueError(
            "Dataset contains invalid policy targets."
        )

    if np.any(values < -1.0) or np.any(values > 1.0):

        raise ValueError(
            "Value targets must be between -1 and +1."
        )

    boards_tensor = torch.from_numpy(
        boards.astype(np.float32)
    )

    policies_tensor = torch.from_numpy(
        policies.astype(np.int64)
    )

    values_tensor = torch.from_numpy(
        values.astype(np.float32)
    ).reshape(-1, 1)

    print("Dataset loaded successfully.")
    print("Total positions:", len(boards_tensor))

    return TensorDataset(
        boards_tensor,
        policies_tensor,
        values_tensor
    )


# ---------------------------------------------------------
# VALIDATION LOSS
# ---------------------------------------------------------

def calculate_validation_loss(
    model,
    loader,
    policy_loss_function,
    value_loss_function,
    device
):
    """Measure model performance on validation positions."""

    model.eval()

    total_loss = 0.0
    total_positions = 0

    with torch.no_grad():

        for boards, policies, values in loader:

            boards = boards.to(device)
            policies = policies.to(device)
            values = values.to(device)

            policy_output, value_output = model(boards)

            policy_loss = policy_loss_function(
                policy_output,
                policies
            )

            value_loss = value_loss_function(
                value_output,
                values
            )

            loss = policy_loss + value_loss

            batch_count = boards.size(0)

            total_loss += loss.item() * batch_count
            total_positions += batch_count

    if total_positions == 0:

        raise ValueError(
            "Validation dataset is empty."
        )

    return total_loss / total_positions


# ---------------------------------------------------------
# SAVE TRAINING HISTORY
# ---------------------------------------------------------

def save_history(history):
    """Save the existing epoch-by-epoch training history."""

    with HISTORY_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )


# ---------------------------------------------------------
# SAVE CHECKPOINT
# ---------------------------------------------------------

def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_loss,
    history,
    dataset_size,
    dataset_sha256
):
    """Save training progress so it can be resumed safely."""

    atomic_torch_save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_validation_loss": best_loss,
            "history": history,
            "dataset_size": dataset_size,
            "dataset_sha256": dataset_sha256,
            "training_script_version": TRAINING_VERSION,
        },
        CHECKPOINT_FILE
    )


# ---------------------------------------------------------
# SAVE CANDIDATE MODEL
# ---------------------------------------------------------

def save_candidate(
    model,
    validation_loss,
    epoch,
    dataset_size,
    dataset_sha256,
    training_settings
):
    """Save the best experimental neural network."""

    atomic_torch_save(
        {
            "model_state_dict": model.state_dict(),
            "channels": 64,
            "residual_blocks": 4,
            "epoch": epoch,
            "validation_loss": validation_loss,
            "dataset_size": dataset_size,
            "dataset_sha256": dataset_sha256,
            "training_settings": training_settings,
            "training_source": "Project Zero analysis dataset",
            "model_version": "0.2",
            "training_script_version": TRAINING_VERSION,
        },
        CANDIDATE_FILE
    )


# ---------------------------------------------------------
# MARK RUN INTERRUPTED
# ---------------------------------------------------------

def mark_run_interrupted(tracker, reason):
    """Safely mark the active run as interrupted."""

    try:

        tracker.interrupt_run(reason)

        print("\nTraining run marked as interrupted.")

    except Exception as error:

        print(
            "\nWARNING: Could not save interrupted "
            "training status:",
            error
        )


# ---------------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------------

def train_model(
    epochs=10,
    batch_size=32,
    learning_rate=0.001,
    resume=False
):
    """
    Train Project Zero's neural network.

    Dataset validation always runs before training.

    When resuming, epochs means the desired final epoch number.
    For example, resuming at epoch 5 with --epochs 10
    trains epochs 6 through 10.

    Every training session receives its own run ID.
    """

    # -----------------------------------------------------
    # DATASET VALIDATION
    # -----------------------------------------------------

    validate_dataset_before_training()

    # Calculate the fingerprint after validation.
    dataset_sha256 = calculate_dataset_sha256(
        DATASET_FILE
    )

    print("\nDataset SHA-256:", dataset_sha256)

    # -----------------------------------------------------
    # OUTPUT FOLDERS
    # -----------------------------------------------------

    CANDIDATE_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------
    # RANDOM SEEDS
    # -----------------------------------------------------

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # -----------------------------------------------------
    # DEVICE
    # -----------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nProject Zero training started.")
    print("Training device:", device)

    # -----------------------------------------------------
    # LOAD DATASET
    # -----------------------------------------------------

    dataset = load_dataset()

    # Confirm the dataset did not change while being loaded.
    loaded_dataset_sha256 = calculate_dataset_sha256(
        DATASET_FILE
    )

    if loaded_dataset_sha256 != dataset_sha256:

        raise RuntimeError(
            "The dataset changed while it was being loaded. "
            "Training has been cancelled. "
            "Prepare and validate the dataset again."
        )

    total_positions = len(dataset)

    # -----------------------------------------------------
    # TRAINING AND VALIDATION SPLIT
    # -----------------------------------------------------

    validation_count = max(
        1,
        int(total_positions * 0.1)
    )

    training_count = (
        total_positions - validation_count
    )

    if training_count < 1:

        raise ValueError(
            "Not enough positions for training and validation."
        )

    training_data, validation_data = random_split(
        dataset,
        [training_count, validation_count],
        generator=torch.Generator().manual_seed(42)
    )

    training_loader = DataLoader(
        training_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # -----------------------------------------------------
    # CREATE MODEL
    # -----------------------------------------------------

    model = create_model().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    policy_loss_function = nn.CrossEntropyLoss()
    value_loss_function = nn.MSELoss()

    start_epoch = 1
    best_validation_loss = float("inf")
    history = []

    # -----------------------------------------------------
    # RESUME TRAINING
    # -----------------------------------------------------

    if resume:

        if not CHECKPOINT_FILE.exists():

            raise FileNotFoundError(
                "No training checkpoint exists to resume."
            )

        try:

            checkpoint = torch.load(
                CHECKPOINT_FILE,
                map_location=device,
                weights_only=True
            )

        except TypeError:

            checkpoint = torch.load(
                CHECKPOINT_FILE,
                map_location=device
            )

        if not isinstance(checkpoint, dict):

            raise ValueError(
                "Training checkpoint has an invalid format."
            )

        required_checkpoint_fields = (
            "epoch",
            "model_state_dict",
            "optimizer_state_dict",
            "dataset_sha256"
        )

        for field in required_checkpoint_fields:

            if field not in checkpoint:

                raise RuntimeError(
                    f"Checkpoint is missing '{field}'. "
                    "This checkpoint was created by an older "
                    "training version and cannot be safely resumed. "
                    "Start a fresh training session without --resume."
                )

        previous_fingerprint = checkpoint["dataset_sha256"]

        if (
            not isinstance(previous_fingerprint, str)
            or len(previous_fingerprint) != 64
            or any(
                character not in "0123456789abcdefABCDEF"
                for character in previous_fingerprint
            )
        ):

            raise RuntimeError(
                "Checkpoint contains an invalid dataset fingerprint. "
                "Training cannot safely resume."
            )

        if previous_fingerprint.lower() != dataset_sha256.lower():

            raise RuntimeError(
                "\nDATASET FINGERPRINT MISMATCH.\n"
                "The dataset has changed since the checkpoint "
                "was created.\n"
                "Resuming could mix incompatible training data.\n"
                "Training has been cancelled.\n"
                "Start a fresh training session without --resume."
            )

        previous_dataset_size = checkpoint.get(
            "dataset_size"
        )

        if (
            previous_dataset_size is not None
            and previous_dataset_size != total_positions
        ):

            raise RuntimeError(
                "Checkpoint dataset size does not match "
                "the current dataset."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_validation_loss = checkpoint.get(
            "best_validation_loss",
            float("inf")
        )

        history = checkpoint.get(
            "history",
            []
        )

        if not isinstance(history, list):

            raise ValueError(
                "Checkpoint training history is invalid."
            )

        print("Dataset fingerprint verified.")
        print("Resuming from epoch:", start_epoch)

    # -----------------------------------------------------
    # TRAINING INFORMATION
    # -----------------------------------------------------

    print("\nTraining positions:", training_count)
    print("Validation positions:", validation_count)
    print("Total positions:", total_positions)

    training_settings = {
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "target_epochs": epochs,
        "validation_percentage": 10,
    }

    if start_epoch > epochs:

        print(
            "\nThe checkpoint has already reached "
            "the requested final epoch."
        )

        return

    # -----------------------------------------------------
    # START TRAINING RUN TRACKER
    # -----------------------------------------------------

    tracker = get_training_run_tracker()

    run_id = tracker.start_run(
        planned_epochs=epochs - start_epoch + 1
    )

    tracker.current_run["starting_epoch"] = start_epoch
    tracker.current_run["target_final_epoch"] = epochs
    tracker.current_run["device"] = str(device)
    tracker.current_run["dataset_size"] = total_positions
    tracker.current_run["dataset_sha256"] = dataset_sha256
    tracker.current_run["batch_size"] = batch_size
    tracker.current_run["learning_rate"] = learning_rate

    tracker.save_history()

    print("\nTraining run ID:", run_id)

    # -----------------------------------------------------
    # TRAINING LOOP
    # -----------------------------------------------------

    try:

        for epoch in range(start_epoch, epochs + 1):

            model.train()

            total_loss = 0.0
            total_positions_trained = 0

            for boards, policies, values in training_loader:

                boards = boards.to(device)
                policies = policies.to(device)
                values = values.to(device)

                optimizer.zero_grad()

                policy_output, value_output = model(boards)

                policy_loss = policy_loss_function(
                    policy_output,
                    policies
                )

                value_loss = value_loss_function(
                    value_output,
                    values
                )

                loss = policy_loss + value_loss

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

                batch_count = boards.size(0)

                total_loss += loss.item() * batch_count
                total_positions_trained += batch_count

            training_loss = (
                total_loss / total_positions_trained
            )

            validation_loss = calculate_validation_loss(
                model,
                validation_loader,
                policy_loss_function,
                value_loss_function,
                device
            )

            print(f"\nEpoch {epoch}/{epochs}")

            print(
                f"Training loss: {training_loss:.4f}"
            )

            print(
                f"Validation loss: {validation_loss:.4f}"
            )

            epoch_record = {
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_loss": validation_loss,
            }

            history.append(epoch_record)

            # ---------------------------------------------
            # SAVE BEST CANDIDATE
            # ---------------------------------------------

            if validation_loss < best_validation_loss:

                best_validation_loss = validation_loss

                save_candidate(
                    model,
                    validation_loss,
                    epoch,
                    total_positions,
                    dataset_sha256,
                    training_settings
                )

                print("New best candidate model saved!")

            # ---------------------------------------------
            # SAVE CHECKPOINT AND EXISTING HISTORY
            # ---------------------------------------------

            save_checkpoint(
                model,
                optimizer,
                epoch,
                best_validation_loss,
                history,
                total_positions,
                dataset_sha256
            )

            save_history(history)

            # ---------------------------------------------
            # RECORD TRAINING RUN
            # ---------------------------------------------

            tracker.record_epoch(
                epoch=epoch,
                training_loss=training_loss,
                validation_loss=validation_loss
            )

            print("Training run progress saved.")

        # -------------------------------------------------
        # COMPLETE TRAINING RUN
        # -------------------------------------------------

        tracker.complete_run()

        print("\nTraining finished!")

        print(
            "Best validation loss:",
            best_validation_loss
        )

        print("Training run ID:", run_id)

        print("Candidate model:", CANDIDATE_FILE)
        print("Checkpoint:", CHECKPOINT_FILE)
        print("Training history:", HISTORY_FILE)

        print(
            "Training run history:",
            tracker.history_path
        )

    except KeyboardInterrupt:

        mark_run_interrupted(
            tracker,
            "Training was stopped by the user."
        )

        print("\nTraining stopped.")

        raise

    except Exception as error:

        mark_run_interrupted(
            tracker,
            f"{type(error).__name__}: {error}"
        )

        raise


# ---------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train Project Zero's neural network."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Final epoch number to reach."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint."
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("Epochs must be at least 1.")

    if args.batch_size < 1:
        parser.error("Batch size must be at least 1.")

    if (
        not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error("Learning rate must be a finite positive number.")

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        resume=args.resume
    )


if __name__ == "__main__":
    main()

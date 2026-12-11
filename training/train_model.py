
"""
Project Zero - Neural Network Training
Version: 0.1

Trains Project Zero using Stockfish analysis datasets.

Input:
    training/datasets/project_zero_dataset.npz

Outputs:
    models/candidate/project_zero_candidate.pt
    training/checkpoints/latest_checkpoint.pt
"""

import argparse
import json
import random

import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader, random_split

from model import create_model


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


def load_dataset():
    """Load and validate the prepared chess dataset."""

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}\n"
            "Run prepare_dataset.py first."
        )

    with np.load(DATASET_FILE, allow_pickle=False) as data:
        boards = data["boards"]
        policies = data["policy_targets"]
        values = data["value_targets"]

    if len(boards) < 2:
        raise ValueError(
            "At least two training positions are required."
        )

    if boards.ndim != 4 or boards.shape[1:] != (18, 8, 8):
        raise ValueError("Unexpected board encoding shape.")

    if not (
        len(boards) == len(policies) == len(values)
    ):
        raise ValueError("Dataset arrays have different lengths.")

    if not (
        np.isfinite(boards).all()
        and np.isfinite(values).all()
    ):
        raise ValueError("Dataset contains invalid numerical values.")

    if np.any(policies < 0) or np.any(policies >= 64 * 64 * 5):
        raise ValueError("Dataset contains invalid policy targets.")

    boards_tensor = torch.from_numpy(
        boards.astype(np.float32)
    )

    policies_tensor = torch.from_numpy(
        policies.astype(np.int64)
    )

    values_tensor = torch.from_numpy(
        values.astype(np.float32)
    ).reshape(-1, 1)

    return TensorDataset(
        boards_tensor,
        policies_tensor,
        values_tensor
    )


def calculate_validation_loss(
    model,
    loader,
    policy_loss_function,
    value_loss_function,
    device
):
    """Measure how well the model performs on validation positions."""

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
                policy_output, policies
            )

            value_loss = value_loss_function(
                value_output, values
            )

            loss = policy_loss + value_loss

            batch_size = boards.size(0)

            total_loss += loss.item() * batch_size
            total_positions += batch_size

    return total_loss / total_positions


def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_loss
):
    """Save training progress."""

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_validation_loss": best_loss,
        },
        CHECKPOINT_FILE
    )


def save_candidate(model, validation_loss, epoch):
    """Save the best experimental neural network."""

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "channels": 64,
            "residual_blocks": 4,
            "epoch": epoch,
            "validation_loss": validation_loss,
            "training_source": "Stockfish analysis",
        },
        CANDIDATE_FILE
    )


def train_model(
    epochs=10,
    batch_size=32,
    learning_rate=0.001,
    resume=False
):
    """Train Project Zero's neural network."""

    CANDIDATE_FOLDER.mkdir(
        parents=True, exist_ok=True
    )

    CHECKPOINT_FOLDER.mkdir(
        parents=True, exist_ok=True
    )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Project Zero training started.")
    print("Training device:", device)

    dataset = load_dataset()

    total_positions = len(dataset)

    validation_count = max(
        1, int(total_positions * 0.1)
    )

    training_count = total_positions - validation_count

    training_data, validation_data = random_split(
        dataset,
        [training_count, validation_count],
        generator=torch.Generator().manual_seed(42)
    )

    training_loader = DataLoader(
        training_data,
        batch_size=batch_size,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=False
    )

    model = create_model().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    policy_loss_function = nn.CrossEntropyLoss()
    value_loss_function = nn.MSELoss()

    start_epoch = 1
    best_validation_loss = float("inf")

    if resume:
        if not CHECKPOINT_FILE.exists():
            raise FileNotFoundError(
                "No training checkpoint exists to resume."
            )

        checkpoint = torch.load(
            CHECKPOINT_FILE,
            map_location=device
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_validation_loss = checkpoint[
            "best_validation_loss"
        ]

        print("Resuming from epoch:", start_epoch)

    print("Training positions:", training_count)
    print("Validation positions:", validation_count)

    for epoch in range(start_epoch, epochs + 1):

        model.train()

        total_loss = 0.0
        total_positions = 0

        for boards, policies, values in training_loader:

            boards = boards.to(device)
            policies = policies.to(device)
            values = values.to(device)

            optimizer.zero_grad()

            policy_output, value_output = model(boards)

            policy_loss = policy_loss_function(
                policy_output, policies
            )

            value_loss = value_loss_function(
                value_output, values
            )

            loss = policy_loss + value_loss

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()

            batch_size_actual = boards.size(0)

            total_loss += loss.item() * batch_size_actual
            total_positions += batch_size_actual

        training_loss = total_loss / total_positions

        validation_loss = calculate_validation_loss(
            model,
            validation_loader,
            policy_loss_function,
            value_loss_function,
            device
        )

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Training loss: {training_loss:.4f} | "
            f"Validation loss: {validation_loss:.4f}"
        )

        save_checkpoint(
            model,
            optimizer,
            epoch,
            best_validation_loss
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            save_candidate(
                model,
                validation_loss,
                epoch
            )

            print("New best candidate model saved!")

        # Update the checkpoint with the latest best loss.
        save_checkpoint(
            model,
            optimizer,
            epoch,
            best_validation_loss
        )

    print("\nTraining finished!")
    print("Best validation loss:", best_validation_loss)
    print("Candidate model:", CANDIDATE_FILE)
    print("Checkpoint:", CHECKPOINT_FILE)


def main():
    parser = argparse.ArgumentParser(
        description="Train Project Zero's neural network."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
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

    if args.learning_rate <= 0:
        parser.error("Learning rate must be positive.")

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        resume=args.resume
    )


if __name__ == "__main__":
    main()

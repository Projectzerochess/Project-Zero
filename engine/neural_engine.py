
"""
Project Zero - Neural Engine
Version: 0.1

Loads the approved neural network and uses it
to select legal chess moves.

Features:
- Loads the approved model
- Supports CPU and CUDA
- Uses the existing Project Zero board encoding
- Masks illegal moves
- Predicts moves using the neural network
- Provides position evaluation
"""

import sys
from pathlib import Path

import numpy as np
import torch

import chess


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APPROVED_MODEL = (
    PROJECT_ROOT
    / "models"
    / "approved"
    / "project_zero_approved.pt"
)


# --------------------------------------------------
# PROJECT ZERO IMPORTS
# --------------------------------------------------

from training.model import ProjectZeroNet
from training.encoding import (
    encode_board,
    index_to_move,
    legal_move_mask
)


# --------------------------------------------------
# NEURAL ENGINE
# --------------------------------------------------

class NeuralEngine:

    def __init__(self, model_path=APPROVED_MODEL, device=None):

        self.model_path = Path(model_path)

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        self.model = None
        self.loaded = False
        self.model_information = {}

        self.load_model()

    # --------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------

    def load_model(self):

        if not self.model_path.exists():
            print(
                "Project Zero: No approved neural model found."
            )
            self.loaded = False
            return False

        try:

            try:
                checkpoint = torch.load(
                    self.model_path,
                    map_location=self.device,
                    weights_only=True
                )
            except TypeError:
                checkpoint = torch.load(
                    self.model_path,
                    map_location=self.device
                )

            if not isinstance(checkpoint, dict):
                raise ValueError("Invalid model checkpoint.")

            if "model_state_dict" not in checkpoint:
                raise ValueError(
                    "Checkpoint has no model_state_dict."
                )

            channels = int(checkpoint.get("channels", 64))
            residual_blocks = int(
                checkpoint.get("residual_blocks", 4)
            )

            self.model = ProjectZeroNet(
                channels=channels,
                residual_blocks=residual_blocks
            )

            self.model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            self.model.to(self.device)
            self.model.eval()

            self.model_information = {
                "model_version": checkpoint.get(
                    "model_version", "Unknown"
                ),
                "epoch": checkpoint.get("epoch", "Unknown"),
                "device": str(self.device),
                "channels": channels,
                "residual_blocks": residual_blocks
            }

            self.loaded = True

            print("Project Zero: Neural model loaded.")
            print(
                "Model version:",
                self.model_information["model_version"]
            )
            print("Device:", self.device)

            return True

        except Exception as error:

            self.model = None
            self.loaded = False

            print(
                f"Project Zero: Could not load neural model: {error}"
            )

            return False

    # --------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------

    def get_model_information(self):

        if not self.loaded:
            return {
                "loaded": False,
                "message": "No approved model loaded."
            }

        return {
            "loaded": True,
            **self.model_information
        }

    # --------------------------------------------------
    # PREDICT POSITION
    # --------------------------------------------------

    def predict(self, board):

        if not self.loaded:
            return None, None

        if board.is_game_over(claim_draw=True):
            return None, None

        encoded_board = encode_board(board)

        board_tensor = torch.from_numpy(
            np.asarray(encoded_board, dtype=np.float32)
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():

            policy, value = self.model(board_tensor)

        return policy.squeeze(0), float(value.item())

    # --------------------------------------------------
    # CHOOSE LEGAL MOVE
    # --------------------------------------------------

    def choose_move(self, board):

        if not self.loaded:
            return None

        if board.is_game_over(claim_draw=True):
            return None

        legal_moves = list(board.legal_moves)

        if not legal_moves:
            return None

        policy, value = self.predict(board)

        if policy is None:
            return None

        mask = legal_move_mask(board)

        mask_tensor = torch.as_tensor(
            mask,
            dtype=torch.bool,
            device=self.device
        )

        # Prevent the network from selecting illegal moves.
        masked_policy = policy.masked_fill(
            ~mask_tensor,
            float("-inf")
        )

        best_index = int(
            torch.argmax(masked_policy).item()
        )

        move = index_to_move(best_index)

        if move not in board.legal_moves:
            return None

        return move

    # --------------------------------------------------
    # EVALUATE POSITION
    # --------------------------------------------------

    def evaluate_position(self, board):

        if not self.loaded:
            return None

        policy, value = self.predict(board)

        if value is None:
            return None

        # The value target was trained from White's
        # perspective, so this is a White-perspective score.
        return value

    # --------------------------------------------------
    # RELOAD APPROVED MODEL
    # --------------------------------------------------

    def reload_model(self):

        self.model = None
        self.loaded = False
        self.model_information = {}

        return self.load_model()


# --------------------------------------------------
# STANDALONE INFORMATION
# --------------------------------------------------

if __name__ == "__main__":

    print("\n================================")
    print(" PROJECT ZERO - NEURAL ENGINE")
    print("================================\n")

    neural_engine = NeuralEngine()

    if neural_engine.loaded:

        print("\nModel information:")

        for key, value in (
            neural_engine.get_model_information().items()
        ):
            print(f"{key}: {value}")

    else:

        print(
            "\nNo approved neural model is currently available."
        )

    print("\nNeural engine initialization finished.")

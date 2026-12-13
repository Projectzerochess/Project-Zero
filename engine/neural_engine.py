
"""
Project Zero - Neural Engine
Version: 0.2

Loads the approved neural network and uses it
to select legal chess moves.

Features:
- Loads the approved model
- Verifies the approved model manifest
- Verifies SHA-256 fingerprints
- Supports older v0.4 model manifests
- Validates checkpoint architecture settings
- Supports CPU and CUDA
- Uses the existing Project Zero board encoding
- Masks illegal moves
- Validates neural network outputs
- Provides position evaluation
- Supports reloading the approved model
"""

import hashlib
import json
import math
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

APPROVED_FOLDER = (
    PROJECT_ROOT
    / "models"
    / "approved"
)

APPROVED_MODEL = (
    APPROVED_FOLDER
    / "project_zero_approved.pt"
)

APPROVED_MANIFEST = (
    APPROVED_FOLDER
    / "approved_model.json"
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
# GENERAL HELPERS
# --------------------------------------------------

def calculate_sha256(path):
    """Calculate the SHA-256 fingerprint of a file."""

    path = Path(path)

    if not path.exists():
        raise RuntimeError(
            f"Model file not found: {path}"
        )

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def load_json(path):
    """Load a JSON file."""

    try:

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except (OSError, json.JSONDecodeError) as error:

        raise RuntimeError(
            f"Could not read model manifest: {error}"
        ) from error


def load_checkpoint(path, device):
    """Load a PyTorch checkpoint."""

    try:

        return torch.load(
            path,
            map_location=device,
            weights_only=True
        )

    except TypeError:

        # Compatibility with older PyTorch versions.
        return torch.load(
            path,
            map_location=device
        )


def validate_positive_integer(value, name):
    """Validate a positive integer setting."""

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise RuntimeError(
            f"Invalid checkpoint setting: {name}"
        )

    return value


# --------------------------------------------------
# MANIFEST VALIDATION
# --------------------------------------------------

def validate_approved_manifest(
    manifest_path,
    model_path
):
    """
    Validate the approved model manifest.

    Supports:
    - New approved_model_sha256 fingerprints
    - Older candidate_model_sha256 fingerprints
    """

    if not manifest_path.exists():

        raise RuntimeError(
            "Approved model manifest is missing."
        )

    manifest = load_json(
        manifest_path
    )

    if not isinstance(manifest, dict):

        raise RuntimeError(
            "Approved model manifest has an invalid format."
        )

    if manifest.get("project") != "Project Zero":

        raise RuntimeError(
            "Model manifest belongs to another project."
        )

    # Check the recorded approved model path when available.
    recorded_model = manifest.get(
        "approved_model"
    )

    if recorded_model:

        recorded_path = Path(
            recorded_model
        )

        if not recorded_path.is_absolute():

            recorded_path = (
                PROJECT_ROOT / recorded_path
            )

        if (
            recorded_path.resolve()
            != model_path.resolve()
        ):

            raise RuntimeError(
                "Manifest identifies a different approved model."
            )

    # Newer manifests use approved_model_sha256.
    expected_hash = manifest.get(
        "approved_model_sha256"
    )

    expected_algorithm = manifest.get(
        "approved_hash_algorithm"
    )

    # Compatibility with older v0.4 manifests.
    if expected_hash is None:

        expected_hash = manifest.get(
            "candidate_model_sha256"
        )

        expected_algorithm = manifest.get(
            "candidate_hash_algorithm"
        )

    if expected_algorithm != "SHA-256":

        raise RuntimeError(
            "Approved model manifest has no supported "
            "fingerprint algorithm."
        )

    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(
            character not in "0123456789abcdefABCDEF"
            for character in expected_hash
        )
    ):

        raise RuntimeError(
            "Approved model manifest has an invalid fingerprint."
        )

    actual_hash = calculate_sha256(
        model_path
    )

    if actual_hash.lower() != expected_hash.lower():

        raise RuntimeError(
            "Approved model fingerprint does not match "
            "its manifest. The model will not be loaded."
        )

    return manifest, actual_hash


# --------------------------------------------------
# NEURAL ENGINE
# --------------------------------------------------

class NeuralEngine:

    def __init__(
        self,
        model_path=APPROVED_MODEL,
        device=None
    ):

        self.model_path = Path(
            model_path
        )

        self.manifest_path = (
            self.model_path.parent
            / "approved_model.json"
        )

        if device is None:

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(
            device
        )

        self.model = None
        self.loaded = False

        self.model_information = {}

        self.load_error = None
        self.last_inference_error = None

        self.load_model()

    # --------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------

    def load_model(self):
        """
        Load the approved neural model.

        The manifest and SHA-256 fingerprint are checked
        before the checkpoint is loaded.
        """

        self.model = None
        self.loaded = False
        self.model_information = {}
        self.load_error = None

        if not self.model_path.exists():

            self.load_error = (
                "No approved neural model found."
            )

            print(
                f"Project Zero: {self.load_error}"
            )

            return False

        try:

            # Verify the approved manifest first.
            manifest, original_hash = (
                validate_approved_manifest(
                    self.manifest_path,
                    self.model_path
                )
            )

            # Load the checkpoint.
            checkpoint = load_checkpoint(
                self.model_path,
                self.device
            )

            # Check that the file did not change during loading.
            current_hash = calculate_sha256(
                self.model_path
            )

            if current_hash.lower() != original_hash.lower():

                raise RuntimeError(
                    "Approved model changed while it was loading."
                )

            if not isinstance(checkpoint, dict):

                raise RuntimeError(
                    "Invalid model checkpoint."
                )

            state_dict = checkpoint.get(
                "model_state_dict"
            )

            if not isinstance(state_dict, dict):

                raise RuntimeError(
                    "Checkpoint has no valid model_state_dict."
                )

            # Validate architecture settings.
            channels = validate_positive_integer(
                checkpoint.get("channels", 64),
                "channels"
            )

            residual_blocks = validate_positive_integer(
                checkpoint.get("residual_blocks", 4),
                "residual_blocks"
            )

            # Build the Project Zero neural network.
            model = ProjectZeroNet(
                channels=channels,
                residual_blocks=residual_blocks
            )

            try:

                model.load_state_dict(
                    state_dict,
                    strict=True
                )

            except RuntimeError as error:

                raise RuntimeError(
                    "Model architecture validation failed: "
                    f"{error}"
                ) from error

            model.to(
                self.device
            )

            model.eval()

            # Verify the file again before accepting the model.
            final_hash = calculate_sha256(
                self.model_path
            )

            if final_hash.lower() != original_hash.lower():

                raise RuntimeError(
                    "Approved model changed during initialization."
                )

            self.model = model

            self.model_information = {
                "model_version": checkpoint.get(
                    "model_version",
                    "Unknown"
                ),

                "epoch": checkpoint.get(
                    "epoch",
                    "Unknown"
                ),

                "device": str(
                    self.device
                ),

                "channels": channels,

                "residual_blocks": residual_blocks,

                "approved_at": manifest.get(
                    "approved_at",
                    "Unknown"
                ),

                "sha256": final_hash,

                "manifest": str(
                    self.manifest_path
                )
            }

            self.loaded = True

            print(
                "Project Zero: Neural model loaded."
            )

            print(
                "Model version:",
                self.model_information["model_version"]
            )

            print(
                "Device:",
                self.device
            )

            print(
                "Model fingerprint: VERIFIED"
            )

            return True

        except Exception as error:

            self.model = None
            self.loaded = False
            self.model_information = {}

            self.load_error = str(error)

            print(
                "Project Zero: Could not load neural model:",
                error
            )

            return False

    # --------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------

    def get_model_information(self):
        """Return information about the loaded model."""

        if not self.loaded:

            return {
                "loaded": False,
                "message": "No approved model loaded.",
                "error": self.load_error
            }

        return {
            "loaded": True,
            **self.model_information
        }

    # --------------------------------------------------
    # PREDICT POSITION
    # --------------------------------------------------

    def predict(self, board):
        """
        Predict policy and value for a chess position.

        Returns:
            (policy, value)

        Returns:
            (None, None) if prediction is unavailable.
        """

        if not self.loaded:
            return None, None

        if board.is_game_over(
            claim_draw=True
        ):
            return None, None

        try:

            encoded_board = encode_board(
                board
            )

            board_array = np.asarray(
                encoded_board,
                dtype=np.float32
            )

            if not np.all(
                np.isfinite(board_array)
            ):

                raise RuntimeError(
                    "Board encoding contains invalid values."
                )

            board_tensor = torch.from_numpy(
                board_array
            ).unsqueeze(0).to(
                self.device
            )

            with torch.no_grad():

                policy, value = self.model(
                    board_tensor
                )

            if not isinstance(policy, torch.Tensor):

                raise RuntimeError(
                    "Neural policy output is invalid."
                )

            if not isinstance(value, torch.Tensor):

                raise RuntimeError(
                    "Neural value output is invalid."
                )

            policy = policy.reshape(-1)

            if policy.numel() == 0:

                raise RuntimeError(
                    "Neural policy output is empty."
                )

            if value.numel() != 1:

                raise RuntimeError(
                    "Neural value output has an invalid shape."
                )

            if not torch.isfinite(policy).all():

                raise RuntimeError(
                    "Neural policy contains invalid values."
                )

            value_number = float(
                value.item()
            )

            if not math.isfinite(value_number):

                raise RuntimeError(
                    "Neural value prediction is invalid."
                )

            self.last_inference_error = None

            return policy, value_number

        except Exception as error:

            self.last_inference_error = str(error)

            print(
                "Project Zero: Neural prediction failed:",
                error
            )

            return None, None

    # --------------------------------------------------
    # CHOOSE LEGAL MOVE
    # --------------------------------------------------

    def choose_move(self, board):
        """
        Choose the highest-scoring legal move.

        Illegal moves are masked before selection.
        """

        if not self.loaded:
            return None

        if board.is_game_over(
            claim_draw=True
        ):
            return None

        legal_moves = list(
            board.legal_moves
        )

        if not legal_moves:
            return None

        policy, value = self.predict(
            board
        )

        if policy is None:
            return None

        try:

            mask = np.asarray(
                legal_move_mask(board),
                dtype=bool
            ).reshape(-1)

            policy = policy.reshape(-1)

            if policy.numel() != mask.size:

                raise RuntimeError(
                    "Policy output size does not match "
                    "the legal move mask."
                )

            mask_tensor = torch.as_tensor(
                mask,
                dtype=torch.bool,
                device=self.device
            )

            # There must be at least one legal policy entry.
            if not mask_tensor.any():

                raise RuntimeError(
                    "Legal move mask contains no available moves."
                )

            # Check that all legal policy scores are finite.
            legal_scores = policy[mask_tensor]

            if not torch.isfinite(
                legal_scores
            ).all():

                raise RuntimeError(
                    "Legal move scores contain invalid values."
                )

            # Prevent the network from selecting illegal moves.
            masked_policy = policy.masked_fill(
                ~mask_tensor,
                float("-inf")
            )

            best_index = int(
                torch.argmax(
                    masked_policy
                ).item()
            )

            if not mask[best_index]:

                raise RuntimeError(
                    "Selected policy index is not legal."
                )

            move = index_to_move(
                best_index
            )

            if move not in legal_moves:

                raise RuntimeError(
                    "Neural engine selected an illegal move."
                )

            return move

        except Exception as error:

            self.last_inference_error = str(error)

            print(
                "Project Zero: Could not select neural move:",
                error
            )

            return None

    # --------------------------------------------------
    # EVALUATE POSITION
    # --------------------------------------------------

    def evaluate_position(self, board):
        """
        Evaluate a chess position.

        The value target was trained from White's
        perspective, so this returns a White-perspective score.
        """

        if not self.loaded:
            return None

        policy, value = self.predict(
            board
        )

        if value is None:
            return None

        return value

    # --------------------------------------------------
    # RELOAD APPROVED MODEL
    # --------------------------------------------------

    def reload_model(self):
        """Reload the currently approved model."""

        self.model = None
        self.loaded = False

        self.model_information = {}
        self.load_error = None
        self.last_inference_error = None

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

        if neural_engine.load_error:
            print(
                "Reason:",
                neural_engine.load_error
            )

    print("\nNeural engine initialization finished.")


"""
Project Zero - Candidate Model Evaluation
Version: 0.5

Evaluates a candidate neural network against the existing
Project Zero minimax engine.

Features:
- Balanced White and Black evaluation games
- Legal-move policy selection
- Incomplete-game detection
- Move-limit games cannot count as draws
- Candidate scoring and passing threshold
- Finite-number input validation
- SHA-256 candidate model fingerprint
- Checks that the candidate does not change during evaluation
- Atomic JSON evaluation reports
- Detailed JSON evaluation reports
- Manual approval remains required

This script never automatically approves or replaces
the official model.
"""

import argparse
import hashlib
import json
import math
import os
import sys

import chess
import torch

from pathlib import Path
from datetime import datetime, timezone


from model import create_model
from encoding import encode_board, move_to_index


# --------------------------------------------------
# PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENGINE_FOLDER = PROJECT_ROOT / "engine"

CANDIDATE_FILE = (
    PROJECT_ROOT / "models" / "candidate"
    / "project_zero_candidate.pt"
)

RESULTS_FOLDER = (
    PROJECT_ROOT / "training" / "analysis"
)

DEFAULT_GAMES = 20
DEFAULT_SEARCH_DEPTH = 2
DEFAULT_PASS_SCORE = 50.0

MAX_PLIES = 300
POLICY_SIZE = 64 * 64 * 5

EVALUATION_VERSION = "0.5"


# Allow importing the existing Project Zero engine.
if str(ENGINE_FOLDER) not in sys.path:
    sys.path.insert(0, str(ENGINE_FOLDER))

from project_zero import choose_ai_move


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def validate_evaluation_settings(
    games,
    search_depth,
    pass_score
):
    """Validate evaluation settings before starting."""

    if (
        not isinstance(games, int)
        or isinstance(games, bool)
        or games < 2
        or games % 2 != 0
    ):

        raise ValueError(
            "The number of games must be an even integer "
            "and at least 2."
        )

    if (
        not isinstance(search_depth, int)
        or isinstance(search_depth, bool)
        or search_depth < 1
    ):

        raise ValueError(
            "Search depth must be a positive integer."
        )

    try:

        pass_score = float(pass_score)

    except (TypeError, ValueError):

        raise ValueError(
            "Pass score must be a valid number."
        )

    if not math.isfinite(pass_score):

        raise ValueError(
            "Pass score must be finite."
        )

    if not 0 <= pass_score <= 100:

        raise ValueError(
            "Pass score must be between 0 and 100."
        )

    if MAX_PLIES < 1:

        raise ValueError(
            "Maximum plies must be positive."
        )

    return pass_score


# --------------------------------------------------
# FILE FINGERPRINT
# --------------------------------------------------

def calculate_sha256(path):
    """
    Calculate the SHA-256 fingerprint of a file.

    Reads the file in chunks to avoid loading the
    entire checkpoint into memory.
    """

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"File not found: {path}"
        )

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def verify_candidate_unchanged(original_hash):
    """
    Check that the candidate file still has
    the same fingerprint.
    """

    current_hash = calculate_sha256(
        CANDIDATE_FILE
    )

    if current_hash != original_hash:

        raise RuntimeError(
            "The candidate model changed during evaluation. "
            "The evaluation report will not be saved."
        )

    return True


# --------------------------------------------------
# ATOMIC REPORT SAVING
# --------------------------------------------------

def save_evaluation_report(results, output_file):
    """Save an evaluation report without partial JSON files."""

    output_file = Path(output_file)

    temporary_file = output_file.with_name(
        output_file.name + ".tmp"
    )

    try:

        with open(
            temporary_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                results,
                file,
                indent=4,
                allow_nan=False
            )

            file.flush()
            os.fsync(file.fileno())

        temporary_file.replace(output_file)

    except Exception:

        if temporary_file.exists():
            temporary_file.unlink()

        raise


# --------------------------------------------------
# LOAD CANDIDATE MODEL
# --------------------------------------------------

def load_candidate(device):
    """Load the experimental neural network and metadata."""

    if not CANDIDATE_FILE.exists():

        raise FileNotFoundError(
            f"Candidate model not found: {CANDIDATE_FILE}"
        )

    # Fingerprint the exact candidate file being evaluated.
    original_hash = calculate_sha256(
        CANDIDATE_FILE
    )

    try:

        checkpoint = torch.load(
            CANDIDATE_FILE,
            map_location=device,
            weights_only=True
        )

    except TypeError:

        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            CANDIDATE_FILE,
            map_location=device
        )

    # Make sure the file did not change while loading.
    verify_candidate_unchanged(
        original_hash
    )

    if not isinstance(checkpoint, dict):

        raise ValueError(
            "Candidate checkpoint has an invalid format."
        )

    if "model_state_dict" not in checkpoint:

        raise ValueError(
            "Candidate checkpoint has no model state dictionary."
        )

    if not isinstance(checkpoint["model_state_dict"], dict):

        raise ValueError(
            "Candidate model state dictionary is invalid."
        )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    metadata = {
        "model_version": checkpoint.get(
            "model_version", "unknown"
        ),

        "training_epoch": checkpoint.get(
            "epoch", "unknown"
        ),

        "training_validation_loss": checkpoint.get(
            "validation_loss", "unknown"
        ),

        "training_dataset_size": checkpoint.get(
            "dataset_size", "unknown"
        ),

        "training_source": checkpoint.get(
            "training_source", "unknown"
        )
    }

    return model, metadata, original_hash


# --------------------------------------------------
# NEURAL MOVE SELECTION
# --------------------------------------------------

def choose_neural_move(model, board, device):
    """Choose the highest-scoring legal move."""

    encoded = encode_board(board)

    board_tensor = torch.from_numpy(
        encoded
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        policy, _value = model(board_tensor)

    if (
        policy.ndim != 2
        or policy.shape[0] != 1
        or policy.shape[1] != POLICY_SIZE
    ):

        raise ValueError(
            "Candidate returned an unexpected policy shape."
        )

    legal_moves = list(board.legal_moves)

    if not legal_moves:
        return None

    legal_indices = [
        move_to_index(move)
        for move in legal_moves
    ]

    indices_tensor = torch.tensor(
        legal_indices,
        dtype=torch.long,
        device=device
    )

    legal_scores = policy[0].index_select(
        0,
        indices_tensor
    )

    if not torch.isfinite(legal_scores).all():

        raise ValueError(
            "Candidate returned invalid move scores."
        )

    best_index = int(
        torch.argmax(legal_scores).item()
    )

    return legal_moves[best_index]


# --------------------------------------------------
# PLAY ONE EVALUATION GAME
# --------------------------------------------------

def play_game(model, device, candidate_color, search_depth):
    """
    Play one evaluation game.

    The candidate neural network plays one colour.
    The existing Project Zero engine plays the other.

    A game reaching MAX_PLIES without a real game
    outcome is classified as incomplete, not a draw.
    """

    board = chess.Board()

    while (
        not board.is_game_over(claim_draw=True)
        and board.ply() < MAX_PLIES
    ):

        if board.turn == candidate_color:

            move = choose_neural_move(
                model,
                board,
                device
            )

        else:

            move = choose_ai_move(
                board,
                depth=search_depth
            )

        if move is None or move not in board.legal_moves:

            return {
                "result": "incomplete",
                "termination": "Invalid or missing move",
                "moves": board.ply()
            }

        board.push(move)

    # Check whether the game actually ended.
    outcome = board.outcome(claim_draw=True)

    if outcome is None:

        return {
            "result": "incomplete",
            "termination": "Maximum ply limit reached",
            "moves": board.ply()
        }

    if outcome.winner is None:

        result = "draw"

    elif outcome.winner == candidate_color:

        result = "candidate_win"

    else:

        result = "current_engine_win"

    return {
        "result": result,
        "termination": outcome.termination.name,
        "moves": board.ply()
    }


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(
    games,
    search_depth,
    pass_score=DEFAULT_PASS_SCORE
):
    """Run the candidate model evaluation."""

    pass_score = validate_evaluation_settings(
        games,
        search_depth,
        pass_score
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nProject Zero model evaluation")
    print("Evaluation version:", EVALUATION_VERSION)
    print("Device:", device)
    print("Games:", games)
    print("Current engine search depth:", search_depth)
    print("Minimum passing score:", pass_score, "%")

    # --------------------------------------------------
    # LOAD AND FINGERPRINT CANDIDATE
    # --------------------------------------------------

    model, metadata, candidate_hash = load_candidate(device)

    print("Candidate SHA-256:", candidate_hash)

    candidate_wins = 0
    engine_wins = 0
    draws = 0

    incomplete_game_numbers = []

    game_results = []

    # --------------------------------------------------
    # PLAY EVALUATION GAMES
    # --------------------------------------------------

    for game_number in range(1, games + 1):

        # Even game count guarantees equal colours.
        candidate_color = (
            chess.WHITE
            if game_number % 2 == 1
            else chess.BLACK
        )

        print(
            f"\nGame {game_number}/{games}"
            f" | Candidate: "
            f"{'White' if candidate_color else 'Black'}"
        )

        try:

            result = play_game(
                model,
                device,
                candidate_color,
                search_depth
            )

        except Exception as error:

            print("Game evaluation error:", error)

            result = {
                "result": "incomplete",
                "termination": "Evaluation error",
                "error": str(error),
                "moves": 0
            }

        result["game_number"] = game_number

        result["candidate_color"] = (
            "white" if candidate_color else "black"
        )

        game_results.append(result)

        if result["result"] == "candidate_win":

            candidate_wins += 1

        elif result["result"] == "current_engine_win":

            engine_wins += 1

        elif result["result"] == "draw":

            draws += 1

        else:

            incomplete_game_numbers.append(game_number)

        print(
            f"Result: {result['result']} "
            f"| Moves: {result['moves']}"
        )

        print(
            f"Score: Candidate {candidate_wins} - "
            f"Engine {engine_wins} - Draws {draws}"
        )

    # --------------------------------------------------
    # CALCULATE RESULTS
    # --------------------------------------------------

    completed_games = (
        candidate_wins + engine_wins + draws
    )

    candidate_score = (
        candidate_wins + draws * 0.5
    )

    if completed_games > 0:

        win_percentage = (
            candidate_wins / completed_games
        ) * 100

        score_percentage = (
            candidate_score / completed_games
        ) * 100

    else:

        win_percentage = 0.0
        score_percentage = 0.0

    # A candidate cannot pass with incomplete games.
    passed = (
        completed_games == games
        and len(incomplete_game_numbers) == 0
        and score_percentage >= pass_score
    )

    if completed_games != games:

        evaluation_status = "INCOMPLETE"

    elif passed:

        evaluation_status = "PASSED - REVIEW REQUIRED"

    else:

        evaluation_status = "NOT PASSED"

    # --------------------------------------------------
    # VERIFY CANDIDATE FINGERPRINT
    # --------------------------------------------------

    # Do not produce an approval-eligible report if the
    # candidate changed while the games were being played.
    verify_candidate_unchanged(
        candidate_hash
    )

    # --------------------------------------------------
    # BUILD EVALUATION REPORT
    # --------------------------------------------------

    evaluated_at = datetime.now(
        timezone.utc
    ).isoformat()

    results = {
        "project": "Project Zero",

        "evaluation_version": EVALUATION_VERSION,

        "evaluated_at": evaluated_at,

        "candidate_model": str(
            CANDIDATE_FILE.relative_to(PROJECT_ROOT)
        ),

        "candidate_model_sha256": candidate_hash,

        "candidate_hash_algorithm": "SHA-256",

        "candidate_metadata": metadata,

        "opponent": "Existing Project Zero minimax engine",

        "evaluation_method": {
            "candidate": (
                "Neural network policy selects "
                "the highest-scoring legal move"
            ),

            "opponent": "Existing Project Zero minimax search",

            "search_depth": search_depth,

            "maximum_plies": MAX_PLIES,

            "colour_balance": (
                "Equal games as White and Black"
            ),

            "move_limit_handling": (
                "Games reaching the move limit are incomplete "
                "and do not count as draws."
            )
        },

        "games_requested": games,

        "games_completed": completed_games,

        "incomplete_games": incomplete_game_numbers,

        "incomplete_game_count": len(
            incomplete_game_numbers
        ),

        "search_depth": search_depth,

        "maximum_plies": MAX_PLIES,

        "candidate_wins": candidate_wins,

        "current_engine_wins": engine_wins,

        "draws": draws,

        "candidate_win_percentage": round(
            win_percentage, 2
        ),

        "candidate_score_percentage": round(
            score_percentage, 2
        ),

        "minimum_passing_score": pass_score,

        "evaluation_passed": passed,

        "evaluation_status": evaluation_status,

        "game_results": game_results,

        "approval": "Manual review required",

        "official_model_replaced": False
    }

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    RESULTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    report_timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_file = (
        RESULTS_FOLDER
        / f"evaluation_{report_timestamp}.json"
    )

    # Verify again immediately before saving.
    verify_candidate_unchanged(
        candidate_hash
    )

    save_evaluation_report(
        results,
        output_file
    )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n========== EVALUATION COMPLETE ==========")

    print("Candidate wins:", candidate_wins)
    print("Current engine wins:", engine_wins)
    print("Draws:", draws)
    print("Incomplete games:", len(incomplete_game_numbers))

    print(
        "Candidate win percentage:",
        round(win_percentage, 2)
    )

    print(
        "Candidate score percentage:",
        round(score_percentage, 2)
    )

    print("Evaluation status:", evaluation_status)

    print("Candidate SHA-256:", candidate_hash)

    print("Results saved to:", output_file)

    print("\nThe candidate has NOT been automatically approved.")
    print("The official model has NOT been replaced.")


# --------------------------------------------------
# COMMAND LINE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate a Project Zero candidate model."
    )

    parser.add_argument(
        "--games",
        type=int,
        default=DEFAULT_GAMES,
        help="Even number of evaluation games."
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_SEARCH_DEPTH
    )

    parser.add_argument(
        "--pass-score",
        type=float,
        default=DEFAULT_PASS_SCORE,
        help="Minimum candidate score percentage to pass."
    )

    args = parser.parse_args()

    try:

        validate_evaluation_settings(
            args.games,
            args.depth,
            args.pass_score
        )

    except ValueError as error:

        parser.error(str(error))

    evaluate_model(
        games=args.games,
        search_depth=args.depth,
        pass_score=args.pass_score
    )


if __name__ == "__main__":
    main()

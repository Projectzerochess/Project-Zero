
"""
Project Zero - Candidate Model Evaluation
Version: 0.1

Tests a candidate neural network against the existing
Project Zero minimax engine.

The candidate plays using its policy network.
The existing engine uses its normal search algorithm.

Results are saved for review. This script does not
automatically approve or replace the official model.
"""

import argparse
import json
import sys

import chess
import torch

from pathlib import Path
from datetime import datetime, timezone

from model import create_model
from encoding import encode_board, move_to_index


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
MAX_PLIES = 300


# Allow importing the existing Project Zero engine.
sys.path.insert(0, str(ENGINE_FOLDER))

from project_zero import choose_ai_move


def load_candidate(device):
    """Load the experimental neural network."""

    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(
            f"Candidate model not found: {CANDIDATE_FILE}"
        )

    checkpoint = torch.load(
        CANDIDATE_FILE,
        map_location=device,
        weights_only=True
    )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model


def choose_neural_move(model, board, device):
    """Choose the highest-scoring legal move."""

    encoded = encode_board(board)

    board_tensor = torch.from_numpy(
        encoded
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        policy, _value = model(board_tensor)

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

    best_index = int(
        torch.argmax(legal_scores).item()
    )

    return legal_moves[best_index]


def play_game(model, device, candidate_color, search_depth):
    """
    Play one game.

    The candidate neural network plays one colour.
    The existing Project Zero engine plays the other.
    """

    board = chess.Board()

    while (
        not board.is_game_over(claim_draw=True)
        and board.fullmove_number <= MAX_PLIES // 2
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
            break

        board.push(move)

    outcome = board.outcome(claim_draw=True)

    if outcome is None:
        return {
            "result": "draw",
            "termination": "Move limit reached",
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


def evaluate_model(games, search_depth):
    """Run the candidate model evaluation."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Project Zero model evaluation")
    print("Device:", device)
    print("Games:", games)
    print("Current engine search depth:", search_depth)

    model = load_candidate(device)

    candidate_wins = 0
    engine_wins = 0
    draws = 0

    game_results = []

    for game_number in range(1, games + 1):

        # Alternate colours every game.
        candidate_color = (
            chess.WHITE
            if game_number % 2 == 1
            else chess.BLACK
        )

        print(
            f"\nGame {game_number}/{games} "
            f"| Candidate: "
            f"{'White' if candidate_color else 'Black'}"
        )

        result = play_game(
            model,
            device,
            candidate_color,
            search_depth
        )

        result["game_number"] = game_number
        result["candidate_color"] = (
            "white" if candidate_color else "black"
        )

        game_results.append(result)

        if result["result"] == "candidate_win":
            candidate_wins += 1

        elif result["result"] == "current_engine_win":
            engine_wins += 1

        else:
            draws += 1

        print(
            f"Result: {result['result']} "
            f"| Moves: {result['moves']}"
        )

        print(
            f"Score: Candidate {candidate_wins} - "
            f"Engine {engine_wins} - Draws {draws}"
        )

    candidate_score = (
        candidate_wins + draws * 0.5
    )

    win_percentage = (
        candidate_wins / games
    ) * 100

    score_percentage = (
        candidate_score / games
    ) * 100

    results = {
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "candidate_model": str(
            CANDIDATE_FILE.relative_to(PROJECT_ROOT)
        ),

        "opponent": "Existing Project Zero minimax engine",
        "games": games,
        "search_depth": search_depth,

        "candidate_wins": candidate_wins,
        "current_engine_wins": engine_wins,
        "draws": draws,

        "candidate_win_percentage": round(
            win_percentage, 2
        ),

        "candidate_score_percentage": round(
            score_percentage, 2
        ),

        "game_results": game_results,

        "approval": "Manual review required"
    }

    RESULTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    output_file = (
        RESULTS_FOLDER
        / f"evaluation_{timestamp}.json"
    )

    output_file.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\n========== EVALUATION COMPLETE ==========")
    print("Candidate wins:", candidate_wins)
    print("Current engine wins:", engine_wins)
    print("Draws:", draws)
    print("Candidate win percentage:", win_percentage)
    print("Candidate score percentage:", score_percentage)
    print("Results saved to:", output_file)
    print("\nThe candidate has NOT been automatically approved.")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a Project Zero candidate model."
    )

    parser.add_argument(
        "--games",
        type=int,
        default=DEFAULT_GAMES
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_SEARCH_DEPTH
    )

    args = parser.parse_args()

    if args.games < 2:
        parser.error("Use at least two games.")

    if args.depth < 1:
        parser.error("Search depth must be at least 1.")

    evaluate_model(
        games=args.games,
        search_depth=args.depth
    )


if __name__ == "__main__":
    main()

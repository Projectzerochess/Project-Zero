
"""
Project Zero - Game Analysis
Version: 0.1

Analyses saved PGN games using Stockfish.

Input:
    games/stockfish/
    games/human/

Output:
    training/analysis/

Each analysed position contains:
    - Board position (FEN)
    - Stockfish's recommended move
    - Stockfish's evaluation
    - Game result
"""

import argparse
import json
import chess
import chess.pgn
import chess.engine

from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parent.parent

GAME_FOLDERS = [
    PROJECT_ROOT / "games" / "stockfish",
    PROJECT_ROOT / "games" / "human",
]

OUTPUT_FOLDER = PROJECT_ROOT / "training" / "analysis"

DEFAULT_STOCKFISH = "stockfish"
DEFAULT_DEPTH = 12


def score_to_white_pawns(score):
    """Convert a Stockfish score to White's perspective in pawns."""

    if score.is_mate():
        mate = score.mate()

        if mate is None:
            return 0.0

        if mate > 0:
            return 100.0

        if mate < 0:
            return -100.0

    return score.score() / 100.0


def analyse_game(game, engine, depth):
    """Analyse every position in a PGN game."""

    board = game.board()
    positions = []

    result = game.headers.get("Result", "*")

    while not board.is_game_over(claim_draw=True):

        if not any(board.legal_moves):
            break

        fen = board.fen()

        try:
            info = engine.analyse(
                board,
                chess.engine.Limit(depth=depth)
            )

            score = info["score"].white()
            evaluation = score_to_white_pawns(score)

            best_move = info.get("pv", [None])[0]

            if best_move is None:
                break

            positions.append({
                "fen": fen,
                "best_move": best_move.uci(),
                "evaluation_white": evaluation,
                "depth": depth,
                "result": result,
            })

        except chess.engine.EngineError as error:
            print("Stockfish analysis error:", error)
            break

        # Follow the actual game, not Stockfish's suggested move.
        actual_move = next(
            game.mainline_moves(),
            None
        ) if False else None

        break

    # Replay the game separately so every position is analysed.
    positions = []
    board = game.board()

    for move in game.mainline_moves():
        if board.is_game_over(claim_draw=True):
            break

        fen = board.fen()

        try:
            info = engine.analyse(
                board,
                chess.engine.Limit(depth=depth)
            )

            score = info["score"].white()
            evaluation = score_to_white_pawns(score)
            best_move = info.get("pv", [None])[0]

            if best_move is not None:
                positions.append({
                    "fen": fen,
                    "best_move": best_move.uci(),
                    "evaluation_white": evaluation,
                    "depth": depth,
                    "result": result,
                })

        except chess.engine.EngineError as error:
            print("Analysis stopped:", error)
            break

        board.push(move)

    return positions


def analyse_pgn_file(path, engine, depth):
    """Analyse every game inside one PGN file."""

    all_positions = []

    with path.open("r", encoding="utf-8") as pgn_file:

        game_number = 0

        while True:
            game = chess.pgn.read_game(pgn_file)

            if game is None:
                break

            game_number += 1

            print(
                f"  Analysing game {game_number}: "
                f"{path.name}"
            )

            positions = analyse_game(game, engine, depth)
            all_positions.extend(positions)

    return all_positions


def main():
    parser = argparse.ArgumentParser(
        description="Analyse Project Zero chess games."
    )

    parser.add_argument(
        "--stockfish",
        default=DEFAULT_STOCKFISH,
        help="Stockfish executable path."
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_DEPTH,
        help="Stockfish analysis depth."
    )

    args = parser.parse_args()

    if args.depth < 1:
        parser.error("Depth must be at least 1.")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    pgn_files = []

    for folder in GAME_FOLDERS:
        if folder.exists():
            pgn_files.extend(folder.glob("*.pgn"))

    if not pgn_files:
        print("No PGN games found.")
        return

    print("Starting Stockfish analysis...")

    engine = chess.engine.SimpleEngine.popen_uci(
        args.stockfish
    )

    engine.configure({
        "Threads": 1,
        "Hash": 128,
    })

    try:
        for pgn_path in sorted(pgn_files):

            print(f"\nReading {pgn_path.name}")

            positions = analyse_pgn_file(
                pgn_path,
                engine,
                args.depth
            )

            output = {
                "source_file": pgn_path.name,
                "analysed_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "engine": "Stockfish",
                "depth": args.depth,
                "positions": positions,
            }

            output_path = OUTPUT_FOLDER / (
                pgn_path.stem + "_analysis.json"
            )

            output_path.write_text(
                json.dumps(output, indent=2),
                encoding="utf-8"
            )

            print(
                f"Saved {len(positions)} positions to "
                f"{output_path.name}"
            )

    finally:
        engine.quit()

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()

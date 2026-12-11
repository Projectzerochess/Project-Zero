

"""
Project Zero - Game Analysis
Version: 0.2

Features:
- Analyses human games
- Analyses Stockfish battle games
- Analyses imported games
- Uses Stockfish to analyse each position
- Records best moves and evaluations
- Saves separate analysis files
"""

import argparse
import json
from pathlib import Path

import chess
import chess.engine
import chess.pgn


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parents[1]

GAME_FOLDERS = [
    PROJECT_FOLDER / "games" / "human",
    PROJECT_FOLDER / "games" / "stockfish",
    PROJECT_FOLDER / "games" / "imported"
]

OUTPUT_FOLDER = PROJECT_FOLDER / "training" / "analysis"


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def score_to_white_pawns(score):
    """
    Convert a Stockfish score to pawns from White's
    perspective.
    """

    if score.is_mate():
        mate = score.mate()

        if mate is None:
            return 0.0

        return 100.0 if mate > 0 else -100.0

    return score.score() / 100.0


# ---------------------------------------------------------
# ANALYSE ONE GAME
# ---------------------------------------------------------

def analyse_game(
    engine,
    game,
    depth,
    source,
    game_number
):

    board = game.board()
    positions = []

    for move_number, move in enumerate(
        game.mainline_moves(),
        start=1
    ):

        if board.is_game_over(claim_draw=True):
            break

        fen = board.fen()

        try:
            info = engine.analyse(
                board,
                chess.engine.Limit(depth=depth)
            )

            score = info["score"].pov(chess.WHITE)

            evaluation = score_to_white_pawns(score)

            best_move = None

            if info.get("pv"):
                best_move = info["pv"][0].uci()

        except chess.engine.EngineError as error:
            print(
                f"Analysis failed at move {move_number}: "
                f"{error}"
            )
            break

        positions.append({
            "fen": fen,
            "best_move": best_move,
            "played_move": move.uci(),
            "evaluation_white": evaluation,
            "depth": depth,
            "game_result": game.headers.get("Result", "*"),
            "source": source
        })

        board.push(move)

    return positions


# ---------------------------------------------------------
# ANALYSE ALL GAMES IN A FILE
# ---------------------------------------------------------

def analyse_file(
    engine,
    path,
    source,
    depth
):

    results = []

    try:
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace"
        ) as pgn_file:

            game_number = 0

            while True:
                game = chess.pgn.read_game(pgn_file)

                if game is None:
                    break

                game_number += 1

                print(
                    f"Analysing {path.name}, "
                    f"game {game_number}..."
                )

                positions = analyse_game(
                    engine,
                    game,
                    depth,
                    source,
                    game_number
                )

                results.append({
                    "game_number": game_number,
                    "source_file": path.name,
                    "source": source,
                    "headers": dict(game.headers),
                    "positions": positions
                })

    except OSError as error:
        print(f"Could not read {path}: {error}")

    return results


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Analyse Project Zero chess games."
    )

    parser.add_argument(
        "--stockfish",
        default="stockfish",
        help="Path to the Stockfish executable."
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=12,
        help="Stockfish analysis depth."
    )

    args = parser.parse_args()

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Project Zero: Starting game analysis...")

    engine = None

    try:
        engine = chess.engine.SimpleEngine.popen_uci(
            args.stockfish
        )

        for folder in GAME_FOLDERS:

            source = folder.name

            if not folder.exists():
                print(f"Skipping missing folder: {folder}")
                continue

            pgn_files = sorted(folder.glob("*.pgn"))

            print(
                f"\nFound {len(pgn_files)} games files "
                f"in {source}."
            )

            for path in pgn_files:

                analysed_games = analyse_file(
                    engine,
                    path,
                    source,
                    args.depth
                )

                if not analysed_games:
                    continue

                output_name = (
                    f"{source}_{path.stem}_analysis.json"
                )

                output_path = OUTPUT_FOLDER / output_name

                data = {
                    "project": "Project Zero",
                    "version": "0.2",
                    "source": source,
                    "source_file": path.name,
                    "analysis_depth": args.depth,
                    "games": analysed_games
                }

                with output_path.open(
                    "w",
                    encoding="utf-8"
                ) as output_file:

                    json.dump(
                        data,
                        output_file,
                        indent=2
                    )

                print(
                    f"Saved analysis: {output_path.name}"
                )

    except (chess.engine.EngineError, OSError) as error:
        print(f"Analysis error: {error}")

    finally:
        if engine is not None:
            engine.quit()

    print("\nProject Zero: Game analysis finished.")


if __name__ == "__main__":
    main()

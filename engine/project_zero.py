
"""
Project Zero - Chess AI
Version: 0.4

Improved draw recognition and search, with PGN support for Engine Battle.
"""

from pathlib import Path
from datetime import datetime
import time

try:
    import chess
    import chess.pgn
except ImportError:
    print("The python-chess package is missing.")
    raise SystemExit


PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

SEARCH_DEPTH = 2
MATE_SCORE = 100000


def evaluate_board(board):
    """Positive scores favour White; negative scores favour Black."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return MATE_SCORE if outcome.winner == chess.WHITE else -MATE_SCORE

    score = 0
    for piece_type, value in PIECE_VALUES.items():
        score += len(board.pieces(piece_type, chess.WHITE)) * value
        score -= len(board.pieces(piece_type, chess.BLACK)) * value

    centre_squares = [chess.D4, chess.E4, chess.D5, chess.E5]
    for square in centre_squares:
        piece = board.piece_at(square)
        if piece:
            score += 15 if piece.color == chess.WHITE else -15
    return score


def ordered_moves(board):
    """Try forcing moves first."""
    moves = list(board.legal_moves)

    def move_priority(move):
        return (
            move.promotion is not None,
            board.is_capture(move),
            board.gives_check(move)
        )

    moves.sort(key=move_priority, reverse=True)
    return moves


def minimax(board, depth, alpha, beta):
    """Minimax search with alpha-beta pruning."""
    if board.is_game_over(claim_draw=True) or depth <= 0:
        return evaluate_board(board)

    if board.turn == chess.WHITE:
        best_score = -float("inf")
        for move in ordered_moves(board):
            board.push(move)
            score = minimax(board, depth - 1, alpha, beta)
            board.pop()
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break
        return best_score

    best_score = float("inf")
    for move in ordered_moves(board):
        board.push(move)
        score = minimax(board, depth - 1, alpha, beta)
        board.pop()
        best_score = min(best_score, score)
        beta = min(beta, best_score)
        if beta <= alpha:
            break
    return best_score


def choose_ai_move(board, depth=SEARCH_DEPTH):
    """Choose the best legal move for the side to move."""
    if board.is_game_over(claim_draw=True):
        return None

    best_move = None
    if board.turn == chess.WHITE:
        best_score = -float("inf")
        for move in ordered_moves(board):
            board.push(move)
            score = minimax(
                board, depth - 1,
                -float("inf"), float("inf")
            )
            board.pop()
            if score > best_score:
                best_score = score
                best_move = move
    else:
        best_score = float("inf")
        for move in ordered_moves(board):
            board.push(move)
            score = minimax(
                board, depth - 1,
                -float("inf"), float("inf")
            )
            board.pop()
            if score < best_score:
                best_score = score
                best_move = move
    return best_move


class SearchTimeout(Exception):
    """Raised when a timed search reaches its deadline or is cancelled."""


def _check_search_time(deadline, stop_event=None):
    if stop_event is not None and stop_event.is_set():
        raise SearchTimeout
    if time.monotonic() >= deadline:
        raise SearchTimeout


def _minimax_timed(board, depth, alpha, beta, deadline, stop_event=None):
    """Minimax search that checks its time budget throughout the tree."""
    _check_search_time(deadline, stop_event)

    if board.is_game_over(claim_draw=True) or depth <= 0:
        return evaluate_board(board)

    if board.turn == chess.WHITE:
        best_score = -float("inf")
        for move in ordered_moves(board):
            _check_search_time(deadline, stop_event)
            board.push(move)
            try:
                score = _minimax_timed(
                    board, depth - 1, alpha, beta, deadline, stop_event
                )
            finally:
                board.pop()
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break
        return best_score

    best_score = float("inf")
    for move in ordered_moves(board):
        _check_search_time(deadline, stop_event)
        board.push(move)
        try:
            score = _minimax_timed(
                board, depth - 1, alpha, beta, deadline, stop_event
            )
        finally:
            board.pop()
        best_score = min(best_score, score)
        beta = min(beta, best_score)
        if beta <= alpha:
            break
    return best_score


def choose_ai_move_time(board, time_limit, stop_event=None):
    """Choose a move using iterative deepening within a time budget.

    The last fully completed search depth is used. If the budget is too short
    to finish depth one, the first legal move is returned as a safe fallback.
    """
    if board.is_game_over(claim_draw=True):
        return None

    legal_moves = ordered_moves(board)
    if not legal_moves:
        return None

    best_move = legal_moves[0]
    deadline = time.monotonic() + max(0.01, float(time_limit))
    depth = 1

    try:
        while depth <= 64:
            _check_search_time(deadline, stop_event)
            iteration_best_move = None

            if board.turn == chess.WHITE:
                best_score = -float("inf")
                for move in legal_moves:
                    _check_search_time(deadline, stop_event)
                    board.push(move)
                    try:
                        score = _minimax_timed(
                            board, depth - 1,
                            -float("inf"), float("inf"),
                            deadline, stop_event
                        )
                    finally:
                        board.pop()
                    if score > best_score:
                        best_score = score
                        iteration_best_move = move
            else:
                best_score = float("inf")
                for move in legal_moves:
                    _check_search_time(deadline, stop_event)
                    board.push(move)
                    try:
                        score = _minimax_timed(
                            board, depth - 1,
                            -float("inf"), float("inf"),
                            deadline, stop_event
                        )
                    finally:
                        board.pop()
                    if score < best_score:
                        best_score = score
                        iteration_best_move = move

            if iteration_best_move is not None:
                best_move = iteration_best_move
            depth += 1
    except SearchTimeout:
        pass

    return best_move


def print_board(board):
    print()
    print(board.unicode(borders=True, empty_square="·"))
    print()
    print("You are White. Project Zero is Black.")



def save_game(board, result):
    """Save a Human vs Project Zero game."""
    games_folder = Path("games") / "human"
    games_folder.mkdir(parents=True, exist_ok=True)

    game = chess.pgn.Game()
    game.setup(chess.Board())

    game.headers["Event"] = "Human vs Project Zero"
    game.headers["White"] = "Human"
    game.headers["Black"] = "Project Zero"
    game.headers["Result"] = result
    game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")

    node = game
    for move in board.move_stack:
        node = node.add_variation(move)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = games_folder / f"human_{stamp}.pgn"

    with filename.open("w", encoding="utf-8") as file:
        print(game, file=file, end="\n\n")

    print(f"Game saved to: {filename}")
    return filename


def save_battle_game(board, result, project_zero_color, termination="Normal"):
    """Save one completed Project Zero vs Stockfish game."""
    games_folder = Path("games") / "stockfish"
    games_folder.mkdir(parents=True, exist_ok=True)

    game = chess.pgn.Game()
    game.setup(chess.Board())

    game.headers["Event"] = "Project Zero vs Stockfish"

    game.headers["White"] = (
        "Project Zero" if project_zero_color == chess.WHITE else "Stockfish"
    )

    game.headers["Black"] = (
        "Stockfish" if project_zero_color == chess.WHITE else "Project Zero"
    )

    game.headers["Result"] = result
    game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
    game.headers["Termination"] = termination

    node = game
    for move in board.move_stack:
        node = node.add_variation(move)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = games_folder / f"battle_{stamp}.pgn"

    with filename.open("w", encoding="utf-8") as file:
        print(game, file=file, end="\n\n")

    print(f"Battle saved to: {filename}")
    return filename

def play_game():
    board = chess.Board()
    print("\n=== PROJECT ZERO ===")
    print("Improved chess prototype")
    print("Enter moves in UCI format, e.g. e2e4.")
    print("Type 'help' for examples or 'quit' to stop.\n")

    while not board.is_game_over(claim_draw=True):
        print_board(board)

        if board.turn == chess.WHITE:
            move_text = input("Your move: ").strip().lower()

            if move_text in ("quit", "exit"):
                print("Game ended. This unfinished game was not saved.")
                return

            if move_text == "help":
                print("Examples: e2e4, g1f3, e1e2")
                print("Promotion example: e7e8q")
                continue

            try:
                move = chess.Move.from_uci(move_text)
            except ValueError:
                print("I couldn't read that move.")
                continue

            if move not in board.legal_moves:
                print("That move is not legal.")
                continue

            board.push(move)

        else:
            print("Project Zero is thinking...")
            move = choose_ai_move(board)

            if move is None:
                break

            print(
                f"Project Zero plays: {board.san(move)} ({move.uci()})"
            )
            board.push(move)

    print_board(board)

    outcome = board.outcome(claim_draw=True)
    result = outcome.result() if outcome else board.result()

    print(f"Game over! Result: {result}")

    if outcome:
        print(
            f"Reason: {outcome.termination.name.replace('_', ' ').lower()}"
        )

    save_game(board, result)


if __name__ == "__main__":
    try:
        play_game()
    except (KeyboardInterrupt, EOFError):
        print("\nProject Zero stopped.")

"""
Project Zero - Raspberry Pi 5 starter chess AI
Version: 0.1

This is the first playable prototype:
- Uses python-chess for legal chess rules.
- Searches a few moves ahead with minimax + alpha-beta pruning.
- Lets a person play White against Project Zero as Black.
- Saves completed games as PGN files in a "games" folder.

This version does NOT train or share a neural-network brain yet.
"""

from pathlib import Path
import random

try:
    import chess
    import chess.pgn
except ImportError:
    print("The python-chess package is missing.")
    print("In Thonny, open Tools > Manage packages, search for python-chess, and install it.")
    raise SystemExit


# Piece values are measured in centipawns (100 = roughly one pawn).
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

SEARCH_DEPTH = 2  # Increase to 3 later if the Pi runs it comfortably.


def evaluate_board(board):
    """Positive scores favour White; negative scores favour Black."""
    if board.is_checkmate():
        # The side whose turn it is has been checkmated.
        return -100000 if board.turn == chess.WHITE else 100000

    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0

    score = 0
    for piece_type, value in PIECE_VALUES.items():
        score += len(board.pieces(piece_type, chess.WHITE)) * value
        score -= len(board.pieces(piece_type, chess.BLACK)) * value

    # A small bonus for having pieces developed toward the centre.
    centre_squares = [chess.D4, chess.E4, chess.D5, chess.E5]
    for square in centre_squares:
        piece = board.piece_at(square)
        if piece:
            score += 15 if piece.color == chess.WHITE else -15

    return score


def minimax(board, depth, alpha, beta):
    """Return a position score using a small minimax search."""
    if depth == 0 or board.is_game_over():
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


def ordered_moves(board):
    """Try captures first to make the search a little more efficient."""
    moves = list(board.legal_moves)
    moves.sort(
        key=lambda move: (
            board.is_capture(move),
            board.gives_check(move),
            random.random() * 0.001,
        ),
        reverse=True,
    )
    return moves


def choose_ai_move(board, depth=SEARCH_DEPTH):
    """Choose a move for the side to move."""
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None

    best_move = None

    # White maximizes the score; Black minimizes it.
    if board.turn == chess.WHITE:
        best_score = -float("inf")
        for move in ordered_moves(board):
            board.push(move)
            score = minimax(board, depth - 1, -float("inf"), float("inf"))
            board.pop()
            if score > best_score:
                best_score = score
                best_move = move
    else:
        best_score = float("inf")
        for move in ordered_moves(board):
            board.push(move)
            score = minimax(board, depth - 1, -float("inf"), float("inf"))
            board.pop()
            if score < best_score:
                best_score = score
                best_move = move

    return best_move


def print_board(board):
    print()
    print(board.unicode(borders=True, empty_square="·"))
    print()
    print("You are White (capital letters). Project Zero is Black (lowercase).")


def save_game(board, result):
    games_folder = Path("games")
    games_folder.mkdir(exist_ok=True)

    game = chess.pgn.Game()
    game.setup(chess.Board())
    game.headers["Event"] = "Project Zero first games"
    game.headers["White"] = "Human"
    game.headers["Black"] = "Project Zero"
    game.headers["Result"] = result

    node = game
    for move in board.move_stack:
        node = node.add_variation(move)

    filename = games_folder / f"game_{len(list(games_folder.glob('*.pgn'))) + 1:03d}.pgn"
    with filename.open("w", encoding="utf-8") as file:
        print(game, file=file, end="\n\n")

    print(f"Game saved to: {filename}")


def play_game():
    board = chess.Board()
    print("\n=== PROJECT ZERO ===")
    print("First playable chess prototype")
    print("Enter moves in UCI format, for example: e2e4")
    print("Type 'help' for examples or 'quit' to stop.\n")

    while not board.is_game_over():
        print_board(board)

        if board.turn == chess.WHITE:
            move_text = input("Your move: ").strip().lower()

            if move_text in ("quit", "exit"):
                print("Game ended. This unfinished game was not saved.")
                return
            if move_text == "help":
                print("Examples: e2e4, g1f3, e1e2")
                print("Type the starting square followed by the destination square.")
                print("For promotion, add q, r, b, or n, e.g. e7e8q.")
                continue

            try:
                move = chess.Move.from_uci(move_text)
            except ValueError:
                print("I couldn't read that move. Try something like e2e4.")
                continue

            if move not in board.legal_moves:
                print("That move is not legal. Please try again.")
                continue

            board.push(move)

        else:
            print("Project Zero is thinking...")
            move = choose_ai_move(board)
            if move is None:
                break
            print(f"Project Zero plays: {board.san(move)} ({move.uci()})")
            board.push(move)

    print_board(board)
    result = board.result()
    print(f"Game over! Result: {result}")
    print(f"Reason: {board.outcome().termination.name.replace('_', ' ').lower()}")
    save_game(board, result)


if __name__ == "__main__":
    try:
        play_game()
    except (KeyboardInterrupt, EOFError):
        print("\nProject Zero stopped.")

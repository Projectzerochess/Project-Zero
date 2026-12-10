
"""
Project Zero - Chess AI
Version: 0.2

Improved draw recognition and search.
"""

from pathlib import Path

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

    # Encourage control of the centre.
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
        capture = board.is_capture(move)
        check = board.gives_check(move)
        promotion = move.promotion is not None

        return (
            promotion,
            capture,
            check,
        )

    moves.sort(key=move_priority, reverse=True)
    return moves


def minimax(board, depth, alpha, beta):
    """Minimax search with alpha-beta pruning."""

    if board.is_game_over(claim_draw=True):
        return evaluate_board(board)

    if depth <= 0:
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


def print_board(board):
    print()
    print(board.unicode(borders=True, empty_square="·"))
    print()
    print("You are White. Project Zero is Black.")


def save_game(board, result):
    games_folder = Path("games")
    games_folder.mkdir(exist_ok=True)

    game = chess.pgn.Game()
    game.setup(chess.Board())

    game.headers["Event"] = "Project Zero games"
    game.headers["White"] = "Human"
    game.headers["Black"] = "Project Zero"
    game.headers["Result"] = result

    node = game

    for move in board.move_stack:
        node = node.add_variation(move)

    filename = games_folder / (
        f"game_{len(list(games_folder.glob('*.pgn'))) + 1:03d}.pgn"
    )

    with filename.open("w", encoding="utf-8") as file:
        print(game, file=file, end="\n\n")

    print(f"Game saved to: {filename}")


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

            print(f"Project Zero plays: {board.san(move)} ({move.uci()})")
            board.push(move)

    print_board(board)

    outcome = board.outcome(claim_draw=True)
    result = outcome.result() if outcome else board.result()

    print(f"Game over! Result: {result}")

    if outcome:
        print(f"Reason: {outcome.termination.name.replace('_', ' ').lower()}")

    save_game(board, result)


if __name__ == "__main__":
    try:
        play_game()
    except (KeyboardInterrupt, EOFError):
        print("\nProject Zero stopped.")

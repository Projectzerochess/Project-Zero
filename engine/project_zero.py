
"""
Project Zero - Chess AI
Version: 0.6

Features:
- Minimax search
- Alpha-beta pruning
- Iterative deepening
- Timed search and cancellation
- Configurable search depth
- Configurable neural evaluation
- Configurable neural evaluation weight
- Neural policy move ordering
- Automatic fallback to traditional evaluation
- PGN saving for human games and Stockfish battles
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


# =========================================================
# SETTINGS
# =========================================================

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
NEURAL_EVALUATION_WEIGHT = 0.25

_neural_engine = None
_neural_engine_attempted = False


def normalise_depth(depth):
    """Keep search depth within a safe range."""
    try:
        return max(1, min(8, int(depth)))
    except (TypeError, ValueError):
        return SEARCH_DEPTH


def normalise_neural_weight(weight):
    """Keep neural evaluation weight between zero and one."""
    try:
        return max(0.0, min(1.0, float(weight)))
    except (TypeError, ValueError):
        return NEURAL_EVALUATION_WEIGHT


# =========================================================
# NEURAL NETWORK CONNECTION
# =========================================================

def get_neural_engine():
    """Load the approved neural engine once, when available."""
    global _neural_engine
    global _neural_engine_attempted

    if _neural_engine_attempted:
        return _neural_engine

    _neural_engine_attempted = True

    try:
        from neural_engine import NeuralEngine

        engine = NeuralEngine()

        if engine.loaded:
            _neural_engine = engine
            print("Project Zero: Neural evaluation enabled.")
        else:
            print("Project Zero: Using traditional evaluation.")

    except Exception as error:
        _neural_engine = None
        print(
            "Project Zero: Neural engine unavailable: "
            f"{error}"
        )

    return _neural_engine


def reload_neural_engine():
    """Try loading the currently approved model again."""
    global _neural_engine
    global _neural_engine_attempted

    _neural_engine = None
    _neural_engine_attempted = False

    return get_neural_engine()


# =========================================================
# POSITION EVALUATION
# =========================================================

def evaluate_material(board):
    """Evaluate material and centre control from White's perspective."""
    score = 0

    for piece_type, value in PIECE_VALUES.items():
        score += (
            len(board.pieces(piece_type, chess.WHITE)) * value
        )
        score -= (
            len(board.pieces(piece_type, chess.BLACK)) * value
        )

    centre_squares = [
        chess.D4,
        chess.E4,
        chess.D5,
        chess.E5
    ]

    for square in centre_squares:
        piece = board.piece_at(square)

        if piece:
            score += (
                15 if piece.color == chess.WHITE else -15
            )

    return score


def evaluate_board(
    board,
    use_neural=True,
    neural_weight=None
):
    """
    Evaluate a position from White's perspective.

    Neural evaluation can be disabled independently of
    whether an approved neural model is installed.
    """

    outcome = board.outcome(claim_draw=True)

    if outcome is not None:
        if outcome.winner is None:
            return 0

        return (
            MATE_SCORE
            if outcome.winner == chess.WHITE
            else -MATE_SCORE
        )

    material_score = evaluate_material(board)

    if not use_neural:
        return material_score

    weight = normalise_neural_weight(
        NEURAL_EVALUATION_WEIGHT
        if neural_weight is None
        else neural_weight
    )

    if weight <= 0:
        return material_score

    neural_engine = get_neural_engine()

    if neural_engine is None:
        return material_score

    try:
        neural_value = neural_engine.evaluate_position(board)

        if neural_value is None:
            return material_score

        neural_score = float(neural_value) * 400

        return (
            material_score * (1.0 - weight)
            + neural_score * weight
        )

    except Exception:
        return material_score


# =========================================================
# MOVE ORDERING
# =========================================================

def ordered_moves(board):
    """Try promotions, captures and checks first."""
    moves = list(board.legal_moves)

    def move_priority(move):
        return (
            move.promotion is not None,
            board.is_capture(move),
            board.gives_check(move)
        )

    moves.sort(key=move_priority, reverse=True)

    return moves


def neural_ordered_moves(board, moves):
    """Use neural policy predictions to order legal moves."""
    neural_engine = get_neural_engine()

    if neural_engine is None:
        return moves

    try:
        from training.encoding import move_to_index

        policy, value = neural_engine.predict(board)

        if policy is None:
            return moves

        scores = {}

        for move in moves:
            index = move_to_index(move)
            scores[move] = float(policy[index].item())

        return sorted(
            moves,
            key=lambda move: scores[move],
            reverse=True
        )

    except Exception:
        return moves


def prepare_moves(board, use_neural=True):
    """Prepare legal moves with optional neural ordering."""
    moves = ordered_moves(board)

    if use_neural and moves:
        return neural_ordered_moves(board, moves)

    return moves


# =========================================================
# MINIMAX SEARCH
# =========================================================

def minimax(
    board,
    depth,
    alpha,
    beta,
    use_neural=True,
    neural_weight=None
):
    """Minimax search with alpha-beta pruning."""

    if board.is_game_over(claim_draw=True) or depth <= 0:
        return evaluate_board(
            board,
            use_neural,
            neural_weight
        )

    moves = ordered_moves(board)

    if board.turn == chess.WHITE:
        best_score = -float("inf")

        for move in moves:
            board.push(move)

            try:
                score = minimax(
                    board,
                    depth - 1,
                    alpha,
                    beta,
                    use_neural,
                    neural_weight
                )
            finally:
                board.pop()

            best_score = max(best_score, score)
            alpha = max(alpha, best_score)

            if beta <= alpha:
                break

        return best_score

    best_score = float("inf")

    for move in moves:
        board.push(move)

        try:
            score = minimax(
                board,
                depth - 1,
                alpha,
                beta,
                use_neural,
                neural_weight
            )
        finally:
            board.pop()

        best_score = min(best_score, score)
        beta = min(beta, best_score)

        if beta <= alpha:
            break

    return best_score


# =========================================================
# CHOOSE AI MOVE
# =========================================================

def choose_ai_move(
    board,
    depth=SEARCH_DEPTH,
    use_neural=True,
    neural_weight=None
):
    """Choose the best legal move using configurable minimax."""

    if board.is_game_over(claim_draw=True):
        return None

    legal_moves = list(board.legal_moves)

    if not legal_moves:
        return None

    depth = normalise_depth(depth)

    if use_neural:
        legal_moves = neural_ordered_moves(
            board,
            legal_moves
        )

    best_move = None

    if board.turn == chess.WHITE:
        best_score = -float("inf")

        for move in legal_moves:
            board.push(move)

            try:
                score = minimax(
                    board,
                    depth - 1,
                    -float("inf"),
                    float("inf"),
                    use_neural,
                    neural_weight
                )
            finally:
                board.pop()

            if score > best_score:
                best_score = score
                best_move = move

    else:
        best_score = float("inf")

        for move in legal_moves:
            board.push(move)

            try:
                score = minimax(
                    board,
                    depth - 1,
                    -float("inf"),
                    float("inf"),
                    use_neural,
                    neural_weight
                )
            finally:
                board.pop()

            if score < best_score:
                best_score = score
                best_move = move

    return best_move


# =========================================================
# TIMED SEARCH
# =========================================================

class SearchTimeout(Exception):
    """Raised when a timed search reaches its deadline or is cancelled."""


def _check_search_time(deadline, stop_event=None):

    if stop_event is not None and stop_event.is_set():
        raise SearchTimeout

    if time.monotonic() >= deadline:
        raise SearchTimeout


def _minimax_timed(
    board,
    depth,
    alpha,
    beta,
    deadline,
    stop_event=None,
    use_neural=True,
    neural_weight=None
):
    """Minimax search with time and cancellation checks."""

    _check_search_time(deadline, stop_event)

    if board.is_game_over(claim_draw=True) or depth <= 0:
        return evaluate_board(
            board,
            use_neural,
            neural_weight
        )

    moves = ordered_moves(board)

    if board.turn == chess.WHITE:
        best_score = -float("inf")

        for move in moves:
            _check_search_time(deadline, stop_event)

            board.push(move)

            try:
                score = _minimax_timed(
                    board,
                    depth - 1,
                    alpha,
                    beta,
                    deadline,
                    stop_event,
                    use_neural,
                    neural_weight
                )
            finally:
                board.pop()

            best_score = max(best_score, score)
            alpha = max(alpha, best_score)

            if beta <= alpha:
                break

        return best_score

    best_score = float("inf")

    for move in moves:
        _check_search_time(deadline, stop_event)

        board.push(move)

        try:
            score = _minimax_timed(
                board,
                depth - 1,
                alpha,
                beta,
                deadline,
                stop_event,
                use_neural,
                neural_weight
            )
        finally:
            board.pop()

        best_score = min(best_score, score)
        beta = min(beta, best_score)

        if beta <= alpha:
            break

    return best_score


def choose_ai_move_time(
    board,
    time_limit,
    stop_event=None,
    depth=8,
    use_neural=True,
    neural_weight=None
):
    """
    Choose a move using iterative deepening.

    Stops at the time limit, cancellation request, or
    configured maximum search depth. Keeps the last
    fully completed search result.
    """

    if board.is_game_over(claim_draw=True):
        return None

    legal_moves = list(board.legal_moves)

    if not legal_moves:
        return None

    max_depth = normalise_depth(depth)

    best_move = legal_moves[0]

    deadline = (
        time.monotonic()
        + max(0.01, float(time_limit))
    )

    try:
        _check_search_time(deadline, stop_event)

        if use_neural:
            legal_moves = neural_ordered_moves(
                board,
                legal_moves
            )

        if legal_moves:
            best_move = legal_moves[0]

        current_depth = 1

        while current_depth <= max_depth:

            _check_search_time(deadline, stop_event)

            iteration_best_move = None

            if board.turn == chess.WHITE:
                best_score = -float("inf")

                for move in legal_moves:
                    _check_search_time(deadline, stop_event)

                    board.push(move)

                    try:
                        score = _minimax_timed(
                            board,
                            current_depth - 1,
                            -float("inf"),
                            float("inf"),
                            deadline,
                            stop_event,
                            use_neural,
                            neural_weight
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
                            board,
                            current_depth - 1,
                            -float("inf"),
                            float("inf"),
                            deadline,
                            stop_event,
                            use_neural,
                            neural_weight
                        )
                    finally:
                        board.pop()

                    if score < best_score:
                        best_score = score
                        iteration_best_move = move

            if iteration_best_move is not None:
                best_move = iteration_best_move

            current_depth += 1

    except SearchTimeout:
        pass

    return best_move


# =========================================================
# BOARD DISPLAY
# =========================================================

def print_board(board):
    print()
    print(board.unicode(borders=True, empty_square="·"))
    print()
    print("You are White. Project Zero is Black.")


# =========================================================
# SAVE HUMAN GAME
# =========================================================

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


# =========================================================
# SAVE STOCKFISH BATTLE GAME
# =========================================================

def save_battle_game(
    board,
    result,
    project_zero_color,
    termination="Normal"
):
    """Save one completed Project Zero vs Stockfish game."""

    games_folder = Path("games") / "stockfish"
    games_folder.mkdir(parents=True, exist_ok=True)

    game = chess.pgn.Game()
    game.setup(chess.Board())

    game.headers["Event"] = "Project Zero vs Stockfish"

    game.headers["White"] = (
        "Project Zero"
        if project_zero_color == chess.WHITE
        else "Stockfish"
    )

    game.headers["Black"] = (
        "Stockfish"
        if project_zero_color == chess.WHITE
        else "Project Zero"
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


# =========================================================
# TERMINAL GAME
# =========================================================

def play_game():

    board = chess.Board()

    print("\n=== PROJECT ZERO ===")
    print("Neural-guided chess engine")
    print("Enter moves in UCI format, e.g. e2e4.")
    print("Type 'help' for examples or 'quit' to stop.\n")

    get_neural_engine()

    while not board.is_game_over(claim_draw=True):

        print_board(board)

        if board.turn == chess.WHITE:

            move_text = input("Your move: ").strip().lower()

            if move_text in ("quit", "exit"):
                print(
                    "Game ended. This unfinished game was not saved."
                )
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
                f"Project Zero plays: "
                f"{board.san(move)} ({move.uci()})"
            )

            board.push(move)

    print_board(board)

    outcome = board.outcome(claim_draw=True)

    result = (
        outcome.result()
        if outcome
        else board.result()
    )

    print(f"Game over! Result: {result}")

    if outcome:
        print(
            "Reason: "
            f"{outcome.termination.name.replace('_', ' ').lower()}"
        )

    save_game(board, result)


# =========================================================
# START
# =========================================================

if __name__ == "__main__":

    try:
        play_game()

    except (KeyboardInterrupt, EOFError):
        print("\nProject Zero stopped.")

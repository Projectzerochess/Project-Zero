

"""
Project Zero - Chess Position Encoding

Converts chess boards and moves into numerical
data that the neural network can understand.
"""

import chess
import numpy as np


INPUT_PLANES = 18
BOARD_SIZE = 8
PROMOTION_TYPES = 5
POLICY_SIZE = 64 * 64 * PROMOTION_TYPES


# Promotion identifiers
PROMOTION_TO_ID = {
    None: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
}

ID_TO_PROMOTION = {
    value: key
    for key, value in PROMOTION_TO_ID.items()
}


def encode_board(board):
    """
    Convert a chess board into an 18 x 8 x 8 array.

    Planes:
        0-5:   White pieces P, N, B, R, Q, K
        6-11:  Black pieces P, N, B, R, Q, K
        12:    Side to move
        13-16: Castling rights
        17:    En passant square
    """

    encoded = np.zeros(
        (INPUT_PLANES, BOARD_SIZE, BOARD_SIZE),
        dtype=np.float32
    )

    piece_types = [
        chess.PAWN,
        chess.KNIGHT,
        chess.BISHOP,
        chess.ROOK,
        chess.QUEEN,
        chess.KING,
    ]

    for square, piece in board.piece_map().items():
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)

        color_offset = 0 if piece.color == chess.WHITE else 6
        plane = color_offset + piece_types.index(piece.piece_type)

        encoded[plane, rank_index, file_index] = 1.0

    # Side to move
    if board.turn == chess.WHITE:
        encoded[12, :, :] = 1.0

    # Castling rights
    if board.has_kingside_castling_rights(chess.WHITE):
        encoded[13, :, :] = 1.0

    if board.has_queenside_castling_rights(chess.WHITE):
        encoded[14, :, :] = 1.0

    if board.has_kingside_castling_rights(chess.BLACK):
        encoded[15, :, :] = 1.0

    if board.has_queenside_castling_rights(chess.BLACK):
        encoded[16, :, :] = 1.0

    # En passant square
    if board.ep_square is not None:
        file_index = chess.square_file(board.ep_square)
        rank_index = chess.square_rank(board.ep_square)

        encoded[17, rank_index, file_index] = 1.0

    return encoded


def move_to_index(move):
    """
    Convert a chess move into a neural network policy index.
    """

    promotion_id = PROMOTION_TO_ID.get(move.promotion)

    if promotion_id is None:
        raise ValueError("Unsupported promotion type")

    index = (
        (move.from_square * 64 + move.to_square)
        * PROMOTION_TYPES
        + promotion_id
    )

    return index


def index_to_move(index):
    """Convert a policy index back into a chess move."""

    if not 0 <= index < POLICY_SIZE:
        raise ValueError("Invalid policy index")

    promotion_id = index % PROMOTION_TYPES
    move_number = index // PROMOTION_TYPES

    from_square = move_number // 64
    to_square = move_number % 64

    promotion = ID_TO_PROMOTION[promotion_id]

    return chess.Move(
        from_square,
        to_square,
        promotion=promotion
    )


def legal_move_mask(board):
    """
    Create a mask identifying legal moves.

    True means the move is legal.
    False means the move must not be selected.
    """

    mask = np.zeros(POLICY_SIZE, dtype=np.bool_)

    for move in board.legal_moves:
        mask[move_to_index(move)] = True

    return mask


if __name__ == "__main__":
    board = chess.Board()

    encoded = encode_board(board)
    mask = legal_move_mask(board)

    print("Project Zero chess encoding ready!")
    print("Board shape:", encoded.shape)
    print("Policy size:", POLICY_SIZE)
    print("Legal moves:", int(mask.sum()))

    example_move = chess.Move.from_uci("e2e4")
    example_index = move_to_index(example_move)

    print("e2e4 policy index:", example_index)
    print("Decoded move:", index_to_move(example_index))
